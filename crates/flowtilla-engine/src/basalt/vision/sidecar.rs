//! The external vision sidecar (plan §5 phase 4; `MV1b`'s other half): the
//! resident `basalt-vision` encoder process a `--vision cpu` / GPU-number model
//! runs its images and videos through. Python's counterpart is the `Vision`
//! class (`basalt @ 0db0a4faa serve/engine/vision.py` 180-643) and its config
//! (`serve/engine/modelfile.py` 72-81, 121-133).
//!
//! The sidecar is a SEPARATE process from the engine: it is spawned with
//! `[vision_bin, --model <pack>]` plus `--gpu` when the mode is not `cpu`
//! (`vision.py` 186), it speaks its own stdin/stdout protocol - an optional
//! `VIDEO <state>` line, then `READY`, then one `ENC <img> <out>` /
//! `ENCV <video> <out> [words]` line per job answered with a bare `OK ...` /
//! `ERR ...` line (NO `ENC ` prefix, unlike the engine's pipe - `vision.py`
//! 548-569, 480-501), and `QUIT` ends it. The encoder's replies carry no
//! prefix, so the [`Encoder`] seam's payloads are the lines as they come.
//!
//! The lifecycle is the service's (`serve/service.py`): the encoder comes up
//! with the model's load (first: "a GPU encoder takes its VRAM before the
//! engine sizes its cache", 520-522), goes down with the model's unload
//! (771-772, 816-817, 997-1011), is restarted when a request finds it down
//! (`_encode_media`'s `ensure_loaded`, 1571), and a request that met a dead
//! encoder is answered with the 400 "the image could not be read: the vision
//! encoder stopped" (`_enc`'s empty line, `vision.py` 566-569) - never a 503.
//! The cache (the LRU, the pins, the combined files) is SHARED with the
//! in-engine path and survives the encoder's restarts; only the process and
//! its video state are the sidecar's.
//!
//! # Concurrency
//!
//! One state mutex guards the process, its stdin and the reader's line channel;
//! [`request`](SidecarVision::request) holds it across the bounded read, so the
//! sidecar serves one job at a time exactly as its single-threaded stdin loop
//! does. Liveness ([`alive`](SidecarVision::alive)) reads two atomics and never
//! the mutex, and the video state has its own mutex, so neither is held up by an
//! encode in flight. A reader thread owns the stdout pipe and pushes every line
//! into the channel; its EOF is the death, which is what `alive` and the
//! round trip's disconnected arm see.
//!
//! `rust_differs` (the cache's own note): the sidecar's `_encode_one`
//! (`vision.py` 512-546) re-normalizes on a tampered raw-key hit, while the
//! dynamic path this port shares (`EngineVision._encode_pinned`, 686-738)
//! encodes the bytes the request brought; the shared [`VisionCache`]
//! orchestration is the dynamic path's, ported as written.

// tools/lint-allows.toml: the sidecar's process table (its `Child`, stdin, the
// reader's line channel, the per-generation death flag) is owned by the encoder
// lifecycle, not by one router task; the state mutex is never held across an
// await and only bounds non-blocking pipe reads, as the registry's reap gate is.
#![allow(clippy::disallowed_types)]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::basalt::vision::cache::{EncodeFailure, Encoder};
use crate::bounds::VISION_READY_S;

/// `modelfile.py:18`: the sidecar's program name, joined with the engine
/// binary's own suffix (`basalt-vision.exe` on Windows, `modelfile.py:76`).
pub const VISION_EXE: &str = "basalt-vision";

/// `vision.py` 628: `proc.wait(timeout=10)` - the reap bound [`end`] gives a
/// sidecar that answered `QUIT` before it falls back to the kill. A healthy
/// encoder exits in milliseconds; this only bounds the stuck one.
const QUIT_WAIT_S: u64 = 10;

/// The sidecar's launch config (`modelfile.py` 72-81 `vision_config` + 121-127
/// `model_config`'s vision block, `vision.py` 186's argv and 842-851
/// `vision_env`). Pure data: the process it starts and the environment it
/// starts in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidecarConfig {
    /// The sidecar's program: the engine binary's directory holding
    /// `basalt-vision` with the engine's own suffix (`modelfile.py:76`).
    pub vision_bin: PathBuf,
    /// The model pack the sidecar opens (it reads the `vision/mmproj` inside
    /// the file itself, `modelfile.py:73`, `:81`), absolute.
    pub model: PathBuf,
    /// The `--vision` MODE text the config was built from (`"cpu"` or a card
    /// number): the [`card`](SidecarVision::card) read and the `--gpu` decision.
    pub mode: String,
    /// Whether the argv carries `--gpu` (`modelfile.py:124`: `vision != "cpu"`).
    pub gpu: bool,
    /// The environment additions the sidecar starts with (`vision.py` 842-851):
    /// a GPU-numbered mode pins the encoder to its card alone, every other mode
    /// inherits the engine's environment.
    pub env: Vec<(String, String)>,
}

/// `vision.py` 836-839 `vision_card`: the GPU number a vision mode names (the
/// sidecar's own card); `None` for `off`, `dynamic`, `cpu` and anything that is
/// not an ASCII digit string.
#[must_use]
pub fn vision_card(mode: &str) -> Option<u32> {
    let text = mode.trim();
    if !text.is_ascii() || text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// The sidecar's config for one launch (`modelfile.py` 72-81, 121-127;
/// `vision.py` 186, 842-851): `vision_bin` is the engine binary's sibling
/// `basalt-vision` with the engine's suffix, `--gpu` rides when the mode is not
/// `cpu`, and the environment pins a GPU-numbered mode to its card alone while
/// every other mode inherits the engine's own additions (`engine_env`).
#[must_use]
pub fn sidecar_config(
    engine_bin: &str,
    model_path: &str,
    mode: &str,
    engine_env: &[(String, String)],
) -> SidecarConfig {
    let bin = Path::new(engine_bin);
    let mut vision_bin = PathBuf::from(bin.parent().unwrap_or_else(|| Path::new("")));
    // `modelfile.py:76`: `VISION_EXE + engine.suffix` - the engine's own suffix
    // WITH its dot (".exe" on Windows, "" for a suffix-less binary). Python's
    // `Path.suffix` carries the dot and `Path::extension` does not, and the two
    // parts are CONCATENATED (not pushed as path components), so the name is
    // built as one string and joined to the engine's directory once.
    let suffix = bin
        .extension()
        .map_or_else(String::new, |ext| format!(".{}", ext.to_string_lossy()));
    vision_bin.push(format!("{VISION_EXE}{suffix}"));
    let env = match vision_card(mode) {
        // `vision.py` 842-851 `vision_env`: a GPU-numbered mode runs the sidecar
        // on that card alone.
        Some(card) => vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), card.to_string()),
        ],
        // Every other mode inherits the engine's environment.
        None => engine_env.to_vec(),
    };
    SidecarConfig {
        vision_bin,
        model: PathBuf::from(model_path),
        mode: mode.to_string(),
        gpu: mode != "cpu",
        env,
    }
}

/// Why a sidecar round trip did not answer.
#[derive(Debug)]
pub enum SidecarError {
    /// The encoder is down (no process, a broken pipe, or it was ended): the
    /// request earns the 400 "the {image|video} could not be read: the vision
    /// encoder stopped" (`vision.py` 543-544, 566-569), never a 503.
    Stopped,
    /// The encoder said nothing inside the bound (`vision.py` 260-280's
    /// `RuntimeError`): the message is the client's text tail, and the encoder
    /// is ended so the next request starts a fresh one.
    Silent(String),
    /// The scratch or the pipe failed at the OS level.
    Io(std::io::Error),
}

impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stopped => f.write_str("the vision encoder stopped"),
            Self::Silent(why) => f.write_str(why),
            Self::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for SidecarError {}

impl From<std::io::Error> for SidecarError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// The state of one sidecar process, under one lock (`vision.py` 197's
/// `self.lock` guards the same figures).
struct Inner {
    /// The child process, while one exists.
    proc: Option<Child>,
    /// Its stdin: the `ENC`/`ENCV`/`QUIT` lines go here (`vision.py` 554, 486).
    stdin: Option<ChildStdin>,
    /// The reader thread's lines: every stdout line, trimmed, in order. The
    /// handshake's `VIDEO`/`READY` and every `OK`/`ERR` reply ride it.
    lines: Option<Receiver<String>>,
    /// The reader thread itself; it ends on the pipe's EOF and is joined nowhere.
    reader: Option<JoinHandle<()>>,
    /// The encoder is down until restarted (`vision.py` 194 `stopped`).
    stopped: bool,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            proc: None,
            stdin: None,
            lines: None,
            reader: None,
            stopped: true,
        }
    }
}

/// The resident `basalt-vision` encoder (`vision.py` 180-643 `Vision`): the
/// process, its handshake, its `ENC`/`ENCV` round trips, its restart and its
/// end. The encoded-image cache is NOT here - it is the shared
/// [`VisionCache`](super::cache::VisionCache) the media pipeline spends, and it
/// survives this process's restarts.
pub struct SidecarVision {
    config: SidecarConfig,
    /// The sidecar's stderr: the engine's log when there is one (`vision.py`
    /// 188-190, `build_model`'s `log=cfg.get("log")`), else the null device.
    log: Option<PathBuf>,
    state: Mutex<Inner>,
    /// The `VIDEO <state>` line, under its own mutex so [`video_state`] is never
    /// held up by an encode in flight (`vision.py` 282-289).
    video: Mutex<Option<String>>,
    /// The CURRENT generation's death flag: its reader thread sets it on the
    /// pipe's EOF. A fresh `Arc` per [`start`](Self::start), so a STALE reader
    /// from an ended process sets the flag it was spawned with - no longer the
    /// current one - and can never mark the new process dead.
    dead: Mutex<Arc<AtomicBool>>,
    /// [`end`](Self::end) and the cleanups set this: down until restarted. Only
    /// the lifecycle paths touch it, so a plain atomic needs no generation.
    stopped: AtomicBool,
}

impl SidecarVision {
    /// A sidecar that is down until [`start`](Self::start) (`vision.py` 184-210
    /// `Vision.__init__` with `start=False`: an unloaded encoder is).
    #[must_use]
    pub fn new(config: SidecarConfig, log: Option<PathBuf>) -> Self {
        Self {
            config,
            log,
            state: Mutex::new(Inner::default()),
            video: Mutex::new(None),
            dead: Mutex::new(Arc::new(AtomicBool::new(true))),
            stopped: AtomicBool::new(true),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the encoder is up (`vision.py` 284-285 `alive`): not stopped and
    /// the current generation's reader has not seen the pipe's EOF. Atomics and
    /// one short mutex (never the state mutex an encode holds across its bounded
    /// read), so an encode in flight never holds this up.
    #[must_use]
    pub fn alive(&self) -> bool {
        if self.stopped.load(Ordering::Acquire) {
            return false;
        }
        let dead = self.dead.lock().unwrap_or_else(PoisonError::into_inner);
        !dead.load(Ordering::Acquire)
    }

    /// The `VIDEO <state>` line the sidecar said (`vision.py` 287-289
    /// `video_state`): `None` before it has said.
    #[must_use]
    pub fn video_state(&self) -> Option<String> {
        self.video.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// The encoder's card, from the mode it was configured with
    /// (`vision.py` 836-839 `vision_card`): `None` for `cpu` and the other
    /// non-numbered modes.
    #[must_use]
    pub fn card(&self) -> Option<u32> {
        vision_card(&self.config.mode)
    }

    /// Start the encoder if it is not already up (`vision.py` 239-258 `_start`):
    /// the spawn, the reader thread, then the handshake - an optional `VIDEO `
    /// line and the `READY` line, each bounded by [`VISION_READY_S`]. A start
    /// that fails leaves the encoder stopped, so the next request retries it.
    ///
    /// Blocking: the handshake waits for the process (a cold model load is not a
    /// hang, `vision.py` 22-24), so a caller on the runtime calls it through a
    /// blocking task.
    ///
    /// # Errors
    /// [`SidecarError::Io`] when the process could not spawn, and
    /// [`SidecarError::Silent`] / [`SidecarError::Stopped`] when the handshake
    /// said nothing or not `READY` (the Python's `RuntimeError` of
    /// `vision.py` 247-256).
    pub fn start(&self) -> Result<(), SidecarError> {
        let mut inner = self.lock();
        if self.alive() {
            return Ok(()); // already up
        }
        self.cleanup_locked(&mut inner);
        let mut command = Command::new(&self.config.vision_bin);
        command
            .arg("--model")
            .arg(&self.config.model)
            .envs(self.config.env.iter().cloned())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        if self.config.gpu {
            // `vision.py` 186: `["--gpu"]` when the config names a GPU.
            command.arg("--gpu");
        }
        command.stderr(match &self.log {
            // `vision.py` 188-190, 242-243: the sidecar's stderr goes to the
            // engine's log (appended), else the null device.
            Some(path) => Stdio::from(std::fs::OpenOptions::new().create(true).append(true).open(path)?),
            None => Stdio::null(),
        });
        let mut child = command.spawn()?;
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(SidecarError::Io(std::io::Error::other(
                "the sidecar's stdout could not be taken",
            )));
        };
        let Some(stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(SidecarError::Io(std::io::Error::other(
                "the sidecar's stdin could not be taken",
            )));
        };
        let (tx, rx) = mpsc::channel();
        // A fresh death flag for THIS generation: the stale reader of an ended
        // process holds the previous one, so its EOF can never mark this process
        // dead (the race a shared flag would lose against a fast restart).
        let dead = Arc::new(AtomicBool::new(false));
        let reader_dead = Arc::clone(&dead);
        let reader = std::thread::spawn(move || pump(stdout, tx, reader_dead));
        *self.dead.lock().unwrap_or_else(PoisonError::into_inner) = dead;
        *self.video.lock().unwrap_or_else(PoisonError::into_inner) = None;
        inner.proc = Some(child);
        inner.stdin = Some(stdin);
        inner.lines = Some(rx);
        inner.reader = Some(reader);
        inner.stopped = false;
        self.stopped.store(false, Ordering::Release);
        // The handshake (vision.py 247-256), under the same lock: an optional
        // `VIDEO ` line, then `READY`, each bounded by VISION_READY_S.
        self.handshake_locked(&mut inner)?;
        Ok(())
    }

    /// The handshake off the lock's holder: the `VIDEO `/`READY` lines the reader
    /// collected, each bounded by [`VISION_READY_S`] (`vision.py` 247-256).
    fn handshake_locked(&self, inner: &mut Inner) -> Result<(), SidecarError> {
        let deadline = Instant::now() + Duration::from_secs(VISION_READY_S);
        let first = self.read_line_locked(inner, deadline)?;
        let second = if let Some(state) = first.strip_prefix("VIDEO ") {
            // `vision.py` 248-250: whether it reads video, before READY.
            *self.video.lock().unwrap_or_else(PoisonError::into_inner) = Some(state.trim().to_string());
            self.read_line_locked(inner, deadline)?
        } else {
            first
        };
        if !second.starts_with("READY") {
            // `vision.py` 251-252: the RuntimeError's text.
            self.cleanup_locked(inner);
            return Err(SidecarError::Silent(format!(
                "the vision encoder did not start: {}",
                second.trim()
            )));
        }
        Ok(())
    }

    /// One line off the reader's channel, bounded by `deadline`
    /// (`vision.py` 260-280 `_readline`): a timeout ends the encoder and raises
    /// the Python's message; a closed channel is the death.
    fn read_line_locked(&self, inner: &mut Inner, deadline: Instant) -> Result<String, SidecarError> {
        let left = deadline.saturating_duration_since(Instant::now());
        let answered = inner.lines.as_ref().map(|lines| lines.recv_timeout(left));
        match answered {
            Some(Ok(line)) => Ok(line),
            Some(Err(mpsc::RecvTimeoutError::Timeout)) => {
                let why = format!("the vision encoder did not start: it said nothing for {VISION_READY_S} s");
                self.cleanup_locked(inner);
                Err(SidecarError::Silent(why))
            }
            Some(Err(mpsc::RecvTimeoutError::Disconnected)) => {
                self.cleanup_locked(inner);
                Err(SidecarError::Stopped)
            }
            None => Err(SidecarError::Stopped),
        }
    }

    /// End the encoder (`vision.py` 295-298 `unload` + 619-631 `_quit`): `QUIT`
    /// in, the pipes closed, the process ended. The encoded images stay cached
    /// on disk - the cache is not here. Best effort: a sidecar that does not
    /// answer `QUIT` is killed.
    pub fn end(&self) {
        let mut inner = self.lock();
        self.quit_locked(&mut inner);
    }

    /// Start the encoder again, keeping the cache (`vision.py` 300-303
    /// `restart`): the old process is ended, a fresh one started.
    ///
    /// # Errors
    /// As [`start`](Self::start).
    pub fn restart(&self) -> Result<(), SidecarError> {
        self.end();
        self.start()
    }

    /// One `ENC`/`ENCV` round trip (`vision.py` 548-569 `_enc`, 480-501 `_encv`):
    /// the line in, the encoder's one reply line out. A broken pipe or a dead
    /// encoder is [`SidecarError::Stopped`]; a silent one inside `timeout` is
    /// [`SidecarError::Silent`] and is ended, so the next request starts a fresh
    /// one. The state mutex is held across the bounded read, so the sidecar
    /// serves one job at a time exactly as its single-threaded stdin loop does.
    ///
    /// # Errors
    /// As above; [`SidecarError::Io`] for a spawn-level failure (never here: the
    /// process exists by the time a round trip runs).
    pub fn request(&self, line: &str, timeout: Duration) -> Result<String, SidecarError> {
        let mut inner = self.lock();
        if inner.stopped || inner.proc.is_none() {
            return Err(SidecarError::Stopped);
        }
        if let Some(stdin) = inner.stdin.as_mut() {
            // The sidecar's protocol is line-based (`readline`, `vision.py`
            // 268): the line goes out WITH its newline (`vision.py` 554 writes
            // `f"ENC {img} {out}\n"`), or the encoder waits for a newline that
            // never comes.
            let written = stdin
                .write_all(line.as_bytes())
                .and_then(|()| stdin.write_all(b"\n"))
                .and_then(|()| stdin.flush());
            if written.is_err() {
                // `vision.py` 556-559: a broken pipe is the sidecar stopped.
                self.quit_locked(&mut inner);
                return Err(SidecarError::Stopped);
            }
        }
        let answered = inner.lines.as_ref().map(|lines| lines.recv_timeout(timeout));
        match answered {
            Some(Ok(reply)) => Ok(reply),
            Some(Err(mpsc::RecvTimeoutError::Timeout)) => {
                // `vision.py` 561-565: silent - the encoder was ended and the
                // request fails with the bound's own text.
                let why = format!("it said nothing for {} s", timeout.as_secs());
                self.quit_locked(&mut inner);
                Err(SidecarError::Silent(why))
            }
            Some(Err(mpsc::RecvTimeoutError::Disconnected)) => {
                // `vision.py` 566-569: the pipe went - the encoder stopped.
                self.quit_locked(&mut inner);
                Err(SidecarError::Stopped)
            }
            None => Err(SidecarError::Stopped),
        }
    }

    /// `QUIT` in, the process ended, the pipes dropped and the encoder marked
    /// down (`vision.py` 619-637 `_quit` + `close`'s end): a bounded reap after
    /// the `QUIT`, then the kill the `_cleanup_proc` falls back to (212-237).
    fn quit_locked(&self, inner: &mut Inner) {
        if let Some(mut proc) = inner.proc.take() {
            if let Some(mut stdin) = inner.stdin.take() {
                let _ = stdin.write_all(b"QUIT\n");
                let _ = stdin.flush();
            }
            // `vision.py` 628: `proc.wait(timeout=10)` - a bounded reap so a
            // sidecar that answers QUIT exits cleanly (and settles its log),
            // then the kill the `_cleanup_proc` falls back to (212-237).
            let deadline = Instant::now() + Duration::from_secs(QUIT_WAIT_S);
            loop {
                match proc.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
                    _ => {
                        let _ = proc.kill();
                        let _ = proc.wait();
                        break;
                    }
                }
            }
        }
        inner.stdin = None;
        inner.lines = None;
        inner.reader = None;
        inner.stopped = true;
        self.stopped.store(true, Ordering::Release);
    }

    /// End the process and drop its pipes WITHOUT the `QUIT` write (the process
    /// is already dead or unanswerable): `vision.py` 212-237 `_cleanup_proc`.
    fn cleanup_locked(&self, inner: &mut Inner) {
        if let Some(mut proc) = inner.proc.take() {
            let _ = proc.kill();
            let _ = proc.wait();
        }
        inner.stdin = None;
        inner.lines = None;
        inner.reader = None;
        inner.stopped = true;
        self.stopped.store(true, Ordering::Release);
    }
}

impl Drop for SidecarVision {
    /// A dropped sidecar ends its process (`vision.py` 633-642 `close`: the
    /// encoder quits; the work folder is the cache's `VisionDir`, not here).
    fn drop(&mut self) {
        let mut inner = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        self.quit_locked(&mut inner);
    }
}

/// The reader thread's body (`vision.py` 266-270's read half): every stdout
/// line, trimmed, into the channel; the thread ends on the pipe's EOF and marks
/// `dead`, which is how `alive` and the round trip's disconnected arm see the
/// death.
#[allow(clippy::needless_pass_by_value)] // tools/lint-allows.toml: a thread body owns its pipe, sender and death flag
fn pump(stdout: std::process::ChildStdout, tx: mpsc::Sender<String>, dead: Arc<AtomicBool>) {
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                if tx.send(line.trim_end().to_string()).is_err() {
                    break;
                }
            }
        }
    }
    dead.store(true, Ordering::Release);
}

/// The [`Encoder`] the vision cache drives over the SIDECAR's pipe (the phase-4
/// twin of the in-engine `PipeEncoder` and the task's `TaskEncoder`): one
/// `ENC <img> <out>` line per image (`vision.py` 509-510 `_encode_pinned` walks
/// `_encode_one`, and `_enc` writes one pair per line, 554 - the sidecar's wire
/// is one pair per line, unlike the engine's batched `ENC`), one `ENCV` per
/// video (`vision.py` 486), and the bare `OK ...` / `ERR ...` replies the
/// sidecar answers with (no `ENC ` prefix to strip).
///
/// It blocks its calling thread for the reply - the cache holds its lock across
/// the call, as the Python's does - so it runs on the media pipeline's
/// `spawn_blocking` thread, exactly like the in-engine bridges.
pub struct SidecarEncoder {
    sidecar: Arc<SidecarVision>,
    timeout: Duration,
}

impl SidecarEncoder {
    /// The encoder over one sidecar. `timeout` is the answer's bound:
    /// [`VISION_ENCODE_S`](crate::bounds::VISION_ENCODE_S) in production
    /// (`vision.py` 26), shrunk by a test.
    #[must_use]
    pub fn new(sidecar: Arc<SidecarVision>, timeout: Duration) -> Self {
        Self { sidecar, timeout }
    }

    /// One round trip mapped the way the cache's [`EncodeFailure`] reads it:
    /// the sidecar's `ERR <why>` is the refusal with the `why` RAW (`vision.py`
    /// 543-544's `line[4:]`), and a stopped or silent encoder is the refusal
    /// "the vision encoder stopped" / the bound's own text - a 400, never a 503
    /// (the sidecar's death is the service's to restart, `service.py` 1571).
    fn round_trip(&self, line: &str) -> Result<String, EncodeFailure> {
        match self.sidecar.request(line, self.timeout) {
            Ok(reply) if reply.starts_with("ERR") => {
                // `vision.py` 543: `line[4:]` - the why after "ERR".
                let why = reply.get(4..).unwrap_or("");
                Err(EncodeFailure::Refused(why.to_string()))
            }
            Ok(reply) => Ok(reply),
            Err(SidecarError::Stopped) => Err(EncodeFailure::Refused("the vision encoder stopped".to_string())),
            Err(SidecarError::Silent(why)) => Err(EncodeFailure::Refused(why)),
            Err(SidecarError::Io(error)) => Err(EncodeFailure::Refused(error.to_string())),
        }
    }
}

impl Encoder for SidecarEncoder {
    /// Every uncached image, ONE `ENC <img> <out>` line each (`vision.py`
    /// 509-510): one reply line per job, in order.
    fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)]) -> Result<Vec<String>, EncodeFailure> {
        let mut lines = Vec::with_capacity(jobs.len());
        for (img, out) in jobs {
            let line = format!("ENC {} {}", img.display(), out.display());
            lines.push(self.round_trip(&line)?);
        }
        Ok(lines)
    }

    /// One video through `ENCV` (`vision.py` 480-501 `_encv`): the single
    /// `OK <groups> <nx> <ny> <ms> <times>` or `ERR <why>` line.
    fn encode_video(&mut self, video: &Path, part: &Path, words: &str) -> Result<String, EncodeFailure> {
        let line = format!("ENCV {} {} {}", video.display(), part.display(), words);
        // `vision.py` 486: `.rstrip()` - no trailing space when the words are empty.
        self.round_trip(line.trim_end())
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    /// `vision.py` 836-839 `vision_card`: the card a mode names, `None` for the
    /// non-numbered modes and anything that is not an ASCII digit string.
    #[test]
    fn vision_card_reads_only_ascii_digit_modes() {
        assert_eq!(vision_card("cpu"), None);
        assert_eq!(vision_card("dynamic"), None);
        assert_eq!(vision_card("off"), None);
        assert_eq!(vision_card(""), None);
        assert_eq!(vision_card("0"), Some(0));
        assert_eq!(vision_card("12"), Some(12));
        // `vision.py` 838 trims, and odd Unicode digits are the error, not int()'s guess.
        assert_eq!(vision_card(" 3 "), Some(3));
        assert_eq!(vision_card("1a"), None);
        assert_eq!(vision_card("١"), None);
    }

    /// `modelfile.py` 76: the sidecar is the engine binary's sibling
    /// `basalt-vision` with the engine's OWN suffix, concatenated (not pushed as
    /// a path component) and with the dot Python's `suffix` carries.
    #[test]
    fn sidecar_config_names_the_engine_sibling_with_its_suffix() {
        let cfg = sidecar_config("/usr/bin/basalt", "/packs/A.basalt", "cpu", &[]);
        assert_eq!(cfg.vision_bin, PathBuf::from("/usr/bin/basalt-vision"));
        let exe = sidecar_config("/usr/bin/basalt.exe", "/packs/A.basalt", "cpu", &[]);
        assert_eq!(exe.vision_bin, PathBuf::from("/usr/bin/basalt-vision.exe"));
        // A suffix-less binary in a bare directory: the name joins to "" cleanly.
        let bare = sidecar_config("basalt", "/packs/A.basalt", "cpu", &[]);
        assert_eq!(bare.vision_bin, PathBuf::from("basalt-vision"));
    }

    /// `modelfile.py` 124 + `vision.py` 186: `--gpu` rides when the mode is not
    /// `cpu`, and the model is the pack's absolute path.
    #[test]
    fn sidecar_config_gpu_flag_and_model() {
        let cpu = sidecar_config("/usr/bin/basalt", "/packs/A.basalt", "cpu", &[]);
        assert!(!cpu.gpu, "cpu mode carries no --gpu");
        let card = sidecar_config("/usr/bin/basalt", "/packs/A.basalt", "1", &[]);
        assert!(card.gpu, "a card-numbered mode carries --gpu");
        assert_eq!(card.model, PathBuf::from("/packs/A.basalt"));
        assert_eq!(card.mode, "1");
    }

    /// `vision.py` 842-851 `vision_env`: a GPU-numbered mode pins the encoder to
    /// its card alone; every other mode inherits the engine's environment.
    #[test]
    fn sidecar_config_env_pins_a_card_or_inherits() {
        let engine_env = vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string()),
        ];
        let card = sidecar_config("/usr/bin/basalt", "/packs/A.basalt", "2", &engine_env);
        assert_eq!(
            card.env,
            vec![
                ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
                ("CUDA_VISIBLE_DEVICES".to_string(), "2".to_string()),
            ],
            "a numbered mode overrides the engine's CUDA view with its own card"
        );
        let cpu = sidecar_config("/usr/bin/basalt", "/packs/A.basalt", "cpu", &engine_env);
        assert_eq!(cpu.env, engine_env, "cpu mode inherits the engine's environment");
    }
}
