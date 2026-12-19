//! Task TG1c: the tool compatibility gate (plan §10.2): the operator tools'
//! OWN parsing against a running Flowtilla, compared with Python Basalt's.
//!
//! The gate reads `$FLOWTILLA_TOOLS_DIR` (the integrator exports it in the
//! trial gate); unset or empty it prints the skip line and passes. Set, it
//! boots `flowtilla` on a REAL Basalt model - the one loaded model alias `m`,
//! no requests - runs `tests/tool_gate/drive.py` against its port and compares
//! the parsed fields with `tests/tool_gate/golden/flowtilla_vs_python.json`.
//! The tool is read from the tools dir at run time only; it is never vendored
//! (the gate's README: `tests/tool_gate/README.md`).
//!
//! WHY the state is a Basalt model over the conformance fake engine, and not
//! the `boot_openai_child.rs` fake child this gate booted before: the golden's
//! `info.ctx` and `slots` figures are the engine's own - `meta.n_ctx` is
//! `engine.max_context or known_ctx or configured_ctx` (basalt @ 0db0a4faa
//! `serve/service.py` 120-121) and every `/slots` row's `n_ctx` is
//! `engine.max_context` with `max(1, engine.batch)` rows (1080, 1086, 1148).
//! The `openai_child` fake child answers only `/health`: it has no context to
//! report and publishes no live facts, so those fields could never reach
//! Python's figures whatever the static facts carry. The Python capture runs
//! the SAME state on the reference side - one Basalt model, alias `m`, over
//! the same conformance fake engine at the same `--max-running` and `--ready`
//! (the capture's exact invocation: `tests/tool_gate/README.md`) - so both
//! servers read the same READY context and the same INFO words, and the
//! parsed fields meet on the figures both engines answered. The pack is the
//! real minimal one (`write_model_pack`, the `pk2_pack_boot` layout) so both
//! start-ups read the same tokenizer and the same dialect; the fake engine is
//! the conformance one (`conformance/fake-engine/fake_batch.py`, the Basalt
//! test suite's own scripted engine), behind the raw-byte tee
//! (`basalt_la4/tee_engine.py`) the Basalt binary tests drive it with.
//!
//! The golden's `known_gaps` lists the fields Flowtilla is known to differ on
//! today, each with the plan item that closes it and Flowtilla's current
//! value. A gap that now matches Python fails (the list shrinks as the items
//! land), and so does one that is neither its pin nor Python's; an unpinned
//! golden value (`null`, "needs a Python capture") keeps the pin rule.
//!
//! The rules of the run are the boot tests': no `/tmp` (every file lives under
//! `logs/tmp/tool-gate`), free ports from binding `127.0.0.1:0`, every wait
//! bounded, a signal only ever to this test's own process tree (the test
//! process is a child subreaper, `support/proc_guard.rs`, and the `Boot`'s
//! `Drop` kills and reaps that tree - no pid list, no scan by name), and
//! `python3` required - a missing one fails by name, never skips.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "support/proc_guard.rs"]
mod proc_guard;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::{json, Value};

/// The budget of the whole gate test, from the boot to the end of its
/// teardown: ONE deadline, 100 s under nextest's 120 s termination
/// (`.config/nextest.toml`: 4 periods of 30 s), so the Boot's drop always
/// runs (ds-tg1c-r5 M2: separate bounds added up to ~170 s). The boot, the
/// load and the driver draw on it less the teardown's reserve; the stop gets
/// [`STOP_WAIT`], the tree check what is left less the drop's `REAP_WAIT`.
const TEST_BUDGET: Duration = Duration::from_secs(100);
/// The bound of the server's exit after our own SIGTERM (part of the
/// teardown's reserve).
const STOP_WAIT: Duration = Duration::from_secs(20);
/// The bound of one raw socket read: no request of the gate may go quiet for
/// longer than the server's own queue beat.
const READ_WAIT: Duration = Duration::from_secs(20);

/// The repo root's `tests/tool_gate/`: the driver and the golden live beside
/// each other, outside every crate (`CARGO_MANIFEST_DIR` is the server crate).
fn gate_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/tool_gate")
}

/// The context the fake engine advertises (`--ready`): the Python capture
/// runs the same fake at the same word, so both servers read the same READY
/// context into `engine.max_context` (the golden's `info.ctx` and the `/slots`
/// rows' `n_ctx`).
const CTX: i64 = 4096;
/// The fake engine's slots (`--max-running`): the fake advertises
/// `INFO batch_slots=2` (`fake_batch.py`: `fit` defaults to the slot count,
/// and `text_prompt=1` needs `fit >= 2`), so both engines report `batch` 2 and
/// `/slots` answers `max(1, batch)` = 2 idle rows on both sides. The Python
/// capture runs the same fake at the same word (README: the capture
/// invocation).
const SLOTS: i64 = 2;

/// The raw-byte tee of `crates/flowtilla-engine/tests/basalt_la4/tee_engine.py`,
/// which records every stdin byte it relays and starts the conformance fake
/// engine on the rest - the engine wrapper `basalt_s_binary.rs` drives the
/// fake with, and the one Python's `ProcessEngine` was driven with beside it
/// (the R7 stdin-diff run's doc, `tee_engine.py` 19-21).
fn tee() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/basalt_la4/tee_engine.py")
}

/// The tokenizer dir the pack's `tokenizer/*` sections carry: the tiny qwen4
/// pack files `tests/data/lc5b_tok/` (the pattern `lc5b_basalt_kit.rs` and
/// `basalt_s_binary.rs` use), so both servers' start-ups read the same
/// tokenizer and the same `qwen4exp`/`qwen4` dialect.
fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok")
}

/// A scratch dir of the gate under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tool-gate")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// `python3` is required for the gate (the tee and the fake engine are both
/// Python, and the engine script runs them): a PATH search names it, a missing
/// one is a failure, never a skip.
fn require_python3() {
    let found = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join("python3"))
        .any(|candidate| {
            fs::metadata(&candidate).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        });
    assert!(
        found,
        "python3 is required for the tool gate's Basalt state: install it (apt install python3)"
    );
}

/// One section to write: its name, its bytes, and the digest its index entry
/// stores (`None`: the real sha256 of the bytes). The same writer
/// `basalt_s_binary.rs` and `pk2_pack_boot/support.rs` carry (the layout
/// Python's `ModelWriter` writes and `ModelFile` reads, basalt @ 0db0a4faa
/// `tools/model_file.py` 21-32, 277-321).
struct Sec<'a> {
    name: &'a str,
    data: &'a [u8],
    digest: Option<[u8; 32]>,
}

/// The header fields a pack writer takes; everything else stays valid.
struct Head {
    magic: [u8; 8],
    version: u32,
    /// `None`: the number of sections written.
    n: Option<u32>,
    /// `None`: what the sections need.
    file_bytes: Option<u64>,
}

impl Default for Head {
    fn default() -> Self {
        Self {
            magic: *b"BASALTMF",
            version: 2,
            n: None,
            file_bytes: None,
        }
    }
}

/// The header window of a pack: the first 64 KiB hold the header and the
/// section index (basalt @ 0db0a4faa `tools/model_file.py` 27 `HEADER_BYTES`).
const HEADER_BYTES: usize = 65536;

/// Write the pack at `path`: the header, the index inside the first 64 KiB,
/// the sections right after.
fn write_pack(path: &Path, head: &Head, secs: &[Sec]) {
    let mut entries = Vec::new();
    let mut offset = HEADER_BYTES as u64;
    let mut body = Vec::new();
    for s in secs {
        let digest = s
            .digest
            .unwrap_or_else(|| flowtilla_engine::basalt::pack::sha256(s.data));
        entries.push((s.name, offset, s.data.len() as u64, digest));
        body.extend_from_slice(s.data);
        offset += s.data.len() as u64;
    }
    let n = head.n.unwrap_or_else(|| {
        u32::try_from(entries.len()).unwrap_or_else(|why| panic!("the section count fits u32: {why}"))
    });
    let file_bytes = head.file_bytes.unwrap_or(offset);
    let mut out = Vec::new();
    out.extend_from_slice(&head.magic);
    out.extend_from_slice(&head.version.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&file_bytes.to_le_bytes());
    out.extend_from_slice(&[0u8; 40]);
    for (name, off, size, digest) in &entries {
        let mut entry = [0u8; 128];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[64..72].copy_from_slice(&off.to_le_bytes());
        entry[72..80].copy_from_slice(&size.to_le_bytes());
        entry[80..112].copy_from_slice(digest);
        out.extend_from_slice(&entry);
    }
    out.resize(HEADER_BYTES, 0);
    out.extend_from_slice(&body);
    fs::write(path, &out).unwrap_or_else(|why| panic!("the pack {} writes: {why}", path.display()));
}

/// The model file the config names (`packs/fake.basalt`, relative to the
/// boot's working dir): a real minimal Qwen4 pack - a meta naming the
/// `qwen4exp` architecture and the `qwen4` chat protocol (`pack_info` reads
/// both; Python's `dialect_for` answers the same Qwen4 dialect from the same
/// meta, `serve/models/__init__.py` 106-111) plus the tiny qwen4 tokenizer
/// files as the `tokenizer/*` sections. The fake ENGINE never reads it; both
/// start-ups do (`basalt_s_binary.rs`'s `write_model_pack`, the same shape).
fn write_model_pack(dir: &Path) {
    let meta = serde_json::to_vec(&json!({
        "name": "m",
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "tokenizer.chat_protocol": "qwen4",
        },
    }))
    .unwrap_or_else(|err| panic!("the meta is valid JSON: {err}"));
    let tok_dir = tokenizer();
    let read = |name: &str| {
        fs::read(tok_dir.join(name)).unwrap_or_else(|err| panic!("the tokenizer file {name} reads: {err}"))
    };
    let secs = [
        Sec {
            name: "meta",
            data: &meta,
            digest: None,
        },
        Sec {
            name: "tokenizer/vocab.json",
            data: &read("vocab.json"),
            digest: None,
        },
        Sec {
            name: "tokenizer/merges.txt",
            data: &read("merges.txt"),
            digest: None,
        },
        Sec {
            name: "tokenizer/token_type.json",
            data: &read("token_type.json"),
            digest: None,
        },
        Sec {
            name: "tokenizer/tokenizer.json",
            data: &read("tokenizer.json"),
            digest: None,
        },
    ];
    let packs = dir.join("packs");
    fs::create_dir_all(&packs).unwrap_or_else(|err| panic!("the packs dir creates: {err}"));
    write_pack(&packs.join("fake.basalt"), &Head::default(), &secs);
}

/// The engine binary of the boot: a scratch-dir script that runs the tee
/// around the conformance fake with the two words the config file cannot carry
/// (`--max-running`: a model entry's word is a ROUTER flag and never reaches a
/// Basalt engine's argv, `basalt_s_binary.rs` 21-27; `--ready`: carried here
/// so the word stands once) - the same script the Python capture runs
/// (README: the capture invocation), so both engines advertise the same INFO
/// words and the same READY context. The script also answers the Python
/// router's two start-up probes, which the Flowtilla boot never sends:
/// `--list-flags` (the engine's own flag list, `serve/config.py` 36-46) and
/// `--gpu-plan` (the engine's card plan, `serve/engine/vision.py` 48) - the
/// fake needs neither a GPU nor a flag list, so each answers once and exits.
fn engine_bin(dir: &Path) -> String {
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nfor a in \"$@\"; do\n  case \"$a\" in\n    --list-flags)\n      printf '%s\\n' \"--model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir\"; exit 0;;\n    --gpu-plan)\n      printf '%s\\n' '{{\"devices\": \"0\", \"cards\": [{{\"smi\": 0}}]}}'; exit 0;;\n  esac\ndone\n\
         exec python3 \"{tee}\" --record \"{rec}\" --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx}\n",
        tee = tee().display(),
        rec = rec.display(),
        hold = hold.display(),
        slots = SLOTS,
        ctx = CTX,
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// The one-model `--config` the binary boots on: ONE Basalt model (an entry
/// with no `"backend"` is Basalt) over the real minimal pack
/// `write_model_pack` writes to `packs/fake.basalt` (relative to the boot's
/// working dir), alias `m`, configured `--max-context` the fake's own READY
/// context ([`CTX`]) - the static facts' `n_ctx` before any start
/// (`main.rs`' `configured_context`, the process.py 317-318 seed) - and
/// `"ready"` the same context as the engine word. The golden's state (one
/// loaded model, alias `m`, no requests) is the state the tool parses, and the
/// state the Python capture runs (README: the capture invocation).
fn write_config(dir: &Path) -> PathBuf {
    write_model_pack(dir);
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "models": [{
            "model": "packs/fake.basalt",
            "alias": "m",
            "ready": CTX,
            "max-context": CTX,
        }],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for every assertion
/// message: a refused start-up is visible in the test failure itself.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The grace the stopped server's engine tree (the tee and the fake behind
/// it) may take to leave this test's tree: the stop ladder's rungs plus the
/// fake's own exit.
const ENGINE_GRACE: Duration = Duration::from_secs(20);

// The waits before the teardown must keep a share of the budget.
const _: () = assert!(TEST_BUDGET.as_secs() > STOP_WAIT.as_secs() + ENGINE_GRACE.as_secs() + REAP_WAIT.as_secs());

/// nextest's termination of a test (`.config/nextest.toml`: 4 periods of
/// 30 s). The whole budget and the drop's reap included must end inside it.
const NEXTEST_LIMIT: Duration = Duration::from_secs(120);
const _: () = assert!(TEST_BUDGET.as_secs() + REAP_WAIT.as_secs() < NEXTEST_LIMIT.as_secs());

/// The live processes of this test's own tree: every descendant of the test
/// process ([`descendants`]) but a zombie, which has ended and only waits to
/// be reaped (`/proc/<pid>/stat` state `Z`, or `X` while it goes away).
fn live_tree() -> Vec<u32> {
    descendants(own_pid())
        .into_iter()
        .filter(|pid| {
            // Only an ended process reads as not live: its stat is gone
            // (`NotFound`) or the read raced its exit (`ESRCH`). Any other
            // read error is no answer, so it fails the test instead of hiding
            // a live process (proc_guard's `ppid_in` rule).
            match fs::read_to_string(format!("/proc/{pid}/stat")) {
                Ok(stat) => stat
                    .rfind(')')
                    .and_then(|end| stat[end + 1..].split_whitespace().next())
                    .is_some_and(|state| state != "Z" && state != "X"),
                Err(err)
                    if err.kind() == std::io::ErrorKind::NotFound
                        || err.raw_os_error() == Some(rustix::io::Errno::SRCH.raw_os_error()) =>
                {
                    false
                }
                Err(err) => panic!("/proc/{pid}/stat cannot be read: {err}"),
            }
        })
        .collect()
}

/// The end-of-test orphan check: once the server has stopped, no live process
/// is left in this test's own tree within `within` (the caller's share of the
/// budget). The test process is a child subreaper ([`Boot::start`]),
/// so an engine the server failed to end is still ours to see here, whatever
/// its parent was; nothing outside our tree is looked at.
fn assert_tree_ended(within: Duration) {
    let deadline = Instant::now() + within;
    let left = loop {
        let left = live_tree();
        if left.is_empty() || Instant::now() >= deadline {
            break left;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(
        left.is_empty(),
        "processes {left:?} of this test's own tree are still alive {} s after the server stopped",
        within.as_secs()
    );
}

/// The started binary: the child we own, its port and its two log files. Its
/// `Drop` is the last guard: it kills and reaps this test's whole process tree
/// (`proc_guard::end_tree`), so a red test still leaks no process and never
/// touches another test's.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over this test's
    /// config and the engine script [`engine_bin`] built (`--engine-bin`: the
    /// config file refuses `server.engine-bin`, `main.rs`' Basalt refusal),
    /// with `HOME` pointed at the scratch dir (the pack's cache dir lands under
    /// `$HOME/.cache/basalt`, PK2's rule - never the real `$HOME`,
    /// `basalt_s_binary.rs`'s Boot) and `XDG_CACHE_HOME`/`RUST_LOG` set, both
    /// streams redirected into files in the scratch dir.
    fn start(dir: &Path, engine: &str) -> Self {
        // Before the spawn: every process the server starts, and every orphan
        // of one, stays in this test's own tree for `Drop`'s `end_tree`.
        become_subreaper();
        let config = write_config(dir);
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let home = dir.join("home");
        fs::create_dir_all(&home).expect("the home dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        // The port race of 2026-12-11: a free port is dropped before the
        // child binds it, so a concurrent gate can take it in between - the
        // helper retries a candidate the child refuses as taken.
        let (child, port) = boot_port::spawn_on_fresh_port(
            |port| {
                let out = fs::File::create(&out_log).expect("the stdout log opens");
                let err = fs::File::create(&err_log).expect("the stderr log opens");
                let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                    .arg("--config")
                    .arg(&config)
                    .arg("--engine-bin")
                    .arg(engine)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .current_dir(dir)
                    .env("HOME", &home)
                    .env("XDG_CACHE_HOME", &cache)
                    .env("RUST_LOG", "info")
                    .stdout(Stdio::from(out))
                    .stderr(Stdio::from(err))
                    .spawn()
                    .expect("the flowtilla binary spawns");
                boot_port::Spawned {
                    child,
                    err_log: err_log.clone(),
                }
            },
            boot_port::fresh_ports(),
        );
        Self {
            child,
            port,
            out_log,
            err_log,
        }
    }

    /// The tails of both logs, for an assertion message.
    fn tails(&self) -> String {
        format!(
            "stdout tail:\n{}\nstderr tail:\n{}",
            tail(&self.out_log),
            tail(&self.err_log)
        )
    }
}

impl Drop for Boot {
    fn drop(&mut self) {
        // The whole tree of THIS test process, whatever state the server is
        // in: nextest runs each test in its own process, and the Boot's start
        // made it a child subreaper, so the server, its engine tree (the tee
        // and the fake behind it) and every
        // orphan of theirs are in it. `end_tree` SIGKILLs and reaps it until
        // none is left - no recorded list, no scan by name, and nothing
        // outside our own tree is ever signalled (ds-tg1c MEDIUM) - and a tree
        // it cannot end within `REAP_WAIT` fails the test.
        end_tree(REAP_WAIT);
        // `end_tree` reaped our child as well; this only settles std's handle.
        let _ = self.child.try_wait();
    }
}

/// One hand-written HTTP/1.1 GET with `Connection: close`: the server crate's
/// dev-dependencies hold no HTTP client and none is added (the driver below
/// is the only client, and it is Python's).
fn get_request(path: &str) -> Vec<u8> {
    format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tg1c-tool-gate\r\n\
         Accept: */*\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

/// Send `req` on a fresh socket and read the answer until EOF, the per-read
/// [`READ_WAIT`] or the caller's absolute `deadline`, whichever comes first
/// (ds-tg1c-r6 HIGH: with only a per-read bound, a server trickling a byte
/// per read kept one answer going past nextest's limit, where the Boot's drop
/// never runs). A refused connect, or a deadline already passed, is an empty
/// answer, not a panic: the health poll starts before the binary has bound
/// its port.
fn answer(port: u16, req: &[u8], deadline: Instant) -> Vec<u8> {
    let left = || bound_left(deadline, Instant::now());
    let Some(bound) = left() else {
        return Vec::new();
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        return Vec::new();
    };
    // The write's bound is what is left AFTER the connect (ds-tg1c-r7 MEDIUM:
    // a slow connect must not hand the write a second full bound).
    let Some(bound) = left() else {
        return Vec::new();
    };
    socket.set_write_timeout(Some(bound)).expect("the write bound stands");
    socket.write_all(req).expect("the request is written");
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    while let Some(bound) = left() {
        socket.set_read_timeout(Some(bound)).expect("the read bound stands");
        match socket.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                break;
            }
            Err(e) => panic!("the answer reads: {e}"),
        }
    }
    data
}

/// The shortest socket timeout [`answer`] ever sets.
const MIN_SOCKET_WAIT: Duration = Duration::from_millis(1);

/// The bound one socket call of [`answer`] may take at `now`: the shorter of
/// [`READ_WAIT`] and what is left before `deadline`, or `None` - expired -
/// when that is under [`MIN_SOCKET_WAIT`] (ds-tg1c-r8 MEDIUM: std rounds a
/// sub-microsecond timeout down to a zero timeval, which on Linux means NO
/// timeout, so a read or write could block forever).
fn bound_left(deadline: Instant, now: Instant) -> Option<Duration> {
    let left = deadline.saturating_duration_since(now).min(READ_WAIT);
    (left >= MIN_SOCKET_WAIT).then_some(left)
}

/// The status code of an answer's status line.
fn status_of(answer: &[u8]) -> Option<u16> {
    let first_line = String::from_utf8_lossy(answer).lines().next()?.to_owned();
    let mut words = first_line.split(' ');
    let version = words.next()?;
    version.starts_with("HTTP/").then(|| words.next()?.parse().ok())?
}

/// The bytes after the header block.
fn payload_of(answer: &[u8]) -> Vec<u8> {
    match answer.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => answer[n + 4..].to_vec(),
        None => Vec::new(),
    }
}

/// Poll `GET /health` until it answers 200: the server only leaves the
/// start-up 503 once its registration has shown a model - here the eager load
/// having run. A binary that died is said so with its log tails.
fn wait_health(boot: &mut Boot, within: Duration) {
    let deadline = Instant::now() + within;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        let status = status_of(&answer(boot.port, &get_request("/health"), deadline));
        if status == Some(200) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /health never answered 200 within {} s (last: {status:?}): {}",
            within.as_secs(),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded` (the core's
/// `model_statuses` figure, rule R5.6): the eager load has finished, and the
/// golden's state (one loaded model, no requests) is the state the tool
/// parses.
fn wait_loaded(boot: &mut Boot, within: Duration) {
    let deadline = Instant::now() + within;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before the model loaded: {}",
            boot.tails()
        );
        let body = answer(boot.port, &get_request("/metrics"), deadline);
        if payload_of(&body)
            .windows(b"\"loaded\"".len())
            .any(|w| w == b"\"loaded\"")
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /metrics never showed the model loaded within {} s (last body: {}): {}",
            within.as_secs(),
            String::from_utf8_lossy(&payload_of(&body)),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The test's own SIGTERM to the flowtilla child it still owns (never reaped:
/// the pid can only be ours), then the wait for its exit; `kill` itself and
/// the exit share the one bound `within` (ds-tg1c-r7 LOW: the `kill` run was
/// unbounded).
fn stop_and_wait(boot: &mut Boot, within: Duration) -> ExitStatus {
    let pid = boot.child.id();
    if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
        return status;
    }
    let deadline = Instant::now() + within;
    let mut kill = Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .spawn()
        .expect("kill TERM on our own child");
    while kill.try_wait().expect("try_wait the kill").is_none() {
        assert!(
            Instant::now() < deadline,
            "kill -TERM did not return within {} s",
            within.as_secs()
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    loop {
        if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "flowtilla did not exit within {} s of our SIGTERM: {}",
            within.as_secs(),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// A float's bits with `-0.0` read as `0.0` (Python: `-0.0 == 0.0`), so the
/// comparison stays a bits comparison (no float `==`, lint-clean).
fn zero_normalised_bits(f: f64) -> u64 {
    if f.abs().to_bits() == 0 {
        0
    } else {
        f.to_bits()
    }
}

/// The comparison rule: two integers compare exactly (ds-tg1c LOW 2: through
/// `f64` two counters above 2^53 that differ would read as equal); two floats
/// compare by their bits (the lint-clean, no float `-`); an integer and a
/// float are equal only when the float is a whole number whose exact decimal
/// digits are the integer's (Python's `0` and `0.0`, `10**18` and `1e18`),
/// with no `f64` round trip of the integer (review LOW 4, ds-tg1c-r5 LOW);
/// `-0.0` equals `0.0` and `0`, as Python compares
/// them (ds-tg1c-r4 LOW); objects key by key, arrays element by element;
/// everything else is Rust's own equality.
fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(p), Some(q)) = (x.as_i64(), y.as_i64()) {
                p == q
            } else if let (Some(p), Some(q)) = (x.as_u64(), y.as_u64()) {
                p == q
            } else if x.is_f64() && y.is_f64() {
                x.as_f64().map(zero_normalised_bits) == y.as_f64().map(zero_normalised_bits)
            } else {
                let (int, float) = if x.is_f64() { (y, x) } else { (x, y) };
                float.as_f64().is_some_and(|f| {
                    if zero_normalised_bits(f) == 0 {
                        int.as_u64() == Some(0)
                    } else {
                        f.fract().abs().to_bits() == 0 && format!("{f:.0}") == int.to_string()
                    }
                })
            }
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| values_equal(x, y))
        }
        (Value::Object(xs), Value::Object(ys)) => {
            xs.len() == ys.len() && xs.iter().all(|(k, v)| ys.get(k).is_some_and(|w| values_equal(v, w)))
        }
        _ => a == b,
    }
}

/// The `{"error": "<type>: <msg>"}` the driver records for a field that
/// raised; `None` for any other value (a parsed field is never this shape:
/// the tool's four parsers yield a string, a pair, a card map or a counter
/// map, and the driver's `info` yields `model`/`ctx`).
fn error_of(value: &Value) -> Option<&str> {
    value
        .as_object()
        .filter(|fields| fields.len() == 1)
        .and_then(|fields| fields.get("error"))
        .and_then(Value::as_str)
}

/// The standard skip line of a test that needs an operator-provided path
/// (the Q13 rule, `docs/morning-questions.md` 13): printed, never a silent pass.
const SKIP_LINE: &str = "skipped: FLOWTILLA_TOOLS_DIR is not set";

/// The tools dir from `FLOWTILLA_TOOLS_DIR`, or [`SKIP_LINE`] when it is
/// unset or blank.
fn tools_dir(var: Option<String>) -> Result<PathBuf, &'static str> {
    match var {
        Some(dir) if !dir.trim().is_empty() => Ok(PathBuf::from(dir)),
        _ => Err(SKIP_LINE),
    }
}

/// Run the driver bounded (review M1): its streams go to files in the scratch
/// dir (no pipe can fill), the child is polled against `within`, and on the
/// deadline it is killed and reaped and the test fails naming the bound -
/// inside nextest's limit, so the Boot's drop still ends the tree.
fn run_driver(cmd: &mut Command, dir: &Path, within: Duration) -> (ExitStatus, String, String) {
    let out_path = dir.join("driver.out");
    let err_path = dir.join("driver.err");
    let out = fs::File::create(&out_path).expect("the driver's stdout file opens");
    let err = fs::File::create(&err_path).expect("the driver's stderr file opens");
    let mut child = cmd
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .spawn()
        .expect("python3 runs the tool gate driver");
    let deadline = Instant::now() + within;
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait the driver") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "drive.py did not finish within {} s and was killed: stderr:\n{}",
                within.as_secs(),
                fs::read_to_string(&err_path).unwrap_or_default()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    (
        status,
        fs::read_to_string(&out_path).unwrap_or_default(),
        fs::read_to_string(&err_path).unwrap_or_default(),
    )
}

/// The host-independent part of the `cards` map: the sorted residents of
/// every card, a model on two cards listed twice (review LOW: one copy per
/// card, so a model spread over two cards never collapses to one). The card
/// numbers and their count are the host's (the gate runs on any machine), so
/// the pin and the comparison use this projection.
fn residents_of(cards: &Value) -> Value {
    let mut names: Vec<String> = cards
        .as_object()
        .into_iter()
        .flat_map(|map| map.values())
        .filter_map(|card| card.get("residents").and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    names.sort();
    Value::from(names)
}

/// The checks the gate runs: each field's path, and the driver field whose
/// recorded error covers it.
const CHECKED: [(&str, &str); 6] = [
    ("engine", "engine"),
    ("info.model", "info"),
    ("info.ctx", "info"),
    ("cards", "cards"),
    ("counters", "counters"),
    ("slots", "slots"),
];

/// The golden's `known_gaps` entries by field (review LOW): an entry without
/// a string `field` fails, and so does a field named twice (never last-wins).
fn gap_map(entries: &[Value]) -> (BTreeMap<&str, &Value>, Vec<String>) {
    let mut gaps = BTreeMap::new();
    let mut failures = Vec::new();
    for (index, gap) in entries.iter().enumerate() {
        match gap.get("field").and_then(Value::as_str) {
            Some(field) => {
                if gaps.insert(field, gap).is_some() {
                    failures.push(format!("known_gaps names {field} more than once"));
                }
            }
            None => failures.push(format!("known_gaps entry {index} has no string field: {gap}")),
        }
    }
    (gaps, failures)
}

/// The stop's share of what is `left` of the budget (ds-tg1c-r6 MEDIUM):
/// [`STOP_WAIT`] at most, and never past the deadline less the tree check's
/// [`ENGINE_GRACE`] and the drop's `REAP_WAIT`.
fn stop_share(left: Duration) -> Duration {
    STOP_WAIT.min(left.saturating_sub(ENGINE_GRACE + REAP_WAIT))
}

/// The golden's `known_gaps` against the checks (ds-tg1c-r5 M1): every gap
/// must name a path the gate checks - a wrongly keyed gap would be ignored - and
/// every checked path whose Python value is `null` (unpinned) must carry a
/// gap - without one `null == null` would pass and the pin would be lost.
fn gap_rule_failures(gaps: &BTreeMap<&str, &Value>, fields: &Value) -> Vec<String> {
    let mut failures = Vec::new();
    for key in gaps.keys() {
        if !CHECKED.iter().any(|(path, _)| path == key) {
            failures.push(format!("known_gaps names {key}, which the gate never checks"));
        }
    }
    for (path, _) in CHECKED {
        if at(fields, path).is_some_and(Value::is_null) && !gaps.contains_key(path) {
            failures.push(format!(
                "field {path} has no Python value in the golden and no known_gaps entry"
            ));
        }
    }
    failures
}

/// A checked value as the gate compares it: a `cards` card map, on either
/// side, as the sorted residents of all cards (the card numbers are the
/// host's); a `cards` value that is already that list (a projected golden) is
/// kept as it is (review LOW: never projected twice), and every other field
/// as it is; a `null` stays `null` (an unpinned golden).
fn compared(path: &str, value: &Value) -> Value {
    if path == "cards" && value.is_object() {
        residents_of(value)
    } else {
        value.clone()
    }
}

/// The value at a dotted `path` (`info.ctx`) of `root`, or `None` when any
/// key on the way is missing: a missing key is a failure, never a null match
/// (review LOW 5).
fn at<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(root, |value, key| value.get(key))
}

/// One field's comparison, with the golden's `known_gaps` rules (review M2):
/// every gap pins Flowtilla's CURRENT value (`flowtilla`), and a gap field
/// passes only while it still equals that pin. It fails when it now matches
/// Python (the closing item landed - shrink the list), when it is neither the
/// pin nor Python's (a third value), and on a driver error. An unpinned Python
/// value (`null`, "needs a Python capture") keeps the pin rule alone (LOW 3).
/// A field outside `known_gaps` must equal Python's, and a key missing from
/// the driver's output or from the golden fails (LOW 5). Every line names the
/// field and the values.
fn check(
    failures: &mut Vec<String>,
    gaps: &BTreeMap<&str, &Value>,
    path: &str,
    got: Option<&Value>,
    want: Option<&Value>,
    err: Option<&str>,
) {
    // The driver's error shape is a failure whether the caller found it on the
    // field or it stands at the path itself (review LOW).
    if let Some(msg) = err.or_else(|| got.and_then(error_of)) {
        failures.push(format!("driver error at {path}: {msg}"));
        return;
    }
    let Some(got) = got else {
        failures.push(format!("field {path} is missing from the driver's output"));
        return;
    };
    let Some(want) = want else {
        failures.push(format!("field {path} is missing from the golden"));
        return;
    };
    if let Some(gap) = gaps.get(path) {
        let closes = gap.get("closes").and_then(Value::as_str).unwrap_or("an unplanned item");
        let Some(pinned) = gap.get("flowtilla") else {
            failures.push(format!(
                "known_gaps field {path} pins no current flowtilla value (closes: {closes})"
            ));
            return;
        };
        if !want.is_null() && values_equal(got, want) {
            failures.push(format!(
                "known_gaps field {path} now matches (python={want}, flowtilla={got}): \
                 the item that closes it ({closes}) has landed - shrink known_gaps"
            ));
        } else if values_equal(got, pinned) {
            println!("gap    {path}: flowtilla={got} (pinned), python={want} (closes: {closes})");
        } else {
            failures.push(format!(
                "known_gaps field {path} changed to a third value: flowtilla={got}, pinned={pinned}, \
                 python={want} (closes: {closes})"
            ));
        }
        return;
    }
    if values_equal(got, want) {
        println!("match  {path}: {got}");
    } else {
        failures.push(format!(
            "field {path} differs and is not in known_gaps: flowtilla={got}, python={want}"
        ));
    }
}

/// The gate: boot Flowtilla on the Basalt model over the conformance fake
/// engine, run the tools' own parsing against it, and compare every parsed
/// field with Python Basalt's golden.
#[test]
fn tool_gate() {
    let tools_dir = match tools_dir(std::env::var("FLOWTILLA_TOOLS_DIR").ok()) {
        Ok(dir) => dir,
        Err(skip) => {
            println!("{skip}");
            return;
        }
    };
    require_python3();
    let started = Instant::now();
    // ONE deadline for the whole test (ds-tg1c-r5 M2): the boot, the load and
    // the driver draw on it less the teardown's reserve (the stop's STOP_WAIT,
    // the tree check's ENGINE_GRACE, the drop's REAP_WAIT).
    let deadline = started + TEST_BUDGET;
    let waits_end = started + TEST_BUDGET.saturating_sub(STOP_WAIT + ENGINE_GRACE + REAP_WAIT);
    let left = || waits_end.saturating_duration_since(Instant::now());
    let dir = scratch("tool_gate");
    let engine = engine_bin(&dir);
    let mut boot = Boot::start(&dir, &engine);
    wait_health(&mut boot, left());
    wait_loaded(&mut boot, left());
    println!(
        "flowtilla is up on port {} (booted in {:?})",
        boot.port,
        started.elapsed()
    );

    // The driver: the tool's own parsing, run with `python3 -I` against the
    // port; the tool file is read from the tools dir, never copied.
    let driver = gate_dir().join("drive.py");
    let (status, stdout, stderr) = run_driver(
        Command::new("python3")
            .arg("-I")
            .arg(&driver)
            .arg("--tools-dir")
            .arg(&tools_dir)
            .arg("--port")
            .arg(boot.port.to_string())
            .current_dir(&dir),
        &dir,
        left(),
    );
    assert!(
        status.success(),
        "drive.py exited with {status:?}, not 0:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let got: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("drive.py's answer is not one JSON object ({e}):\n{stdout}"));
    println!("the tools parsed:\n{stdout}");

    // The golden: Python Basalt's parsed values for the same state, with the
    // known gaps each carrying the plan item that closes it.
    let golden_path = gate_dir().join("golden/flowtilla_vs_python.json");
    let golden: Value = serde_json::from_str(&fs::read_to_string(&golden_path).expect("the golden file reads"))
        .unwrap_or_else(|e| panic!("{} is not valid JSON: {e}", golden_path.display()));
    let fields = golden
        .get("fields")
        .filter(|fields| fields.is_object())
        .expect("the golden holds a fields object");
    let entries = golden
        .get("known_gaps")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    let (gaps, mut failures) = gap_map(entries);
    // Every planned item has landed: the list may stand empty - each field
    // then must match Python - while a gap that still differs keeps its
    // entry. A `known_gaps` that is not a list is malformed.
    if !golden.get("known_gaps").is_some_and(Value::is_array) {
        failures.push("the golden's known_gaps is not a list".to_string());
    }
    failures.extend(gap_rule_failures(&gaps, fields));

    for (path, field) in CHECKED {
        // `cards` is compared as its host-independent projection, on both sides.
        let got_value = at(&got, path).map(|value| compared(path, value));
        let want_value = at(fields, path).map(|value| compared(path, value));
        check(
            &mut failures,
            &gaps,
            path,
            got_value.as_ref(),
            want_value.as_ref(),
            at(&got, field).and_then(error_of),
        );
    }

    // The comparison's failures are printed now, so a failing stop below can
    // never hide them (review LOW); they are asserted after the clean end.
    if !failures.is_empty() {
        eprintln!(
            "the tool gate's comparison failures (asserted after the stop):\n{}",
            failures.join("\n")
        );
    }

    // The end: our own SIGTERM to the child we own and the clean exit; then no
    // live process may be left in this test's own tree - the stop ladder has
    // ended the engine (the tee and the fake behind it) with the server.
    let status = stop_and_wait(
        &mut boot,
        stop_share(deadline.saturating_duration_since(Instant::now())),
    );
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    assert_tree_ended(
        deadline
            .saturating_duration_since(Instant::now())
            .saturating_sub(REAP_WAIT),
    );

    assert!(
        failures.is_empty(),
        "the tool gate found {} difference(s) not allowed by known_gaps:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!(
        "the tool gate passed: every field matches or stands in known_gaps ({:?})",
        started.elapsed()
    );
}

/// ds-tg1c LOW 2: two integers compare exactly, so counters above 2^53 that
/// differ never read as a match; an integer and a float still compare by
/// value, as the tool's parsers read Python's `0` and `0.0` alike.
#[test]
fn numbers_compare_exactly_and_ints_equal_floats_by_value() {
    assert!(
        !values_equal(&json!(9_007_199_254_740_993_u64), &json!(9_007_199_254_740_992_u64)),
        "two different integers above 2^53 read as equal"
    );
    assert!(
        !values_equal(&json!(-9_007_199_254_740_993_i64), &json!(-9_007_199_254_740_992_i64)),
        "two different negative integers below -2^53 read as equal"
    );
    assert!(
        values_equal(&json!(0), &json!(0.0)),
        "0 and 0.0 are one figure to the tool"
    );
    assert!(values_equal(&json!(7), &json!(7)), "an integer equals itself");
    assert!(
        values_equal(&json!(3), &json!(3.0)),
        "3 and 3.0 are one figure to the tool"
    );
    assert!(!values_equal(&json!(7), &json!(7.5)), "7 and 7.5 differ");
    assert!(
        !values_equal(&json!(9_007_199_254_740_993_u64), &json!(9_007_199_254_740_992.0)),
        "an integer above 2^53 and the float next to it differ (no f64 round trip)"
    );
    assert!(
        values_equal(&json!(-0.0), &json!(0.0)),
        "-0.0 and 0.0 are equal, as in Python"
    );
    assert!(
        values_equal(&json!(0), &json!(-0.0)),
        "0 and -0.0 are equal, as in Python"
    );
    assert!(
        values_equal(&json!(1_000_000_000_000_000_000_u64), &json!(1e18)),
        "10**18 and 1e18 are equal, as in Python"
    );
    assert!(!values_equal(&json!(7), &json!(7.25)), "7 and 7.25 differ");
}

/// The known_gaps rules of [`check`] (review LOW 7), each on its own value.
#[test]
fn check_applies_the_known_gaps_rules() {
    let gap = json!({"field": "f", "closes": "X", "flowtilla": {}});
    let err_gap = json!({"field": "e", "closes": "X", "flowtilla": {"error": "E: x"}});
    let gaps: BTreeMap<&str, &Value> = BTreeMap::from([("f", &gap), ("e", &err_gap)]);
    let python = json!({"a": 0});
    let run = |path: &str, got: Option<&Value>, want: Option<&Value>, err: Option<&str>| {
        let mut failures = Vec::new();
        check(&mut failures, &gaps, path, got, want, err);
        failures
    };
    assert!(
        run("f", Some(&json!({})), Some(&python), None).is_empty(),
        "a gap still at its pinned value passes"
    );
    assert_eq!(
        run("f", Some(&python), Some(&python), None).len(),
        1,
        "a gap that now matches Python fails"
    );
    assert_eq!(
        run("f", Some(&json!({"a": 1})), Some(&python), None).len(),
        1,
        "a gap at a third value fails"
    );
    assert_eq!(
        run("e", Some(&json!({"error": "E: x"})), Some(&python), Some("E: x")).len(),
        1,
        "a driver error inside a gap fails, even one equal to the pin"
    );
    assert_eq!(
        run("e", Some(&json!({"error": "E: x"})), Some(&Value::Null), None).len(),
        1,
        "an error-shaped value equal to the pin is a driver error, and fails"
    );
    let null_gap = json!({"field": "n", "closes": "X", "flowtilla": null});
    let null_gaps: BTreeMap<&str, &Value> = BTreeMap::from([("n", &null_gap)]);
    let mut failures = Vec::new();
    check(
        &mut failures,
        &null_gaps,
        "n",
        Some(&Value::Null),
        Some(&Value::Null),
        None,
    );
    assert!(
        failures.is_empty(),
        "got null, pin null, golden null passes: {failures:?}"
    );
    assert!(
        run("f", Some(&json!({})), Some(&Value::Null), None).is_empty(),
        "an unpinned Python value keeps the pin rule: the pin passes"
    );
    assert_eq!(
        run("f", Some(&json!(5)), Some(&Value::Null), None).len(),
        1,
        "an unpinned Python value keeps the pin rule: another value fails"
    );
    assert!(
        run("g", Some(&json!(1)), Some(&json!(1)), None).is_empty(),
        "outside the gaps, equal passes"
    );
    assert_eq!(
        run("g", Some(&json!(2)), Some(&json!(1)), None).len(),
        1,
        "outside the gaps, a difference fails"
    );
    assert_eq!(
        run("g", None, Some(&json!(1)), None).len(),
        1,
        "a key missing from the driver's output fails"
    );
    assert_eq!(
        run("g", Some(&json!(1)), None, None).len(),
        1,
        "a key missing from the golden fails"
    );
}

/// The skip line (review LOW 7, the Q13 rule): an unset or blank
/// `FLOWTILLA_TOOLS_DIR` answers the standard printed line, a set one the dir.
#[test]
fn an_unset_tools_dir_answers_the_standard_skip_line() {
    assert_eq!(SKIP_LINE, "skipped: FLOWTILLA_TOOLS_DIR is not set");
    assert_eq!(tools_dir(None), Err(SKIP_LINE));
    assert_eq!(tools_dir(Some("  ".to_string())), Err(SKIP_LINE));
    assert_eq!(tools_dir(Some("tools".to_string())), Ok(PathBuf::from("tools")));
}

/// ds-tg1c-r5 M1: a gap that names no checked path fails, and a checked path
/// with a null golden and no gap fails.
#[test]
fn every_gap_names_a_checked_path_and_every_null_golden_has_a_gap() {
    let ctx_gap = json!({"field": "info.ctx", "closes": "X", "flowtilla": null});
    let fields = json!({"engine": "basalt", "info": {"model": "m", "ctx": null}, "cards": null, "counters": {}});
    let cards_gap = json!({"field": "cards", "closes": "X", "flowtilla": ["m"]});
    let good: BTreeMap<&str, &Value> = BTreeMap::from([("info.ctx", &ctx_gap), ("cards", &cards_gap)]);
    assert!(gap_rule_failures(&good, &fields).is_empty(), "matched gaps pass");
    let misspelled_gap = json!({"field": "info.ctxx", "closes": "X", "flowtilla": null});
    let misspelled: BTreeMap<&str, &Value> = BTreeMap::from([
        ("info.ctx", &ctx_gap),
        ("cards", &cards_gap),
        ("info.ctxx", &misspelled_gap),
    ]);
    assert_eq!(
        gap_rule_failures(&misspelled, &fields).len(),
        1,
        "a misspelled gap key fails"
    );
    let missing: BTreeMap<&str, &Value> = BTreeMap::from([("cards", &cards_gap)]);
    assert_eq!(
        gap_rule_failures(&missing, &fields).len(),
        1,
        "a null golden without a gap fails"
    );
}

/// The skip path prints its line (review LOW 7, the Q13 rule): this binary's
/// own gate test, run as a child with FLOWTILLA_TOOLS_DIR removed, passes and
/// prints the standard skip line.
#[test]
fn the_skip_path_prints_its_line() {
    let exe = std::env::current_exe().expect("the test binary's own path");
    let out = Command::new(exe)
        .args(["--exact", "tool_gate", "--nocapture", "--test-threads", "1"])
        .env_remove("FLOWTILLA_TOOLS_DIR")
        .output()
        .expect("the test binary runs as a child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains(SKIP_LINE),
        "the skipped gate must pass and print {SKIP_LINE:?}: {}\n{stdout}",
        out.status
    );
}

/// ds-tg1c-r6 HIGH: a server trickling one byte a second never lets one read
/// reach READ_WAIT; `answer` must still return by its own deadline.
#[test]
fn answer_returns_by_its_deadline_from_a_trickling_server() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free local port");
    let port = listener.local_addr().expect("the bound address").port();
    std::thread::spawn(move || {
        if let Ok((mut peer, _)) = listener.accept() {
            for _ in 0..120 {
                if peer.write_all(b"x").is_err() {
                    return;
                }
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    });
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let started = Instant::now();
        let data = answer(port, &get_request("/"), started + Duration::from_secs(3));
        let _ = done_tx.send((data.len(), started.elapsed()));
    });
    let Ok((read, took)) = done_rx.recv_timeout(Duration::from_secs(10)) else {
        panic!("answer() did not return within 10 s of its 3 s deadline from a trickling server");
    };
    assert!(
        read > 0,
        "answer() read nothing: it gave up before the trickle, not at its deadline"
    );
    assert!(
        took >= Duration::from_millis(2500) && took < Duration::from_secs(5),
        "answer() returned after {took:?}, not near its 3 s deadline"
    );
}

/// ds-tg1c-r6 MEDIUM: the stop takes STOP_WAIT at most, and never more than
/// what is left of the budget less the tree check's and the drop's reserve.
#[test]
fn the_stop_draws_on_what_is_left_of_the_budget() {
    assert_eq!(
        stop_share(Duration::from_secs(100)),
        STOP_WAIT,
        "a full budget gives the whole STOP_WAIT"
    );
    let reserve = ENGINE_GRACE + REAP_WAIT;
    assert_eq!(
        stop_share(reserve + Duration::from_secs(5)),
        Duration::from_secs(5),
        "the stop takes only what is left above the reserve"
    );
    assert_eq!(
        stop_share(reserve),
        Duration::ZERO,
        "nothing left above the reserve: no stop wait"
    );
}

/// Review LOWs: a gap field named twice and an entry without a string
/// `field` both fail.
#[test]
fn duplicate_and_malformed_gap_entries_fail() {
    let entries = vec![
        json!({"field": "a", "closes": "X", "flowtilla": null}),
        json!({"field": "a", "closes": "Y", "flowtilla": 1}),
        json!({"closes": "Z", "flowtilla": null}),
    ];
    let (gaps, failures) = gap_map(&entries);
    assert_eq!(gaps.len(), 1, "one field named");
    assert_eq!(
        failures.len(),
        2,
        "the duplicate and the entry without a field fail: {failures:?}"
    );
}

/// Review LOWs: a model on two cards stays listed twice, and an already
/// projected golden list is not projected again.
#[test]
fn the_cards_projection_keeps_each_card_and_a_list_stays_as_it_is() {
    let two_cards = json!({"0": {"residents": ["m"]}, "1": {"residents": ["m"]}});
    assert_eq!(residents_of(&two_cards), json!(["m", "m"]), "one copy per card");
    assert_eq!(
        compared("cards", &json!(["m", "m"])),
        json!(["m", "m"]),
        "a list is kept as it is"
    );
}

/// ds-tg1c-r8 MEDIUM: a bound under a millisecond is expired, never a socket
/// timeout (a sub-microsecond one would become "no timeout at all").
#[test]
fn a_sub_millisecond_bound_is_expired_not_a_timeout() {
    let now = Instant::now();
    assert_eq!(
        bound_left(now + Duration::from_nanos(500), now),
        None,
        "500 ns left is expired"
    );
    assert_eq!(bound_left(now, now), None, "nothing left is expired");
    assert_eq!(
        bound_left(now + Duration::from_millis(2), now),
        Some(Duration::from_millis(2)),
        "2 ms left is a 2 ms bound"
    );
    assert_eq!(
        bound_left(now + Duration::from_secs(60), now),
        Some(READ_WAIT),
        "a far deadline is READ_WAIT"
    );
}
