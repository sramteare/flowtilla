//! S round 1c: a text prompt's unset cap and clip, as Python's raw completion sets them
//! (basalt @ 0db0a4faa, serve/handler.py 1414-1422, `_completions`), on the batched conformance
//! fake.
//!
//! Every test drives a `ServedBasalt` over the fake engine (`tests/basalt_la4/engine.sh`'s
//! engine, `--max-running 2`, so the fake advertises `text_prompt=1` and two slots), the engine
//! running under a stdin recorder so the exact stdin lines are readable: the recorder is
//! `tests/basalt_la4/tee_engine.py` (the raw-byte one the crate's served tests use, as
//! `tests/basalt_le1b_r2_e2e.rs` and `tests/basalt_la4_stdin.rs` use it), NOT
//! `tests/data/basalt/tee_engine.py`: that tee relays stdin LINE BY LINE, and a text prompt's
//! PROMPT body carries no trailing newline (the wire's byte trap, process.py:1877-1878), so its
//! relay never forwards the body until EOF - the engine waits for the body and the tee waits for
//! the newline, a deadlock on exactly this scenario (its log stops at `> PROMPT <n>`).
//!
//! The fake counts a text prompt as its UTF-8 byte length (one id per byte,
//! `conformance/fake-engine/fake_batch.py:36-47`) and answers `READY <ctx>` (`--ready N`,
//! `fake_batch.py:16, 77`); the expected caps are computed from those, never from a run.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkFacts, SinkMaker};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::basalt::session::text_prompt::overflow_error_text;
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;
use flowtilla_engine::shaping::CTX_SLACK;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The context the fake advertises (`--ready`): every expected cap is computed from it.
const CTX: i64 = 64;

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_s_text_cap")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The engine binary of one test: a scratch-dir wrapper that runs the conformance fake under
/// `tests/basalt_la4/tee_engine.py --record <file>`, so every byte the engine gets is recorded
/// in the file the tests read (the raw-byte tee; the line-based `tests/data/basalt/tee_engine.py`
/// deadlocks on a text prompt's newline-less body, the module doc's reason).
fn engine_bin(dir: &Path) -> String {
    use std::os::unix::fs::PermissionsExt;
    let tee = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/tee_engine.py")
        .display()
        .to_string();
    let rec = dir.join("stdin.bin");
    let bin = dir.join("run_engine.sh");
    std::fs::write(
        &bin,
        format!(
            "#!/bin/sh\nexec python3 \"{tee}\" --record \"{}\" \"$@\"\n",
            rec.display()
        ),
    )
    .expect("the wrapper script writes into the scratch dir");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

fn options(dir: &Path) -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: dir.join("cache"),
    }
}

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The test sink: one sink per request, the ids below 256 read as bytes of text.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// The same maker, recording each request's own `max_new` on the way through (as
/// `tests/basalt_le2_served_maker.rs` 119-125 records it). The maker is called with the request
/// the session RESOLVED for a text prompt (`session_run_steps.rs` 89: `resolve_text_prompt` runs
/// before the sink is made at 120), so this sees Python's `max_new = ctx - CTX_SLACK`
/// (serve/handler.py 1416-1419) itself - the number the batch core's settle then clamps to the
/// room, and the one no run line can show on its own.
fn recording_sinks(tx: std::sync::mpsc::Sender<u32>) -> SinkMaker {
    Arc::new(move |request: &GenRequest, _: &SinkFacts| {
        let _ = tx.send(request.max_new);
        Box::new(ByteSink::new())
    })
}

/// The drop guard that ends the child when an assertion below fails (as
/// `tests/basalt_le2_served.rs` 118-139).
struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            identity: tree::identity(pid),
        }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| tree::identity(self.pid) == Some(id)) {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

/// One `ServedBasalt` over the tee'd fake, its stdin recorded under the scratch dir.
struct Served {
    backend: ServedBasalt,
    rec: PathBuf,
}

impl Served {
    fn new(name: &str) -> Self {
        Self::with(name, sinks())
    }

    /// The same served engine over a maker that records the resolved cap (see [`recording_sinks`]).
    fn with(name: &str, maker: SinkMaker) -> Self {
        let dir = scratch(name);
        let bin = engine_bin(&dir);
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
        Self {
            backend: ServedBasalt::new(backend, inbox, REPLICA, maker),
            rec: dir.join("stdin.bin"),
        }
    }

    /// Start one generation: the fake with two slots (so it advertises `text_prompt=1`) and the
    /// context every expected cap is computed from, its pid under a [`KillGuard`].
    async fn start(&self, generation: u64) -> KillGuard {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let words = vec![
            "--max-running".to_string(),
            "2".to_string(),
            "--ready".to_string(),
            CTX.to_string(),
        ];
        bounded!(self.backend.start(&spec(&words), Generation(generation), report))
            .unwrap_or_else(|err| panic!("generation {generation} never answered READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        KillGuard::new(spawned.pids[0])
    }

    /// Hand one request to the engine and take its stream.
    async fn generate(&self, request: GenRequest, generation: u64) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation
            },
            request
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The engine's stdin lines the recorder holds, in order: the recording split on `\n`, its
    /// trailing empty element dropped. A PROMPT body carries no trailing newline (the wire's
    /// byte trap), so the body merges with the next command written after it - the run lines
    /// (`GEN ...`) each end on their own `\n` and stay exact.
    fn lines(&self) -> Vec<String> {
        let bytes = std::fs::read(&self.rec).unwrap_or_else(|why| panic!("the recording is there: {why}"));
        let mut lines: Vec<String> = String::from_utf8_lossy(&bytes)
            .split('\n')
            .map(str::to_string)
            .collect();
        if lines.last().is_some_and(String::is_empty) {
            lines.pop();
        }
        lines
    }

    /// The run lines (`GEN`/`GENI`/`BGEN`/`BGENI`/`SGEN`/`SGENI` heads), in order.
    fn runs(&self) -> Vec<String> {
        self.lines()
            .into_iter()
            .filter(|line| {
                matches!(
                    line.split_whitespace().next().unwrap_or(""),
                    "GEN" | "GENI" | "BGEN" | "BGENI" | "SGEN" | "SGENI"
                )
            })
            .collect()
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the fake");
    }
}

/// The cap of one run line: the word after the head, or after the slot for the slot heads
/// (`GEN <cap>...`, `SGEN <slot> <cap>...`, `BGEN <slot> <cap>...`; wire.rs 747-819).
fn cap_of(line: &str) -> i64 {
    let mut words = line.split_whitespace();
    let head = words.next().unwrap_or("");
    if matches!(head, "SGEN" | "SGENI" | "BGEN" | "BGENI") {
        words.next();
    }
    words
        .next()
        .and_then(|word| word.parse().ok())
        .unwrap_or_else(|| panic!("the run line carries a cap: {line:?}"))
}

/// Read one stream to its end, keeping the deltas' text; an `Error` event fails the test (as
/// `tests/basalt_le2_served.rs` 205-230).
async fn collect(stream: &mut GenStream) -> (String, FinishReason) {
    let mut text = String::new();
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
            Some(GenEvent::Done { finish_reason, .. }) => return (text, finish_reason),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The stream's next event past the request's one `Counted` (TG1b-2), as
/// `tests/basalt_le2_served.rs` 398-409.
async fn next_event(stream: &mut GenStream) -> Option<GenEvent> {
    loop {
        let Ok(event) = tokio::time::timeout(Duration::from_secs(30), stream.next()).await else {
            return None;
        };
        if !matches!(event, Some(GenEvent::Counted { .. })) {
            return event;
        }
    }
}

/// (a) A `Prompt::Text` request with `max_new` 0: the unset cap is resolved to the room the
/// context leaves (`ctx - CTX_SLACK`) and the prompt clips, so the batch core's settle at the
/// PROMPT reply clamps it to `ctx - CTX_SLACK - n` - the first generate line carries that cap,
/// and a reply comes back (serve/handler.py 1414-1422, serve/prompt.py 100-111).
#[tokio::test]
async fn an_unset_text_cap_is_resolved_and_clipped_to_the_room() {
    let (tx, seen) = std::sync::mpsc::channel::<u32>();
    let engine = Served::with("unset", recording_sinks(tx));
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(GenRequest::text("ab".to_string(), 0), 1).await;
    let (text, finish) = collect(&mut stream).await;
    let runs = engine.runs();
    let resolved = seen.try_recv().expect("the sink maker ran for the request");
    engine.unload().await;
    // The fake counts a text prompt as its UTF-8 byte length (fake_batch.py:36-47).
    let n = i64::try_from("ab".len()).unwrap_or(i64::MAX);
    // Python's `max_new = ctx - CTX_SLACK` for an unset cap (serve/handler.py 1416-1419), the cap
    // the session resolves BEFORE the settle clamps it to the room - the plant of this assertion
    // (`ctx.max(0)`, session_run_steps.rs 525) survives every run line below, since the settle
    // clamps 64 and 56 to the same room, and only the maker sees which one went out.
    assert_eq!(
        resolved,
        u32::try_from(CTX - CTX_SLACK).expect("ctx - 8 fits a u32"),
        "the sink maker sees the resolved cap ctx - 8, not the room-clamped one"
    );
    assert_eq!(runs.len(), 1, "ONE run over the held prompt: {runs:?}");
    assert_eq!(
        cap_of(&runs[0]),
        CTX - CTX_SLACK - n,
        "the first generate line's cap is ctx - 8 - n, the settle's clamp of the unset cap"
    );
    assert_eq!(text, "ok, done.", "the fake's reply (fake_batch.py:82)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
}

/// (b) A `Prompt::Text` request with an explicit `max_new` that fits: the cap goes out unchanged
/// (no unset, no clip - the settle keeps it, serve/prompt.py 100-111).
#[tokio::test]
async fn an_explicit_text_cap_that_fits_goes_out_unchanged() {
    let (tx, seen) = std::sync::mpsc::channel::<u32>();
    let engine = Served::with("fits", recording_sinks(tx));
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(GenRequest::text("abc".to_string(), 10), 1).await;
    let (text, finish) = collect(&mut stream).await;
    let runs = engine.runs();
    // No unset, so the resolve keeps the client's own cap (session_run_steps.rs 529-531): the
    // maker sees the request's 10, and so does the run line.
    assert_eq!(
        seen.try_recv().expect("the sink maker ran for the request"),
        10,
        "an explicit cap reaches the sink as the client set it"
    );
    engine.unload().await;
    assert_eq!(runs.len(), 1, "ONE run over the held prompt: {runs:?}");
    assert_eq!(cap_of(&runs[0]), 10, "the request's own cap, unchanged");
    assert_eq!(text, "ok, done.", "the fake's reply (fake_batch.py:82)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
}

/// (c) A `Prompt::Text` request with an explicit `max_new` that does not fit: the settle refuses
/// it with Python's `overflow_error` text (serve/prompt.py 22-29) as an HTTP 400, before any
/// token: no run goes out, no token is written and no Delta reaches the stream.
#[tokio::test]
async fn an_explicit_text_cap_that_does_not_fit_ends_in_a_400() {
    let engine = Served::new("overflow");
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(GenRequest::text("ab".to_string(), 100), 1).await;
    let mut text = String::new();
    let refusal = loop {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
            Some(GenEvent::Error(EngineError::ContextOverflow {
                prompt,
                context,
                max_new,
                message,
            })) => {
                assert_eq!((prompt, context, max_new), (2, CTX, Some(100)));
                break (Some(400u16), message);
            }
            Some(GenEvent::Error(error)) => panic!("the refusal is the request's fault, got {error:?}"),
            Some(GenEvent::Done { .. }) => panic!("the refusal ends the request, not a Done"),
            Some(GenEvent::Counted { .. }) => panic!("the refusal arrives before the count"),
            None => panic!("the stream ended without the engine's end"),
        }
    };
    let lines = engine.lines();
    engine.unload().await;
    assert_eq!(refusal.0, Some(400), "the settle's refusal is the request's fault");
    assert_eq!(
        refusal.1,
        overflow_error_text(2, 100, CTX),
        "Python's overflow_error text (serve/prompt.py 22-29)"
    );
    assert!(text.is_empty(), "no token is produced: {text:?}");
    assert!(
        !lines
            .iter()
            .any(|line| line.starts_with("GEN") || line.starts_with("BGEN") || line.starts_with("SGEN")),
        "no run goes out for a refused prompt: {lines:?}"
    );
    assert!(
        !lines.iter().any(|line| line.starts_with("T ")),
        "no token is written to the engine: {lines:?}"
    );
}

/// (d) A `Prompt::Tokens` request: unchanged - the cap goes out as the request gave it, with no
/// settle (an ids prompt keeps the `max_new` it was given, batch.rs 295-321).
#[tokio::test]
async fn a_tokens_prompt_keeps_its_cap_unchanged() {
    let engine = Served::new("tokens");
    let _guard = engine.start(1).await;
    let request = GenRequest::new(Prompt::Tokens(vec![104, 105]), 32);
    let mut stream = engine.generate(request, 1).await;
    let (text, finish) = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    assert_eq!(runs.len(), 1, "ONE run over the held prompt: {runs:?}");
    assert_eq!(cap_of(&runs[0]), 32, "the ids prompt keeps the cap it was given");
    assert_eq!(text, "ok, done.", "the fake's reply (fake_batch.py:82)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
}
