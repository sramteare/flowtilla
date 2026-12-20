//! TM9 commit 2: the Basalt adapter's `engine_info()` and `metrics()`.
//!
//! The goldens (`tests/data/basalt_tm9/goldens/`, produced by `gen.py` from the real
//! `info_facts` of `basalt @ 0db0a4faa serve/engine/process.py`) are compared byte for
//! byte against `serde_json::to_string` of the map [`InfoWords`] answers, driven in the
//! reference's own update order. The four harness tests go through `ServedBasalt` - the
//! delegation commit 1 added - over the conformance fake (`tests/basalt_la4/engine.sh`,
//! the harness `tests/basalt_*.rs` use; the `fake_engine`/`extract_fake_engine` names
//! the brief asked for do not exist in this tree) and over TM9's own engine stubs
//! (`tests/data/basalt_tm9/`): the recorded start-up's INFO lines, one scripted INFO
//! line, and a start with no INFO word at all.
//!
//! The harness is the construction half of `tests/basalt_le1_hooks.rs` (the smallest
//! served harness): every await sits under [`bounded`], every started child carries a
//! [`KillGuard`], and no test unwraps (the workspace bans `unwrap`/`expect` outside an
//! allow, and this file's own code carries none: the included `basalt_la4/write_stub.rs`
//! module has scoped allows of its own - `dead_code`, because only `start_failure` is
//! used here, and `clippy::expect_used`, for the module's writer, which no test here
//! calls).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, Metrics, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::{Lines, RoutedLine};
use flowtilla_engine::basalt::backend::reader::Dest;
use flowtilla_engine::basalt::backend::session_task::{
    ByteSink, PassWords, SilenceBounds, SinkEnd, SinkMaker, TokenSink,
};
use flowtilla_engine::basalt::backend::state::RunState;
use flowtilla_engine::basalt::metrics_agg::{feed_words, new_cell, InfoWords, MetricsAgg};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::basalt::wire::Logprobs;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Usage};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

#[allow(dead_code)]
#[allow(clippy::expect_used)]
#[path = "basalt_la4/write_stub.rs"]
mod write_stub;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names (`tests/basalt_le1_hooks.rs`).
const REPLICA: u64 = 7;

/// The cases where the reference's rule RAISES and Rust keeps the word a string
/// (`rust_differs`): the generator records the raise in a `<case>.raises` golden; the
/// reason is the difference itself.
const RUST_DIFFERS: [(&str, &str); 2] = [
    (
        "double_dash",
        "Python's int('--5') raises ValueError - lstrip('-') strips every leading dash, so \
         isdigit passes, and int() takes at most one sign; Rust keeps the word a string",
    ),
    (
        "superscript",
        "Python's int('²') raises ValueError - isdigit is Unicode-aware (² passes), int() reads \
         only decimal digits; Rust keeps the word a string",
    ),
];

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(inner) => inner,
            Err(_) => panic!("the test outlived its bound of {} s", WAIT.as_secs()),
        }
    };
}

/// One golden case, as `goldens/manifest.json` records it.
struct Case {
    name: String,
    lines: Vec<String>,
    golden: String,
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/basalt_tm9")
}

fn goldens_dir() -> PathBuf {
    data_dir().join("goldens")
}

fn read_file(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|err| panic!("reading {}: {err}", path.display()))
}

/// The generator's case list: name, INFO lines, golden file (relative to `goldens/`).
fn manifest() -> Vec<Case> {
    let parsed: serde_json::Value = serde_json::from_str(&read_file(&goldens_dir().join("manifest.json")))
        .unwrap_or_else(|err| panic!("the manifest parses: {err}"));
    let Some(array) = parsed.as_array() else {
        panic!("the manifest is an array");
    };
    array
        .iter()
        .map(|case| {
            let name = case
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| panic!("a case has no name"))
                .to_string();
            let golden = case
                .get("golden")
                .and_then(|v| v.as_str())
                .unwrap_or_else(|| panic!("case {name} has no golden"))
                .to_string();
            let Some(lines) = case.get("lines").and_then(|v| v.as_array()) else {
                panic!("case {name} has no lines");
            };
            let lines: Vec<String> = lines
                .iter()
                .map(|line| {
                    line.as_str()
                        .unwrap_or_else(|| panic!("case {name} has a line that is not a string"))
                        .to_string()
                })
                .collect();
            Case { name, lines, golden }
        })
        .collect()
}

/// The goldens, byte for byte: every case's INFO lines driven through [`InfoWords`] in
/// the reference's own update order (`self.info = {}`, the BUILD.json version, `update`
/// per line, the `engine=` overwrite) serialize to exactly the text `gen.py` recorded
/// from the real `info_facts`. The two cases where the reference's rule raises are
/// marked `rust_differs`: Rust keeps those words strings.
#[test]
fn basalt_tm9_goldens_byte_for_byte() {
    let cases = manifest();
    assert!(
        cases.len() >= 16,
        "the generator recorded its full case list, got {}",
        cases.len()
    );
    let mut raises = 0;
    for case in &cases {
        let mut words = InfoWords::new();
        words.set_version(serde_json::Value::Null);
        for line in &case.lines {
            words.update_line(line);
        }
        words.engine_override();
        let golden = read_file(&goldens_dir().join(&case.golden));
        if case.golden.ends_with(".raises") {
            raises += 1;
            assert_eq!(
                golden, "ValueError",
                "the generator recorded the reference's raise for {}",
                case.name
            );
            let reason = match RUST_DIFFERS.iter().find(|(name, _)| *name == case.name) {
                Some((_, reason)) => *reason,
                None => panic!(
                    "case {} raises in the reference but is not marked rust_differs",
                    case.name
                ),
            };
            for (key, value) in words.map() {
                if key != "version" {
                    assert!(
                        value.is_string(),
                        "rust_differs {} - {reason} - got {value:?}",
                        case.name
                    );
                }
            }
        } else {
            let got = serde_json::to_string(&words.map()).unwrap_or_else(|err| panic!("case {}: {err}", case.name));
            assert_eq!(got, golden, "case {}", case.name);
        }
    }
    assert_eq!(
        raises,
        RUST_DIFFERS.len(),
        "every rust_differs case raised in the reference"
    );
}

/// Drop the entries of processes that are GONE, so the per-process scratch
/// tree does not pile up across runs (Integrator LOW #125, #128). An entry is
/// dropped only when its name is exactly `<prefix><digits><suffix>`, the digits
/// parse as a pid that is not this process's, and `/proc/<pid>` does not exist.
/// A name that does not match exactly is never touched, and nothing is dropped
/// when a run ENDS: a failed run's logs stay on disk for diagnosis. A missing
/// `parent` is fine, and so is every error - pruning is best-effort.
fn prune_dead(parent: &Path, prefix: &str, suffix: &str) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let own = std::process::id();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(digits) = name.strip_prefix(prefix).and_then(|rest| rest.strip_suffix(suffix)) else {
            continue;
        };
        let Ok(pid) = digits.parse::<u32>() else {
            continue;
        };
        if pid == own || Path::new(&format!("/proc/{pid}")).exists() {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            let _ = std::fs::remove_dir_all(&path);
        } else {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored). The dir
/// carries the process id, so two runs of this file in one worktree never remove each other's
/// engine logs: each run owns `<name>-<pid>`.
fn scratch(name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/basalt_tm9");
    prune_dead(&root, &format!("{name}-"), "");
    let dir = root.join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the scratch dir creates under logs/tmp: {err}"));
    dir
}

/// The pid suffix is what keeps two concurrent runs of this file apart, and P39's plant
/// drops it. The catcher asserts the property directly: the scratch dir's final component
/// is always `<name>-<pid>`, so a dropped suffix fails here in every process at once -
/// no 8-copy concurrency race and no luck needed.
#[test]
fn scratch_dirs_carry_the_process_id() {
    let dir = scratch("pidcheck");
    assert_eq!(
        dir.file_name().map(|n| n.to_string_lossy().into_owned()),
        Some(format!("pidcheck-{}", std::process::id())),
        "the scratch dir carries the process id: `<name>-<pid>`, never the bare name"
    );
}

/// The conformance fake (`tests/basalt_la4/engine.sh`), the harness `tests/basalt_*.rs` use.
fn fake_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/engine.sh")
        .display()
        .to_string()
}

/// One of TM9's own engine stubs (`tests/data/basalt_tm9/`).
fn stub_bin(which: &str) -> String {
    data_dir().join(which).display().to_string()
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

/// The test sink of the served harnesses (`tests/basalt_le2_served.rs` 92-94).
fn plain_sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// The metrics test's sink maker: the second request (its cap is 2, the first's is 3)
/// gets a sink that COUNTS (`Some(7)` - the request's n, IR-12), every other request
/// the plain sink (the engine's own count).
fn counted_sinks() -> SinkMaker {
    Arc::new(|request, _| -> Box<dyn TokenSink> {
        if request.max_new == 2 {
            Box::new(CountedSink { n: 7 })
        } else {
            Box::new(ByteSink::new())
        }
    })
}

/// A sink that counts: its `finish` answers `Some(n)` - the request's n - where the
/// engine's own `generated` is the fake's reply length.
struct CountedSink {
    n: u32,
}

impl TokenSink for CountedSink {
    fn push(&mut self, _id: u32, _logprobs: Option<Logprobs>) -> Delta {
        Delta::default()
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta::default(),
            finish: engine,
            reasoning_tokens: 0,
            stop_sequence: None,
            completion_tokens: Some(self.n),
        }
    }
}

/// The drop guard that ends the child when an assertion below fails
/// (`tests/basalt_le1_hooks.rs`).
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

/// The backend's state, polled until it is `RunState::Exited` (every 50 ms, at most 3 s), so a
/// start failure's panic names how the child died - the exit status or the signal in `exit.note` -
/// instead of the `Starting { .. }` read before the backend has seen the child end. When the state
/// never reaches `Exited`, the last state read is returned. Both start paths call it before
/// [`write_stub::start_failure`].
async fn settled_state(backend: &BasaltBackend) -> RunState {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        let state = backend.state();
        if matches!(state, RunState::Exited { .. }) {
            return state;
        }
        if tokio::time::Instant::now() >= deadline {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// One `ServedBasalt` over one engine binary, built the way `tests/basalt_le1_hooks.rs`
/// builds it.
struct Served {
    backend: ServedBasalt,
    words: Vec<String>,
    log: PathBuf,
}

impl Served {
    fn fake(name: &str, bin: String, words: Vec<String>, sinks: SinkMaker) -> Self {
        let dir = scratch(name);
        let log = dir.join("engine.log");
        let opts = options(&dir);
        let (backend, inbox) = BasaltBackend::new(bin, dir, "engine", None, opts);
        Self {
            backend: ServedBasalt::new(backend, inbox, REPLICA, sinks),
            words,
            log,
        }
    }

    fn spec(&self) -> LaunchSpec {
        LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(self.words.clone())
    }

    /// Start one generation, its `on_spawn` pid under a [`KillGuard`].
    async fn start(&self, generation: u64) -> KillGuard {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        if let Err(err) = bounded!(self.backend.start(&self.spec(), Generation(generation), report)) {
            let state = settled_state(self.backend.backend()).await;
            panic!(
                "generation {generation} never answered READY: {}",
                write_stub::start_failure(&err, &state, &self.log)
            );
        }
        let spawned = seen
            .try_recv()
            .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"));
        KillGuard::new(spawned.pids[0])
    }

    /// Hand a tokens-prompt request to the engine and take its stream.
    async fn generate(&self, ids: Vec<u32>, max_new: u32, generation: u64) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation
            },
            GenRequest {
                input: Prompt::Tokens(ids),
                ..GenRequest::text(String::new(), max_new)
            }
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the stub");
    }
}

/// A [`BasaltBackend`] whose session task was spawned with TEST bounds, the way
/// `tests/basalt_la4_bounds.rs` does it: `start`, then `inbox.try_recv()` for the process's
/// [`Lines`], then [`BasaltBackend::spawn_session_with`] with a shrunk [`SilenceBounds`]. The
/// ending tests that need a stall to run out (the no-DONE cancel/disconnect, the pure stall)
/// use it - production `FIRST_TOKEN_S`/`STREAM_STALL_S` are minutes, and no test waits one.
struct Bounded {
    backend: BasaltBackend,
    _guard: KillGuard,
}

impl Bounded {
    /// Start `stub` with `words` and attach its task under `bounds`.
    async fn start(name: &str, stub: &str, words: Vec<String>, bounds: SilenceBounds) -> Self {
        let dir = scratch(name);
        let log = dir.join("engine.log");
        let opts = options(&dir);
        let (backend, inbox) = BasaltBackend::new(stub_bin(stub), dir, "engine", None, opts);
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = match bounded!(backend.start(&spec, Generation(1), report)) {
            Ok(ready) => ready,
            Err(err) => {
                let state = settled_state(&backend).await;
                panic!(
                    "generation 1 never answered READY: {}",
                    write_stub::start_failure(&err, &state, &log)
                )
            }
        };
        let spawned = seen
            .try_recv()
            .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"));
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox
            .try_recv()
            .unwrap_or_else(|err| panic!("the Lines were handed out: {err}"));
        let handle = backend
            .spawn_session_with(lines, &ready, REPLICA, plain_sinks(), bounds)
            .unwrap_or_else(|| panic!("the task attaches to the running process"));
        assert_eq!(handle.generation(), 1, "the task owns generation 1");
        Self { backend, _guard: guard }
    }

    /// Hand a tokens-prompt request to the engine and take its stream.
    async fn generate(&self, ids: Vec<u32>, max_new: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1
            },
            GenRequest {
                input: Prompt::Tokens(ids),
                ..GenRequest::text(String::new(), max_new)
            }
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The counters as they stand.
    async fn metrics(&self) -> Metrics {
        bounded!(self.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"))
    }

    /// The counters once the live count has settled at `live` (the ending lands on the
    /// session task's clock; the wait only gives it time, the caller's assert is the
    /// property). A bound that never settles returns the last read.
    async fn settled(&self, live: u32) -> Metrics {
        let mut metrics = self.metrics().await;
        for _ in 0..500 {
            if metrics.requests_processing == live {
                return metrics;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
            metrics = self.metrics().await;
        }
        metrics
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the stub");
    }
}

/// The shrunk bounds the ending tests run under: a first token that always arrives in time
/// and a stall that runs out in a second, so only the STALL bound can end a silent request.
fn short_stall() -> SilenceBounds {
    SilenceBounds {
        first_token: Duration::from_secs(10),
        stall: Duration::from_secs(1),
        engine_silence_s: 300.0,
    }
}

/// Read one stream to its TERMINAL event (`Done` or `Error`), draining the Deltas: the
/// no-DONE endings (cancel, disconnect, stall) end on an `Error`, the Done-driven ones on a
/// `Done`; the test's property is the figures, the terminal only proves the request ended.
async fn terminal_of(stream: &mut GenStream) -> GenEvent {
    loop {
        match bounded!(stream.next()) {
            Some(event) => {
                if matches!(event, GenEvent::Done { .. } | GenEvent::Error(_)) {
                    return event;
                }
            }
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// Read one stream to its end: the `Done`'s `Usage` is the test's; an `Error` event or a
/// stream that ends without the engine's end fails it.
async fn usage_of(stream: &mut GenStream) -> Usage {
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Done { usage, .. }) => return usage,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The recorded start-up's INFO lines, through a start of them: `engine_info()` answers
/// the words llm-stats reads from the engine block - `version` (from the `engine=` word),
/// `quant`, `kv`, `slot_cards`, `spill_total` - present and typed as Python types them,
/// the whole map byte for byte the generator's golden over the same file.
#[tokio::test]
async fn basalt_tm9_startup_fixture_answers_engine_info() {
    let served = Served::fake(
        "startup_fixture",
        stub_bin("startup_engine.sh"),
        Vec::new(),
        plain_sinks(),
    );
    let _guard = served.start(1).await;
    let info =
        bounded!(served.backend.engine_info()).unwrap_or_else(|err| panic!("the start-up's INFO words: {err:?}"));
    assert_eq!(
        info.get("version"),
        Some(&serde_json::Value::String("0.5.7".into())),
        "version: the engine= word overwrote the BUILD.json fallback"
    );
    assert_eq!(
        info.get("quant"),
        Some(&serde_json::Value::String("Q4_K_XL".into())),
        "quant: carried verbatim"
    );
    assert_eq!(
        info.get("kv"),
        Some(&serde_json::Value::String("int8".into())),
        "kv: carried verbatim"
    );
    assert_eq!(
        info.get("slot_cards"),
        Some(&serde_json::Value::String("0,0,1,1".into())),
        "slot_cards is a STRING: it has commas"
    );
    assert_eq!(
        info.get("spill_total"),
        Some(&serde_json::Value::from(24576)),
        "spill_total is an integer"
    );
    let golden = read_file(&goldens_dir().join("startup_fixture.json"));
    let got = serde_json::to_string(&info).unwrap_or_else(|err| panic!("serializing: {err}"));
    assert_eq!(
        got, golden,
        "the start-up's words, in arrival order, as Python types them"
    );
    served.unload().await;
}

/// A start whose INFO lines carry `spill_total=12 slot_cards=0,1 name=x`: `engine_info()`
/// answers those words, typed - the integer an integer, the comma string a string, and
/// `version` null (no BUILD.json beside the stub, no `engine=` word to overwrite it).
#[tokio::test]
async fn basalt_tm9_words_engine_answers_typed_words() {
    let served = Served::fake("words", stub_bin("words_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let info = bounded!(served.backend.engine_info()).unwrap_or_else(|err| panic!("the words: {err:?}"));
    assert_eq!(
        info.get("spill_total"),
        Some(&serde_json::Value::from(12)),
        "an integer stays an integer"
    );
    assert_eq!(
        info.get("slot_cards"),
        Some(&serde_json::Value::String("0,1".into())),
        "a comma string stays a string"
    );
    assert_eq!(info.get("name"), Some(&serde_json::Value::String("x".into())));
    assert_eq!(
        info.get("version"),
        Some(&serde_json::Value::Null),
        "no BUILD.json, no engine= word: the version is null"
    );
    let got = serde_json::to_string(&info).unwrap_or_else(|err| panic!("serializing: {err}"));
    assert_eq!(
        got,
        r#"{"version":null,"spill_total":12,"slot_cards":"0,1","name":"x"}"#
    );
    served.unload().await;
}

/// An engine that sent no INFO word: `engine_info()` answers `Unsupported`, not an empty
/// map - the BUILD.json `version` seed alone is not an INFO word.
#[tokio::test]
async fn basalt_tm9_engine_without_info_answers_unsupported() {
    let served = Served::fake("no_info", stub_bin("no_info_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let info = bounded!(served.backend.engine_info());
    assert_eq!(
        info,
        Err(EngineError::Unsupported("engine_info")),
        "no INFO word arrived: Unsupported"
    );
    served.unload().await;
}

/// Two scripted requests on the conformance fake (its conversation cache on, `--reuse`:
/// the second prompt shares a two-token head with the first, so its DONE carries
/// `reused=2`): `metrics()` gives the summed prompt minus the cache hits, the summed
/// generated counts (the first request's engine count, the second's sink n), nothing
/// running, and no KV share.
#[tokio::test]
async fn basalt_tm9_metrics_sum_finished_requests() {
    let served = Served::fake("metrics", fake_bin(), vec!["--reuse".to_string()], counted_sinks());
    let _guard = served.start(1).await;
    let mut first = served.generate(vec![97, 98, 99], 3, 1).await;
    let usage1 = usage_of(&mut first).await;
    let mut second = served.generate(vec![97, 98, 100], 2, 1).await;
    let usage2 = usage_of(&mut second).await;
    // IR-12: the counting sink's n (7) replaced the engine's count on the second Done.
    assert_eq!(usage2.completion_tokens, 7);
    let mut metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    // The totals ride the Done (the tally runs before the Done goes out); the live count
    // settles when the task drops the cores - wait for the quiescence, then assert it.
    for _ in 0..500 {
        if metrics.requests_processing == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    }
    assert_eq!(
        metrics.prompt_tokens_total, 4,
        "prompt read minus cache hits: (3-0) + (3-2)"
    );
    assert_eq!(
        metrics.prefix_cache_hit_tokens_total,
        Some(2),
        "the second request's 2 cache hits"
    );
    assert_eq!(
        metrics.generated_tokens_total,
        u64::from(usage1.completion_tokens) + u64::from(usage2.completion_tokens),
        "the requests' n summed"
    );
    assert_eq!(metrics.requests_processing, 0, "nothing runs after both requests ended");
    assert_eq!(metrics.kv_used_frac, None, "Basalt reports no KV share");
    served.unload().await;
}

/// One scripted ending's golden: Python's `finally` figures for it (`endings.json`,
/// produced by `gen.py` through the real `prompt_tokens_seen`).
struct Ending {
    name: String,
    written: u64,
    prompt: u64,
    reused: u64,
    prompt_read: u64,
}

/// The endings goldens: every case, and the loop's minimum is the full case list.
fn endings() -> Vec<Ending> {
    let parsed: serde_json::Value = serde_json::from_str(&read_file(&goldens_dir().join("endings.json")))
        .unwrap_or_else(|err| panic!("the endings goldens parse: {err}"));
    let Some(array) = parsed.as_array() else {
        panic!("endings.json is an array");
    };
    assert!(
        array.len() >= 7,
        "the generator recorded every ending kind, got {}",
        array.len()
    );
    array
        .iter()
        .map(|case| {
            let name = case
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_else(|| panic!("an ending case has no name"))
                .to_string();
            let field = |key: &str| {
                case.get(key)
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or_else(|| panic!("ending case {name} has no {key}"))
            };
            let ending = Ending {
                name: name.clone(),
                written: field("written"),
                prompt: field("prompt"),
                reused: field("reused"),
                prompt_read: field("prompt_read"),
            };
            assert_eq!(
                ending.prompt.saturating_sub(ending.reused),
                ending.prompt_read,
                "case {name}: the golden's read is its prompt minus its reused"
            );
            ending
        })
        .collect()
}

/// One ending golden by name.
fn ending(name: &str) -> Ending {
    match endings().into_iter().find(|case| case.name == name) {
        Some(case) => case,
        None => panic!("the generator recorded no ending case {name}"),
    }
}

/// Read one stream to its `Done` and answer its finish reason; an `Error` event or a
/// stream that ends without the engine's end fails the test.
async fn finish_of(stream: &mut GenStream) -> FinishReason {
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Done { finish_reason, .. }) => return finish_reason,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The counters once the engine took the request and the ending landed: the live count
/// settles when the request's end is processed - wait for the quiescence, then answer.
async fn settled_metrics(served: &Served) -> Metrics {
    let mut metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    for _ in 0..500 {
        if metrics.requests_processing == 0 {
            return metrics;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    }
    metrics
}

/// The cancel ending, mid-decode: one token delivered, then the client cancels - and the
/// engine never answers the STOP with a DONE. Python's `finally` still adds the request's
/// figures (`last = {}`: the prompt it asked for, the token it wrote) - service.py
/// 2282-2309 - and the counters answer them.
///
/// The stub is `nodone_engine.sh` (GEN -> one `T`, then NOTHING: a STOP is never answered
/// with a DONE, the stub reads on until QUIT), so the request's ending is a genuine no-DONE
/// ending - the stall bound runs out on the silence and the stall site
/// (`session_run_bounds`) notes it. Round 2's `decode_engine.sh` answered the STOP with a
/// late DONE, so this request ended through the normal Done branch (`pass_done`), not the
/// no-DONE ending the test names; the shrunk stall bound (`short_stall`) is what lets a test
/// see the no-DONE ending at all (production `STREAM_STALL_S` is 300 s).
#[tokio::test]
async fn basalt_tm9_ending_cancel_mid_decode_adds_its_figures() {
    let served = Bounded::start("ending_cancel", "nodone_engine.sh", Vec::new(), short_stall()).await;
    let mut stream = served.generate(vec![97, 98, 99], 5).await;
    let first = bounded!(first_event(&mut stream));
    assert!(
        matches!(first, Some(GenEvent::Delta(_))),
        "the engine decoded a token before the cancel"
    );
    stream.cancel();
    // The no-DONE ending: the stub never DONEs, the stall bound ends the stream, and the
    // stall site notes the ending before its terminal.
    let _terminal = terminal_of(&mut stream).await;
    let golden = ending("ending_cancel");
    let metrics = served.settled(0).await;
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "the cancel ending added the prompt the request asked for ({} - {})",
        golden.prompt, golden.reused
    );
    assert_eq!(
        metrics.generated_tokens_total, golden.written,
        "the cancel ending added the token the loop wrote"
    );
    assert_eq!(
        metrics.requests_processing, 0,
        "the cancelled request is no longer running"
    );
    served.unload().await;
}

/// The disconnect ending: the consumer leaves mid-decode (the stream is dropped - the
/// `ConsumerLeft` a leaving client is, life.rs's `generate` doc), and the engine never answers
/// the STOP with a DONE. The request ends as the cancelled one - the no-DONE ending, the stall
/// site notes it - and its figures land as at the cancel (`last = {}`: the prompt it asked for,
/// the token it wrote; service.py 2282-2309). The stub is `nodone_engine.sh` and the bound is
/// `short_stall`, for the reason the cancel test above gives.
#[tokio::test]
async fn basalt_tm9_ending_disconnect_adds_its_figures() {
    let served = Bounded::start("ending_disconnect", "nodone_engine.sh", Vec::new(), short_stall()).await;
    let mut stream = served.generate(vec![97, 98, 99], 5).await;
    let first = bounded!(first_event(&mut stream));
    assert!(
        matches!(first, Some(GenEvent::Delta(_))),
        "the engine decoded a token before the consumer left"
    );
    drop(stream);
    let golden = ending("ending_disconnect");
    let metrics = served.settled(0).await;
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "the disconnect ending added the prompt the request asked for"
    );
    assert_eq!(
        metrics.generated_tokens_total, golden.written,
        "the disconnect ending added the token the loop wrote"
    );
    assert_eq!(metrics.requests_processing, 0, "the left request is no longer running");
    served.unload().await;
}

/// The engine-error ending: the engine answers the GEN with an `ERR` line - the request
/// ends as an error, with no DONE. Python's `finally` adds the figures anyway
/// (`last = {}`); so do the counters.
#[tokio::test]
async fn basalt_tm9_ending_engine_error_adds_its_figures() {
    let served = Served::fake("ending_error", stub_bin("err_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let event = bounded!(first_event(&mut stream));
    assert!(
        matches!(event, Some(GenEvent::Error(_))),
        "the ERR line ends the request as an error: {event:?}"
    );
    let golden = ending("ending_error");
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "the error ending added the prompt the request asked for"
    );
    assert_eq!(
        metrics.generated_tokens_total, golden.written,
        "the error ending added nothing written (the ERR came before any token)"
    );
    assert_eq!(
        metrics.requests_processing, 0,
        "the errored request is no longer running"
    );
    served.unload().await;
}

/// The engine-death ending: the engine answers with ONE token and dies - the reader's EOF
/// ends the request mid-flight (`end_core`), with no DONE. Python's `finally` adds the
/// figures anyway: the prompt it asked for and the token the loop wrote before the death.
#[tokio::test]
async fn basalt_tm9_ending_engine_death_adds_its_figures() {
    let served = Served::fake("ending_death", stub_bin("death_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let first = bounded!(first_event(&mut stream));
    assert!(
        matches!(first, Some(GenEvent::Delta(_))),
        "the engine delivered its one token before dying"
    );
    let second = bounded!(stream.next());
    assert!(
        matches!(second, Some(GenEvent::Error(_))),
        "the engine's death ends the request: {second:?}"
    );
    let golden = ending("ending_death");
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "the death ending added the prompt the request asked for"
    );
    assert_eq!(
        metrics.generated_tokens_total, golden.written,
        "the death ending added the token written before the death"
    );
    assert_eq!(metrics.requests_processing, 0, "the dead engine runs nothing");
    served.unload().await;
}

/// The stall ending: the engine answers the GEN with ONE token and then goes SILENT - no
/// DONE, no EOF, no further line. The request's stall bound (`short_stall` shrinks it to a
/// second; production `STREAM_STALL_S` is 300 s) runs out on the silence, the stall site
/// (`session_run_bounds`) ends the stream with a `TimedOut` and notes the figures BEFORE the
/// terminal. The figures are the no-DONE ones: Python's `finally` (service.py 2282-2309)
/// adds `prompt_tokens_seen(len(ids), last={})` - the whole 3-token prompt - and `written =
/// n`, the one token the loop wrote before the silence. There is no `ending_stall` golden yet
/// (item 5 adds the Python-driven ones), so the test pins the figures it derives.
#[tokio::test]
async fn basalt_tm9_ending_stall_adds_its_figures() {
    let served = Bounded::start("ending_stall", "silence_engine.sh", Vec::new(), short_stall()).await;
    let mut stream = served.generate(vec![97, 98, 99], 5).await;
    let first = bounded!(first_event(&mut stream));
    assert!(
        matches!(first, Some(GenEvent::Delta(_))),
        "the engine decoded a token, then went silent"
    );
    let terminal = terminal_of(&mut stream).await;
    assert!(
        matches!(terminal, GenEvent::Error(_)),
        "the stall ends the request with a TimedOut: {terminal:?}"
    );
    let metrics = served.settled(0).await;
    assert_eq!(
        metrics.prompt_tokens_total, 3,
        "the stall ending added the whole prompt (service.py 2304-2305 over an empty last)"
    );
    assert_eq!(
        metrics.generated_tokens_total, 1,
        "the stall ending added the one token the loop wrote (service.py 2306's n)"
    );
    assert_eq!(
        metrics.requests_processing, 0,
        "the stalled request is no longer running"
    );
    served.unload().await;
}

/// The engine-error DONE ending: the engine answers the GEN with a `DONE` whose `finish`
/// field (f[5], process.py 753) is `error`. That is NOT the normal Done: service.py
/// 2130-2137 raises `EngineError` when the last DONE says "error" or "room", so the request
/// ends as an engine error - the engine-error DONE branch (`session_run_passes`) stashes the
/// DONE and notes the figures before its `Failed` terminal. The DONE carries no token before
/// it, so nothing was written: the figures are the whole prompt (3, `finish != "cancel"` so
/// `prompt_tokens_seen` returns it unclamped) and 0 written.
#[tokio::test]
async fn basalt_tm9_ending_done_error_adds_its_figures() {
    let served = Served::fake(
        "ending_done_error",
        stub_bin("doneerr_engine.sh"),
        Vec::new(),
        plain_sinks(),
    );
    let _guard = served.start(1).await;
    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let terminal = terminal_of(&mut stream).await;
    assert!(
        matches!(terminal, GenEvent::Error(_)),
        "the DONE-error ends the request as an engine error: {terminal:?}"
    );
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prompt_tokens_total, 3,
        "the engine-error DONE added the whole prompt (service.py 2304-2305)"
    );
    assert_eq!(
        metrics.generated_tokens_total, 0,
        "the engine-error DONE added nothing written (no token preceded it)"
    );
    assert_eq!(
        metrics.requests_processing, 0,
        "the errored request is no longer running"
    );
    served.unload().await;
}

/// The DONE-driven cancel: the engine's own DONE says `finish=cancel` with `prompt_read`
/// - the prompt the request GOT THROUGH is reused + read, capped at the prompt
/// (`prompt_tokens_seen`, service.py 2650-2655), and the counters answer the clamped
/// read, not the whole prompt. The DONE's `reused` lands on the cache-hit counter, and
/// the two sum to Python's exposed `basalt_prompt_tokens_total` - its `totals["prompt"]`
/// keeps the hits in (service.py 2304-2305, prometheus.py 189-195): the read 4 + the
/// hits 2 = the golden's 6.
#[tokio::test]
async fn basalt_tm9_ending_done_cancel_clamps_the_prompt_read() {
    let served = Served::fake(
        "ending_done_clamp",
        stub_bin("clamp_engine.sh"),
        Vec::new(),
        plain_sinks(),
    );
    let _guard = served.start(1).await;
    let mut stream = served.generate((1..=10).collect(), 3, 1).await;
    let finish = finish_of(&mut stream).await;
    assert_eq!(finish, FinishReason::Cancel, "the DONE's cancel ends the reply");
    let golden = ending("ending_done_clamp");
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "the clamped read is reused + prompt_read, capped at the prompt: min(10, 2 + 4) - 2"
    );
    assert_eq!(
        metrics.prefix_cache_hit_tokens_total,
        Some(golden.reused),
        "the hits are the DONE's reused, from the reference's _parse_done"
    );
    assert_eq!(
        metrics.prompt_tokens_total + metrics.prefix_cache_hit_tokens_total.unwrap_or(0),
        golden.prompt,
        "read + hits is Python's totals[\"prompt\"]"
    );
    assert_eq!(metrics.generated_tokens_total, golden.written, "nothing was written");
    assert_eq!(
        metrics.requests_processing, 0,
        "the clamped request is no longer running"
    );
    served.unload().await;
}

/// A sink that wants a second pass once (the moving request A): `next_pass` answers
/// `Some` - the continuation's words - on the first call and `None` after, so the
/// request runs exactly two passes and its first pass's END, arrived while the old
/// core still drains, moves it to a new core.
struct TwoPassSink {
    body: ByteSink,
    asked: u32,
    ids: Vec<u32>,
}

impl TwoPassSink {
    fn new() -> Self {
        Self {
            body: ByteSink::new(),
            asked: 0,
            ids: Vec::new(),
        }
    }
}

impl TokenSink for TwoPassSink {
    fn push(&mut self, id: u32, logprobs: Option<Logprobs>) -> Delta {
        self.ids.push(id);
        self.body.push(id, logprobs)
    }

    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let _ = engine;
        self.asked += 1;
        if self.asked > 1 {
            return None;
        }
        let mut prompt = self.ids.clone();
        prompt.extend_from_slice(&[9, 9]);
        Some(PassWords {
            prompt: Some(prompt),
            cap: 3,
            ban_ids: Vec::new(),
            reply_at: None,
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// The moving test's sinks: the cap-2 request (A) gets the two-pass sink, every other
/// request (B, cap 300) the plain one - the same shape `counted_sinks` uses.
fn move_sinks() -> SinkMaker {
    Arc::new(|request, _| -> Box<dyn TokenSink> {
        if request.max_new == 2 {
            Box::new(TwoPassSink::new())
        } else {
            Box::new(ByteSink::new())
        }
    })
}

/// The counters once `live` requests are running: the accepts land on the session
/// task's clock, so wait for that count, then answer (the caller's assert is the
/// property; the wait only gives the async accepts time to land).
async fn wait_processing(served: &Served, live: u32) -> Metrics {
    let mut metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    for _ in 0..500 {
        if metrics.requests_processing == live {
            return metrics;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    }
    metrics
}

/// The live count follows REQUESTS, not cores (Python's `slots.active`,
/// `serve/service.py` 1082; a drained core with no request is not running): request A
/// is multi-pass - the stub holds its first pass's `BDONE` 3 s, so that pass ends while
/// the slot is still held and the second pass starts on the same core - and request B
/// decodes beside it. The count is 2 while both run, 1 once A's `Done` has landed while
/// B still decodes, and 0 after B's `Done`. This pins the invariant the fix guarantees:
/// the count drops once per request ENDING (`note_ending`, guarded), never per core
/// drop, so a request spanning several cores - or a core dropped after, or before, its
/// request's end - cannot skew it.
///
/// The sharpest form of the bug - `move_next_pass` placing a SECOND core for one request
/// while `drop_core` on the first decrements - needs an END-while-draining with no
/// cancel and no leave, which a stub engine cannot reach: a cancelled or left consumer
/// lands in `finish_between_passes`, the engine's death lands in `Died`, and a
/// non-cancelled batched multi-pass continues in place through `start_next_pass` (one
/// core). The fix is therefore verified by this invariant, the during-decode test below,
/// and code inspection - see the report.
#[tokio::test]
async fn basalt_tm9_counting_follows_requests_not_cores() {
    let marker = scratch("move").join("marker");
    let served = Served::fake(
        "move",
        stub_bin("move_engine.py"),
        vec!["--log".to_string(), marker.display().to_string()],
        move_sinks(),
    );
    let _guard = served.start(1).await;
    let mut a = served.generate(vec![97, 98, 99], 2, 1).await;
    let mut b = served.generate(vec![113], 300, 1).await;
    let first_b = bounded!(first_event(&mut b));
    assert!(matches!(first_b, Some(GenEvent::Delta(_))), "B is decoding beside A");
    let metrics = wait_processing(&served, 2).await;
    assert_eq!(
        metrics.requests_processing, 2,
        "A (first pass, ending into the move) and B are two live REQUESTS"
    );
    // A's first pass ends through the release drain's "wait" (the stub holds its BDONE
    // 3 s): A moves to a new core, the old one keeps the slot until the held BDONE. The
    // stub marks its log the moment it releases it; the old core's drop follows it.
    for _ in 0..600 {
        if marker.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(marker.exists(), "the stub released the held BDONE");
    let a_finish = finish_of(&mut a).await;
    assert_eq!(a_finish, FinishReason::Length, "A's second pass ended it");
    // A's `Done` has landed (its ending decremented the count) while B - 300 tokens,
    // ~6 s - is still decoding: give that window a beat, then read the count.
    tokio::time::sleep(Duration::from_millis(1200)).await;
    let metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    assert_eq!(
        metrics.requests_processing, 1,
        "A ended and its old core is gone, but B still decodes: the count is B alone"
    );
    let _b_usage = usage_of(&mut b).await;
    let metrics = settled_metrics(&served).await;
    assert_eq!(metrics.requests_processing, 0, "both requests ended: nothing runs");
    served.unload().await;
}

/// The count is 1 during a decode: one request, its tokens flowing - the live count
/// reads 1 from the accept to the ending, whatever core the passes run on.
#[tokio::test]
async fn basalt_tm9_count_is_one_during_a_decode() {
    let served = Served::fake("decode_count", stub_bin("decode_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let first = bounded!(first_event(&mut stream));
    assert!(matches!(first, Some(GenEvent::Delta(_))), "the engine is decoding");
    let metrics = wait_processing(&served, 1).await;
    assert_eq!(metrics.requests_processing, 1, "one request is live during its decode");
    let _finish = finish_of(&mut stream).await;
    let metrics = settled_metrics(&served).await;
    assert_eq!(metrics.requests_processing, 0, "the request ended: nothing runs");
    served.unload().await;
}

/// The count leaves out the request WAITING for admission (Python's `slots.active`,
/// `basalt @ 0db0a4faa serve/service.py` 1078-1087: `active = max(0, min(max(1, total),
/// running - waiting))`, `waiting` the engine's `queue_depth()` - process.py 1941-1944):
/// ONE slot, one request decoding in it (a 150-token continuous run, ~3 s), one waiting
/// for the slot - the count is the decoding one alone, never the two started. The stub
/// marks its log the moment it answers the waiter's PMATCH, so the wait has begun; the
/// count is then polled to its property (a timeout never makes the read succeed).
#[tokio::test]
async fn basalt_tm9_count_leaves_out_the_request_waiting_for_admission() {
    let marker = scratch("wait").join("marker");
    let served = Served::fake(
        "wait",
        stub_bin("wait_engine.py"),
        vec!["--log".to_string(), marker.display().to_string()],
        plain_sinks(),
    );
    let _guard = served.start(1).await;
    // A: the continuous run in the ONE slot.
    let mut a = served.generate(vec![97, 98, 99], 150, 1).await;
    let first_a = bounded!(first_event(&mut a));
    assert!(
        matches!(first_a, Some(GenEvent::Delta(_))),
        "A is decoding in the slot: {first_a:?}"
    );
    // B: the request that must wait for the slot.
    let mut b = served.generate(vec![113], 300, 1).await;
    for _ in 0..600 {
        if marker.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(marker.exists(), "the stub answered B's PMATCH: B reached the engine");
    // B's wait begins at its first board step after the PMATCH reply. Poll the count over
    // a 500 ms window: B's wait lands in milliseconds, and A's ~3 s stream outlasts the
    // window - a count that does not subtract the waiter stays 2 here and never lands 1.
    let mut metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    for _ in 0..50 {
        if metrics.requests_processing == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("metrics: {err:?}"));
    }
    assert_eq!(
        metrics.requests_processing, 1,
        "B waits for the one slot: the count is A decoding alone (Python's running - waiting)"
    );
    // A's BDONE ends A; B takes the slot and decodes - still one request, still one.
    let _a_usage = usage_of(&mut a).await;
    let metrics = wait_processing(&served, 1).await;
    assert_eq!(
        metrics.requests_processing, 1,
        "B took the slot: the count is B decoding alone"
    );
    let first_b = bounded!(first_event(&mut b));
    assert!(
        matches!(first_b, Some(GenEvent::Delta(_))),
        "B is decoding in the slot now: {first_b:?}"
    );
    served.unload().await;
}

/// One VRAM answer's golden (`vram.json`, produced by `gen.py` through the reference's
/// own `info_facts` + the merge of process.py 855-861).
struct VramCase {
    name: String,
    line: String,
    out: serde_json::Value,
    merged: serde_json::Value,
}

/// The VRAM goldens: every case, and the loop's minimum is the full case list.
fn vram_cases() -> Vec<VramCase> {
    let parsed: serde_json::Value = serde_json::from_str(&read_file(&goldens_dir().join("vram.json")))
        .unwrap_or_else(|err| panic!("the vram goldens parse: {err}"));
    let Some(array) = parsed.as_array() else {
        panic!("vram.json is an array");
    };
    assert!(
        array.len() >= 3,
        "the generator recorded every vram case, got {}",
        array.len()
    );
    array
        .iter()
        .map(|case| {
            let name = case
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_else(|| panic!("a vram case has no name"))
                .to_string();
            let line = case
                .get("line")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_else(|| panic!("vram case {name} has no line"))
                .to_string();
            let field = |key: &str| {
                case.get(key)
                    .cloned()
                    .unwrap_or_else(|| panic!("vram case {name} has no {key}"))
            };
            let out = field("out");
            let merged = field("merged");
            VramCase {
                name,
                line,
                out,
                merged,
            }
        })
        .collect()
}

/// One VRAM golden by name.
fn vram_case(name: &str) -> VramCase {
    match vram_cases().into_iter().find(|case| case.name == name) {
        Some(case) => case,
        None => panic!("the generator recorded no vram case {name}"),
    }
}

/// The VRAM answer reaches `engine_info()`: a `VRAM`/`SLEEP`/`WAKE` command's answer
/// folds its `expert_slots`/`vram_free_mib` into the INFO map and sets the WHOLE answer
/// under `vram` (process.py 855-861), so `engine_info()` - the map the engine block and
/// llm-stats read - shows them. The stub answers `VRAM 50` with the `vram_basic` line.
#[tokio::test]
async fn basalt_tm9_vram_answer_updates_engine_info() {
    let served = Served::fake("vram", stub_bin("vram_engine.py"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let golden = vram_case("vram_basic");
    bounded!(served.backend.vram(Some(50))).unwrap_or_else(|err| panic!("the reserve applies: {err:?}"));
    let info = bounded!(served.backend.engine_info()).unwrap_or_else(|err| panic!("engine_info: {err:?}"));
    assert_eq!(
        info.get("expert_slots"),
        golden.merged.get("expert_slots"),
        "the VRAM answer's expert_slots joined the INFO map"
    );
    assert_eq!(
        info.get("vram_free_mib"),
        golden.merged.get("vram_free_mib"),
        "the VRAM answer's vram_free_mib joined the INFO map"
    );
    assert_eq!(
        info.get("vram"),
        Some(&golden.out),
        "the whole VRAM answer sits under `vram`, as Python sets it (P859)"
    );
    served.unload().await;
}

/// The VRAM goldens the engine-level test does not drive: every case through
/// [`InfoWords::note_vram`] - the method the backend's `note_figures` calls (process.py
/// 855-861) - must merge to exactly the golden's `merged`: `vram_extra`'s word the
/// merge does NOT lift (`expert_count`) stays inside `vram`, and `vram_string`'s
/// non-digit value keeps its string under the int rule (P857-859 = P114).
#[test]
fn basalt_tm9_vram_words_merge_the_golden_answers() {
    for case in vram_cases() {
        let mut words = InfoWords::new();
        words.note_vram(&flowtilla_engine::basalt::wire::facts(&case.line));
        let merged = serde_json::Value::Object(words.map().clone());
        assert_eq!(
            merged, case.merged,
            "the VRAM answer {} merges into the words as the reference's handler does",
            case.name
        );
    }
}

/// One restart golden (`restart.json`, produced by `gen.py`: the reference's start
/// statements over each process's lines, then the P719/P748 merge).
struct RestartCase {
    name: String,
    old_version: serde_json::Value,
    old_lines: Vec<String>,
    new_version: serde_json::Value,
    new_lines: Vec<String>,
    merged: serde_json::Value,
}

/// The restart goldens: every case, and the loop's minimum is the full case list.
fn restart_cases() -> Vec<RestartCase> {
    let parsed: serde_json::Value = serde_json::from_str(&read_file(&goldens_dir().join("restart.json")))
        .unwrap_or_else(|err| panic!("the restart goldens parse: {err}"));
    let Some(array) = parsed.as_array() else {
        panic!("restart.json is an array");
    };
    assert!(
        array.len() >= 3,
        "the generator recorded every restart case, got {}",
        array.len()
    );
    array
        .iter()
        .map(|case| {
            let name = case
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_else(|| panic!("a restart case has no name"))
                .to_string();
            let field = |key: &str| {
                case.get(key)
                    .cloned()
                    .unwrap_or_else(|| panic!("restart case {name} has no {key}"))
            };
            let lines = |key: &str| {
                let value = field(key);
                value
                    .as_array()
                    .unwrap_or_else(|| panic!("restart case {name} has no {key} array"))
                    .iter()
                    .map(|line| {
                        line.as_str()
                            .unwrap_or_else(|| panic!("restart case {name} has a non-string {key}"))
                            .to_string()
                    })
                    .collect()
            };
            let old_version = field("old_version");
            let new_version = field("new_version");
            let merged = field("merged");
            let old_lines = lines("old_lines");
            let new_lines = lines("new_lines");
            RestartCase {
                name,
                old_version,
                old_lines,
                new_version,
                new_lines,
                merged,
            }
        })
        .collect()
}

/// The keys of one INFO line, as the reference's `info_facts` splits them
/// (`basalt @ 0db0a4faa serve/engine/process.py` P109-115: the words after the
/// first, a key and its value at the first `=`) - only the KEY is read here; the
/// values are the golden's own.
fn line_keys(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .flat_map(|line| line.split_whitespace().skip(1))
        .map(|word| word.split('=').next().unwrap_or(word).to_string())
        .collect()
}

/// The restart window (`basalt @ 0db0a4faa serve/engine/process.py` P719, P322,
/// P748), in the reference's own states: the restart SAVES the old map
/// (`info = dict(self.info)`, P719) and `__init__` rebuilds a fresh one
/// (`self.info = {}`, P322) - until the READY merge the words are the NEW
/// process's alone (`engine_info()` answers `Unsupported` until its first INFO
/// word), and a FAILED start never reaches the merge (P748 is past the raise), so
/// the old words are lost with it. `restart_engine_survives` is the provenance
/// case: the old process's `engine=` word survives the merge, but the version is
/// the NEW process's seed, because the READY overwrite (P438-439) ran on the new
/// map before the merge. The final merge is the golden's `merged`, values and key
/// order.
#[test]
fn basalt_tm9_restart_window_goldens() {
    for case in restart_cases() {
        // The keys ONLY the old process carried: the new process's lines lack them.
        let new_keys = line_keys(&case.new_lines);
        let old_only: Vec<String> = line_keys(&case.old_lines)
            .into_iter()
            .filter(|key| key != "version" && !new_keys.contains(key))
            .collect();

        // BEFORE READY (the restart window): P322 rebuilt the map - the old words are
        // saved apart (P719), not shown: `engine_info()` answers `Unsupported` until
        // the new process's first INFO word. (Round 2 asserted the opposite - the old
        // map under the new seed - which is not Python's window state.)
        let mut words = InfoWords::new();
        words.set_version(case.old_version.clone());
        for line in &case.old_lines {
            words.update_line(line);
        }
        words.engine_override();
        words.reset(case.new_version.clone());
        assert!(
            words.snapshot().is_none(),
            "restart case {}: the old words are not the answer before READY: the save is held apart, the new process has no INFO word yet",
            case.name
        );

        // Mid-window: the new process's words arrive (P394) and the READY overwrite
        // (P438-439) runs on THEM. Still pre-merge: the map is the new process's
        // alone - its keys, in its lines' order - and the old-only keys are absent.
        for line in &case.new_lines {
            words.update_line(line);
        }
        words.engine_override();
        let mut want_keys = vec!["version".to_string()];
        for key in &new_keys {
            if !want_keys.contains(key) {
                want_keys.push(key.clone());
            }
        }
        let got_keys: Vec<String> = words.map().keys().cloned().collect();
        assert_eq!(
            got_keys, want_keys,
            "restart case {}: the pre-READY map is the new process's alone",
            case.name
        );
        for key in &old_only {
            assert!(
                words.map().get(key.as_str()).is_none(),
                "restart case {}: the pre-READY map is the new process's alone: {} leaked",
                case.name,
                key
            );
        }

        // AFTER A FAILED START: the save is dropped (P748 is past the raise) - the old
        // words are lost, and even a stray merge cannot bring them back.
        let mut failed = InfoWords::new();
        failed.set_version(case.old_version.clone());
        for line in &case.old_lines {
            failed.update_line(line);
        }
        failed.engine_override();
        failed.reset(case.new_version.clone());
        for line in &case.new_lines {
            failed.update_line(line);
        }
        failed.engine_override();
        failed.drop_saved();
        failed.merge_saved();
        for key in &old_only {
            assert!(
                failed.map().get(key.as_str()).is_none(),
                "restart case {}: a failed start loses the old words: {} survived",
                case.name,
                key
            );
        }

        // AFTER READY: the merge (P748) - the saved old map under the new words: the
        // golden's `merged`, values and key order.
        words.merge_saved();
        let map = words.map();
        let merged = serde_json::Value::Object(map.clone());
        assert_eq!(
            merged, case.merged,
            "restart case {}: the map is the reference's P748 merge",
            case.name
        );
        let got: Vec<&str> = map.keys().map(String::as_str).collect();
        let want: Vec<&str> = case
            .merged
            .as_object()
            .unwrap_or_else(|| panic!("restart case {}: the golden's merged is an object", case.name))
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            got, want,
            "restart case {}: the merged map keeps the reference's key order",
            case.name
        );
    }
}

/// The INFO line AFTER READY reaches `engine_info()` (P523-526 through the side
/// task's `feed_words`): the stub prints `INFO late=1` when the first GEN
/// arrives - after READY - and the word shows up, where the start-up map did not
/// have it. This guards the side task's wiring (`session_run_side.rs` 25): the
/// queue no core reads is read into the backend's words.
#[tokio::test]
async fn basalt_tm9_info_after_ready_shows_up() {
    let served = Served::fake("late_info", stub_bin("late_info_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    let mut info = bounded!(served.backend.engine_info()).unwrap_or_else(|err| panic!("the start-up words: {err:?}"));
    assert!(info.get("late").is_none(), "the word is not a start-up one: {info:?}");
    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let first = bounded!(first_event(&mut stream));
    assert!(matches!(first, Some(GenEvent::Delta(_))), "the engine is decoding");
    // The word rides the side task's queue: polled to its ARRIVAL - the bound
    // only ever fails the test, a timeout never makes the read succeed.
    let started = std::time::Instant::now();
    while info.get("late").is_none() {
        assert!(
            started.elapsed() < WAIT,
            "the post-READY INFO line never reached engine_info()"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
        info = bounded!(served.backend.engine_info()).unwrap_or_else(|err| panic!("the words: {err:?}"));
    }
    assert_eq!(
        info.get("late"),
        Some(&serde_json::Value::Number(1.into())),
        "the post-READY word shows up, parsed by the same int rule"
    );
    let _finish = finish_of(&mut stream).await;
    served.unload().await;
}

/// The backstop under the generation guard: an ending that lands after the
/// respawn's reset zeroed the counters - the window a check-then-decrement
/// cannot close - clamps the live count at 0 instead of wrapping it to ~4.29e9.
#[test]
fn basalt_tm9_request_ended_clamps_at_zero() {
    let metrics = MetricsAgg::new();
    metrics.request_ended();
    assert_eq!(
        metrics.snapshot().requests_processing,
        0,
        "the late ending clamps at zero, it does not wrap"
    );
}

/// The stale-process guard on the counters (Python's `if self.proc is proc`,
/// `serve/engine/process.py` 525) and the wrap it prevents: a request the OLD
/// generation took ends AFTER a respawn reset the counters - its ending adds
/// nothing to the new process's figures and its decrement does not wrap the
/// fresh count to ~4.29e9.
///
/// The old task is held past the respawn deterministically: the stub's
/// grandchild inherits stdout and outlives the main process, so the death is
/// reported (the owner's reap) while the stdout pipe stays open - no EOF, no
/// task exit - and the grandchild is killed only once generation 2 has reset.
/// The stream's `Error` terminal orders the counter read: `end_core` notes the
/// figures BEFORE it writes the terminal, so seeing the terminal means the
/// ending already ran.
#[tokio::test]
async fn basalt_tm9_late_ending_after_respawn_adds_nothing() {
    let dir = scratch("late_ending");
    let kid_dir = dir.join("kids");
    std::fs::create_dir_all(&kid_dir).unwrap_or_else(|err| panic!("the kid dir creates: {err}"));
    let opts = options(&dir);
    let log = dir.join("engine.log");
    let (backend, inbox) = BasaltBackend::new(stub_bin("stale_engine.sh"), dir, "engine", None, opts);
    let served = Served {
        backend: ServedBasalt::new(backend, inbox, REPLICA, plain_sinks()),
        words: Vec::new(),
        log,
    };

    // Generation 1: the stub's grandchild holds its stdout open past the main's death.
    let spec1 = LaunchSpec::new("A", "/packs/A.basalt")
        .with_engine_words(vec!["--kid-dir".to_string(), kid_dir.display().to_string()]);
    let (tx1, seen1) = std::sync::mpsc::channel::<Spawned>();
    let report1: SpawnReport = Box::new(move |spawned| {
        let _ = tx1.send(spawned);
    });
    let _ready1 = bounded!(served.backend.start(&spec1, Generation(1), report1))
        .unwrap_or_else(|err| panic!("generation 1 reaches READY: {err:?}"));
    let spawned1 = seen1
        .try_recv()
        .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"));
    let main_pid = spawned1.pids[0];
    let _guard1 = KillGuard::new(main_pid);

    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let first = bounded!(first_event(&mut stream));
    assert!(matches!(first, Some(GenEvent::Delta(_))), "the request is mid-decode");
    let metrics = wait_processing(&served, 1).await;
    assert_eq!(metrics.requests_processing, 1, "the request runs");

    // Kill the main process: the owner reaps it and reports the death, while the
    // grandchild keeps the stdout pipe open - the old task lives on.
    let _ = Command::new("kill").args(["-9", &main_pid.to_string()]).status();

    // Generation 2: its start claims the Exited state and its `reset_for_spawn`
    // zeroes the counters under the old task's feet. Polled to its Ok - the
    // death report races the kill, and the bound only fails the test.
    let spec2 = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx2, seen2) = std::sync::mpsc::channel::<Spawned>();
    let started = std::time::Instant::now();
    let _ready2 = loop {
        let report2: SpawnReport = {
            let tx2 = tx2.clone();
            Box::new(move |spawned| {
                let _ = tx2.send(spawned);
            })
        };
        match bounded!(served.backend.start(&spec2, Generation(2), report2)) {
            Ok(ready) => break ready,
            Err(EngineError::Start(_)) => {
                assert!(started.elapsed() < WAIT, "generation 1's death was never reported");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Err(other) => panic!("generation 2 failed to start: {other:?}"),
        }
    };
    let spawned2 = seen2
        .try_recv()
        .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"));
    let _guard2 = KillGuard::new(spawned2.pids[0]);

    // The counters were reset under the live request: now let the old task see
    // its engine's EOF - the grandchild dies - and its ending lands.
    let kid_file = kid_dir.join(format!("kid-{main_pid}.pid"));
    let kid_pid: u32 = std::fs::read_to_string(&kid_file)
        .unwrap_or_else(|err| panic!("the stub recorded its grandchild's pid: {err}"))
        .trim()
        .parse()
        .unwrap_or_else(|err| panic!("the kid pid is a number: {err}"));
    let _ = Command::new("kill").args(["-9", &kid_pid.to_string()]).status();

    // The ending: the not-sent death is the terminal `end_core` writes AFTER
    // noting the figures, so its arrival orders the counter read below.
    let terminal = bounded!(stream.next());
    assert!(
        matches!(terminal, Some(GenEvent::Error(_))),
        "the old request ended with the not-sent death: {terminal:?}"
    );
    let metrics = bounded!(served.backend.metrics()).unwrap_or_else(|err| panic!("the metrics answer: {err}"));
    assert_eq!(
        metrics.requests_processing, 0,
        "the late ending did not wrap the fresh count (it reads {})",
        metrics.requests_processing
    );
    assert_eq!(
        metrics.prompt_tokens_total, 0,
        "the late ending added nothing to the new process's prompt figure"
    );
    assert_eq!(
        metrics.generated_tokens_total, 0,
        "the late ending added nothing to the new process's generated figure"
    );
    served.unload().await;
}

/// The stale-process guard on the words (Python's `if self.proc is proc`,
/// `serve/engine/process.py` 525): the side task of an OLD generation must not
/// merge its lines into the cell a respawn has taken over - and the CURRENT
/// generation's lines must still merge, so the guard skips the stale, never the
/// live. The feeders end when their channels close, so joining them orders the
/// assertions - no timeout makes a read here.
#[tokio::test]
async fn basalt_tm9_feed_words_skips_the_stale_generation() {
    let tm9 = new_cell();
    // The respawn: the cell belongs to generation 2 from here on.
    tm9.reset_for_spawn("engine", 2).await;
    // The OLD generation's side task, its one stale line in flight.
    let (stale_tx, stale_rx) = tokio::sync::mpsc::unbounded_channel();
    let stale = tokio::spawn(feed_words(stale_rx, tm9.clone(), 1));
    stale_tx
        .send(RoutedLine {
            text: "INFO stale=1".to_string(),
            dest: Dest::Info(Vec::new()),
        })
        .unwrap_or_else(|err| panic!("the feeder is running: {err}"));
    drop(stale_tx);
    stale.await.unwrap_or_else(|err| panic!("the feeder ends: {err}"));
    // The CURRENT generation's side task: its line merges.
    let (live_tx, live_rx) = tokio::sync::mpsc::unbounded_channel();
    let live = tokio::spawn(feed_words(live_rx, tm9.clone(), 2));
    live_tx
        .send(RoutedLine {
            text: "INFO live=1".to_string(),
            dest: Dest::Info(Vec::new()),
        })
        .unwrap_or_else(|err| panic!("the feeder is running: {err}"));
    drop(live_tx);
    live.await.unwrap_or_else(|err| panic!("the feeder ends: {err}"));
    let map = tm9.info.borrow().map().clone();
    assert!(
        map.get("stale").is_none(),
        "the old generation's line did not land on the new process's map"
    );
    assert_eq!(
        map.get("live"),
        Some(&serde_json::Value::Number(1.into())),
        "the current generation's line still merges"
    );
}

/// The multi-pass ending's prompt figure reads the FIRST pass's `reused` (the
/// restart note's item 7; `basalt @ 0db0a4faa serve/service.py` 2138-2140,
/// 2291-2292): the reference books the first pass's `reused` - clamped by the
/// prompt's length - as `reused0`, and the `finally` REPLACES the last DONE's
/// `reused` with it before `prompt_tokens_seen` and the totals. A two-pass
/// request whose last DONE reports a DIFFERENT `reused` must answer Python's
/// figure for the same script: the `ending_multipass_reused0` golden -
/// min(10, 2 + 4) - 2 = 4, not the last pass's min(10, 7 + 4) - 7 = 3.
#[tokio::test]
async fn basalt_tm9_multipass_ending_reads_the_first_pass_reused() {
    let served = Served::fake(
        "multipass_reused",
        stub_bin("twopass_reused_engine.sh"),
        Vec::new(),
        move_sinks(),
    );
    let _guard = served.start(1).await;
    let mut stream = served.generate((1..=10).collect(), 2, 1).await;
    let finish = finish_of(&mut stream).await;
    assert_eq!(
        finish,
        FinishReason::Cancel,
        "the last pass's DONE cancel ends the reply"
    );
    let golden = ending("ending_multipass_reused0");
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "the ending read the first pass's reused0: min(10, 2 + 4) - 2 = 4"
    );
    assert_eq!(metrics.requests_processing, 0, "the request is no longer running");
    served.unload().await;
}

/// The queued request of a dead engine adds NO figures (TM9 item 3, as corrected): the
/// not-sent figures belong ONLY where Python had already set `busy`
/// (`basalt @ 0db0a4faa serve/service.py` 1852) AND passed `ensure_loaded` (1868-1884). B
/// queued behind A on the solo control line when the engine died, but Python's fifo waiter
/// (1826) had not set `busy` for it yet - its `finally` (2282-2309) has nothing to add.
/// `rust_differs`: Python serves such a request after a restart (`ensure_loaded` restarts
/// the dead engine inline); this port ends the task and refuses the queued request with the
/// not-sent `Died` instead. A - the request in flight - still ends through its death, adding
/// its own figures (the whole prompt over an empty `last`, its one written token).
#[tokio::test]
async fn basalt_tm9_queued_request_of_a_dead_engine_adds_no_figures() {
    let served = Served::fake("notsent", stub_bin("notsent_engine.sh"), Vec::new(), plain_sinks());
    let _guard = served.start(1).await;
    // A: the request in flight - one token, then the engine dies 0.6 s later.
    let mut a = served.generate(vec![97, 98, 99], 5, 1).await;
    let first = bounded!(first_event(&mut a));
    assert!(
        matches!(first, Some(GenEvent::Delta(_))),
        "A decoded its token: {first:?}"
    );
    // B: queued behind A (the solo line is A's) - the engine dies while B waits.
    let mut b = served.generate(vec![113], 300, 1).await;
    // A's death terminal: A's core saw the EOF and ended, its figures already in.
    let a_end = bounded!(a.next());
    assert!(
        matches!(a_end, Some(GenEvent::Error(_))),
        "A ended with the engine's death: {a_end:?}"
    );
    // B's terminal: the not-sent Died of end_queued - but NO figures land for it.
    let b_end = bounded!(b.next());
    assert!(matches!(b_end, Some(GenEvent::Error(_))), "B was never sent: {b_end:?}");
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prompt_tokens_total, 3,
        "A's prompt (3, the death ending) alone: B was still at Python's fifo waiter (service.py 1826), before busy (1852), so its ending adds nothing"
    );
    assert_eq!(
        metrics.generated_tokens_total, 1,
        "A wrote its one token; B wrote nothing (service.py 2306's n)"
    );
    assert_eq!(metrics.requests_processing, 0, "nothing runs after the engine died");
    served.unload().await;
}

/// TM9 round 6 (LOW L9): a DONE whose `reused` is ABOVE the prompt the request offered -
/// `over_reuse_engine.sh` answers a 3-id prompt with `reused=50` (and a `prompt_tokens`
/// field of 60). The ending caps the hits at the prompt it saw (`session_run_live.rs`'s
/// `reused.min(seen)`, and the read is `seen.saturating_sub(reused)`), and that cap is what
/// keeps the two sides answering the same question: Python books the first run's `reused`
/// clamped by the REQUEST's `len(ids)` (`basalt @ 0db0a4faa serve/service.py` 2138-2140) and
/// replaces the last DONE's `reused` with it (2291-2292), so its totals gain
/// `prompt += seen = 3` and `reused += 3` (2304-2305) - `ending_over_reuse_capped` is the
/// reference's own figures for this very DONE line.
///
/// `rust_differs` (the reason the cap is there): Rust's `reused0` clamps by the FIRST DONE's
/// own `prompt_tokens` (`session_run_live.rs`'s `PassTally::note`), which this engine lies
/// about, so Rust's raw hits figure would be the DONE's 50 while Python's is 3. Capped, the
/// counters reconstruct the reference's numbers exactly: hits == `seen` == the golden's
/// `reused`, read == 0 == the golden's `prompt_read`, and read + hits == the golden's
/// `prompt` - the reconstruction rule `Metrics` documents (`read + hits = prompt_tokens_seen`,
/// `serve/service.py` 1280, 2304-2305). Uncapped, the counter would report 50 hits the
/// request never had and 0 + 50 against the reference's prompt total of 3.
#[tokio::test]
async fn basalt_tm9_hits_are_capped_at_the_prompt_seen() {
    let served = Served::fake(
        "over_reuse",
        stub_bin("over_reuse_engine.sh"),
        Vec::new(),
        plain_sinks(),
    );
    let _guard = served.start(1).await;
    let mut stream = served.generate(vec![97, 98, 99], 5, 1).await;
    let finish = finish_of(&mut stream).await;
    assert_eq!(
        finish,
        FinishReason::Stop,
        "the over-reuse DONE ends the reply with its own `stop`"
    );
    let golden = ending("ending_over_reuse_capped");
    let metrics = settled_metrics(&served).await;
    assert_eq!(
        metrics.prefix_cache_hit_tokens_total,
        Some(golden.reused),
        "hits == seen: the DONE's raw 50 reused is capped at the reference's booked figure (the prompt it saw)"
    );
    assert_eq!(
        metrics.prompt_tokens_total, golden.prompt_read,
        "read == 0: the read is `seen` minus the RAW reused, and it never goes below 0"
    );
    assert_eq!(
        metrics
            .prompt_tokens_total
            .saturating_add(metrics.prefix_cache_hit_tokens_total.unwrap_or(0)),
        golden.prompt,
        "read + hits reconstructs Python's prompt total (the rule `Metrics` documents)"
    );
    assert_eq!(
        metrics.generated_tokens_total, golden.written,
        "the one token the stub delivered (service.py 2306's n)"
    );
    assert_eq!(metrics.requests_processing, 0, "the request is no longer running");
    served.unload().await;
}

/// A Basalt stream's first event after the request's own `Counted`: TG1b-2's adapter counts a
/// prompt before its first Delta (`basalt @ 0db0a4faa serve/service.py` 1630, `tokens_known`), and
/// these tests are about what comes after it.
async fn first_event(stream: &mut flowtilla_engine::generate::GenStream) -> Option<GenEvent> {
    match stream.next().await {
        Some(GenEvent::Counted { .. }) => stream.next().await,
        other => other,
    }
}
