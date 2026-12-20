//! EU2 step B: the engine-reply counters of one `BasaltBackend`, read off its `EngineView`
//! (`not_understood`). A reply the wire reader recognised by its word but could not read counts as
//! `malformed` - once per failed request, and the request still fails as it did before; an unparsed
//! line whose first word looks like a protocol word counts as `unknown_word`, once per line. The
//! 2026-12-19 engine sent a `PMATCH 7 3:4:turn ...` form this router could not read and nothing
//! showed it until requests failed: these are the figures that show it on the first one.
//!
//! The stubs are runtime-written scripts (the `basalt_la4` stubs carry no malformed reply), one
//! answering a prompt with a `PMATCH` pair the wire refuses and one printing protocol-shaped lines
//! after READY. Every await sits under [`tokio::time::timeout`] and every child carries a
//! [`KillGuard`].

#![allow(clippy::disallowed_types, clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, EngineView, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::{Lines, LinesInbox};
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::generate::{GenEvent, GenRequest, Lease, Prompt};
use flowtilla_engine::process::tree;

#[path = "basalt_la4/write_stub.rs"]
mod write_stub;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_eu2b_not_understood")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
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

fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
}

/// The stub of the malformed reply: two slots under `READY`, a `PROMPT`/`PROMPTI` held as the fake
/// holds one, and a `PMATCH` answered with a pair the wire refuses (`x` is no `int:int`), so the
/// reader reads the line as a `PMATCH` whose pairs are malformed - the shape of 2026-12-19's
/// `PMATCH 7 3:4:turn ...`.
fn malformed_stub(dir: &Path) -> String {
    write_stub::write_stub(
        dir,
        "malformed_pmatch_engine.py",
        r"import sys
rd = sys.stdin.buffer
hseq = 0
print('INFO engine=stub batch_slots=2', flush=True)
print('READY 4096 stop', flush=True)
while True:
    raw = rd.readline()
    if not raw:
        break
    line = raw.decode().strip()
    if line == 'QUIT':
        break
    if line.startswith('PROMPT '):
        rd.read(int(line.split()[1]))
        hseq += 1
        print('PROMPT %d 1' % hseq, flush=True)
    elif line.startswith('PROMPTI'):
        f = line.split()
        ids = f[-1].split(',') if len(f) > 1 and f[-1] != 'img' else []
        hseq += 1
        print('PROMPT %d %d' % (hseq, len(ids)), flush=True)
    elif line.startswith('PMATCH '):
        print('PMATCH %s x' % line.split()[1], flush=True)
",
    )
}

/// The stub of a malformed batch reply: a held prompt answered, a `PMATCH`
/// answered validly, and a `BGEN` answered with `BDONE 0 x` - a known word
/// whose fields the wire refuses.
fn bad_bdone_stub(dir: &Path) -> String {
    write_stub::write_stub(
        dir,
        "bad_bdone_engine.py",
        r"import sys
rd = sys.stdin.buffer
hseq = 0
print('INFO engine=stub batch_slots=2', flush=True)
print('READY 4096 stop', flush=True)
while True:
    raw = rd.readline()
    if not raw:
        break
    line = raw.decode().strip()
    if line == 'QUIT':
        break
    if line.startswith('PROMPT '):
        rd.read(int(line.split()[1]))
        hseq += 1
        print('PROMPT %d 1' % hseq, flush=True)
    elif line.startswith('PROMPTI'):
        f = line.split()
        ids = f[-1].split(',') if len(f) > 1 and f[-1] != 'img' else []
        hseq += 1
        print('PROMPT %d %d' % (hseq, len(ids)), flush=True)
    elif line.startswith('PMATCH '):
        print('PMATCH %s 0:0' % line.split()[1], flush=True)
    elif line.startswith('BGEN ') or line.startswith('SGEN ') or line.startswith('GEN '):
        print('BDONE 0 x', flush=True)
",
    )
}

/// A global `tracing` capture for this file's warn check: the pump runs on
/// its own thread, so a thread-local `with_default` cannot see it. One
/// process per test under nextest, so a single global default is safe.
static CAPTURED: std::sync::OnceLock<std::sync::Arc<std::sync::Mutex<Vec<String>>>> = std::sync::OnceLock::new();

struct CaptureVisitor<'a> {
    fields: &'a mut Vec<String>,
}

impl tracing::field::Visit for CaptureVisitor<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields.push(format!("{}={value:?}", field.name()));
    }
}

struct CaptureSubscriber;

impl tracing::Subscriber for CaptureSubscriber {
    fn enabled(&self, _meta: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _span: &tracing::span::Id, _fields: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = Vec::new();
        event.record(&mut CaptureVisitor { fields: &mut fields });
        if let Some(captured) = CAPTURED.get() {
            captured.lock().expect("the capture lock is free").push(format!(
                "{} {:?} {:?}",
                event.metadata().level(),
                event.metadata().target(),
                fields
            ));
        }
    }
    fn enter(&self, _span: &tracing::span::Id) {}
    fn exit(&self, _span: &tracing::span::Id) {}
}

fn install_capture() -> std::sync::Arc<std::sync::Mutex<Vec<String>>> {
    let captured = CAPTURED
        .get_or_init(|| std::sync::Arc::new(std::sync::Mutex::new(Vec::new())))
        .clone();
    let _ = tracing::subscriber::set_global_default(CaptureSubscriber);
    captured
}

/// The stub of the unknown word: two slots, then two extra lines after READY - one whose first word
/// is a protocol word this router does not know (`ENCM`), one that is ordinary engine chatter
/// (`Loading model x`).
fn word_stub(dir: &Path) -> String {
    write_stub::write_stub(
        dir,
        "unknown_word_engine.py",
        r"import sys
print('INFO engine=stub batch_slots=2', flush=True)
print('READY 4096 stop', flush=True)
print('ENCM 3 ok', flush=True)
print('Loading model x', flush=True)
for raw in sys.stdin.buffer:
    if raw.strip() == b'QUIT':
        break
",
    )
}

/// A stub printing one extra line after READY, then reading stdin for QUIT.
fn extra_line_stub(dir: &Path, name: &str, extra: &str) -> String {
    write_stub::write_stub(
        dir,
        name,
        &format!(
            "import sys\nprint('INFO engine=stub batch_slots=2', flush=True)\nprint('READY 4096 stop', flush=True)\nprint('{extra}', flush=True)\nfor raw in sys.stdin.buffer:\n    if raw.strip() == b'QUIT':\n        break\n"
        ),
    )
}

/// A stub printing an unknown word before a good INFO and READY.
fn pre_ready_stub(dir: &Path) -> String {
    write_stub::write_stub(
        dir,
        "pre_ready_unknown_engine.py",
        r"import sys
print('ENCM 3 ok', flush=True)
print('INFO engine=stub batch_slots=2', flush=True)
print('READY 4096 stop', flush=True)
for raw in sys.stdin.buffer:
    if raw.strip() == b'QUIT':
        break
",
    )
}

/// A stub printing only a good INFO and READY, then reading stdin for QUIT.
fn good_ready_stub(dir: &Path) -> String {
    write_stub::write_stub(
        dir,
        "good_ready_engine.py",
        r"import sys
print('INFO engine=stub batch_slots=2', flush=True)
print('READY 4096 stop', flush=True)
for raw in sys.stdin.buffer:
    if raw.strip() == b'QUIT':
        break
",
    )
}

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

/// One running stub with its session task attached, its pid guard and its inbox.
async fn start_one(dir: &Path, bin: String, generation: u64) -> (BasaltBackend, LinesInbox, KillGuard) {
    let (backend, inbox) = BasaltBackend::new(bin, dir.to_path_buf(), "eu2b", None, options(dir));
    let backend = backend.with_bounds(bounds());
    let guard = attach(dir, &backend, &inbox, generation).await;
    (backend, inbox, guard)
}

/// Start one generation on `backend` and attach its task; the respawn half of the restart test.
async fn attach(dir: &Path, backend: &BasaltBackend, inbox: &LinesInbox, generation: u64) -> KillGuard {
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let ready = match bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(generation), report))
    {
        Ok(ready) => ready,
        Err(e) => panic!(
            "{}",
            write_stub::start_failure(&e, &backend.state(), &dir.join("engine.log"))
        ),
    };
    let spawned = seen.try_recv().expect("on_spawn ran before start returned");
    let guard = KillGuard::new(spawned.pids[0]);
    let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
    let sinks: SinkMaker = Arc::new(|_, _| Box::new(ByteSink::new()));
    backend
        .spawn_session(lines, &ready, REPLICA, sinks)
        .expect("the task attaches to the running process");
    guard
}

/// One ids-prompt request over the running generation, drained to its terminal.
async fn ask(backend: &BasaltBackend, generation: u64) -> GenEvent {
    let mut stream = bounded!(backend.generate(
        Lease {
            replica: REPLICA,
            generation
        },
        GenRequest::new(Prompt::Tokens(vec![65, 66, 67]), 3)
    ))
    .expect("a lease of the running generation is taken");
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Error(error)) => return GenEvent::Error(error),
            Some(GenEvent::Done { .. }) => panic!("the malformed PMATCH must not end as a Done"),
            Some(GenEvent::Counted { .. } | GenEvent::Delta(_)) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// Waits until the backend's view answers `want`, bounded 10 s.
async fn wait_view(backend: &BasaltBackend, want: (u64, u64)) -> EngineView {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let view = bounded!(backend.engine_view()).expect("the backend answers its own view");
        let got = (view.not_understood.malformed, view.not_understood.unknown_word);
        if got == want {
            return view;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the view never reached {want:?}, it holds {got:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// EU2 step B: a malformed `PMATCH` reply still fails the request as it did, and the backend's view
/// shows one `malformed` for it - two such requests, two.
#[tokio::test]
async fn not_understood_a_malformed_pmatch_counts_one_per_request() {
    let dir = scratch("malformed");
    let (backend, _inbox, _guard) = start_one(&dir, malformed_stub(&dir), 1).await;
    assert_eq!(backend.not_understood().malformed, 0, "nothing has been asked yet");

    let error = ask(&backend, 1).await;
    let text = format!("{error:?}");
    assert!(
        text.contains("not understood"),
        "the request fails as it did before, with the engine's words: {text}"
    );
    let view = wait_view(&backend, (1, 0)).await;
    assert_eq!(view.not_understood.malformed, 1, "one malformed for one failed request");
    assert_eq!(view.not_understood.unknown_word, 0, "a PMATCH line is a protocol word");

    ask(&backend, 1).await;
    let view = wait_view(&backend, (2, 0)).await;
    assert_eq!(view.not_understood.malformed, 2, "two failed requests, two malformed");
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// EU2 fix 1 item 1: a malformed `BDONE` answering a request is counted once
/// in the pump (not once per request in the session path) and warned about
/// with the full line. The request itself is left in flight - the malformed
/// line reads as silence downstream - so the test polls the counter and
/// drops the stream; the `KillGuard` ends the stub.
#[tokio::test]
async fn not_understood_a_malformed_bdone_counts_once_in_the_pump() {
    let captured = install_capture();
    let dir = scratch("bad_bdone");
    let (backend, _inbox, _guard) = start_one(&dir, bad_bdone_stub(&dir), 1).await;
    assert_eq!(backend.not_understood().malformed, 0, "nothing has been asked yet");
    let stream = bounded!(backend.generate(
        Lease {
            replica: REPLICA,
            generation: 1,
        },
        GenRequest::new(Prompt::Tokens(vec![65, 66, 67]), 3),
    ))
    .expect("a lease of the running generation is taken");
    // The stream stays open while the counter is polled: the request is in
    // flight, and dropping it here would end it before the BDONE is read.
    wait_view(&backend, (1, 0)).await;
    drop(stream);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        backend.not_understood().malformed,
        1,
        "exactly one malformed for the one bad BDONE"
    );
    assert_eq!(backend.not_understood().unknown_word, 0, "BDONE is a known word");
    let warns = captured.lock().expect("the capture lock is free");
    assert!(
        warns.iter().any(|w| w.contains("BDONE 0 x")),
        "the warn names the full line: {warns:?}"
    );
}

/// EU2 step B: a line whose first word looks like a protocol word counts once; ordinary engine
/// chatter beside it does not. The lines still reach the engine log as they did.
#[tokio::test]
async fn not_understood_an_unknown_word_line_counts_one() {
    let dir = scratch("word");
    let (backend, _inbox, _guard) = start_one(&dir, word_stub(&dir), 1).await;
    let view = wait_view(&backend, (0, 1)).await;
    assert_eq!(view.not_understood.unknown_word, 1, "only ENCM is a protocol word");
    assert_eq!(view.not_understood.malformed, 0, "no reply was malformed");
    // The counter lands in the pump before the owner thread flushes the
    // line to the log, so wait for the flush rather than reading at once.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let mut log = String::new();
    while !(log.contains("ENCM 3 ok") && log.contains("Loading model x")) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the lines reached the engine log: {log:?}"
        );
        log = std::fs::read_to_string(dir.join("eu2b.log")).unwrap_or_default();
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// EU2 step B: the counters belong to the model, not to one engine process - a respawn keeps them,
/// so a promoted engine that keeps failing shows a rising number.
#[tokio::test]
async fn not_understood_the_count_survives_a_restart() {
    let dir = scratch("restart");
    let (backend, inbox, _guard1) = start_one(&dir, malformed_stub(&dir), 1).await;
    ask(&backend, 1).await;
    wait_view(&backend, (1, 0)).await;
    bounded!(backend.unload()).expect("QUIT ends the first stub");
    bounded!(backend.exited());

    let _guard2 = attach(&dir, &backend, &inbox, 2).await;
    assert_eq!(
        backend.not_understood().malformed,
        1,
        "the respawn keeps the count of the engine before it"
    );
    ask(&backend, 2).await;
    let view = wait_view(&backend, (2, 0)).await;
    assert_eq!(
        view.not_understood.malformed, 2,
        "and the new engine's reply adds to it"
    );
    bounded!(backend.unload()).expect("QUIT ends the second stub");
}

/// EU2 fix 2 (H1): a malformed PMATCH with no request waiting still counts,
/// once, in the pump - idle lines are not dropped.
#[tokio::test]
async fn not_understood_idle_malformed_pmatch_counts() {
    let dir = scratch("idle_pmatch");
    let (backend, _inbox, _guard) = start_one(
        &dir,
        extra_line_stub(&dir, "idle_pmatch_engine.py", "PMATCH 1 3:4:turnX"),
        1,
    )
    .await;
    let view = wait_view(&backend, (1, 0)).await;
    assert_eq!(view.not_understood.malformed, 1);
    assert_eq!(view.not_understood.unknown_word, 0);
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// EU2 fix 2 (M1): a bare known word moves exactly one counter - malformed,
/// not `unknown_word` as well.
#[tokio::test]
async fn not_understood_bare_info_counts_malformed_only() {
    let dir = scratch("bare_info");
    let (backend, _inbox, _guard) = start_one(&dir, extra_line_stub(&dir, "bare_info_engine.py", "INFO"), 1).await;
    let view = wait_view(&backend, (1, 0)).await;
    assert_eq!(view.not_understood.malformed, 1);
    assert_eq!(view.not_understood.unknown_word, 0);
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// EU2 fix 2 (M2): a no-space prefix of a known word is an unknown word,
/// not silently nothing.
#[tokio::test]
async fn not_understood_done_extra_counts_unknown_word() {
    let dir = scratch("done_extra");
    let (backend, _inbox, _guard) =
        start_one(&dir, extra_line_stub(&dir, "done_extra_engine.py", "DONE_EXTRA 1"), 1).await;
    let view = wait_view(&backend, (0, 1)).await;
    assert_eq!(view.not_understood.unknown_word, 1);
    assert_eq!(view.not_understood.malformed, 0);
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// EU2 fix 2 (M3): a line before READY is counted by the handshake, and
/// warned about, before the start returns.
#[tokio::test]
async fn not_understood_pre_ready_unknown_word_counts() {
    let captured = install_capture();
    let dir = scratch("pre_ready");
    let (backend, _inbox, _guard) = start_one(&dir, pre_ready_stub(&dir), 1).await;
    let view = wait_view(&backend, (0, 1)).await;
    assert_eq!(view.not_understood.unknown_word, 1);
    assert_eq!(view.not_understood.malformed, 0);
    let saw_warn = {
        let warns = captured.lock().expect("the capture lock is free");
        warns
            .iter()
            .any(|w| w.contains("ENCM 3 ok") && w.contains("engine reply word not understood"))
    };
    assert!(saw_warn, "the pre-READY warn names the line");
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// EU2 fix 2 (M3): lines the handshake understands count nothing.
#[tokio::test]
async fn not_understood_pre_ready_good_lines_count_nothing() {
    let dir = scratch("pre_ready_good");
    let (backend, _inbox, _guard) = start_one(&dir, good_ready_stub(&dir), 1).await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(backend.not_understood().malformed, 0);
    assert_eq!(backend.not_understood().unknown_word, 0);
    bounded!(backend.unload()).expect("QUIT ends the stub");
}
