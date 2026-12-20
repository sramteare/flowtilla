#![allow(clippy::disallowed_types, clippy::unwrap_used, clippy::expect_used)]

//! EU2 PR2: the wire profile picked at READY and the strictness it carries.
//! Stub engines (shell scripts, the `basalt_version_gate` shape) report
//! 0.7.2 / 0.10.0 / no version / 0.11.0 and the backend's `engine_view`
//! shows the picked profile; a `:turn` `PMATCH` counts malformed from a V07
//! engine and not from a V010 one, and the batch core ends a V07 request
//! with `NOT_UNDERSTOOD` on it. `ERR context_kv_room` is accepted on every
//! profile (the live 0.7.2 fork backports it).

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::err_kind::classify_err;
use flowtilla_engine::basalt::session::{
    BatchFacts, Core, End, EngineFacts, InfoFacts, Input, Now, Output, Prompt, SessionError, SessionSpec, SlotBoard,
};
use flowtilla_engine::basalt::wire::{EngineLine, PmatchEntry};
use flowtilla_engine::basalt::wire_profile::{ProtocolId, WireProfile};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

const WAIT: Duration = Duration::from_secs(30);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_wire_profile")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A stub printing `info` (when given), an extra line (when given), then
/// `READY 4096 stop`, serving stdin until killed.
fn stub(dir: &Path, name: &str, info: Option<&str>, extra: Option<&str>) -> String {
    let body = format!(
        r#"echo "$$" > "{pid}"
{info}
echo "READY 4096 stop"
{extra}
cat > /dev/null
"#,
        pid = dir.join("pid").display(),
        info = match info {
            Some(line) => format!("echo \"{line}\""),
            None => String::new(),
        },
        extra = match extra {
            Some(line) => format!("echo \"{line}\""),
            None => String::new(),
        },
    );
    let bin = dir.join(format!("{name}.sh"));
    let tmp = dir.join(format!("{name}.sh.tmp"));
    std::fs::write(&tmp, format!("#!/bin/sh\n{body}")).expect("writing the stub");
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).expect("chmod on the stub");
    std::fs::rename(&tmp, &bin).expect("renaming the stub into place");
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

fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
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

/// Start a stub engine and return the backend, with its pid guarded.
async fn start_stub(dir: &Path, name: &str, info: Option<&str>, extra: Option<&str>, allow: bool) -> BasaltBackend {
    let bin = stub(dir, name, info, extra);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.to_path_buf(), "engine", None, options(dir));
    let backend = backend.with_bounds(bounds()).with_allow_unverified_engine(allow);
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the stub engine starts: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let guard = KillGuard::new(spawned.pids[0]);
    // The backend's own drop ends the child; keep the guard from killing it
    // when this helper returns.
    std::mem::forget(guard);
    backend
}

async fn profile_of(backend: &BasaltBackend) -> WireProfile {
    bounded!(backend.engine_view())
        .expect("the backend answers its own view")
        .wire_profile
        .expect("a started engine carries a wire profile")
}

#[tokio::test]
async fn a_072_engine_picks_v07() {
    let dir = scratch("v07");
    let backend = start_stub(&dir, "gate", Some("INFO engine=0.7.2 batch_slots=2"), None, false).await;
    let profile = profile_of(&backend).await;
    assert_eq!(profile.protocol, ProtocolId::V07);
    assert_eq!(profile.version, Some((0, 7, 2)));
    assert!(!profile.pmatch_turn);
    assert!(!profile.fallback);
    assert!(!profile.unverified);
}

#[tokio::test]
async fn a_010_engine_picks_v010() {
    let dir = scratch("v010");
    let backend = start_stub(
        &dir,
        "gate",
        Some("INFO engine=0.10.0 batch_slots=2 media_cache=1"),
        None,
        false,
    )
    .await;
    let profile = profile_of(&backend).await;
    assert_eq!(profile.protocol, ProtocolId::V010);
    assert_eq!(profile.version, Some((0, 10, 0)));
    assert!(profile.pmatch_turn);
    assert!(profile.media_cache, "media_cache=1 reaches the profile");
    assert!(!profile.fallback);
}

#[tokio::test]
async fn no_version_falls_back_to_the_newest_with_a_warning() {
    let captured = install_capture();
    let dir = scratch("none");
    let backend = start_stub(&dir, "gate", Some("INFO batch_slots=1"), None, false).await;
    let profile = profile_of(&backend).await;
    assert_eq!(profile.protocol, ProtocolId::V010);
    assert_eq!(profile.version, None);
    assert!(profile.fallback);
    let warns = captured.lock().expect("the capture lock is free");
    assert!(
        warns
            .iter()
            .any(|w| w.contains("model") && w.contains("fell back") && w.contains('A')),
        "the fallback warning names the model and says it fell back: {warns:?}"
    );
}

#[tokio::test]
async fn a_newer_engine_with_the_override_is_unverified() {
    let dir = scratch("override");
    let backend = start_stub(&dir, "gate", Some("INFO engine=0.11.0 batch_slots=2"), None, true).await;
    let profile = profile_of(&backend).await;
    assert_eq!(profile.protocol, ProtocolId::V010);
    assert_eq!(profile.version, Some((0, 11, 0)));
    assert!(profile.unverified);
    assert!(!profile.fallback);
}

#[tokio::test]
async fn a_newer_engine_is_refused() {
    let dir = scratch("refused");
    let bin = stub(&dir, "gate", Some("INFO engine=0.11.0"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, _seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    match outcome {
        Err(EngineError::Start(text)) => assert!(
            text.contains("engine 0.11.0 is newer than 0.10.0") && text.contains("model A"),
            "the refusal names both versions and the model: {text}"
        ),
        other => panic!("a newer engine is refused: {other:?}"),
    }
}

/// Wait (bounded) until the backend's view reports `want` malformed.
async fn wait_malformed(backend: &BasaltBackend, want: u64) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let view = bounded!(backend.engine_view()).expect("the backend answers its own view");
        if view.not_understood.malformed == want {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "malformed never reached {want}, it holds {}",
            view.not_understood.malformed
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_turn_pmatch_counts_malformed_from_a_v07_engine() {
    let dir = scratch("turn-v07");
    let backend = start_stub(
        &dir,
        "gate",
        Some("INFO engine=0.7.2 batch_slots=2"),
        Some("PMATCH 1 3:4:turn"),
        false,
    )
    .await;
    wait_malformed(&backend, 1).await;
}

#[tokio::test]
async fn a_turn_pmatch_counts_nothing_from_a_v010_engine() {
    let dir = scratch("turn-v010");
    let backend = start_stub(
        &dir,
        "gate",
        Some("INFO engine=0.10.0 batch_slots=2"),
        Some("PMATCH 1 3:4:turn"),
        false,
    )
    .await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert_eq!(backend.not_understood().malformed, 0);
}

fn now(secs: f64) -> Now {
    Now(Duration::from_secs_f64(secs))
}

fn core_facts(pmatch_turn: bool) -> EngineFacts {
    EngineFacts {
        can_stop: true,
        silence_s: 300.0,
        info: InfoFacts {
            pmatch_turn,
            ..InfoFacts::default()
        },
        eos_ids: Vec::new(),
        max_context: 8192,
        known_ctx: 8192,
        batch: BatchFacts::default(),
        slot_context: None,
        generation: 0,
    }
}

/// Drive a request to the `PMATCH` reply and return its outputs.
fn meet_with(pmatch_turn: bool) -> (Vec<Output>, SlotBoard) {
    let spec = SessionSpec {
        prompt: Prompt::Ids(b"hello".iter().map(|&b| i64::from(b)).collect()),
        max_new: 1,
        keys: String::new(),
        embeddings: None,
        session: Some("A".to_string()),
        pin_session: false,
        last_slot: None,
    };
    let (mut core, _start) = BatchCore::start(&spec, &core_facts(pmatch_turn), now(1.0));
    let mut board = SlotBoard::new(2);
    board.busy = vec![false, true];
    board.held = vec![0, 3000];
    let mut out = Vec::new();
    core.step(
        now(2.0),
        Input::Prompt(EngineLine::PromptHandle { handle: 1, n: 5000 }),
        &mut board,
        &mut out,
    );
    core.step(
        now(2.0),
        Input::Ctl(EngineLine::Pmatch {
            handle: 1,
            entries: vec![Ok(PmatchEntry {
                matched: 100,
                held: 0,
                turn: true,
            })],
            raw: "PMATCH 1 100:0:turn".to_string(),
        }),
        &mut board,
        &mut out,
    );
    (out, board)
}

#[test]
fn a_turn_pmatch_ends_a_v07_request_not_understood() {
    let (out, _) = meet_with(false);
    assert!(
        out.iter().any(|o| matches!(
            o,
            Output::End(End::Error(SessionError::Engine { message, .. }))
                if message.contains("not understood") && message.contains("PMATCH 1 100:0:turn")
        )),
        "a :turn entry on a V07 profile ends the request NOT_UNDERSTOOD: {out:?}"
    );
}

#[test]
fn a_turn_pmatch_is_accepted_by_a_v010_core() {
    let (out, board) = meet_with(true);
    assert!(
        !out.iter().any(|o| matches!(o, Output::End(_))),
        "a :turn entry on a V010 profile does not end the request: {out:?}"
    );
    assert!(board.busy[0], "the meet claimed slot 0");
}

#[test]
fn context_kv_room_is_accepted_on_every_profile() {
    // The live 0.7.2 fork backports `ERR context_kv_room`, so it is not a
    // version fact: the classification is the same on V07 and V010.
    let err = "context_kv_room prompt=7: prompt (7 tokens) exceeds the context";
    let EngineLine::Err(parsed) = EngineLine::parse(&format!("ERR {err}")) else {
        panic!("the coded ERR parses");
    };
    assert_eq!(
        classify_err(&parsed, err, None),
        SessionError::Request {
            message: "request exceeds the context window: prompt (7 tokens) exceeds the context; requests are never truncated"
                .to_string(),
            raw: err.to_string(),
        },
        "context_kv_room is the KV-room 400 text, accepted on every profile"
    );
}

// --- tracing capture (the eu2b shape): one global default per process ---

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
