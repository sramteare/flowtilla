//! Phase 4: the external vision sidecar end to end on the REAL fake processes -
//! `tools/fakes/fake_vision.py` as the engine and `tools/fakes/fake_sidecar.py`
//! as the `basalt-vision` encoder - behind `BasaltBackend` with a `--vision`
//! sidecar mode (`cpu`). No prompt, no GPU.
//!
//! The sidecar is the engine's OTHER encoder half (Python's `Vision`,
//! `serve/engine/vision.py` 180-643): a separate process the media pipeline
//! encodes through when the launch's resolved vision kind is a sidecar
//! (`--vision cpu`/a card number, the `--vision-external` word). These tests
//! drive a parked media request through the read, the cache, the SIDECAR's
//! `ENC`/`ENCV` pipe, the prompt path and the `GENI` head, asserting the wire
//! (the sidecar's log carries the encode, the engine's never does), the crash
//! recovery (a dead encoder fails the request with the 400 "the vision encoder
//! stopped" and the next one restarts it), the encode refusal, the video path
//! and the unload lifecycle.
//!
//! As in `tests/basalt_mv1b_media.rs`, every await sits under [`bounded`] and
//! every started child carries a [`KillGuard`], so a failing assertion still
//! ends it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value};

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::generate::{ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, Lease, Prompt, Role};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;
use flowtilla_families::deepseek41::encoding::IMAGE_PLACEHOLDER;
use flowtilla_models::bpe::{bytes_to_unicode, Bpe};

#[path = "support/renderers.rs"]
mod renderers;

#[path = "support/dialects.rs"]
mod dialects;

/// The bound of every await: the slowest case waits out the fake's encode and
/// the pipeline's round trip.
const WAIT: Duration = Duration::from_secs(25);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The generation every lease of this file names (one start per test).
const GEN: u64 = 1;

/// A minimal 1x1 PNG, base64 as a data: URL: the passthrough magic
/// (`normalize.rs`) takes it undecoded, and a data: URL is always readable
/// under the default remote policy.
const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe";

/// A video source: the fake never reads it (the ENCV out is the fake's own
/// bytes), so any data: URL reads.
const VIDEO: &str = "data:video/mp4;base64,AAAA";

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// The scratch root of this file's tests under `logs/tmp/` (no `/tmp`; `logs/`
/// is git-ignored).
fn scratch_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/basalt_p4_sidecar")
}

/// The scratch dir of one test (without creating it): the crash test names the
/// statefile inside it before the harness creates the dir.
fn scratch_dir(name: &str) -> PathBuf {
    scratch_root().join(name)
}

/// A scratch dir of one test under `logs/tmp/`.
fn scratch(name: &str) -> PathBuf {
    let dir = scratch_dir(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The engine fake's launcher: a scratch-dir wrapper that runs
/// `tools/fakes/fake_vision.py` with the engine words after `--serve`.
fn engine_bin(dir: &Path) -> String {
    use std::os::unix::fs::PermissionsExt;
    let fake = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/fakes/fake_vision.py")
        .display()
        .to_string();
    let bin = dir.join("run_engine.sh");
    std::fs::write(&bin, format!("#!/bin/sh\nexec python3 \"{fake}\" \"$@\"\n"))
        .expect("the wrapper script writes into the scratch dir");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// The sidecar fake's launcher: the engine binary's sibling `basalt-vision.sh`
/// (the name [`sidecar_config`](flowtilla_engine::basalt::vision::sidecar::sidecar_config)
/// derives from `run_engine.sh`), a wrapper that runs `tools/fakes/fake_sidecar.py`
/// with the sidecar's own words (`"$@"`: `--model <pack> [--gpu]`) plus the
/// test's `--log` and `extra` arguments.
fn sidecar_bin(dir: &Path, extra: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let fake = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/fakes/fake_sidecar.py")
        .display()
        .to_string();
    let bin = dir.join("basalt-vision.sh");
    let log = dir.join("sidecar.log").display().to_string();
    let script = format!("#!/bin/sh\nexec python3 \"{fake}\" \"$@\" --log \"{log}\" {extra}\n");
    std::fs::write(&bin, script).expect("the sidecar wrapper writes into the scratch dir");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("the sidecar wrapper is executable");
    bin
}

fn options(dir: &Path, vision: Vision) -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        // Phase 4: the sidecar kind - the media path encodes through the
        // sidecar's own process (`tests/basalt_p4_sidecar.rs`'s harness runs
        // the fake beside the engine).
        vision,
        cache_dir: dir.join("cache"),
    }
}

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The test sink: the e2e tests read the stream's own events.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

fn spawn_report() -> (std::sync::mpsc::Sender<Spawned>, std::sync::mpsc::Receiver<Spawned>) {
    std::sync::mpsc::channel()
}

fn into_report(tx: std::sync::mpsc::Sender<Spawned>) -> SpawnReport {
    Box::new(move |spawned| {
        let _ = tx.send(spawned);
    })
}

/// The drop guard that ends the child when an assertion below fails.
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

// ------------------------------------------------------- the stand-in tokenizer

/// The vision specials in the stand-in tokenizer's order: each is ONE id of
/// the prompt's count, whatever its length in bytes - the fake engine's own
/// special shape, plus the `DeepSeek41` encoder's image placeholder as a fifth.
const VISION_SPECIALS: [&str; 5] = [
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
    IMAGE_PLACEHOLDER,
];

/// A byte-per-char stand-in tokenizer with the vision specials as type-3
/// literals (matched only with `parse_special`, as the pack's specials are):
/// the template's markers tokenize to one id each, a quoted marker in message
/// text (marked, then unmarked into a plain span) stays ordinary bytes.
fn vision_bpe() -> Bpe {
    let table = bytes_to_unicode();
    let mut vocab = Map::new();
    for (id, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), json!(id));
    }
    for (i, tag) in VISION_SPECIALS.iter().enumerate() {
        vocab.insert((*tag).to_string(), json!(256 + i));
    }
    let mut types = vec![0i64; 256];
    types.extend(std::iter::repeat_n(3, VISION_SPECIALS.len()));
    Bpe::from_parts(
        &Value::Object(vocab).to_string(),
        "a a",
        &Value::Array(types.iter().map(|t| json!(t)).collect::<Vec<_>>()).to_string(),
        "qwen4",
    )
    .expect("the vision stand-in vocabulary is well-formed")
}

fn vision_tok() -> &'static Bpe {
    Box::leak(Box::new(vision_bpe()))
}

/// The Qwen family's forced opening: `CALL_START` plus the named function's
/// opener.
fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{}\n<function={n}>\n", flowtilla_models::parse::CALL_START),
        _ => format!("{}\n", flowtilla_models::parse::CALL_START),
    }
}

/// A Qwen4-dialect render on the vision stand-in tokenizer: the media path's
/// template kind decides the dialect's media values.
fn qwen4_model() -> RenderModel {
    RenderModel {
        caps: Map::new(),
        renderer: Arc::new(renderers::Qwen4Renderer::new()),
        tok: vision_tok(),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: dialects::qwen4_effort_hook,
        minimal_off: true,
        literal_tags: Vec::new(),
    }
}

// ------------------------------------------------------------- request shapes

fn text(role: Role, body: &str) -> ChatMessage {
    ChatMessage::new(role, vec![ContentPart::Text(body.to_string())])
}

fn image(source: &str) -> ContentPart {
    ContentPart::Image {
        url: source.to_string(),
    }
}

fn video(source: &str) -> ContentPart {
    ContentPart::Video {
        url: source.to_string(),
        fps: None,
        max_frames: None,
    }
}

/// A message list carrying media: the gate a route has earned (`render_ok`)
/// and the cap the request asks for.
fn media_request(messages: Vec<ChatMessage>) -> GenRequest {
    let mut request = GenRequest::new(Prompt::Messages(messages), 64);
    request.render_ok = true;
    request
}

/// The stream's answer: the text, the finish and the usage.
struct Reply {
    text: String,
    finish: FinishReason,
    prompt_tokens: u32,
}

async fn collect(stream: &mut flowtilla_engine::generate::GenStream) -> Reply {
    let mut reply = Reply {
        text: String::new(),
        finish: FinishReason::Stop,
        prompt_tokens: 0,
    };
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => reply.text.push_str(&delta.content),
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => {
                reply.finish = finish_reason;
                reply.prompt_tokens = usage.prompt_tokens;
                return reply;
            }
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

// ================================================================ the harness

struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    guard: KillGuard,
}

impl Engine {
    /// Start the engine fake with a sidecar: the fake sidecar wrapper (with
    /// `extra` for `fake_sidecar.py`) is written beside the engine so the
    /// launch can claim it, then the engine starts, its [`Lines`] go to a
    /// session task carrying the Qwen4 render, and the task attaches. The
    /// engine's stdin is recorded to `<scratch>/stdin.log` and the sidecar's to
    /// `<scratch>/sidecar.log` for the wire assertions.
    async fn start_sidecar(name: &str, mode_words: &[&str], extra: &str) -> Self {
        Self::start(name, mode_words, Some(qwen4_model()), Vision::Sidecar, extra).await
    }

    /// The harness body: one engine of a chosen vision kind. A sidecar kind
    /// writes the fake sidecar wrapper (with `extra`) before the start, which
    /// is what lets [`begin_start`](BasaltBackend) claim it.
    async fn start(name: &str, mode_words: &[&str], render: Option<RenderModel>, vision: Vision, extra: &str) -> Self {
        let dir = scratch(name);
        let bin = engine_bin(&dir);
        if vision == Vision::Sidecar {
            sidecar_bin(&dir, extra);
        }
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir, vision));
        let (tx, seen) = spawn_report();
        let mut all: Vec<String> = mode_words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), dir.join("stdin.log").display().to_string()]);
        let ready = bounded!(backend.start(&spec(&all), Generation(GEN), into_report(tx)))
            .unwrap_or_else(|err| panic!("the vision fake never answered READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let _handle = backend
            .spawn_session_rendered(lines, &ready, REPLICA, sinks(), render.map(Arc::new))
            .expect("the task attaches to the running process");
        Self { backend, dir, guard }
    }

    fn lease() -> Lease {
        Lease {
            replica: REPLICA,
            generation: GEN,
        }
    }

    /// Kill the engine child now rather than waiting for the guard's `Drop`
    /// (the same explicit teardown `basalt_mv1b_media` uses).
    fn kill_now(&self) {
        let _ = Command::new("kill").args(["-9", &self.guard.pid.to_string()]).status();
    }

    async fn generate(&self, request: GenRequest) -> flowtilla_engine::generate::GenStream {
        bounded!(self.backend.generate(Engine::lease(), request))
            .unwrap_or_else(|err| panic!("the request was not taken: {err:?}"))
    }

    /// The engine fake's stdin log (`--log`), one line per stdin line it
    /// received.
    fn stdin_log(&self) -> Vec<String> {
        read_log(&self.dir.join("stdin.log"))
    }

    /// The sidecar fake's stdin log, one line per stdin line it received.
    fn sidecar_log(&self) -> Vec<String> {
        read_log(&self.dir.join("sidecar.log"))
    }
}

/// The log's lines that start with one word.
fn lines_with(log: Vec<String>, word: &str) -> Vec<String> {
    log.into_iter().filter(|line| line.starts_with(word)).collect()
}

fn read_log(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

// ================================================================ the tests

/// The basic sidecar encode: an image request runs end to end, and the encode
/// rode the SIDECAR's pipe - the sidecar's log carries the `ENC`, the engine's
/// never does (the engine's pipe is the in-engine encoder's; the sidecar is a
/// separate process, `vision.py` 180-643). The run itself is the engine's `GENI`
/// head over the sidecar's embeddings.
#[tokio::test]
async fn a_sidecar_image_request_encodes_through_the_sidecar_not_the_engine() {
    let engine = Engine::start_sidecar("sidecar_image", &[], "").await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the run ends");
    let sidecar = engine.sidecar_log();
    assert!(
        sidecar.iter().any(|line| line.starts_with("ENC ")),
        "the sidecar's pipe carried the encode: {sidecar:?}"
    );
    let engine_log = engine.stdin_log();
    assert!(
        !engine_log.iter().any(|line| line.starts_with("ENC")),
        "the engine's pipe never saw an ENC: {engine_log:?}"
    );
    assert!(
        engine_log.iter().any(|line| line.starts_with("GENI ")),
        "the run is the engine's GENI head: {engine_log:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The crash-recovery row
/// (`test_server.py`'s `SharingTheGpu::test_crashed_vision_sidecar_restarts_for_next_image`):
/// a sidecar that dies mid-encode fails ITS request with the 400 "the image
/// could not be read: the vision encoder stopped" (`vision.py` 543-544, 566-569
/// - a 400, never a 503), and the NEXT request restarts it (Python's
/// `_encode_media`'s `ensure_loaded`, `service.py` 1571) and succeeds. The engine
/// is never restarted: one `GENI` (the second request's run).
#[tokio::test]
async fn a_crashed_sidecar_fails_the_request_and_the_next_restarts_it() {
    let name = "sidecar_crash";
    let statefile = scratch_dir(name).join("statefile");
    let extra = format!("--crash-first {}", statefile.display());
    let engine = Engine::start_sidecar(name, &[], &extra).await;
    let request = || media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]);

    // The first request: the sidecar crashes on its first encode.
    let mut first = engine.generate(request()).await;
    match bounded!(first.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400), "the sidecar's death is a 400, not a 503: {message}");
            assert!(
                message.contains("the vision encoder stopped"),
                "the sidecar's own words: {message}"
            );
        }
        other => panic!("the crashed sidecar fails the request, got {other:?}"),
    }

    // The second request: the sidecar is restarted inside the pipeline and the
    // encode succeeds.
    let mut second = engine.generate(request()).await;
    let reply = collect(&mut second).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the restarted sidecar encodes");

    // The engine ran once (the second request): it was never restarted, only
    // the sidecar was.
    let gens = lines_with(engine.stdin_log(), "GENI ");
    assert_eq!(gens.len(), 1, "the engine ran once, not restarted: {gens:?}");
    engine.backend.unload().await.expect("the engine unloads");
}

/// A sidecar that refuses an image answers the request with the 400 the cache
/// builds from its `ERR <why>` line (`vision.py` 541-544): "the image could not
/// be read: <why>".
#[tokio::test]
async fn a_sidecar_encode_refusal_is_the_400() {
    let engine = Engine::start_sidecar("sidecar_err", &[], "--enc-mode err").await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400), "{message}");
            assert!(
                message.starts_with("the image could not be read: cannot read the image"),
                "the sidecar's ERR why, raw: {message}"
            );
        }
        other => panic!("the sidecar's refusal is the 400, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

/// The video path rides the sidecar's `ENCV` (`vision.py` 480-501): a video
/// request's groups come from the sidecar's pipe, and the run is the engine's
/// `GENI` head. The sidecar's `VIDEO ` line (read before `READY`) is what the
/// video-state check reads in sidecar mode (Python's `self.vision.video_state()`,
/// the `Vision` half, `vision.py` 287-289).
#[tokio::test]
async fn a_sidecar_video_request_goes_through_encv() {
    let engine = Engine::start_sidecar("sidecar_video", &[], "").await;
    let messages = vec![ChatMessage::new(Role::User, vec![video(VIDEO)])];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the run ends");
    let sidecar = engine.sidecar_log();
    assert!(
        sidecar.iter().any(|line| line.starts_with("ENCV ")),
        "the sidecar's pipe carried the ENCV: {sidecar:?}"
    );
    let engine_log = engine.stdin_log();
    assert!(
        engine_log.iter().any(|line| line.starts_with("GENI ")),
        "the run is the engine's GENI head: {engine_log:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The media gates run before the encode on a sidecar config too (Python's
/// `_prepare` 1519-1522 runs `_check_images`/`_check_videos` before
/// `_encode_media`): a system-prompt image earns the gate's 400, and the
/// sidecar's pipe never sees an encode.
#[tokio::test]
async fn a_system_image_on_a_sidecar_config_is_the_gate_400_before_any_encode() {
    let engine = Engine::start_sidecar("sidecar_gate", &[], "").await;
    let messages = vec![ChatMessage::new(Role::System, vec![image(PNG)]), text(Role::User, "hi")];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(message, "a system prompt cannot hold an image", "the gate's own words");
        }
        other => panic!("the malformed media is the gate's 400, got {other:?}"),
    }
    assert!(
        !engine.sidecar_log().iter().any(|line| line.starts_with("ENC")),
        "the gate's 400 lands before any encode: {:?}",
        engine.sidecar_log()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The unload lifecycle (Python's `vision.unload()` after `engine.unload()`,
/// service.py 771-772): the sidecar goes down with the engine - it is told
/// `QUIT` - and the encoded images stay cached (the cache is not the sidecar's).
#[tokio::test]
async fn unloading_the_engine_takes_the_sidecar_down() {
    let engine = Engine::start_sidecar("sidecar_unload", &[], "").await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(
        reply.finish,
        FinishReason::Stop,
        "the sidecar encodes before the unload"
    );
    engine.backend.unload().await.expect("the engine unloads");
    let sidecar = engine.sidecar_log();
    assert!(
        sidecar.iter().any(|line| line == "QUIT"),
        "the sidecar was told to quit with the engine: {sidecar:?}"
    );
    engine.kill_now();
}
// ================================================================ direct sidecar isolation

/// Isolation: `SidecarVision` started and driven directly (no backend, no
/// session), to pin the process/pipe half apart from the media pipeline.
#[tokio::test]
async fn sidecar_direct_start_and_request() {
    use flowtilla_engine::basalt::vision::cache::Encoder;
    use flowtilla_engine::basalt::vision::sidecar::{sidecar_config, SidecarEncoder, SidecarVision};
    let dir = scratch("sidecar_direct");
    sidecar_bin(&dir, "");
    let engine_bin = dir.join("run_engine.sh").display().to_string();
    let config = sidecar_config(&engine_bin, "/packs/A.basalt", "cpu", &[]);
    let sidecar = Arc::new(SidecarVision::new(config, Some(dir.join("engine.log"))));
    let s = Arc::clone(&sidecar);
    bounded!(tokio::task::spawn_blocking(move || s.start()))
        .expect("start joined")
        .expect("the sidecar started");
    assert!(sidecar.alive(), "the sidecar is alive after the handshake");
    assert_eq!(
        sidecar.video_state().as_deref(),
        Some("on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62")
    );
    let img = dir.join("img.png");
    std::fs::write(&img, b"png").expect("the image writes");
    let out = dir.join("out.sve");
    let s2 = Arc::clone(&sidecar);
    let resp = bounded!(tokio::task::spawn_blocking(move || {
        let mut enc = SidecarEncoder::new(s2, Duration::from_secs(5));
        enc.encode_images(&[(img.clone(), out.clone())])
    }))
    .expect("encode joined");
    assert!(resp.is_ok(), "the encode answered: {resp:?}");
    sidecar.end();
}
