//! EU10 step A: the wire tap on a real (fake) engine process. The tap
//! records every stdin write and stdout line of one process, in order,
//! to `<dir>/<alias>/<generation>.wire`; off by default, best-effort
//! when its directory cannot be made.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, PassWords, SinkEnd, SinkMaker, TokenSink};
use flowtilla_engine::basalt::wire::Logprobs;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, Lease, Prompt, ToolChoice, ToolSpec};
use flowtilla_engine::process::tree;
use flowtilla_engine::shaping::{
    shaper_sinks, AnswerRoom, DialectTexts, ShapeCaps, ShapeDialect, ShapeEncode, ShapeModel,
};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{OutputParser, CALL_START};

const WAIT: Duration = Duration::from_secs(25);
const REPLICA: u64 = 7;
const PROMPT_TEXT: &str = "wiretap hell";

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_wire_tap")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn engine_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/engine.sh")
        .display()
        .to_string()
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

fn sinks() -> SinkMaker {
    std::sync::Arc::new(|_, _| Box::new(ByteSink::new()))
}

fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{CALL_START}\n<function={n}>\n"),
        _ => format!("{CALL_START}\n"),
    }
}

fn shaping_sinks() -> SinkMaker {
    shaper_sinks(Arc::new(ShapeModel {
        tok: Box::leak(Box::new(ByteTokenizer::new())),
        dialect: ShapeDialect {
            texts: DialectTexts {
                reasoning_close: "\n</think>\n\n".to_string(),
                reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
                    .to_string(),
                answer_lead: String::new(),
                call_newlines: 2,
                thinks_in_blocks: false,
                call_closes_message: false,
            },
            stop_ids: Vec::new(),
            reasoning_ban: String::new(),
            forced_call_ends_reply: false,
            no_think_lead: String::new(),
            none_effort: false,
        },
        marks: HashMap::new(),
        parser: OutputParser::new,
        forced_opening: qwen_forced_opening,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: 256,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Fixed(0),
        grammar_engine: false,
        grammar_bans_thinking: false,
        minimal_off: false,
    }))
}

/// A byte sink that reports a guarded grammar, as the shaping sink does when
/// the thinking-off grammar guard fires (`serve/service.py::Service.run` 57-64).
struct GuardedSink {
    inner: ByteSink,
    grammar: Option<String>,
    extra_pass: bool,
}

impl TokenSink for GuardedSink {
    fn push(&mut self, id: u32, logprobs: Option<Logprobs>) -> Delta {
        self.inner.push(id, logprobs)
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.inner.finish(engine)
    }

    fn guarded_grammar(&self) -> Option<String> {
        self.grammar.clone()
    }

    fn next_pass(&mut self, _engine: FinishReason) -> Option<PassWords> {
        if self.extra_pass {
            self.extra_pass = false;
            Some(PassWords {
                prompt: Some(vec![104, 105, 9, 9]),
                cap: 8,
                ban_ids: Vec::new(),
                reply_at: None,
                grammar_at: None,
            })
        } else {
            None
        }
    }
}

fn guarded_sinks(grammar: Option<&'static str>, extra_pass: bool) -> SinkMaker {
    std::sync::Arc::new(move |_, _| {
        Box::new(GuardedSink {
            inner: ByteSink::new(),
            grammar: grammar.map(str::to_string),
            extra_pass,
        })
    })
}

struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| tree::identity(self.pid) == Some(id)) {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

struct Engine {
    backend: BasaltBackend,
    _guard: KillGuard,
    tap_dir: Option<PathBuf>,
    alias: String,
}

impl Engine {
    async fn start(name: &str, alias: &str, tap: Option<PathBuf>) -> Self {
        Self::start_with(name, alias, tap, sinks()).await
    }

    async fn start_with(name: &str, alias: &str, tap: Option<PathBuf>, sinks: SinkMaker) -> Self {
        let dir = scratch(name);
        let (backend, inbox) = BasaltBackend::new(engine_bin(), dir.clone(), alias, None, options(&dir));
        let backend = backend.with_wire_tap(tap.clone());
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt")
            .with_engine_words(vec!["--max-running".to_string(), "2".to_string()]);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the fake reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard {
            pid: spawned.pids[0],
            identity: tree::identity(spawned.pids[0]),
        };
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session(lines, &ready, REPLICA, sinks)
            .expect("the task attaches");
        Self {
            backend,
            _guard: guard,
            tap_dir: tap,
            alias: alias.to_string(),
        }
    }

    async fn generate(&self) -> String {
        self.generate_request(GenRequest::new(Prompt::Text(PROMPT_TEXT.to_string()), 32))
            .await
    }

    async fn generate_request(&self, request: GenRequest) -> String {
        let mut stream = bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request,
        ))
        .expect("a lease of the running generation is taken");
        let mut text = String::new();
        loop {
            match bounded!(stream.next()) {
                Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
                Some(GenEvent::Done { .. }) => return text,
                Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
                Some(GenEvent::Counted { .. }) => {}
                None => panic!("the stream ended without the engine's end"),
            }
        }
    }

    async fn unload(&self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the fake");
    }

    fn transcript(&self) -> String {
        let path = self
            .tap_dir
            .clone()
            .expect("the tap is on")
            .join(&self.alias)
            .join("1.wire");
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("the transcript at {}: {e}", path.display()))
    }
}

fn raw_bodies(transcript: &str) -> Vec<Vec<u8>> {
    let mut bodies = Vec::new();
    let mut lines = transcript.lines();
    while let Some(line) = lines.next() {
        if let Some(count) = line.strip_prefix(">raw ") {
            let n: usize = count.parse().expect("the raw count is a number");
            let encoded = lines.next().expect("a base64 line follows >raw");
            let decoded = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, encoded)
                .expect("the raw body is base64");
            assert_eq!(decoded.len(), n, "the raw count matches the decoded body");
            bodies.push(decoded);
        }
    }
    bodies
}

#[tokio::test]
async fn tap_records_stdin_and_stdout_in_order() {
    let dir = scratch("on");
    let tap_dir = dir.join("tap");
    let engine = Engine::start("on", "tapmodel", Some(tap_dir.clone())).await;
    assert_eq!(engine.generate().await, "ok, done.");
    engine.unload().await;
    let text = engine.transcript();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines.first(),
        Some(&"# flowtilla wire tap v1 model=tapmodel generation=1"),
        "the header is first: {text}"
    );
    assert!(text.contains("< INFO engine=0.0.1"), "pre-READY INFO is tapped: {text}");
    assert!(text.contains("< READY 4096 stop"), "pre-READY READY is tapped: {text}");
    assert!(text.contains("> STATS"), "the post-READY STATS is tapped: {text}");
    assert!(
        text.contains("> PROMPT ") || text.contains("> GENT "),
        "the text prompt command is tapped: {text}"
    );
    let bodies = raw_bodies(&text);
    assert!(
        bodies.iter().any(|body| body == PROMPT_TEXT.as_bytes()),
        "the raw prompt body is base64 with its exact bytes: {bodies:?}"
    );
    let info_at = text.find("< INFO").expect("INFO tapped");
    let stats_at = text.find("> STATS").expect("STATS tapped");
    assert!(info_at < stats_at, "the transcript is in pipe order: {text}");
    // The stop ladder's QUIT, written through Supervised::write_quit,
    // is recorded by the owner's ending path, as the last line.
    assert_eq!(
        lines.last(),
        Some(&"> QUIT"),
        "a normal unload's transcript ends with the stop ladder's QUIT: {text}"
    );
}

#[tokio::test]
async fn two_backends_same_generation_write_two_files() {
    let dir = scratch("no-overwrite");
    let tap_dir = dir.join("tap");
    let first = Engine::start("no-overwrite-a", "tapmodel", Some(tap_dir.clone())).await;
    let second = Engine::start("no-overwrite-b", "tapmodel", Some(tap_dir.clone())).await;
    assert_eq!(first.generate().await, "ok, done.");
    assert_eq!(second.generate().await, "ok, done.");
    first.unload().await;
    second.unload().await;
    let plain = tap_dir.join("tapmodel").join("1.wire");
    let suffixed = tap_dir.join("tapmodel").join("1-2.wire");
    assert!(plain.exists(), "the first backend writes 1.wire: {plain:?}");
    assert!(
        suffixed.exists(),
        "the second backend writes 1-2.wire, not over 1.wire: {suffixed:?}"
    );
    assert!(std::fs::read_to_string(&plain)
        .expect("1.wire reads")
        .contains("> QUIT"));
    assert!(std::fs::read_to_string(&suffixed)
        .expect("1-2.wire reads")
        .contains("> QUIT"));
}

#[tokio::test]
async fn tap_off_creates_no_directory() {
    let dir = scratch("off");
    let tap_dir = dir.join("tap");
    let engine = Engine::start("off", "tapmodel", None).await;
    assert_eq!(engine.generate().await, "ok, done.");
    engine.unload().await;
    assert!(!tap_dir.exists(), "no tap directory when the tap is off");
}

/// The committed fake transcript: regenerated by real tap traffic
/// (one text-prompt request over `fake_batch.py`, generation 1) and
/// compared byte for byte with `tests/data/wire/0.0.1/fake-batch.wire`
/// - the format carries no timestamps, so the shape is the file.
/// With `EU10_GENERATE_CORPUS=1` this test writes the corpus file
/// instead of comparing it (the one-time generation); without it,
/// the check runs against `logs/tmp` only.
#[tokio::test]
async fn fake_batch_transcript_matches_committed_corpus() {
    let dir = scratch("corpus-check");
    let tap_dir = dir.join("tap");
    let engine = Engine::start("corpus-check", "fake-batch", Some(tap_dir)).await;
    assert_eq!(engine.generate().await, "ok, done.");
    engine.unload().await;
    let generated = engine.transcript();
    // Order across directions: the stdin record lands before the bytes
    // are written, so it always precedes the engine's reply.
    let sent = generated.find("> PROMPT ").expect("the prompt send is tapped");
    let replied = generated.find("< PROMPT ").expect("the prompt reply is tapped");
    assert!(
        sent < replied,
        "the `> PROMPT` record precedes its `< PROMPT` reply: {generated}"
    );
    let committed = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/wire/0.0.1/fake-batch.wire");
    if std::env::var_os("EU10_GENERATE_CORPUS").is_some_and(|v| v == "1") {
        if let Some(parent) = committed.parent() {
            std::fs::create_dir_all(parent).expect("the corpus dir creates");
        }
        std::fs::write(&committed, &generated).expect("the corpus file writes");
        return;
    }
    let want = std::fs::read_to_string(&committed)
        .unwrap_or_else(|e| panic!("the committed corpus at {}: {e}", committed.display()));
    assert_eq!(
        generated, want,
        "the regenerated transcript matches the committed corpus"
    );
}

#[tokio::test]
async fn unwritable_tap_dir_still_serves() {
    // The blocker lives in its own scratch dir: `Engine::start` wipes
    // its own, so the two names differ.
    let dir = scratch("unwritable-blocker");
    let blocker = dir.join("tapfile");
    std::fs::write(&blocker, b"not a directory").expect("the blocker file writes");
    let engine = Engine::start("unwritable", "tapmodel", Some(blocker.clone())).await;
    assert_eq!(engine.generate().await, "ok, done.");
    engine.unload().await;
    assert!(!blocker.join("tapmodel").exists(), "no transcript under a file");
}

#[tokio::test]
async fn a_guarded_grammar_reaches_the_gen_line() {
    let dir = scratch("guarded-grammar");
    let tap_dir = dir.join("tap");
    let engine = Engine::start_with(
        "guarded-grammar",
        "tapmodel",
        Some(tap_dir),
        guarded_sinks(Some(r#"{"kind":"text","calls":false,"think":false}"#), false),
    )
    .await;
    assert_eq!(engine.generate().await, "ok, done.");
    engine.unload().await;
    let text = engine.transcript();
    assert!(
        text.lines().any(|line| {
            line.starts_with("> ")
                && line.contains("GEN")
                && line.contains(r#" grammar={"kind":"text","calls":false,"think":false}"#)
        }),
        "the guarded grammar reaches a GEN line: {text}"
    );
}

#[tokio::test]
async fn a_guarded_grammar_rides_every_pass() {
    let dir = scratch("guarded-two-pass");
    let tap_dir = dir.join("tap");
    let engine = Engine::start_with(
        "guarded-two-pass",
        "tapmodel",
        Some(tap_dir),
        guarded_sinks(Some(r#"{"kind":"text","calls":false,"think":false}"#), true),
    )
    .await;
    engine.generate().await;
    engine.unload().await;
    let text = engine.transcript();
    let gen_lines: Vec<&str> = text
        .lines()
        .filter(|line| {
            line.strip_prefix("> ")
                .and_then(|rest| rest.split_whitespace().next())
                .is_some_and(|command| command.contains("GEN"))
        })
        .collect();
    assert!(gen_lines.len() >= 2, "the guarded grammar rides every pass: {text}");
    assert!(
        gen_lines
            .iter()
            .all(|line| line.contains(r#" grammar={"kind":"text","calls":false,"think":false}"#)),
        "every GEN line contains the guarded grammar: {text}"
    );
}

#[tokio::test]
async fn no_guarded_grammar_sends_no_grammar_word() {
    let dir = scratch("no-guarded-grammar");
    let tap_dir = dir.join("tap");
    let engine = Engine::start_with(
        "no-guarded-grammar",
        "tapmodel",
        Some(tap_dir),
        guarded_sinks(None, false),
    )
    .await;
    assert_eq!(engine.generate().await, "ok, done.");
    engine.unload().await;
    let text = engine.transcript();
    assert!(!text.contains(" grammar="), "no grammar word is sent: {text}");
}

#[tokio::test]
async fn a_forced_call_under_a_grammar_sends_its_first_pass_offset() {
    let tok = ByteTokenizer::new();
    let ids = ShapeEncode::encode(&tok, &format!("hello world{}", qwen_forced_opening(Some("f"))), true);
    let offset = ShapeEncode::encode(&tok, "hello world", true).len();
    let prompt_len = ids.len();
    let mut request = GenRequest::new(Prompt::Tokens(ids), 32);
    request.reasoning.thinking = false;
    request.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];
    request.tool_choice = ToolChoice::Named("f".to_string());
    request.grammar = Some(r#"{"kind":"json_object"}"#.to_string());

    let dir = scratch("forced-gprompt");
    let tap_dir = dir.join("tap");
    let engine = Engine::start_with("forced-gprompt", "tapmodel", Some(tap_dir), shaping_sinks()).await;
    engine.generate_request(request).await;
    engine.unload().await;
    let text = engine.transcript();
    let grammar = r#"{"kind":"json_object"}"#;
    let expected = format!(" grammar={grammar} gprompt={offset}");
    let Some(first_gen) = text.lines().find(|line| line.starts_with("> ") && line.contains("GEN")) else {
        panic!("a GEN line was sent: {text}")
    };
    assert!(
        first_gen.contains(&expected),
        "the first GEN carries the grammar offset: {text}"
    );
    let wrong = format!(" grammar={grammar} gprompt={prompt_len}");
    assert!(
        !first_gen.contains(&wrong),
        "the grammar does not start at the prompt's end: {text}"
    );
}
