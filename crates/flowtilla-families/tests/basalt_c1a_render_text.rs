#![allow(clippy::unwrap_used, clippy::expect_used)]
//! C1a: a `Prompt::Messages` request reaches a `text_prompt` Basalt engine as the text Python's
//! `Service.prepare` renders for it (basalt @ 0db0a4faa, serve/service.py 1487-1504), handed over
//! the way `serve/engine/process.py` 1889-1891 hands it: `PROMPT <nbytes><header_words>` and then
//! `body + tail` as the raw bytes.
//!
//! The harness is `tests/basalt_s_text_cap.rs`'s: a `ServedBasalt` over the conformance fake
//! (`--max-running 2`, so the fake advertises `text_prompt=1` and two slots) under the raw-byte tee
//! `tests/basalt_la4/tee_engine.py --record`, whose recording every assertion below reads. The
//! render model is `tests/basalt_le4_render.rs` 40-85's: the Qwen4 template, the byte-per-char
//! stand-in tokenizer and the sentinel no-think lead.
//!
//! Every expected byte is computed by calling `render()` in the test and building the header with
//! `wire::Command::Prompt { .. }.to_parts()`; no prompt is hand-typed. Test (f) is the one
//! exception, and the point of round 2b: its expected bytes come from the LA5 encoding corpus the
//! real Python generated, so the wire is checked against Python and not against this crate alone.
//!
//! Round 3 adds the two cases the text path's own rules need: (g) a message list with media, which
//! Python's `_prepare` does not render (serve/service.py 1515-1524), and (h) a model whose
//! tokenizer cannot encode the render at all - the text path sends it anyway, because Python
//! encodes only when `PromptText.ids()` is called (serve/prompt.py 45-53) and `_prepare_text`
//! never calls it.
//!
//! Two traps of this wire make the tests read the recording's RAW BYTES rather than its `\n`-split
//! lines: a prompt's body
//! carries no trailing newline (the byte trap, process.py:1877-1878), and a rendered body carries
//! newlines of its own, so neither the next command's head nor a line of the body stands alone.
//!
//! The fake counts a prompt with its own `tok` (conformance/fake-engine/fake_batch.py:36-47): one
//! id per special token, one id per other byte - so [`fake_count`] mirrors it over the render's
//! body, and the settled cap of test (c) is computed from that count and `CTX`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::render::{encode_rendered, render, render_text, EncodedPrompt, RenderModel};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::basalt::wire::Command as WireCommand;
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, ReasoningSpec, Role,
    ToolChoice, ToolSpec,
};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;
use flowtilla_engine::shaping::ShapeEncode;
use flowtilla_engine::shaping::{
    shaper_sinks, AnswerRoom, DialectTexts, ShapeCaps, ShapeDialect, ShapeModel, CTX_SLACK,
};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::parse::OutputParser;

/// The LE4b test models, whole - as `tests/basalt_le4_render.rs` 35-36 and
/// `tests/basalt_le4_render_route.rs` 17-18 include them.
#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

/// The LA5 corpus reader and its `GenRequest` conversion (`tests/basalt_le4_render.rs` 32-33), the
/// only way into `crates/flowtilla-models/tests/data/qwen4/encoding_corpus.jsonl` this file uses.
#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_helpers.rs"]
mod render_helpers;

#[path = "support/renderers.rs"]
mod renderers;

#[path = "support/dialects.rs"]
mod dialects;

/// `base_effort` is the base dialect's level, which this file's Qwen4 model does not read; naming
/// it here keeps the shared module whole without a dead-code allow.
const _: fn(&str) -> Result<String, String> = render_models::base_effort;

/// The pack-side helper of the shared module: this file's cases all go over the wire, so no test
/// here reads a pack. Naming it keeps the module whole without a dead-code allow.
const _: fn() -> Result<Option<Bpe>, String> = render_helpers::pack_bpe_or_skip;

use render_helpers::{corpus_cases, junction_bpe, request_from_case};
use render_models::{fake_bpe, qwen_forced_opening};

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The context the fake advertises (`--ready`): every expected cap is computed from it. Bigger than
/// `tests/basalt_s_text_cap.rs`'s 64 because a rendered prompt is not a two-byte text one: the
/// Qwen4 template's own scaffolding (its system line, the generation prompt and `<think>`) puts one
/// user turn at 73 of the fake's tokens, and at 64 the settle would refuse every prompt here with
/// "leaves no room to answer" before any run line could be read.
const CTX: i64 = 256;

/// The context of the one test whose forced call must FIT: the forced render with its tool
/// schema is over 600 of the fake's tokens, past [`CTX`], so that test's fake advertises this.
const FORCED_CTX: i64 = 700;

/// The no-think lead of the test models: a sentinel, so a tail built as
/// `no_think_lead + force` is told apart from one built as `force` alone (`tests/basalt_le4_render.rs` 41-45).
const NO_THINK_LEAD: &str = "NO_THINK_LEAD";

/// The specials the fake's tokenizer counts as one id each (`conformance/fake-engine/fake_batch.py`
/// `SPECIALS`).
const SPECIALS: [&str; 7] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
];

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

// ------------------------------------------------------------------ the render model (LE4b's)

/// A model on the Qwen4 template with the given tokenizer and words
/// (`tests/basalt_le4_render.rs` 48-58).
fn render_model(tok: &'static Bpe, no_think_lead: &str, fit_max_tokens: bool) -> RenderModel {
    RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::Qwen4Renderer::new()),
        tok,
        no_think_lead: no_think_lead.to_string(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens,
        effort_level: dialects::qwen4_effort_hook,
        minimal_off: false,
        literal_tags: Vec::new(),
    }
}

/// The stand-in model every test of this file renders with and serves with
/// (`tests/basalt_le4_render.rs` 60-64).
fn stand_in_model() -> RenderModel {
    render_model(Box::leak(Box::new(fake_bpe())), NO_THINK_LEAD, false)
}

/// A one-user-turn messages request with the given cap (`tests/basalt_le4_render.rs` 66-70). The
/// gate (C): `render_ok` is a route's word that its translation carries everything Python's render
/// reads; a request built here is that complete one, so the session renders it. [`forced_req`] takes
/// it from here and so carries the word too.
fn messages_req(text: &str, max_new: u32) -> GenRequest {
    let message = ChatMessage::new(Role::User, vec![ContentPart::Text(text.to_string())]);
    let mut request = GenRequest::new(Prompt::Messages(vec![message]), max_new);
    request.render_ok = true;
    request
}

/// A forced-call request: one named tool, thinking as given (`tests/basalt_le4_render.rs` 72-85).
fn forced_req(thinking: bool) -> GenRequest {
    let mut req = messages_req("What is the weather in Paris?", 64);
    req.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object", "properties": {"city": {"type": "string"}}}"#.to_string(),
    )];
    req.tool_choice = ToolChoice::Named("get_weather".to_string());
    req.reasoning = ReasoningSpec {
        thinking,
        ..ReasoningSpec::default()
    };
    req
}

/// The render of `request` on the stand-in model at the fake's context - the call the session makes
/// (`session_run_steps.rs`, `resolve_message_prompt`), so every expectation below is the session's
/// own, computed and not typed.
fn render_of(request: &GenRequest) -> (EncodedPrompt, u32) {
    render(
        &stand_in_model(),
        request,
        u32::try_from(CTX).expect("the fake's context fits a u32"),
    )
    .unwrap_or_else(|error| panic!("the render takes a message list: {error}"))
}

/// The wire's PROMPT of one render: the header `Command::Prompt::to_parts` builds from the render's
/// own plain spans, cuts and bytes (wire.rs 663-668, 763-766), and the bytes that follow it.
fn prompt_command(enc: &EncodedPrompt) -> WireCommand {
    // `std::process::Command` (the harness's `kill`) takes the plain name, so the wire's is aliased.
    WireCommand::Prompt {
        plain: enc
            .plain
            .iter()
            .map(|&(start, end)| {
                (
                    i64::try_from(start).expect("a byte offset fits an i64"),
                    i64::try_from(end).expect("a byte offset fits an i64"),
                )
            })
            .collect(),
        cuts: enc
            .cuts
            .iter()
            .map(|&cut| i64::try_from(cut).expect("a byte offset fits an i64"))
            .collect(),
        body: (enc.body.clone() + &enc.tail).into_bytes(),
    }
}

/// The count the fake gives one prompt body (`fake_batch.py` `tok`): every special token is one id,
/// every other byte is one id. The body is the render's, never hand-typed.
fn fake_count(body: &str) -> i64 {
    let bytes = body.as_bytes();
    let mut count = 0;
    let mut at = 0;
    while at < bytes.len() {
        if let Some(special) = SPECIALS
            .iter()
            .find(|special| bytes[at..].starts_with(special.as_bytes()))
        {
            at += special.len();
            count += 1;
        } else {
            at += 1;
            count += 1;
        }
    }
    count
}

/// Does the request carry a media part? Python's `_prepare` renders text only when the request has
/// no media (serve/service.py 1515-1524), so such a case is not the text path's - and this session
/// refuses it instead of rendering it (test (g)).
fn carries_media(request: &GenRequest) -> bool {
    let Prompt::Messages(messages) = &request.input else {
        return false;
    };
    messages.iter().any(|message| {
        message
            .content
            .iter()
            .any(|part| matches!(part, ContentPart::Image { .. } | ContentPart::Video { .. }))
    })
}

// ----------------------------------------------------------------------- the harness (S 1c's)

/// The test sink: one sink per request, the ids below 256 read as bytes of text.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// The real shaping sink (`ShaperSink`) on the stand-in model's tokenizer, Qwen's forced opening
/// and the render's no-think lead: it answers `forced_call_under_grammar` and computes the
/// first-pass grammar offset, as the server's own sink does.
fn shaping_sinks() -> SinkMaker {
    shaper_sinks(Arc::new(ShapeModel {
        tok: Box::leak(Box::new(fake_bpe())),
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
            no_think_lead: NO_THINK_LEAD.to_string(),
            none_effort: false,
        },
        marks: std::collections::HashMap::new(),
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

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_c1a_render_text")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The engine binary of one test: a scratch-dir wrapper that runs the conformance fake under
/// `tests/basalt_la4/tee_engine.py --record <file>`, so every byte the engine gets is recorded in
/// the file the tests read (the raw-byte tee, as `tests/basalt_s_text_cap.rs` uses it).
fn engine_bin(dir: &Path) -> String {
    use std::os::unix::fs::PermissionsExt;
    let tee = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-engine/tests/basalt_la4/tee_engine.py"
    ))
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

/// The drop guard that ends the child when an assertion below fails (as
/// `tests/basalt_s_text_cap.rs` 122-144).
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
    /// The served engine WITHOUT a render: a message list stays refused, as today.
    fn new(name: &str) -> Self {
        Self::with(name, None, sinks())
    }

    /// The served engine WITH the model's chat render (`ServedBasalt::with_render`), the C1a path.
    fn rendered(name: &str) -> Self {
        Self::with(name, Some(Arc::new(stand_in_model())), sinks())
    }

    fn rendered_with(name: &str, sinks: SinkMaker) -> Self {
        Self::with(name, Some(Arc::new(stand_in_model())), sinks)
    }

    fn with(name: &str, render: Option<Arc<RenderModel>>, sinks: SinkMaker) -> Self {
        let dir = scratch(name);
        let bin = engine_bin(&dir);
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
        let served = ServedBasalt::new(backend, inbox, REPLICA, sinks);
        Self {
            backend: match render {
                Some(render) => served.with_render(render),
                None => served,
            },
            rec: dir.join("stdin.bin"),
        }
    }

    /// Start one generation: the fake with two slots (so it advertises `text_prompt=1`) and the
    /// context every expected cap is computed from, its pid under a [`KillGuard`].
    async fn start(&self, generation: u64) -> KillGuard {
        self.start_at(generation, CTX).await
    }

    /// `start` at the given `--ready` context.
    async fn start_at(&self, generation: u64, ctx: i64) -> KillGuard {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let words = vec![
            "--max-running".to_string(),
            "2".to_string(),
            "--ready".to_string(),
            ctx.to_string(),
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

    /// The recording's raw bytes: the exact wire, newlines and all.
    fn raw(&self) -> Vec<u8> {
        std::fs::read(&self.rec).unwrap_or_else(|why| panic!("the recording is there: {why}"))
    }

    /// The recording after the whole tree has ended: unload first, then read. The tee wrapper
    /// opens its `--record` file only after starting the engine, so a refused request never makes
    /// the engine write and the file may not exist yet; after the unload the fake and the tee are
    /// gone, so an absent file means nothing was ever sent and a present one is complete.
    async fn unload_then_recording(self) -> Vec<u8> {
        let rec = self.rec.clone();
        self.unload().await;
        recording_at(&rec)
    }

    /// The engine's stdin lines the recorder holds, in order: the recording split on `\n`, its
    /// trailing empty element dropped (as `tests/basalt_s_text_cap.rs` 199-213).
    fn lines(&self) -> Vec<String> {
        lines_of(&self.raw())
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

/// The recording's bytes split on `\n`, its trailing empty element dropped.
fn lines_of(bytes: &[u8]) -> Vec<String> {
    let mut lines: Vec<String> = String::from_utf8_lossy(bytes).split('\n').map(str::to_string).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// The recording at `rec`: an absent file is the empty Vec (nothing was ever sent), any other
/// error panics naming it.
fn recording_at(rec: &Path) -> Vec<u8> {
    match std::fs::read(rec) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(err) => panic!("the recording at {} is there: {err}", rec.display()),
    }
}

/// The cap of one run line: the word after the head, or after the slot for the slot heads
/// (`tests/basalt_s_text_cap.rs` 234-246).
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

/// Read one stream to its end, keeping the deltas' text; an `Error` event fails the test.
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

/// Read one stream to its end whatever it ends on: a test that asserts the wire and not the answer
/// still has to let the request finish before the QUIT.
async fn drain(stream: &mut GenStream) {
    while let Some(event) = next_event(stream).await {
        if matches!(event, GenEvent::Done { .. } | GenEvent::Error(_)) {
            return;
        }
    }
}

/// Read one stream to its `Error`: the refusals of (d) and (e).
async fn refusal_of(stream: &mut GenStream) -> EngineError {
    loop {
        match next_event(stream).await {
            Some(GenEvent::Error(error)) => return error,
            Some(GenEvent::Delta(delta)) => panic!("a refusal produces no text: {:?}", delta.content),
            Some(GenEvent::Done { .. }) => panic!("a refusal ends the request, not a Done"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The stream's next event past the request's one `Counted` (TG1b-2).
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

/// The offset of `want` in `hay`, or a panic showing the recording.
fn find(hay: &[u8], want: &[u8], why: &str) -> usize {
    let shown = String::from_utf8_lossy(hay);
    assert!(
        want.len() <= hay.len(),
        "{why}: the recording is shorter than the prompt it must hold: {shown}"
    );
    hay.windows(want.len())
        .position(|window| window == want)
        .unwrap_or_else(|| panic!("{why}: the recording holds {shown}"))
}

/// Every PROMPT of a recording, in order: the header line and exactly the `<nbytes>` body bytes
/// that follow it. The wire writes the header, its `\n` and the raw body with NO newline after it
/// (process.py 1889-1891, `session_run_steps.rs` 481-487), so the next command's head merges with
/// the body's last line and only the header's own count can say where one prompt ends. Reading the
/// count also keeps a body's own text - a case may carry the word `PROMPT` - out of the search.
fn prompts_of(raw: &[u8]) -> Vec<(String, Vec<u8>)> {
    const HEAD: &[u8] = b"PROMPT ";
    let mut records = Vec::new();
    let mut at = 0usize;
    while let Some(found) = raw[at..].windows(HEAD.len()).position(|window| window == HEAD) {
        let head_at = at + found;
        let Some(break_at) = raw[head_at..].iter().position(|byte| *byte == b'\n') else {
            break;
        };
        let head = String::from_utf8_lossy(&raw[head_at..head_at + break_at]).to_string();
        let word = head
            .split_whitespace()
            .nth(1)
            .unwrap_or_else(|| panic!("a PROMPT header carries a byte count: {head:?}"));
        let nbytes = word
            .parse::<usize>()
            .unwrap_or_else(|why| panic!("the byte count {word:?} of {head:?} is a number: {why}"));
        let body_at = head_at + break_at + 1;
        let body = raw
            .get(body_at..body_at + nbytes)
            .unwrap_or_else(|| panic!("the recording ends inside the {nbytes}-byte body of {head:?}"))
            .to_vec();
        records.push((head, body));
        at = body_at + nbytes;
    }
    records
}

// -------------------------------------------------------------------------------- the tests

/// (a) A `Prompt::Messages` request on an engine with a render and `text_prompt`: the engine is
/// handed exactly the PROMPT header the render's own plain spans and cuts build, and the rendered
/// `body + tail` after it (process.py 1889-1891) - and a reply comes back. The cap is the
/// request's own and fits the room, so this test is about the bytes and not about the settle:
/// (c) is the cap's test.
#[tokio::test]
async fn messages_reach_a_text_engine_as_the_rendered_prompt() {
    let engine = Served::rendered("messages");
    let _guard = engine.start(1).await;
    let request = messages_req("Hello", 16);
    let (enc, _cap) = render_of(&request);
    let mut stream = engine.generate(request, 1).await;
    let (text, finish) = collect(&mut stream).await;
    let raw = engine.raw();
    engine.unload().await;
    let (head, parts) = prompt_command(&enc).to_parts();
    let body = parts.expect("a PROMPT carries its bytes");
    let want = [format!("{head}\n").into_bytes(), body].concat();
    let at = find(&raw, &want, "the rendered prompt");
    assert_eq!(
        &raw[at..at + want.len()],
        want.as_slice(),
        "the engine is handed the render's header line and its bytes, exactly"
    );
    if at > 0 {
        assert_eq!(
            raw[at - 1],
            b'\n',
            "the header is its own line: {}",
            String::from_utf8_lossy(&raw)
        );
    }
    assert_eq!(text, "ok, done.", "the fake's reply (fake_batch.py:82)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
}

/// (b) A forced call with thinking off (S1491): the tail - the no-think lead plus the forced
/// opening - is not empty and is the LAST thing of the body the engine is handed.
#[tokio::test]
async fn a_forced_call_with_thinking_off_sends_its_tail_last() {
    let engine = Served::rendered("forced");
    let _guard = engine.start(1).await;
    let request = forced_req(false);
    let (enc, _cap) = render_of(&request);
    assert!(
        !enc.tail.is_empty(),
        "a forced call with thinking off ends the prompt with a tail (serve/service.py 1491)"
    );
    let mut stream = engine.generate(request, 1).await;
    // The request's own cap (64) does not fit the room the rendered prompt leaves, so the settle
    // refuses it after the prompt is held: this test is about the bytes on the wire, and `drain`
    // lets the request end before the QUIT.
    drain(&mut stream).await;
    let raw = engine.raw();
    engine.unload().await;
    let (head, parts) = prompt_command(&enc).to_parts();
    let body = parts.expect("a PROMPT carries its bytes");
    let want = [format!("{head}\n").into_bytes(), body.clone()].concat();
    let at = find(&raw, &want, "the rendered prompt of a forced call");
    let sent = &raw[at + head.len() + 1..at + want.len()];
    assert!(
        sent.ends_with(enc.tail.as_bytes()),
        "the sent body ends with the tail {:?}: {}",
        enc.tail,
        String::from_utf8_lossy(sent)
    );
    assert_eq!(
        sent,
        body.as_slice(),
        "the whole body the engine got is the render's, tail last"
    );
}

#[tokio::test]
async fn a_forced_call_under_a_grammar_reaches_the_engine_as_ids_with_its_offset() {
    let mut request = forced_req(false);
    request.max_new = 8;
    request.grammar = Some(r#"{"kind":"json_object"}"#.to_string());

    let model = stand_in_model();
    let (text, _cap) = render_text(
        &model,
        &request,
        u32::try_from(FORCED_CTX).expect("the fake's context fits a u32"),
    )
    .expect("the forced render succeeds");
    let ids = encode_rendered(&model, &text).expect("the forced render encodes");
    let tail_n = ShapeEncode::encode(model.tok, &text.tail, true).len();
    let offset = ids.len() - tail_n;
    let prompt_n = i64::try_from(ids.len()).expect("the prompt length fits an i64");

    let engine = Served::rendered_with("forced-grammar", shaping_sinks());
    let _guard = engine.start_at(1, FORCED_CTX).await;
    let mut stream = engine.generate(request, 1).await;
    drain(&mut stream).await;
    let lines = engine.lines();
    let runs = engine.runs();
    engine.unload().await;

    assert!(
        !text.tail.is_empty(),
        "a forced call with thinking off has a tail: {lines:?}"
    );
    assert!(
        prompt_n + 8 + CTX_SLACK <= FORCED_CTX,
        "the ids prompt leaves room for the requested cap: {lines:?}"
    );

    let prompt_line = lines
        .iter()
        .find(|line| line.starts_with("PROMPTI "))
        .unwrap_or_else(|| panic!("the engine sent an ids prompt: {lines:?}"));
    let sent_ids = prompt_line
        .strip_prefix("PROMPTI ")
        .expect("the ids line has its prefix")
        .split(',')
        .map(|id| id.parse::<u32>().expect("each prompt id is a u32"))
        .collect::<Vec<_>>();
    assert_eq!(sent_ids, ids, "the engine received the rendered ids: {lines:?}");
    assert!(
        !lines.iter().any(|line| line.starts_with("PROMPT ")),
        "the rendered text prompt was not sent: {lines:?}"
    );
    let first_run = runs
        .first()
        .unwrap_or_else(|| panic!("the engine ran the request: {lines:?}"));
    let grammar_offset = format!(" grammar={{\"kind\":\"json_object\"}} gprompt={offset}");
    assert!(
        first_run.contains(&grammar_offset),
        "the first run carries the ids prompt's grammar offset: {lines:?}"
    );
}

#[tokio::test]
async fn a_forced_call_under_a_grammar_that_does_not_fit_is_refused_before_sending() {
    let mut request = forced_req(false);
    request.grammar = Some(r#"{"kind":"json_object"}"#.to_string());

    let model = stand_in_model();
    let (text, _cap) = render_text(
        &model,
        &request,
        u32::try_from(CTX).expect("the fake's context fits a u32"),
    )
    .expect("the forced render succeeds");
    let ids = encode_rendered(&model, &text).expect("the forced render encodes");
    let n = i64::try_from(ids.len()).expect("the prompt length fits an i64");
    let refusal = flowtilla_engine::basalt::session::text_prompt::settle(n, 64, CTX, text.clip)
        .expect_err("the rendered prompt does not fit the context");

    let engine = Served::rendered_with("forced-grammar-overflow", shaping_sinks());
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(request, 1).await;
    let error = refusal_of(&mut stream).await;
    let recording = engine.unload_then_recording().await;
    let lines = lines_of(&recording);

    let EngineError::ContextOverflow { message, .. } = &error else {
        panic!("the refusal is ContextOverflow: {error:?}; lines: {lines:?}");
    };
    assert_eq!(
        message, &refusal.message,
        "the refusal is the settle refusal: {lines:?}"
    );
    assert!(
        !lines
            .iter()
            .any(|line| { line.starts_with("PROMPT ") || line.starts_with("PROMPTI ") }),
        "no prompt was sent before the refusal: {lines:?}"
    );
}

/// (c) An unset cap (`max_new` 0): the render settles it to the room the context leaves
/// (serve/service.py 1499-1501) and the prompt clips, so the batch core's settle at the PROMPT
/// reply clamps it to `ctx - CTX_SLACK - n`, `n` the count the fake gives the rendered body.
#[tokio::test]
async fn an_unset_cap_runs_with_the_rendered_cap() {
    let engine = Served::rendered("unset_cap");
    let _guard = engine.start(1).await;
    let request = messages_req("hi", 0);
    let (enc, cap) = render_of(&request);
    assert_eq!(
        cap,
        u32::try_from(CTX - CTX_SLACK).expect("ctx - 8 fits a u32"),
        "an unset cap takes the room the context leaves (serve/service.py 1500-1501)"
    );
    let mut stream = engine.generate(request, 1).await;
    let (text, finish) = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    let n = fake_count(&(enc.body.clone() + &enc.tail));
    assert_eq!(runs.len(), 1, "ONE run over the held prompt: {runs:?}");
    assert_eq!(
        cap_of(&runs[0]),
        CTX - CTX_SLACK - n,
        "the first run line's cap is the settle's clamp of the rendered cap (serve/prompt.py 100-111)"
    );
    assert_eq!(text, "ok, done.", "the fake's reply (fake_batch.py:82)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
}

/// (d) A served engine with NO render: a message list is refused exactly as today
/// (`session_map.rs`'s `spec_of`), and nothing of it is sent.
#[tokio::test]
async fn without_a_render_a_message_list_is_still_refused() {
    let engine = Served::new("no_render");
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(messages_req("Hello", 0), 1).await;
    let error = refusal_of(&mut stream).await;
    let raw = engine.unload_then_recording().await;
    let lines = lines_of(&raw);
    assert!(
        matches!(error, EngineError::Unsupported("generate from a message list")),
        "the refusal is the session's own, as today: {error:?}"
    );
    assert!(
        !lines.iter().any(|line| line.starts_with("PROMPT")),
        "nothing of the message list is sent: {lines:?}"
    );
}

/// (e) A render the model refuses - a `tool_choice` naming a tool that is not in `tools`
/// (`forced_call`, serve/frontend.py 1013-1035): a 400 on the request's stream, and no PROMPT.
#[tokio::test]
async fn a_render_error_is_a_400_and_nothing_is_sent() {
    let engine = Served::rendered("render_error");
    let _guard = engine.start(1).await;
    let mut request = messages_req("Hello", 0);
    request.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object", "properties": {"city": {"type": "string"}}}"#.to_string(),
    )];
    request.tool_choice = ToolChoice::Named("no_such_tool".to_string());
    let mut stream = engine.generate(request, 1).await;
    let error = refusal_of(&mut stream).await;
    let raw = engine.unload_then_recording().await;
    let EngineError::Failed { status, message, .. } = error else {
        panic!("a render the model refuses is the request's fault: {error:?}");
    };
    assert_eq!(status, Some(400), "the render's refusal is a 400");
    assert!(
        message.contains("no_such_tool"),
        "the refusal names the tool the request has none of: {message:?}"
    );
    assert!(
        !raw.windows(6).any(|window| window == b"PROMPT"),
        "no PROMPT is sent for a request the render refused: {}",
        String::from_utf8_lossy(&raw)
    );
}

/// (f) C1a round 2b: the PROMPT bytes above are Rust against Rust - both sides come from this
/// crate's `render()`. This test compares the engine's stdin with the bytes the REAL Python made:
/// every case of `crates/flowtilla-models/tests/data/qwen4/encoding_corpus.jsonl` (generated by
/// `gen_qwen4_corpora.py` over basalt @ 0db0a4faa) that `request_from_case` can carry goes to ONE
/// served engine in order, and the i-th PROMPT of the recording must be the corpus' own header
/// (`PROMPT <len(prompt as UTF-8)><header_words>`, process.py 1889-1891 over `header_words`) and
/// its own `prompt` as UTF-8 bytes. These cases carry no forced-call tail, so `prompt` is the whole
/// body. Each request's `max_new` is 1 so the fake answers fast - neither the header nor the body
/// reads it - and every stream is drained before the next case is sent. Round 3 skips the cases
/// that carry media as well: Python's `_prepare` does not render them (serve/service.py
/// 1515-1524), so their bytes are not the text path's.
#[tokio::test]
async fn every_encoding_corpus_case_reaches_the_engine_as_pythons_prompt_bytes() {
    let engine = Served::rendered("corpus_prompt");
    let _guard = engine.start(1).await;
    let cases = corpus_cases();
    // One entry per case sent, in send order: the case's name, the header line Python's own
    // `prompt` and `header_words` build, and the prompt's UTF-8 bytes.
    let mut sent: Vec<(String, String, Vec<u8>)> = Vec::new();
    let mut skipped = 0usize;
    let mut media = 0usize;
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>").to_string();
        let Some(mut request) = request_from_case(case) else {
            skipped += 1;
            continue;
        };
        // A case with a media part is not the text path's: Python's `_prepare` renders text only
        // `if not media` (serve/service.py 1515-1524), and this session refuses such a list instead
        // of rendering it (test (g)), so there is no PROMPT of its own to compare.
        if carries_media(&request) {
            media += 1;
            continue;
        }
        request.max_new = 1;
        let prompt = case["prompt"]
            .as_str()
            .unwrap_or_else(|| panic!("{name}: the corpus case carries no prompt"));
        let words = case["header_words"]
            .as_str()
            .unwrap_or_else(|| panic!("{name}: the corpus case carries no header_words"));
        let mut stream = engine.generate(request, 1).await;
        // Most of these prompts leave the fake's context no room, so the settle ends the request
        // with an Error AFTER the prompt is held; `drain` reads to either end.
        drain(&mut stream).await;
        sent.push((
            name,
            format!("PROMPT {}{}", prompt.len(), words),
            prompt.as_bytes().to_vec(),
        ));
    }
    let raw = engine.raw();
    engine.unload().await;
    let prompts = prompts_of(&raw);
    assert_eq!(
        prompts.len(),
        sent.len(),
        "one PROMPT per case sent, in order: {} prompts for {} cases",
        prompts.len(),
        sent.len()
    );
    for (index, (name, want_head, want_body)) in sent.iter().enumerate() {
        let (head, body) = &prompts[index];
        assert_eq!(head, want_head, "{name}: the header line of PROMPT #{}", index + 1);
        assert_eq!(body, want_body, "{name}: the body bytes of PROMPT #{}", index + 1);
    }
    assert_eq!(
        sent.len() + skipped + media,
        cases.len(),
        "every case was sent, skipped as uncarryable or skipped for its media"
    );
    assert!(
        sent.len() > 35,
        "the text path's cases went in number, only {} were sent",
        sent.len()
    );
    println!(
        "sent {} cases, skipped {} uncarryable and {} with media, of {}",
        sent.len(),
        skipped,
        media,
        cases.len()
    );
}

/// (g) C1a round 3: only a MEDIA-FREE message list is rendered. Python's `_prepare` takes its text
/// path `if not media and getattr(self.engine, "takes_text", False)` (basalt @ 0db0a4faa,
/// serve/service.py 1515-1524), so a list carrying an image part keeps the path it has today: it is
/// refused by `spec_of` exactly as (d) expects, and no PROMPT reaches the engine. The no-vision and
/// video-state 400s are the server's (`flowtilla-server`'s `routes/media.rs`), so nothing here
/// refuses the image itself.
#[tokio::test]
async fn a_message_list_with_an_image_is_not_rendered() {
    let engine = Served::rendered("image_part");
    let _guard = engine.start(1).await;
    let message = ChatMessage::new(
        Role::User,
        vec![
            ContentPart::Text("Hello".to_string()),
            ContentPart::Image {
                url: "http://x/y.png".to_string(),
            },
        ],
    );
    let mut stream = engine
        .generate(GenRequest::new(Prompt::Messages(vec![message]), 0), 1)
        .await;
    let error = refusal_of(&mut stream).await;
    let raw = engine.unload_then_recording().await;
    let lines = lines_of(&raw);
    assert!(
        matches!(error, EngineError::Unsupported("generate from a message list")),
        "a list with media keeps today's refusal, as (d): {error:?}"
    );
    assert!(
        !lines.iter().any(|line| line.starts_with("PROMPT")),
        "nothing of the message list is sent: {lines:?}"
    );
}

/// (h) C1a round 3: the text path does not tokenize. Python's `PromptText` encodes only when
/// `ids()` is called (serve/prompt.py 45-53) and `Service._prepare_text` never calls it
/// (serve/service.py 1515-1524), so the engine counts the prompt. The model here carries
/// `render_helpers::junction_bpe()` - the tiny "a"/"b"/"ab" Bpe - which cannot encode a rendered
/// prompt at all, so `render()` on this request is an `Err` (asserted first, in the test); yet the
/// request still reaches the engine as the text `render_text` made, and a reply comes back.
#[tokio::test]
async fn the_text_path_sends_a_prompt_the_tokenizer_cannot_encode() {
    let model = render_model(Box::leak(Box::new(junction_bpe())), NO_THINK_LEAD, false);
    let context = u32::try_from(CTX).expect("the fake's context fits a u32");
    let request = messages_req("Hello", 16);
    assert!(
        render(&model, &request, context).is_err(),
        "the junction tokenizer cannot encode a rendered prompt, so `render` refuses this request"
    );
    let (rendered, cap) = render_text(&model, &request, context)
        .unwrap_or_else(|error| panic!("the text path's render does not encode, so it takes this request: {error}"));
    assert_eq!(cap, 16, "the request's own cap is the render's");
    let engine = Served::with("untokenizable", Some(Arc::new(model)), sinks());
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(request, 1).await;
    let (text, finish) = collect(&mut stream).await;
    let raw = engine.raw();
    engine.unload().await;
    let prompts = prompts_of(&raw);
    assert_eq!(
        prompts.len(),
        1,
        "ONE PROMPT reached the engine, untokenized: {}",
        String::from_utf8_lossy(&raw)
    );
    assert_eq!(
        String::from_utf8_lossy(&prompts[0].1),
        rendered.body + &rendered.tail,
        "the body the engine got is `render_text`'s, tail last"
    );
    assert_eq!(text, "ok, done.", "the fake's reply (fake_batch.py:82)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
}

/// `lines_of` splits on `\n` and drops the trailing empty element, so a recording that ends with a
/// newline does not yield a phantom last line; an empty recording yields nothing.
#[test]
fn lines_of_splits_on_newlines_and_drops_the_trailing_empty() {
    assert_eq!(
        lines_of(b"PROMPT 5\nhello\nGEN 4 #1\n"),
        vec!["PROMPT 5", "hello", "GEN 4 #1"]
    );
    assert_eq!(lines_of(b""), Vec::<String>::new(), "an empty recording has no lines");
    assert_eq!(lines_of(b"a"), vec!["a"], "a line with no newline is one line");
}

/// `recording_at` reads an absent recording as the empty Vec (nothing was ever sent) and a present
/// one as its exact bytes; no engine, no tee, just the file.
#[test]
fn recording_at_reads_a_missing_file_as_empty_and_a_present_one_as_is() {
    let dir = scratch("recording_at");
    let rec = dir.join("stdin.bin");
    assert!(
        recording_at(&rec).is_empty(),
        "no stdin.bin gives the empty Vec, not a panic"
    );
    std::fs::write(&rec, b"abc").expect("the recording writes under logs/tmp");
    assert_eq!(
        recording_at(&rec),
        b"abc".to_vec(),
        "a present recording is read as its exact bytes"
    );
}
