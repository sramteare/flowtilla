//! The fixture of `tests/basalt_le1b_r2_e2e.rs`, split out with it for the rules' 400-line
//! cap: the tee'd conformance fake behind a `ServedBasalt` (the shape
//! `tests/basalt_le1b_passes/helpers.rs` uses), the stream collector, and the production
//! `ShaperSink` maker over the corpus's Qwen dialect.
//!
//! Every figure the tests assert is derived from a cited line - the fake's reply
//! (`conformance/fake-engine/fake_batch.py` 79-85), the budget's cap
//! (`basalt @ 0db0a4faa, serve/service.py` S1920-1922), the close's extras and the extended
//! prompt (S2223-2237, S2258), the ban (S2241-2249) and the done dict's `n` (S2381).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{PromptIdsCell, SinkFacts, SinkMaker};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Usage};
use flowtilla_engine::process::tree;
use flowtilla_engine::shaping::{
    shaper_sinks, AnswerRoom, ShapeCaps, ShapeDialect, ShapeEncode, ShapeModel, ShaperSink,
};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{OutputParser, CALL_START};

use crate::shaper_dialect::{marks, qwen_shape_dialect};

/// The request's prompt: two ids that end with nothing of the fake's reply, so `reply()`
/// answers all of `R` (`fake_batch.py` 83-84: `k` is the prompt's longest suffix that is a
/// prefix of `R`, and here it is 0).
pub const PROMPT: &[u32] = &[120, 121];

/// The fake's whole reply: `b"ok, done."` + the end id 257 (`fake_batch.py` 82), ten ids.
pub const REPLY: &[u32] = &[111, 107, 44, 32, 100, 111, 110, 101, 46, 257];

/// Pass 1's cap: the budget's own, `max(1, budget - thought)` with `thought` 0 (S1921-1922),
/// so pass 1 writes the first [`PASS1_N`] ids of the fake's reply.
pub const PASS1_N: usize = 4;

/// The service's thinking budget the model carries (`basalt @ 0db0a4faa, serve/service.py`
/// 274 `reasoning_budget_tokens`, read at S358-359): small enough that pass 1's cap is the
/// budget's own.
pub const BUDGET: i64 = 4;

/// The request's cap: with `AnswerRoom::Fixed(0)` (S388) the whole cap is the thinking's, so
/// the wrap-up close keeps its room (S2186-2189) and pass 2 keeps `max_new - n` (S1917).
pub const MAX_NEW: u32 = 256;

/// The Qwen wrap-up the budget's close writes (`qwen_texts`'s `reasoning_wrap_up`,
/// the Python's `serve/models/qwen.py` L21, chosen at S2178-2180).
pub const WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";

/// The opening a named `tool_choice` forces (`forced_call`, parse.rs 593-597 over
/// `CALL_START` parse.rs 90; the Python's `serve/frontend.py` 1013-1035).
pub const FORCE: &str = "<tool_call>\n<function=search>\n";

/// A dialect's reasoning ban (`basalt @ 0db0a4faa, serve/models/inkling2.py` 608
/// `reasoning_ban = THINK`, `THINK` at 18): banned for the rest of the turn after a forced
/// close (S2241-2249), and never on a batched engine (S2241: one bias map serves every slot).
pub const BAN: &str = "<|content_thinking|>";

/// The Qwen bare close: what the ended-thinking close writes and what the budget's close
/// falls back to when the wrap-up does not fit (`qwen_texts`'s `reasoning_close`,
/// `serve/models/qwen.py` L13, chosen at S2162-2175 / S2178-2180).
pub const CLOSE: &str = "\n</think>\n\n";

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py` 20, 240).
const WAIT: Duration = Duration::from_secs(60);

/// The replica every lease of this fixture names.
const REPLICA: u64 = 7;

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored), unique to
/// this process (`<name>-<pid>`): parallel processes running the same test must not share the
/// stdin recording or the gate file, or one wipes the other's dir.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_le1b_r2_e2e")
        .join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The fake wrapped in the stdin recorder (`tests/basalt_la4/tee_engine.py`).
fn tee_bin() -> String {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-engine/tests/basalt_la4/tee_engine.py"
    ))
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

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The ids `text` encodes to, specials parsed - the Shaper's own encoder
/// (`ShapeEncode::encode`, what `begin_pass` bans with at S2244-2246).
pub fn ids(text: &str) -> Vec<u32> {
    ShapeEncode::encode(&ByteTokenizer::new(), text, true)
}

/// The wire's id list as the engine's stdin writes it.
pub fn wire(list: &[u32]) -> String {
    list.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

/// `i64` of a length the fixture keeps small: `try_from`, never a wrap.
pub fn count(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// The drop guard that ends the child when an assertion in the test fails; the test binds it
/// and never looks inside.
pub struct KillGuard {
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

/// One `ServedBasalt` over the tee'd conformance fake, its stdin recorded under the scratch dir.
pub struct Served {
    backend: ServedBasalt,
    dir: PathBuf,
    rec: PathBuf,
    words: Vec<String>,
    /// The `--gate-bdone` gate's file (C1a round 3b run 3b): `Some` only for a fake built by
    /// [`Served::tee_rendered_gating_bdone`], and it EXISTS from [`Served::hold_bdone`] on.
    gate: Option<PathBuf>,
}

impl Served {
    /// The fake of one test, started with the caller's words (a batched engine names
    /// `--max-running`).
    pub fn tee(name: &str, sinks: SinkMaker, fake_words: &[&str]) -> Self {
        Self::with(name, sinks, fake_words, None)
    }

    /// The fake WITH the model's chat render (C1a round 3b, `ServedBasalt::with_render`): a
    /// `Prompt::Messages` request is then rendered and handed over as text, and the session
    /// encodes its ids in the background. The fake advertises `text_prompt=1` only with two
    /// slots, so `fake_words` must name `--max-running 2` (and a `--ready` context big enough
    /// for the render's settle).
    pub fn tee_rendered(name: &str, sinks: SinkMaker, fake_words: &[&str], render: Arc<RenderModel>) -> Self {
        Self::with(name, sinks, fake_words, Some(render))
    }

    /// The tee'd fake WITH the render AND a `BDONE` gate (C1a round 3b run 3b): the wrapper is
    /// started with `--gate-bdone <file>` under this test's scratch dir, so while that file
    /// EXISTS every `BDONE ` line the child writes is held and never reaches the session
    /// (`tests/basalt_la4/tee_engine.py`) - a slot's release drain runs out at `BDONE_WAIT_S`
    /// and the request's core stays DRAINING past its run's `DONE`. [`Served::hold_bdone`]
    /// closes the gate, [`Served::release_bdone`] opens it again.
    pub fn tee_rendered_gating_bdone(
        name: &str,
        sinks: SinkMaker,
        fake_words: &[&str],
        render: Arc<RenderModel>,
    ) -> Self {
        let mut served = Self::tee_rendered(name, sinks, fake_words, render);
        served.gate = Some(served.dir.join("hold-bdone"));
        served
    }

    fn with(name: &str, sinks: SinkMaker, fake_words: &[&str], render: Option<Arc<RenderModel>>) -> Self {
        let dir = scratch(name);
        let rec = dir.join("stdin.bin");
        let (backend, inbox) = BasaltBackend::new(tee_bin(), dir.clone(), "engine", None, options(&dir));
        let served = ServedBasalt::new(backend, inbox, REPLICA, sinks);
        Self {
            backend: match render {
                Some(render) => served.with_render(render),
                None => served,
            },
            dir,
            rec,
            words: fake_words.iter().map(|word| (*word).to_string()).collect(),
            gate: None,
        }
    }

    /// Close the `BDONE` gate: from here the wrapper holds every `BDONE ` the child writes.
    pub fn hold_bdone(&self) {
        let gate = self.gate_path();
        std::fs::File::create(gate).unwrap_or_else(|why| panic!("the BDONE gate file creates: {why}"));
    }

    /// Open the `BDONE` gate again: the held lines travel and a draining core's drain ends.
    pub fn release_bdone(&self) {
        let gate = self.gate_path();
        std::fs::remove_file(gate).unwrap_or_else(|why| panic!("the BDONE gate opens: {why}"));
    }

    /// The gate file of a fake built with [`Served::tee_rendered_gating_bdone`].
    fn gate_path(&self) -> &Path {
        self.gate.as_deref().expect("this fake carries no --gate-bdone gate")
    }

    /// Start one generation through the `Backend` method, its `on_spawn` pid under a [`KillGuard`].
    pub async fn start(&self, generation: u64) -> KillGuard {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let mut words = self.words.clone();
        if let Some(gate) = &self.gate {
            words.push("--gate-bdone".to_string());
            words.push(gate.display().to_string());
        }
        words.extend([
            "--record".to_string(),
            self.rec.display().to_string(),
            "--log".to_string(),
            self.dir.join("engine.log").display().to_string(),
        ]);
        bounded!(self.backend.start(&spec(&words), Generation(generation), report))
            .unwrap_or_else(|err| panic!("generation {generation} never answered READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        KillGuard::new(spawned.pids[0])
    }

    /// Hand one request to the engine and take its stream.
    pub async fn generate(&self, request: GenRequest, generation: u64) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation
            },
            request
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The whole stdin recording, as the tee wrote it: the `PROMPT`/`PROMPTI` lines and the text
    /// bodies they carry included, which [`Self::runs`] filters out.
    pub fn recording(&self) -> Vec<u8> {
        std::fs::read(&self.rec).unwrap_or_else(|why| panic!("the recording is there: {why}"))
    }

    /// The recording as far as the tee has written it: empty while the tee has not created its
    /// `--record` file yet (`tee_engine.py` opens it after starting the child), which a wait that
    /// polls from the request's start can see. Any other read error is a failure.
    pub fn recording_so_far(&self) -> Vec<u8> {
        match std::fs::read(&self.rec) {
            Ok(bytes) => bytes,
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(why) => panic!("the recording reads: {why}"),
        }
    }

    /// The lines of the engine's stdin that start a run (`GEN`, `BGEN`, `SGEN`), in order.
    pub fn runs(&self) -> Vec<String> {
        run_lines(&self.recording())
    }

    /// [`Self::runs`] over [`Self::recording_so_far`]: no runs while the file is not there yet.
    pub fn runs_so_far(&self) -> Vec<String> {
        run_lines(&self.recording_so_far())
    }

    /// The engine was asked to end, and did.
    pub async fn unload(self) {
        assert!(
            bounded!(self.backend.unload()).is_ok(),
            "QUIT ends the wrapper (the scratch dir {} keeps its recording)",
            self.dir.display()
        );
    }
}

/// The run lines (`GEN`, `BGEN`, `SGEN`) of a stdin recording, in order.
fn run_lines(bytes: &[u8]) -> Vec<String> {
    String::from_utf8_lossy(bytes)
        .lines()
        .filter(|line| line.starts_with("GEN ") || line.starts_with("BGEN ") || line.starts_with("SGEN "))
        .map(str::to_string)
        .collect()
}

/// What a read-to-end stream answered: every Delta's reasoning, content and tool-call
/// fragments, and how many `Done`s the reply carried with their figures.
pub struct Ended {
    pub reasoning: String,
    pub content: String,
    pub tools: usize,
    pub dones: usize,
    pub finish: FinishReason,
    pub usage: Usage,
}

/// [`collect`] bounded as a whole stream: a stream that keeps yielding (heartbeats are empty
/// `Delta`s) never reaches `None`, so [`collect`]'s per-event bound alone cannot end it.
/// Panics with `what` when the whole stream outlives `bound`.
pub async fn collect_within(stream: &mut GenStream, bound: Duration, what: &str) -> Ended {
    if let Ok(ended) = tokio::time::timeout(bound, collect(stream)).await {
        return ended;
    }
    panic!("{what}: the stream did not end within {bound:?}")
}

/// Read one stream to its end; an `Error` event fails the test. The loop runs past the `Done`
/// to the stream's `None`, so a second `Done` is counted instead of hidden.
pub async fn collect(stream: &mut GenStream) -> Ended {
    let mut out = Ended {
        reasoning: String::new(),
        content: String::new(),
        tools: 0,
        dones: 0,
        finish: FinishReason::Error,
        usage: Usage::default(),
    };
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => {
                out.reasoning.push_str(&delta.reasoning);
                out.content.push_str(&delta.content);
                out.tools += delta.tool_calls.len();
            }
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => {
                out.finish = finish_reason;
                out.usage = usage;
                out.dones += 1;
            }
            // IR-11: the count is not a reply token.
            Some(GenEvent::Counted { .. }) => {}
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => return out,
        }
    }
}

/// The production sink maker of one model: the byte tokenizer's Qwen dialect with the ban
/// named here, the reply parser, the unit caps (the ban allowed, S2242-2243), the S277 loop
/// default, no answer reserve (S388) and the model's thinking budget (S274).
pub fn maker(ban: &str) -> SinkMaker {
    shaper_sinks(Arc::new(kit(ban)))
}

/// The kit as a `ShapeModel`: the unit-level tests (`pass_units.rs`) drive
/// `ShaperSink::for_request` themselves, where no session makes the sink.
pub fn model(ban: &str) -> ShapeModel<ByteTokenizer, OutputParser> {
    kit(ban)
}

/// A `ShaperSink` over `req` and these facts - the unit drive of the pass hooks: `prompt_ids`
/// Some is an ids prompt (the session holds the ids, S2258's `prompt`), None a text prompt.
pub fn sink_for(req: &GenRequest, prompt_ids: Option<&[u32]>) -> ShaperSink<ByteTokenizer, OutputParser> {
    let facts = SinkFacts {
        max_context: 0,
        prompt_len: u32::try_from(prompt_ids.map_or(0, <[u32]>::len)).unwrap_or(u32::MAX),
        prompt_ids: prompt_ids.map(std::sync::Arc::from),
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    };
    ShaperSink::for_request(&model(""), req, &facts)
}

/// A `ShaperSink` over a rendered prompt (C1a round 3b): `prompt_ids` None - the session held no
/// ids at start - and the cell the session fills in the background. The test owns the cell:
/// empty (the encode is still running) or filled with `Ok` of the prompt's ids, or `Err`.
pub fn sink_with_cell(req: &GenRequest, cell: PromptIdsCell) -> ShaperSink<ByteTokenizer, OutputParser> {
    let facts = SinkFacts {
        max_context: 0,
        prompt_len: 0,
        prompt_ids: None,
        prompt_ids_later: Some(cell),
        prompt_clips: false,
        batched: false,
    };
    ShaperSink::for_request(&model(""), req, &facts)
}

/// The Qwen opening, exactly what `forced_call`'s `None` branch returns
/// (`flowtilla_models::parse::forced_call`).
fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{CALL_START}\n<function={n}>\n"),
        _ => format!("{CALL_START}\n"),
    }
}

/// The kit behind [`maker`].
fn kit(ban: &str) -> ShapeModel<ByteTokenizer, OutputParser> {
    // `ShapeModel.tok` is a `&'static` borrow: the `Box::leak` the start-up wiring does.
    let tok: &'static ByteTokenizer = Box::leak(Box::new(ByteTokenizer::new()));
    ShapeModel {
        tok,
        dialect: ShapeDialect {
            reasoning_ban: ban.to_string(),
            ..qwen_shape_dialect(*tok)
        },
        marks: marks(),
        parser: OutputParser::new,
        forced_opening: qwen_forced_opening,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: 256,
        reasoning_budget_tokens: Some(BUDGET),
        answer_room: AnswerRoom::Fixed(0),
        grammar_engine: false,
        grammar_bans_thinking: false,
        minimal_off: false,
    }
}

/// A thinking request over [`PROMPT`] with the cap [`MAX_NEW`] (IR-6's own switch on).
pub fn think_req() -> GenRequest {
    let mut req = GenRequest::text(String::new(), MAX_NEW);
    req.input = Prompt::Tokens(PROMPT.to_vec());
    req.reasoning.thinking = true;
    req
}

/// The ids of pass 2's prompt: `prompt + seg + extra` (S2258) - the request's own, the ids
/// pass 1 generated (the stop id never enters `seg`, S2004-2005) and the close's extras.
pub fn second_prompt(extra: &[u32]) -> Vec<u32> {
    let mut want = PROMPT.to_vec();
    want.extend_from_slice(&REPLY[..PASS1_N]);
    want.extend_from_slice(extra);
    want
}

/// Pass 2's cap: `max_new - n` (S1917) with `n` the pass-1 ids plus the close's extras.
pub fn second_cap(extra: &[u32]) -> u32 {
    u32::try_from(i64::from(MAX_NEW) - count(PASS1_N) - count(extra.len())).unwrap_or(u32::MAX)
}

/// The Shaper's `n` over a reply that ends on the fake's end id: pass 1's ids, the close's
/// extras and the whole reply (S2381, the extras counted at S2224).
pub fn sink_n(extra: &[u32]) -> u32 {
    u32::try_from(count(PASS1_N) + count(extra.len()) + count(REPLY.len())).unwrap_or(u32::MAX)
}
