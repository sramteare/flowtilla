//! The `OpenAI` Responses goldens (task LD6): `POST /v1/responses` collected and
//! streamed, and the `POST /v1/responses/{id}` stateless 404, answered against
//! the Python conformance goldens in `conformance/golden/python/`.
//!
//! Each test scripts the engine's answer - the thinking, the answer and any
//! tool call a mock would have produced, at the granularity the streamed
//! goldens carry - into a [`GoldenBackend`], drives the scenario's requests
//! through the real route, and compares the answers, normalised by
//! `conformance/normalize.json`, with the golden's recorded bodies and statuses.
//! A step's golden body is an array of frames when the step streamed (the
//! request's `stream`, truthy as `serve/handler.py` 1053 reads it) and one JSON
//! body otherwise, so the comparison follows the golden's own shape.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), as the `OpenAI` chat goldens in `openai_lc1.rs` do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::{header, HeaderMap, Method};
use axum::response::Response as AxumResponse;
use axum::Router;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Timings, ToolCallDelta, Usage,
};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::api::{
    Config, Hooks, ModelId, ReplicaBackend, ReplicaId, RouterHandle, Setup, RAM_FLOOR_DEFAULT_MIB,
};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};
use tower::ServiceExt;

/// The model every golden names: the mock's alias, the one a single-model
/// server serves.
const MODEL: &str = "basalt";

// The scripted engine.

/// One scripted answer: the thinking and the answer the engine decoded, the tool
/// call it made when it made one, and what its `DONE` line cost. The backend
/// replays `reasoning` then `content` a character at a time - the granularity
/// the streamed goldens carry - then the call as its announce and its argument
/// pieces, and ends on `finish` with `usage`.
#[derive(Clone)]
struct Script {
    reasoning: &'static str,
    content: &'static str,
    /// The tool call the engine made when it made one; `None` for an answer
    /// with no call.
    call: Option<Call>,
    usage: Usage,
    finish: FinishReason,
    /// The engine error the stream ends on after the pieces above: `None` for
    /// an answer that completes. The refusals and failures of the routes ride
    /// these as `GenEvent::Error` (`serve/service.py` raises them from the run
    /// the handler's items loop catches, `serve/handler.py` 1226-1230).
    error: Option<EngineError>,
}

/// The scripted tool call: the whitespace the engine's script carries between
/// its `<tool_call>` and `<function=` tags, the tool's name, and its argument
/// pieces.
#[derive(Clone)]
struct Call {
    /// The whitespace between the two tags: the parser lstrips any whitespace
    /// before the name (`serve/frontend.py` 1844), and every byte the script
    /// carries is produced while the parser still sits in the reasoning state,
    /// so [`scripted_reasoning_tokens`] reads the script's own whitespace.
    lead: &'static str,
    /// The engine's tool name.
    name: &'static str,
    /// The argument pieces, each one a `ToolCallDelta` fragment.
    pieces: &'static [&'static str],
}

const fn usage(prompt: u32, completion: u32) -> Usage {
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        cached_tokens: 0,
        // IR-2 (#48) added the engine's reasoning count; the rig derives it
        // per request when the reply ends (`scripted_reasoning_tokens`), so
        // the field starts at 0 here.
        reasoning_tokens: 0,
    }
}

/// The engine's `thinking_n` for one scripted reply - the reasoning count the
/// engine reports at its end - over exactly the tokens the reply emits.
///
/// Python: `serve/service.py` 2011 tallies a generated token into
/// `thinking_n` while `parser.state == "reasoning"` - the state read BEFORE
/// the token's text is fed to the parser - and 2381 answers it as the
/// `DONE`'s `reasoning_tokens`, which `serve/api/responses.py` 622-625
/// reports as `usage.output_tokens_details.reasoning_tokens`. The parser
/// opens in the reasoning state only when the request leaves thinking on
/// (`serve/frontend.py` 1470): `reasoning.effort: "none"` is
/// `enable_thinking: false` (`serve/service.py` 1383-1389), and then no
/// token is ever counted.
///
/// The goldens were recorded with the mock engine and the byte tokenizer
/// (`serve/engine/mock.py` 31-33: the script tokenized with
/// `parse_special=True`, plus the `IM_END` end token; `serve/util/text.py`
/// 10-36: one id per UTF-8 byte), so one counted token is one byte of the
/// script; the end token itself is never counted (`serve/service.py`
/// 1981-1986 breaks before the tally).
///
/// The cap: the engine emits at most `max_new` tokens of the script and
/// stops (`serve/engine/mock.py` 77: `for t in script[:max_new]`), and the
/// service loop tallies every token the engine gives it - the token that
/// hits the cap is yielded and counted like any other; the cap only stops
/// what comes after, and the reply ends on the cap with the finish "length"
/// (`serve/service.py` 1742 opens the run at "length", 2001 sets "stop" on
/// the end token alone). The rig models a cap only where it lands inside the
/// thinking text or exactly at its end, on a character boundary: there the
/// count is the cap itself, and the emission is the first `cap` bytes of the
/// thinking - one unit, bytes, for both. A cap that would cut at or past the
/// closing tag, or anywhere in a reply with a call, spends tag and marker
/// bytes the rig does not emit, so it panics rather than guess; no golden
/// needs one (063 and 086 cap with thinking off, 089's cap is 0, the rest of
/// the context). A real-sink rig over the mock engine is filed (LE3).
///
/// The parser leaves the reasoning state at the completed `</think>`
/// (`serve/frontend.py` 1876), or - a call the model writes inside its
/// thinking ends it (1837-1846) - at the completed `<tool_call>` whose
/// `<function=` opening the parser holds for until the name has arrived,
/// lstripping any whitespace between the two tags (1844): the region reads
/// the script's own whitespace. The token delivering either's last byte is
/// itself counted, the tally reading the state before the feed. A script's
/// region is therefore its thinking text plus the closing tag (the mock's
/// default: 18 + 8 = 26; `Easy.` and `Done.`: 5 + 8 = 13), or - for a reply
/// that opens with its call - `<tool_call>` plus its lead plus `<function=`
/// (11 + 1 + 10 = 22 for the corpus's single newline).
///
/// The rig takes a script's `</think>` as its close; the parser's quoted-tag
/// check (`serve/frontend.py` 1724-1738) is not modelled, and no corpus
/// script quotes the tag. A thinking-on script with neither a thinking block
/// nor a call panics: the parser would sit in the reasoning state for the
/// whole reply and every token would count.
/// The panic a cap the rig does not model raises.
const UNMODELLED_CAP: &str = "rig does not model a cap past the reasoning region (see followups)";

fn scripted_reasoning_tokens(script: &Script, thinking: bool, cap: u32) -> u32 {
    if cap > 0 {
        let cut = usize::try_from(cap).expect("a cap fits a usize");
        assert!(script.call.is_none(), "{UNMODELLED_CAP}: a capped reply with a call");
        if thinking {
            assert!(
                cut <= script.reasoning.len() && script.reasoning.is_char_boundary(cut),
                "{UNMODELLED_CAP}: cap {cap} against {} bytes of thinking",
                script.reasoning.len()
            );
            return cap;
        }
    }
    if !thinking {
        return 0;
    }
    let region = if !script.reasoning.is_empty() {
        script.reasoning.len() + "</think>".len()
    } else if let Some(call) = &script.call {
        "<tool_call>".len() + call.lead.len() + "<function=".len()
    } else {
        panic!(
            "the rig does not model a thinking-on script with neither a thinking block nor a \
             call: the parser would sit in the reasoning state for the whole reply \
             (serve/frontend.py 1470) and every token would count"
        );
    };
    u32::try_from(region).expect("a script's count fits a u32")
}

/// The mock's default script (`serve/engine/mock.py`): a thinking block and an
/// answer.
const DEFAULT_SCRIPT: Script = Script {
    reasoning: "Thinking about it.",
    content: "Hello from the mock engine.",
    call: None,
    usage: usage(246, 56),
    finish: FinishReason::Stop,
    error: None,
};

/// The script of `064`/`082`/`083`: a call to `get_weather`. `pieces` are the
/// argument fragments, `usage` and `finish` what the `DONE` line cost.
const fn weather(pieces: &'static [&'static str], usage: Usage, finish: FinishReason) -> Script {
    Script {
        reasoning: "",
        content: "",
        call: Some(Call {
            lead: "\n",
            name: "get_weather",
            pieces,
        }),
        usage,
        finish,
        error: None,
    }
}

/// The script of `068`/`085`: a call to the custom tool `write_file` whose
/// input is `input`.
const fn write_file(input: &'static [&'static str], usage: Usage) -> Script {
    Script {
        reasoning: "",
        content: "",
        call: Some(Call {
            lead: "\n",
            name: "write_file",
            pieces: input,
        }),
        usage,
        finish: FinishReason::ToolCalls,
        error: None,
    }
}

/// A backend that answers every generation with a script: the `GoldenBackend`
/// is the engine of these tests, so the reply it decodes is the one the golden
/// recorded, and the route, the `Responses` translation (`flowtilla_api::
/// responses`) and the assembler are what is measured.
///
/// The lifecycle rides the fake engine behind it (as in `openai_lc1.rs`); only
/// `generate` is its own, replaying the script of the request in arrival order -
/// the last script repeats, as the mock's does when more requests come than
/// there are scripts (`serve/engine/mock.py` 62-66).
struct GoldenBackend {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    turn: AtomicUsize,
    /// Call ids are unique per call for the life of the server, as the
    /// engine's `new_id("call")` is (`serve/engine/dialects/qwen3_coder.py`
    /// names each call fresh): a scenario's second turn gets a fresh id, and
    /// the harness numbering of the goldens follows it.
    calls: AtomicUsize,
    /// How long [`Backend::start`] takes before the inner engine answers: the
    /// load a cold model's first request waits on, held long enough for the
    /// route's own wait bounds to run out first.
    start_delay: Duration,
    /// A start that fails after `start_delay` with this error: the load a
    /// cold model's first request waits on ends in failure, which the router
    /// answers `Outcome::EngineDied` (`schedule/fail.rs`).
    fail_start: Option<EngineError>,
    /// A `generate` that fails at once with this error, before any event: the
    /// engine call of a *granted* turn ending in failure - distinct from
    /// [`fail_start`], which fails the load and so is a router refusal. This is
    /// the error Python's `primed` meets when the engine call raises before the
    /// stream opens (`serve/prompt.py` 136-162): a `ValueError` re-raised at
    /// once, a dead engine held to raise inside the replay.
    fail_generate: Option<EngineError>,
}

impl GoldenBackend {
    fn new(scripts: Vec<Script>) -> Arc<Self> {
        Self::with(scripts, Duration::ZERO)
    }

    /// The backend whose engine start takes `delay`: a cold server's first
    /// request waits on it, which is how a test holds a grant past the
    /// route's own bounds.
    fn slow(scripts: Vec<Script>, delay: Duration) -> Arc<Self> {
        Self::with(scripts, delay)
    }

    fn with(scripts: Vec<Script>, start_delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            start_delay,
            fail_start: None,
            fail_generate: None,
        })
    }

    /// The backend whose engine start fails with `error` after `delay`: the
    /// load of a cold model's first request ends in failure.
    fn failing(scripts: Vec<Script>, delay: Duration, error: EngineError) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            start_delay: delay,
            fail_start: Some(error),
            fail_generate: None,
        })
    }

    /// The backend whose `generate` fails at once with `error`, before any
    /// event: the engine call of a granted turn ending in failure (the error
    /// Python's `primed` meets before the stream opens, `serve/prompt.py`
    /// 136-162). The engine still starts (the load succeeds), so the grant
    /// comes and the failure is the generation's own.
    fn failing_generate(scripts: Vec<Script>, error: EngineError) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            start_delay: Duration::ZERO,
            fail_start: None,
            fail_generate: Some(error),
        })
    }
}

impl Backend for GoldenBackend {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let delay = self.start_delay;
        let failed = self.fail_start.clone();
        async move {
            tokio::time::sleep(delay).await;
            if let Some(error) = failed {
                return Err(error);
            }
            self.inner.start(spec, generation, on_spawn).await
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let failed = self.fail_generate.clone();
        let picked = self.turn.fetch_add(1, Ordering::Relaxed);
        let call_id = format!("call_{:024x}", self.calls.fetch_add(1, Ordering::Relaxed) + 1);
        let script = self.scripts[picked.min(self.scripts.len() - 1)].clone();
        let thinking = request.reasoning.thinking;
        let cap = request.max_new;
        async move {
            // The engine call of a granted turn failing before any event: the
            // error Python's `primed` meets when the engine raises before the
            // stream opens (`serve/prompt.py` 136-162).
            if let Some(error) = failed {
                return Err(error);
            }
            let (stream, producer) = channel();
            tokio::spawn(async move {
                // The thinking first, a character per step, then the answer: the
                // granularity the streamed goldens carry (`serve/api/responses.py`
                // feeds the Assembler one engine event at a time). The cap cuts the
                // emission where it cuts the script (`serve/engine/mock.py` 77:
                // `for t in script[:max_new]`; 0 is the rest of the context), in
                // bytes as the byte tokenizer counts them, so what goes out and
                // what [`scripted_reasoning_tokens`] reads are one emission.
                let mut room = (cap > 0).then_some(cap);
                for ch in script.reasoning.chars() {
                    let bytes = u32::try_from(ch.len_utf8()).expect("a char's bytes fit a u32");
                    match room {
                        Some(n) if n < bytes => break,
                        Some(n) => room = Some(n - bytes),
                        None => {}
                    }
                    let delta = Delta {
                        reasoning: ch.to_string(),
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                }
                for ch in script.content.chars() {
                    let bytes = u32::try_from(ch.len_utf8()).expect("a char's bytes fit a u32");
                    match room {
                        Some(n) if n < bytes => break,
                        Some(n) => room = Some(n - bytes),
                        None => {}
                    }
                    let delta = Delta {
                        content: ch.to_string(),
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                }
                // The call as its announce (id and name, no arguments) and then
                // one fragment per argument piece, as the engine's dialect
                // parser streams them (`serve/frontend.py` 1466). A call the cap
                // reached before it began is not emitted; the rig's deltas carry
                // a call whole, so the room is not counted per piece.
                if let Some(call) = &script.call {
                    if room != Some(0) {
                        let announce = ToolCallDelta {
                            index: 0,
                            id: Some(call_id.clone()),
                            name: Some(call.name.to_string()),
                            arguments: String::new(),
                        };
                        let mut delta = Delta::default();
                        delta.tool_calls.push(announce);
                        if producer.delta(&delta).is_err() {
                            return;
                        }
                        for piece in call.pieces {
                            let fragment = ToolCallDelta {
                                index: 0,
                                id: None,
                                name: None,
                                arguments: (*piece).to_string(),
                            };
                            let mut delta = Delta::default();
                            delta.tool_calls.push(fragment);
                            if producer.delta(&delta).is_err() {
                                return;
                            }
                        }
                    }
                }
                if let Some(error) = script.error {
                    producer.error(error);
                    return;
                }
                // The engine's own measure: the count the service loop would
                // have tallied for the tokens this reply emits, under this
                // request's thinking and cap.
                let mut usage = script.usage;
                usage.reasoning_tokens = scripted_reasoning_tokens(&script, thinking, cap);
                producer.done(script.finish, usage, Timings::default());
                producer.end();
            });
            Ok(stream)
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

// The normaliser: `conformance/normalize.json`'s rules, as the Python
// conformance harness applies them (`prototype/basalt-conformance`
// `normalize.rs`), copied from `openai_lc1.rs`.

/// One `id_patterns` entry: a literal prefix and a character class, the shape
/// every pattern in `normalize.json` has (`^resp_[0-9a-f]+$` and friends).
struct IdPattern {
    prefix: String,
    charset: String,
}

/// Whether every character of `rest` lies in a `start-end` range of `charset`.
fn charset_matches(rest: &str, charset: &str) -> bool {
    let chars: Vec<char> = charset.chars().collect();
    !rest.is_empty()
        && rest.chars().all(|c| {
            chars
                .chunks(3)
                .any(|range| range.len() == 3 && range[0] <= c && c <= range[2])
        })
}

/// Parse one pattern: `^prefix[charset]+$`.
fn parse_pattern(pattern: &str) -> Option<IdPattern> {
    let body = pattern.strip_prefix('^')?.strip_suffix('$')?;
    let open = body.find('[')?;
    let close = body.find(']')?;
    if close < open {
        return None;
    }
    Some(IdPattern {
        prefix: body[..open].to_string(),
        charset: body[open + 1..close].to_string(),
    })
}

fn matches(pattern: &IdPattern, value: &str) -> bool {
    value
        .strip_prefix(&pattern.prefix)
        .is_some_and(|rest| charset_matches(rest, &pattern.charset))
}

/// The normaliser of one scenario: its `mask_keys` blanked to `<masked>` and
/// its ids numbered `<id:N>` in first-seen order. The id map is held across the
/// scenario's steps, so a second request's answer carries `<id:2>` as the
/// golden does.
struct Normalizer {
    mask_keys: Vec<String>,
    patterns: Vec<IdPattern>,
    ids: HashMap<String, usize>,
    next_id: usize,
}

impl Normalizer {
    fn load() -> Self {
        let rules = load_json("normalize.json");
        let mask_keys = rules
            .get("mask_keys")
            .and_then(Value::as_array)
            .map(|keys| keys.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let patterns = rules
            .get("id_patterns")
            .and_then(Value::as_array)
            .map(|pats| {
                pats.iter()
                    .filter_map(Value::as_str)
                    .filter_map(parse_pattern)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            mask_keys,
            patterns,
            ids: HashMap::new(),
            next_id: 0,
        }
    }

    fn normalize(&mut self, value: &Value) -> Value {
        match value {
            Value::String(text) => match self.id_of(text) {
                Some(n) => Value::String(format!("<id:{n}>")),
                None => Value::String(text.clone()),
            },
            Value::Array(items) => Value::Array(items.iter().map(|item| self.normalize(item)).collect()),
            Value::Object(map) => {
                let mut out = serde_json::Map::new();
                // The golden's `<id:N>` numbers follow sorted-key order (the
                // harness records its ids that way), so the walk - and with it
                // the numbering - sorts the keys.
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                for (key, val) in entries {
                    if self.mask_keys.iter().any(|masked| masked == key) {
                        let kind = match val {
                            Value::Null => "null",
                            Value::Bool(_) => "bool",
                            Value::Number(_) => "number",
                            Value::String(_) => "string",
                            Value::Array(_) => "array",
                            Value::Object(_) => "object",
                        };
                        out.insert(key.clone(), Value::String(format!("<masked:{kind}>")));
                    } else {
                        out.insert(key.clone(), self.normalize(val));
                    }
                }
                Value::Object(out)
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
        }
    }

    fn id_of(&mut self, text: &str) -> Option<usize> {
        if !self.patterns.iter().any(|pattern| matches(pattern, text)) {
            return None;
        }
        if let Some(&seen) = self.ids.get(text) {
            return Some(seen);
        }
        self.next_id += 1;
        self.ids.insert(text.to_string(), self.next_id);
        Some(self.next_id)
    }
}

// The SSE reader: the reference harness's (`prototype/basalt-conformance`
// `sse.rs`), each frame as `{"event": ..., "data": ...}` with `data` parsed as
// JSON or kept as the text it was.

fn parse_sse(body: &str) -> Vec<Value> {
    let mut events = Vec::new();
    let mut event: Option<String> = None;
    let mut data: Option<String> = None;
    let mut data_seen = false;
    for line in sse_lines(body) {
        if line.is_empty() {
            if data_seen {
                events.push(event_value(event.as_deref(), data.take().unwrap_or_default()));
            }
            event = None;
            data = None;
            data_seen = false;
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => event = Some(value.to_string()),
            "data" => {
                data_seen = true;
                match data.take() {
                    Some(mut held) => {
                        held.push('\n');
                        held.push_str(value);
                        data = Some(held);
                    }
                    None => data = Some(value.to_string()),
                }
            }
            _ => {}
        }
    }
    if data_seen {
        events.push(event_value(event.as_deref(), data.unwrap_or_default()));
    }
    events
}

fn event_value(event: Option<&str>, data: String) -> Value {
    let parsed = serde_json::from_str::<Value>(&data).unwrap_or_else(|_| Value::String(data));
    json!({ "event": event, "data": parsed })
}

fn sse_lines(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            out.push(&body[start..i]);
            if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < body.len() {
        out.push(&body[start..]);
    }
    out
}

// The rig.

fn conformance_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../conformance")
        .join(rel)
}

fn load_json(rel: &str) -> Value {
    let path = conformance_path(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad json in {}: {e}", path.display()))
}

/// A server whose scripted engine is up, with the scenario's model served.
async fn raised(backend: Arc<GoldenBackend>) -> TestServer {
    let server = TestServer::start(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// Drive one scenario against the server and compare every step's answer -
/// normalised - with the golden's recorded body and status. The golden's own
/// shape decides the reading: an array of frames when the step streamed, one
/// JSON body otherwise. A step with `raw_body` sends those bytes as they are.
async fn compare_scenario(server: &TestServer, scenario: &Value, golden: &Value, normalizer: &mut Normalizer) {
    let steps = scenario["steps"].as_array().expect("the scenario has steps");
    let goldens = golden["steps"].as_array().expect("the golden has steps");
    assert_eq!(steps.len(), goldens.len(), "one golden step per scenario step");
    for (index, (step, golden_step)) in steps.iter().zip(goldens).enumerate() {
        let path = step["path"].as_str().expect("the step has a path");
        let want_status = u16::try_from(golden_step["status"].as_u64().expect("a status")).expect("a u16 status");
        let request = match step.get("raw_body") {
            Some(Value::String(raw)) => raw.clone().into_bytes(),
            _ => step["body"].to_string().into_bytes(),
        };
        let streamed = step.get("body").and_then(|body| body.get("stream")).is_some_and(truthy);
        assert_eq!(
            streamed,
            golden_step["body"].is_array(),
            "step {index}: the golden's shape and the request's `stream` agree"
        );
        let req = server.build_post(path, request, &[("content-type", "application/json")]);
        let response = server.response(req).await;
        assert_eq!(response.status().as_u16(), want_status, "step {index} status");
        let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
        let answer = if streamed {
            let frames = parse_sse(&String::from_utf8_lossy(&bytes));
            Value::Array(frames.iter().map(|frame| normalizer.normalize(frame)).collect())
        } else {
            let body: Value = serde_json::from_slice(&bytes).expect("a json body");
            normalizer.normalize(&body)
        };
        let wanted = &golden_step["body"];
        assert_eq!(answer, *wanted, "step {index}: the answer");
    }
}

/// Python's truthiness, the way `serve/handler.py` 1053 reads `stream`.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_none_or(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

// The goldens.

/// `060-responses-text`: a plain question, answered with the mock's thinking
/// and its answer, collected into one response.
#[tokio::test]
async fn golden_060_responses_text() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/060-responses-text.json"),
        &load_json("golden/python/060-responses-text.json"),
        &mut normalizer,
    )
    .await;
}

/// `061-responses-stream`: the same answer streamed - the opening events, the
/// thinking and the answer a character at a time, then `response.completed`.
#[tokio::test]
async fn golden_061_responses_stream() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/061-responses-stream.json"),
        &load_json("golden/python/061-responses-stream.json"),
        &mut normalizer,
    )
    .await;
}

/// `062-responses-instructions`: `instructions` join the conversation; the
/// answer is the mock's, the request echoed back as sent.
#[tokio::test]
async fn golden_062_responses_instructions() {
    let server = raised(GoldenBackend::new(vec![Script {
        usage: usage(262, 56),
        ..DEFAULT_SCRIPT
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/062-responses-instructions.json"),
        &load_json("golden/python/062-responses-instructions.json"),
        &mut normalizer,
    )
    .await;
}

/// `063-responses-max-output-tokens`: the cap cuts the answer short - an
/// `incomplete` message item and `incomplete_details`.
#[tokio::test]
async fn golden_063_responses_max_output_tokens() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "Thinking a",
        call: None,
        usage: usage(40, 10),
        finish: FinishReason::Length,
        error: None,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/063-responses-max-output-tokens.json"),
        &load_json("golden/python/063-responses-max-output-tokens.json"),
        &mut normalizer,
    )
    .await;
}

/// `064-responses-tool`: a function call, collected and streamed - the
/// arguments stream as the engine's incremental pieces and the item closes
/// `completed` because its text parses whole.
#[tokio::test]
async fn golden_064_responses_tool() {
    let call = weather(
        &["{", "\"city\":", "\"", "P", "a", "r", "i", "s", "\"", "}"],
        usage(1301, 96),
        FinishReason::ToolCalls,
    );
    let server = raised(GoldenBackend::new(vec![call.clone(), call])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/064-responses-tool.json"),
        &load_json("golden/python/064-responses-tool.json"),
        &mut normalizer,
    )
    .await;
}

/// `065-responses-reasoning`: `reasoning.effort` low; the thinking arrives as a
/// `reasoning` item beside the answer.
#[tokio::test]
async fn golden_065_responses_reasoning() {
    let server = raised(GoldenBackend::new(vec![Script {
        usage: usage(175, 56),
        ..DEFAULT_SCRIPT
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/065-responses-reasoning.json"),
        &load_json("golden/python/065-responses-reasoning.json"),
        &mut normalizer,
    )
    .await;
}

/// `066-responses-id-404`: the server keeps no responses, so the `POST` to a
/// response id answers the stateless 404 before anything else (`serve/handler.py`
/// 669-671).
#[tokio::test]
async fn golden_066_responses_id_404() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    let golden = load_json("golden/python/066-responses-id-404.json");
    compare_scenario(
        &server,
        &load_json("scenarios/066-responses-id-404.json"),
        &golden,
        &mut normalizer,
    )
    .await;
    // The prefix branch (`serve/handler.py` 668-671): every POST whose path
    // starts with `/v1/responses/` answers this same stateless 404, at any
    // depth - a `/x/cancel` two-segment path included.
    let req = server.build_post(
        "/v1/responses/resp_abc123/cancel",
        b"{}".to_vec(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        404,
        response.status().as_u16(),
        "a two-segment path under /v1/responses/ is the stateless 404 (handler 668-671)"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(golden["steps"][0]["body"], body, "the same body as the one-segment 404");
}

/// The trailing slash is not the prefix branch: `request_path` strips the
/// slashes before anything is compared (`serve/handler.py` 109-113), so
/// `POST /v1/responses/` is `POST /v1/responses` and the plain route answers
/// it - here the missing-`input` 400 the same body gets on the plain path
/// (the wording `067-responses-errors` step 1 pins).
#[tokio::test]
async fn a_trailing_slash_is_the_plain_route() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let req = server.build_post(
        "/v1/responses/",
        json!({ "model": MODEL }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        400,
        response.status().as_u16(),
        "the plain /v1/responses answer, not the stateless 404"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        "input is required: a string or an array of input items",
        body["error"]["message"].as_str().expect("the error message"),
        "the missing-input 400 of the plain route (golden 067 step 1)"
    );
}

/// `067-responses-errors`: the errors before the answer - Python's `json` words
/// for a broken body, the missing `input`, the single-model fallback answering
/// an unknown name (`serve/handler.py` 806-810), an unsupported item type, and
/// the empty model name's 404.
#[tokio::test]
async fn golden_067_responses_errors() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/067-responses-errors.json"),
        &load_json("golden/python/067-responses-errors.json"),
        &mut normalizer,
    )
    .await;
}

/// `068-responses-custom-tool`: a custom tool call, collected: its pieces join
/// into the item's `input`.
#[tokio::test]
async fn golden_068_responses_custom_tool() {
    let server = raised(GoldenBackend::new(vec![write_file(&["hello file"], usage(1329, 101))])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/068-responses-custom-tool.json"),
        &load_json("golden/python/068-responses-custom-tool.json"),
        &mut normalizer,
    )
    .await;
}

/// `080-responses-input-items`: an `input` of conversation items; the answer is
/// a thinking pass and its reply.
#[tokio::test]
async fn golden_080_responses_input_items() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "Easy.",
        content: "Two plus two is four.",
        call: None,
        usage: usage(328, 37),
        finish: FinishReason::Stop,
        error: None,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/080-responses-input-items.json"),
        &load_json("golden/python/080-responses-input-items.json"),
        &mut normalizer,
    )
    .await;
}

/// `081-responses-tool-round-trip`: the conversation carries a `function_call`
/// and its output; the answer names the tool's result.
#[tokio::test]
async fn golden_081_responses_tool_round_trip() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "Done.",
        content: "Sunny and 21C in Paris.",
        call: None,
        usage: usage(1483, 39),
        finish: FinishReason::Stop,
        error: None,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/081-responses-tool-round-trip.json"),
        &load_json("golden/python/081-responses-tool-round-trip.json"),
        &mut normalizer,
    )
    .await;
}

/// `082-responses-tool-choice-required`: a forced call the model cuts short -
/// the item closes `incomplete` inside a `completed` response.
#[tokio::test]
async fn golden_082_responses_tool_choice_required() {
    let server = raised(GoldenBackend::new(vec![weather(
        &["{"],
        usage(1138, 26),
        FinishReason::Stop,
    )]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/082-responses-tool-choice-required.json"),
        &load_json("golden/python/082-responses-tool-choice-required.json"),
        &mut normalizer,
    )
    .await;
}

/// `083-responses-tool-choice-named`: the same forced call named as an object;
/// the answer is `082`'s.
#[tokio::test]
async fn golden_083_responses_tool_choice_named() {
    let server = raised(GoldenBackend::new(vec![weather(
        &["{"],
        usage(1138, 27),
        FinishReason::Stop,
    )]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/083-responses-tool-choice-named.json"),
        &load_json("golden/python/083-responses-tool-choice-named.json"),
        &mut normalizer,
    )
    .await;
}

/// `084-responses-tool-choice-none`: `tool_choice: none` offers no tools; the
/// answer is a plain message.
#[tokio::test]
async fn golden_084_responses_tool_choice_none() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "The weather is sunny.",
        call: None,
        usage: usage(46, 22),
        finish: FinishReason::Stop,
        error: None,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/084-responses-tool-choice-none.json"),
        &load_json("golden/python/084-responses-tool-choice-none.json"),
        &mut normalizer,
    )
    .await;
}

/// `085-responses-custom-tool-stream`: a custom call streamed - the input
/// arrives as one `custom_tool_call_input.delta` and closes whole.
#[tokio::test]
async fn golden_085_responses_custom_tool_stream() {
    let server = raised(GoldenBackend::new(vec![write_file(
        &["hello stream"],
        usage(1329, 103),
    )]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/085-responses-custom-tool-stream.json"),
        &load_json("golden/python/085-responses-custom-tool-stream.json"),
        &mut normalizer,
    )
    .await;
}

/// `086-responses-incomplete-stream`: the cap cuts the answer short mid-stream -
/// an `incomplete` message item and `response.incomplete`.
#[tokio::test]
async fn golden_086_responses_incomplete_stream() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "This a",
        call: None,
        usage: usage(40, 6),
        finish: FinishReason::Length,
        error: None,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/086-responses-incomplete-stream.json"),
        &load_json("golden/python/086-responses-incomplete-stream.json"),
        &mut normalizer,
    )
    .await;
}

/// The cap's count, held to its arithmetic: a cap that cuts inside the
/// thinking counts only the tokens the engine produced before the cut.
///
/// The mock's default thinking, "Thinking about it." - 18 bytes, the byte
/// tokenizer's one id per byte - under a cap of 10: the engine emits the
/// first 10 tokens of the script, "Thinking a", and stops on the cap
/// (`serve/engine/mock.py` 77: `for t in script[:max_new]`), so the
/// `</think>` never completes and the parser never leaves the reasoning
/// state. The service loop tallies every token the engine gives it - the
/// 10th token, the one that hits the cap, is yielded and counted before the
/// loop ends with the finish still "length" (`serve/service.py` 1980-2011,
/// 1742) - so the count is
///
///     min(10, 18 + 8) = 10
///
/// not the script's whole 26.
#[tokio::test]
async fn a_cap_cutting_the_thinking_counts_only_what_was_produced() {
    let (count, text) = capped_reply("Thinking about it.", 10).await;
    assert_eq!(
        Some(10),
        count,
        "the cap cut the thinking at 10 of its 26 reasoning-state tokens"
    );
    assert_eq!(
        "Thinking a", text,
        "the rig emitted the cap's cut, not the script's whole thinking"
    );
}

/// The cap is bytes, as the byte tokenizer counts them, for the emission and
/// the count alike: a cap of 3 inside `"\u{dc}ber"` is the two bytes of the
/// `\u{dc}` and one more - `"\u{dc}b"`, counted 3 - not three characters.
#[tokio::test]
async fn a_cap_is_bytes_for_the_emission_and_the_count() {
    let (count, text) = capped_reply("\u{dc}ber alles.", 3).await;
    assert_eq!(Some(3), count);
    assert_eq!("\u{dc}b", text);
}

/// A thinking-on reply of `reasoning` under `max_output_tokens: cap`: its
/// reported reasoning count and the thinking text it emitted.
async fn capped_reply(reasoning: &'static str, cap: u32) -> (Option<u64>, String) {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning,
        content: "Hello from the mock engine.",
        call: None,
        usage: usage(246, cap),
        finish: FinishReason::Length,
        error: None,
    }]))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi", "max_output_tokens": cap })
            .to_string()
            .into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(200, response.status().as_u16());
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    (
        body["usage"]["output_tokens_details"]["reasoning_tokens"].as_u64(),
        body["output"][0]["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
    )
}

/// The rig's cap model is narrow on purpose: a cap at the very end of the
/// thinking text is modelled (all of it, counted whole), and a cap that
/// would cut into the closing tag, past it into the answer, or anywhere in a
/// reply with a call, panics by name - those spend tag and marker bytes the
/// rig does not emit (`serve/engine/mock.py` 77).
#[test]
fn the_rig_models_a_cap_only_inside_the_thinking() {
    assert_eq!(18, scripted_reasoning_tokens(&DEFAULT_SCRIPT, true, 18));
    for cap in [19, 26, 30] {
        let refused = std::panic::catch_unwind(|| scripted_reasoning_tokens(&DEFAULT_SCRIPT, true, cap));
        let message = refused.expect_err("a cap past the thinking text panics");
        let text = message.downcast_ref::<String>().map(String::as_str).unwrap_or_default();
        assert!(text.contains(UNMODELLED_CAP), "cap {cap}: {text}");
    }
    let with_call = Script {
        reasoning: "",
        call: Some(Call {
            lead: "\n",
            name: "get_weather",
            pieces: &[],
        }),
        ..DEFAULT_SCRIPT
    };
    for thinking in [true, false] {
        let refused = std::panic::catch_unwind(|| scripted_reasoning_tokens(&with_call, thinking, 5));
        let message = refused.expect_err("a capped reply with a call panics");
        let text = message.downcast_ref::<String>().map(String::as_str).unwrap_or_default();
        assert!(text.contains(UNMODELLED_CAP), "thinking {thinking}: {text}");
    }
}

/// `087-responses-previous-response-id`: a stateless server refuses
/// `previous_response_id` (`serve/api/responses.py` `check_request`).
#[tokio::test]
async fn golden_087_responses_previous_response_id() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/087-responses-previous-response-id.json"),
        &load_json("golden/python/087-responses-previous-response-id.json"),
        &mut normalizer,
    )
    .await;
}

/// `088-responses-background`: a stateless server refuses `background`.
#[tokio::test]
async fn golden_088_responses_background() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/088-responses-background.json"),
        &load_json("golden/python/088-responses-background.json"),
        &mut normalizer,
    )
    .await;
}

/// `089-responses-max-output-tokens`: a `max_output_tokens` that is not a
/// positive whole number is refused.
#[tokio::test]
async fn golden_089_responses_max_output_tokens() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/089-responses-max-output-tokens.json"),
        &load_json("golden/python/089-responses-max-output-tokens.json"),
        &mut normalizer,
    )
    .await;
}

// The refusals and the failures: the answers the routes give when the engine
// or the room refuses, as Python gives them (`serve/handler.py` 418-433,
// 855-877, 1226-1230).

/// Drives one streamed request and returns its frames.
async fn stream(server: &TestServer, input: &str) -> Vec<Value> {
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": input, "stream": true })
            .to_string()
            .into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(200, response.status().as_u16(), "the stream opens");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    parse_sse(&String::from_utf8_lossy(&bytes))
}

/// The script of a mid-stream refusal: a piece of the answer, then the engine
/// that will not end (`EngineError::Stuck`, `serve/engine/errors.py`): Python
/// raises it from the run, the items loop does not catch it, and the `do_POST`
/// arm answers it (`serve/handler.py` 876-877) - through `_json` into
/// `_stream_error` once the headers are out (428-430).
fn stuck_script() -> Script {
    Script {
        reasoning: "",
        content: "a piece of the answer",
        call: None,
        usage: usage(10, 5),
        finish: FinishReason::Stop,
        error: Some(EngineError::Stuck { pid: 4242 }),
    }
}

/// C, after the stream opened: the engine that will not end is an engine
/// failure, not a refusal - the items loop's arms answer `response.failed`
/// with the `server_error` code (`serve/handler.py` 1226-1230), and once the
/// answer opened the stream never carries the bare `event: error` frame.
#[tokio::test]
async fn a_mid_stream_stuck_answers_response_failed() {
    let server = raised(GoldenBackend::new(vec![stuck_script()])).await;
    let frames = stream(&server, "hi").await;
    let failed = frames
        .iter()
        .find(|frame| frame["event"] == "response.failed")
        .expect("response.failed (handler 1226-1230)");
    assert_eq!(
        Value::String("server_error".into()),
        failed["data"]["response"]["error"]["code"]
    );
    assert!(
        !frames.iter().any(|frame| frame["event"] == "error"),
        "never a bare frame once the answer opened: {frames:?}"
    );
}

/// B and C, the engine's own 5xx: a `Failed` that is not a death is still an
/// engine failure - mid-stream the loop's arms answer it `response.failed`
/// with the `server_error` code (`serve/handler.py` 1134, 1226-1230), never
/// the bare frame and never the engine's own type.
#[tokio::test]
async fn a_mid_stream_engine_failure_answers_response_failed() {
    let server = raised(GoldenBackend::new(vec![failed_script(500)])).await;
    let frames = stream(&server, "hi").await;
    let failed = frames
        .iter()
        .find(|frame| frame["event"] == "response.failed")
        .expect("response.failed (handler 1134, 1226-1230)");
    assert_eq!(
        Value::String("server_error".into()),
        failed["data"]["response"]["error"]["code"],
        "the loop's code, not the engine's own type"
    );
    assert!(
        !frames.iter().any(|frame| frame["event"] == "error"),
        "never a bare frame once the answer opened: {frames:?}"
    );
}

/// The scripted engine's failure at a status of its own.
fn failed_script(status: u16) -> Script {
    Script {
        reasoning: "",
        content: "a piece of the answer",
        call: None,
        usage: usage(10, 5),
        finish: FinishReason::Stop,
        error: Some(EngineError::Failed {
            status: Some(status),
            kind: "internal_error".to_string(),
            message: "the engine failed the request".to_string(),
        }),
    }
}

/// LOW d, before any frame: a refusal that lands after the headers went out
/// but before the first event is the single bare `event: error` frame - no
/// `response.created`, no `response.failed` (`serve/handler.py` 418-430). The
/// cold server's load holds the grant past the queue beat, so the headers go
/// out first and the wait's refusal rides the stream.
#[tokio::test]
async fn a_refusal_before_any_frame_is_the_single_error_frame() {
    let backend = GoldenBackend::slow(
        vec![Script {
            reasoning: "",
            content: "",
            call: None,
            usage: usage(0, 0),
            finish: FinishReason::Stop,
            error: None,
        }],
        Duration::from_secs(30),
    );
    let server = TestServer::start_cold_with(&[MODEL], vec![backend], |cfg| {
        cfg.control_wait = Duration::from_millis(300);
        cfg.queue_beat = Duration::from_millis(50);
    })
    .await
    .expect("the server starts");
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi", "stream": true })
            .to_string()
            .into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(200, response.status().as_u16(), "the headers went out on the beat");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let frames = parse_sse(&String::from_utf8_lossy(&bytes));
    assert_eq!(1, frames.len(), "the single frame: {frames:?}");
    assert_eq!(Value::String("error".into()), frames[0]["event"]);
    assert_eq!(Value::Null, frames[0]["data"]["code"]);
    assert!(!frames.iter().any(|frame| frame["event"] == "response.created"));
}

/// LOW d, mid-stream failure: the engine dying after the stream opened is the
/// items loop's `EngineDied` (`serve/handler.py` 1226-1227) - `response.failed`
/// with the `server_error` code and the message the API's `died()` wraps with
/// the restart hint (`flowtilla-api` errors).
#[tokio::test]
async fn a_mid_stream_engine_death_answers_response_failed() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "",
        call: None,
        usage: usage(0, 0),
        finish: FinishReason::Stop,
        error: Some(EngineError::Died {
            note: "exit status 1".to_string(),
        }),
    }]))
    .await;
    let frames = stream(&server, "hi").await;
    let failed = frames
        .iter()
        .find(|frame| frame["event"] == "response.failed")
        .expect("response.failed (handler 1226-1227)");
    assert_eq!(
        Value::String("server_error".into()),
        failed["data"]["response"]["error"]["code"],
        "the loop passes server_error"
    );
    let message = failed["data"]["response"]["error"]["message"]
        .as_str()
        .expect("the message");
    assert!(message.contains("exit status 1"), "the death note: {message}");
    assert!(
        message.contains("; the next request restarts it"),
        "the restart hint of died(): {message}"
    );
}

/// LOW b: a server-side cancel never writes `response.completed` - Python
/// skips `asm.finish` on it (`serve/handler.py` 1166-1167: the finish rides
/// only when `done["finish"] != "cancel"`), and the stream simply ends after
/// the last event. The script carries a thinking block - the rig's engine
/// reports its reasoning count at the `DONE` even here, and a content-only
/// script with thinking on is a shape the rig does not model; the cancel
/// skips the finish, so the count never rides the stream.
#[tokio::test]
async fn a_cancelled_stream_carries_no_completed_event() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "Done.",
        content: "cut short",
        call: None,
        usage: usage(5, 3),
        finish: FinishReason::Cancel,
        error: None,
    }]))
    .await;
    let frames = stream(&server, "hi").await;
    assert!(
        frames.iter().any(|frame| frame["event"] == "response.created"),
        "the stream opened: {frames:?}"
    );
    assert!(
        !frames.iter().any(|frame| frame["event"] == "response.completed"),
        "handler 1166-1167 skips the finish on a cancel: {frames:?}"
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame["event"] == "response.output_text.delta"),
        "the deltas still went out, and the stream ends after them (handler 1166-1167): {frames:?}"
    );
}

// Item 1: the body errors of a nested path in the two-key shape.

/// Python's `do_POST` answers a broken body differently by path: the
/// `responses_error_body` only for the exact `/v1/responses`, the two-key
/// `{"error": {"type": "invalid_request_error", "message": ...}}` for every
/// deeper path (`serve/handler.py` 857-866) - the bad JSON, the non-object
/// body (`raise ValueError("send a JSON object")` at 660, before the prefix
/// branch at 668) and the 413 alike.
#[tokio::test]
async fn a_nested_path_answers_body_errors_in_the_two_key_shape() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let req = server.build_post(
        "/v1/responses/abc",
        b"{not json".to_vec(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(400, response.status().as_u16());
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        json!({"error": {"type": "invalid_request_error",
                 "message": "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"}}),
        body,
        "handler 863-866: the two-key shape on a nested path"
    );

    let req = server.build_post(
        "/v1/responses/abc",
        b"[]".to_vec(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(400, response.status().as_u16());
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        json!({"error": {"type": "invalid_request_error", "message": "send a JSON object"}}),
        body,
        "the non-object body, in the two-key shape (handler 660, 863-866)"
    );
}

/// Item 4a: a UTF-8 BOM is stripped before the parse, as the Python's
/// `json.loads` on bytes strips it (`json.detect_encoding`): the body below is
/// the plain missing-`input` 400, not a parse error.
#[tokio::test]
async fn a_utf8_bom_prefix_is_stripped_like_the_pythons_decode() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let mut raw = vec![0xEF, 0xBB, 0xBF];
    raw.extend_from_slice(br#"{"model": "basalt"}"#);
    let req = server.build_post("/v1/responses", raw, &[("content-type", "application/json")]);
    let response = server.response(req).await;
    assert_eq!(400, response.status().as_u16());
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        "input is required: a string or an array of input items",
        body["error"]["message"].as_str().expect("the message"),
        "the BOM came off and the body parsed"
    );
}

/// Item 4b: a `NaN` on its own line is reported at its own line and character
/// - the Python counts line, column and char off the whole document
/// (`json/decoder.py`'s `JSONDecodeError`), not off a column within a line.
#[tokio::test]
async fn a_multi_line_nan_body_is_reported_at_its_own_line() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let raw = "{\n  \"model\": \"basalt\",\n  \"temperature\": NaN\n}";
    let req = server.build_post(
        "/v1/responses",
        raw.as_bytes().to_vec(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(400, response.status().as_u16());
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        "Expecting value: line 3 column 18 (char 40)",
        body["error"]["message"].as_str().expect("the message"),
        "the N sits at line 3 column 18, character 40 of the document"
    );
}

/// LOW a: a rest made only of slashes is the plain route - the Python rstrips
/// the slashes before it looks at the path (`serve/handler.py` 109-113), so
/// `/v1/responses//` is `/v1/responses` and answers the missing-`input` 400.
#[tokio::test]
async fn a_slashes_only_rest_is_the_plain_route() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let req = server.build_post(
        "/v1/responses//",
        json!({ "model": "basalt" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        400,
        response.status().as_u16(),
        "the plain route's answer, not the stateless 404"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        "input is required: a string or an array of input items",
        body["error"]["message"].as_str().expect("the message"),
        "the missing-input 400 of the plain route"
    );
}

// The refusal rig of `tests/refusals.rs`, over the Responses routes: a load
// refused for RAM (A) and the `_nowhere` refusal of the model whose only card
// an outside process holds (C).

/// The need a previous start measured for A (R4.1's scalar, R4.3's memory).
const NEED_MIB: u64 = 60_000;
/// The machine's available RAM, under the floor.
const AVAILABLE_MIB: u64 = 1_000;
/// The outside process holding C's card.
const OUTSIDE_PID: u32 = 777;
const OUTSIDE_HELD_MIB: u64 = 8_000;

/// One card of the machine reading, as NVML reads it.
fn card(index: u32, processes: Vec<GpuProcess>) -> CardReading {
    CardReading {
        nvml_index: index,
        cuda_index: Some(index),
        total_mib: Some(16_384),
        free_mib: Some(12_000),
        processes: Some(processes),
    }
}

/// The two-card reading of `tests/refusals.rs`: card 0 free, card 1 held by
/// the outside process, the RAM under the floor.
fn reading() -> Snapshot {
    Snapshot {
        taken_at: Instant::now(),
        cards: vec![
            card(0, Vec::new()),
            card(
                1,
                vec![GpuProcess {
                    pid: OUTSIDE_PID,
                    used_mib: Some(OUTSIDE_HELD_MIB),
                }],
            ),
        ],
        available_ram_mib: Some(AVAILABLE_MIB),
    }
}

/// The refusal server of `tests/refusals.rs`: two cold models - A carrying the
/// need the room check refuses on, C the placed model whose only card the
/// outside process holds.
fn refusal_server() -> (RouterHandle, Router) {
    refusal_server_with(Duration::from_secs(3600))
}

/// The refusal server whose queue beat is `beat`: a beat that ran out before
/// the router answered is what commits the stream's headers, and the refusal
/// that lands after it rides the stream instead of the status code.
fn refusal_server_with(beat: Duration) -> (RouterHandle, Router) {
    let mut setup = Setup::new(Config::default());
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    let mut models: Vec<(ModelId, String)> = Vec::new();
    let (a_model, a_replica) = setup.model("A", 0, Vec::new());
    setup.measured_need(a_replica, NEED_MIB);
    backends.insert(a_replica, fake_backend("A"));
    models.push((a_model, "A".to_string()));
    let placement = setup.placement(0, Some(BTreeSet::from([1_u32])), None);
    let (c_model, c_replica) = setup.model("C", 1, vec![placement]);
    backends.insert(c_replica, fake_backend("C"));
    models.push((c_model, "C".to_string()));
    let handle = setup.spawn(backends, None, Hooks::logging());
    handle.hw(reading()).expect("the reading reaches the actor");
    let cfg = ServerConfig {
        models,
        card_count: 2,
        control_wait: Duration::from_secs(5),
        queue_beat: beat,
        ..ServerConfig::default()
    };
    let app = app(handle.clone(), cfg);
    (handle, app)
}

/// One `POST /v1/responses` through the app, with the answer's header map.
async fn post_responses(app: &Router, body: Value) -> (u16, Value, HeaderMap) {
    let req = Request::builder()
        .method(Method::POST)
        .uri("http://127.0.0.1/v1/responses")
        .header(header::HOST, "127.0.0.1")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("the request builds");
    let response: AxumResponse = app.clone().oneshot(req).await.expect("the app answers");
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), 8 << 20).await.expect("the body reads");
    let text = String::from_utf8_lossy(&bytes).to_string();
    let value = serde_json::from_str::<Value>(&text).unwrap_or_else(|_| Value::String(text));
    (status, value, headers)
}

/// Item 2, before headers: the RAM refusal answers `_starting` (`serve/handler.py`
/// 432-433, caught at 1146-1147): 503, the two-key `server_error` body - not the
/// Responses one - and the `Retry-After` of rule R4.10.
#[tokio::test]
async fn a_ram_refusal_answers_the_starting_shape() {
    let (_handle, app) = refusal_server();
    let (status, body, headers) = post_responses(&app, json!({"model": "A", "input": "hi"})).await;
    assert_eq!(503, status, "{body}");
    assert_eq!(
        headers.get(header::RETRY_AFTER).and_then(|value| value.to_str().ok()),
        Some("5"),
        "the RAM refusal asks for a retry (rule R4.10): {headers:?}"
    );
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": format!(
            "A did not load: A needs {NEED_MIB} MiB of RAM, {AVAILABLE_MIB} MiB available (floor {RAM_FLOOR_DEFAULT_MIB} MiB): not loaded")}}),
        "the two-key body of _starting, not the Responses one"
    );
}

/// A, before headers: the `_nowhere` refusal of the model whose only card an
/// outside process holds is a `GpuBusy` - `_responses`' own arm answers it
/// with the Responses body, type and code `server_error`, the message as it
/// came and no restart hint (`serve/handler.py` 1147-1149) - and no
/// `Retry-After`, which only the RAM refusal carries.
#[tokio::test]
async fn the_nowhere_refusal_answers_the_responses_body() {
    let (_handle, app) = refusal_server();
    let (status, body, headers) = post_responses(&app, json!({"model": "C", "input": "hi"})).await;
    assert_eq!(503, status, "{body}");
    assert_eq!(
        headers.get(header::RETRY_AFTER),
        None,
        "only the RAM refusal asks for a retry: {headers:?}"
    );
    assert_eq!(
        body,
        json!({"error": {"message": format!(
            "C has no card: card 1 held by an outside process (pid {OUTSIDE_PID}, {OUTSIDE_HELD_MIB} MiB)"),
            "param": null,
            "type": "server_error",
            "code": "server_error"}}),
        "{body}"
    );
}

/// A after the stream opened: a refusal whose body carries the `server_error`
/// code - here the load of a cold model failing under the generation - rides
/// `_stream_error` (`serve/handler.py` 421-430): the bare `event: error`
/// frame whose `code` is that body's `error.code`, `server_error`, and no
/// `response.failed`, which is the engine's own death's frame alone. The rig:
/// a beat of 50 ms commits the headers, and the failing load answers at 200 ms
/// - past the beat, inside the wait.
#[tokio::test]
async fn a_load_failure_after_the_stream_opened_carries_the_server_error_code() {
    let backend = GoldenBackend::failing(
        vec![DEFAULT_SCRIPT],
        Duration::from_millis(200),
        EngineError::Died {
            note: "exit status 1".to_string(),
        },
    );
    let server = TestServer::start_cold_with(&[MODEL], vec![backend], |cfg| {
        cfg.control_wait = Duration::from_secs(2);
        cfg.queue_beat = Duration::from_millis(50);
    })
    .await
    .expect("the server starts");
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi", "stream": true })
            .to_string()
            .into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(200, response.status().as_u16(), "the beat committed the headers");
    let bytes = to_bytes(response.into_body(), 8 << 20).await.expect("the body reads");
    let frames = parse_sse(&String::from_utf8_lossy(&bytes));
    let error = frames
        .iter()
        .find(|frame| frame["event"] == "error")
        .expect("the bare error frame (handler 424-426)");
    assert_eq!(
        Value::String("server_error".into()),
        error["data"]["code"],
        "the refusal body's code"
    );
    assert_eq!(Value::String("error".into()), error["data"]["type"]);
    assert!(
        error["data"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("did not load")),
        "the load's own words: {error:?}"
    );
    // Item 2: the router's `EngineDied` is the prepare arm's `(GpuBusy,
    // EngineStarting, EngineStuck, EngineDied)` - `str(e)`, the message as it
    // came and **no** restart hint (`serve/handler.py` 1147-1149). The hint
    // belongs to the chat arm's `_died` (874-875), not to this one.
    assert!(
        !error["data"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("the next request restarts it")),
        "the plain str(e), no restart hint (handler 1147-1149): {error:?}"
    );
    assert!(
        !frames.iter().any(|frame| frame["event"] == "response.failed"),
        "a router refusal is not the engine's death on the stream: {frames:?}"
    );
}

/// B, collected: the engine's 5xx is `EngineError` that is not a death - the
/// collect arm answers it 500 with the Responses body, type and code
/// `server_error` (`serve/handler.py` 1184-1186).
#[tokio::test]
async fn a_collected_engine_failure_5xx_answers_500() {
    let server = raised(GoldenBackend::new(vec![failed_script(500)])).await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(500, response.status().as_u16(), "handler 1184-1186");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["type"]);
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
    assert!(body["error"]["param"].is_null(), "{body}");
    // `str(e)`: the engine's own words, no restart hint and no prefix.
    assert_eq!(
        Value::String("the engine failed the request".into()),
        body["error"]["message"],
        "{body}"
    );
}

/// E1, collected: the engine refusing the request is a plain `ValueError` in
/// Python, answered as `ResponsesError(str(e), "input", ...)` - whose status
/// is 400 whatever the engine's own 4xx was (basalt @ 0db0a4faa
/// `serve/api/responses.py` 39 `status=400`; `serve/handler.py` 1186-1188).
#[tokio::test]
async fn a_collected_engine_refusal_answers_400_whatever_its_4xx() {
    for engine_status in [400_u16, 413, 422] {
        let server = raised(GoldenBackend::new(vec![Script {
            error: Some(EngineError::Failed {
                status: Some(engine_status),
                kind: "invalid_request_error".to_string(),
                message: "prompt (12 tokens) exceeds the context".to_string(),
            }),
            ..failed_script(400)
        }]))
        .await;
        let req = server.build_post(
            "/v1/responses",
            json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
            &[("content-type", "application/json")],
        );
        let response = server.response(req).await;
        assert_eq!(
            400,
            response.status().as_u16(),
            "engine {engine_status}: ResponsesError's status is 400"
        );
        let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
        let body: Value = serde_json::from_slice(&bytes).expect("a json body");
        assert_eq!(Value::String("invalid_request_error".into()), body["error"]["type"]);
        assert_eq!(Value::String("input".into()), body["error"]["param"]);
        assert_eq!(Value::String("context_length_exceeded".into()), body["error"]["code"]);
    }
}

/// B, collected: the engine dying under a collected answer is the collect
/// arm's first (`serve/handler.py` 1181-1183): 503, the Responses body with
/// the `server_error` code and the restart hint the API's `died()` appends.
#[tokio::test]
async fn a_collected_engine_death_answers_503_with_the_hint() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "",
        call: None,
        usage: usage(0, 0),
        finish: FinishReason::Stop,
        error: Some(EngineError::Died {
            note: "exit status 1".to_string(),
        }),
    }]))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(503, response.status().as_u16(), "handler 1181-1183");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["type"]);
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
    let message = body["error"]["message"].as_str().expect("the message");
    assert!(message.contains("exit status 1"), "the death note: {message}");
    assert!(
        message.contains("; the next request restarts it"),
        "the restart hint of died(): {message}"
    );
}

// Item 1: the engine that ran out its bound is a death, not a live failure.

/// Item 1, collected: an engine that ran out its bound mid-answer is silent -
/// `EngineSilent` is an `EngineDied` subclass (`serve/engine/errors.py` 53) -
/// so the collect arm's first answer is the death's: 503, the Responses body
/// with the `server_error` code and the restart hint (`serve/handler.py`
/// 1181-1183), not the 500 of a live engine's failure (1184-1186).
#[tokio::test]
async fn a_collected_timed_out_death_answers_503_with_the_hint() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "",
        call: None,
        usage: usage(0, 0),
        finish: FinishReason::Stop,
        error: Some(EngineError::TimedOut {
            op: "start",
            after_s: 30,
        }),
    }]))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        503,
        response.status().as_u16(),
        "handler 1181-1183: a silent engine is a death, not a 500 failure"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["type"]);
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
    let message = body["error"]["message"].as_str().expect("the message");
    assert!(
        message.contains("did not finish start within 30 s"),
        "the bound the engine ran out: {message}"
    );
    assert!(
        message.contains("; the next request restarts it"),
        "the restart hint of died(): {message}"
    );
}

// Item 2, collected: the router's EngineDied carries the plain message.

/// Item 2, collected: a cold load that failed is the router's `EngineDied` -
/// the prepare arm's `(GpuBusy, EngineStarting, EngineStuck, EngineDied)`: 503,
/// the Responses body, type and code `server_error`, the message as it came and
/// **no** restart hint (`serve/handler.py` 1147-1149). The hint belongs to the
/// chat arm's `_died` (874-875), which this route does not share.
#[tokio::test]
async fn a_collected_router_death_answers_the_plain_message() {
    let backend = GoldenBackend::failing(
        vec![DEFAULT_SCRIPT],
        Duration::from_millis(50),
        EngineError::Died {
            note: "exit status 1".to_string(),
        },
    );
    let server = TestServer::start_cold_with(&[MODEL], vec![backend], |cfg| {
        cfg.control_wait = Duration::from_secs(2);
    })
    .await
    .expect("the server starts");
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(503, response.status().as_u16(), "{response:?}");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["type"]);
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
    let message = body["error"]["message"].as_str().expect("the message");
    assert!(message.contains("did not load"), "the load's own words: {message}");
    assert!(
        !message.contains("the next request restarts it"),
        "the plain str(e), no restart hint (handler 1147-1149): {message}"
    );
}

// Item 3: the engine error at the generation's start - after the grant, before
// any event - which Python's `primed` answers before the stream opens
// (`serve/prompt.py` 136-162): a `ValueError` re-raised at once as the 500 of
// the `do_POST` arm (851-856), a dead engine held to raise inside the replay.

/// Item 3, collected: the engine's 5xx at the generation's start is an
/// `EngineError` the `primed` count re-raises before any header, which the
/// `do_POST` arm answers 500 with the Responses body (`serve/handler.py`
/// 851-856) - not the shared table's 503.
#[tokio::test]
async fn a_start_engine_failure_collected_answers_500() {
    let server = raised(GoldenBackend::failing_generate(
        vec![DEFAULT_SCRIPT],
        EngineError::Failed {
            status: Some(500),
            kind: "internal_error".to_string(),
            message: "the engine failed the request".to_string(),
        },
    ))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        500,
        response.status().as_u16(),
        "handler 851-856: the start-time EngineError is 500, not the table's 503"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["type"]);
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("the engine failed the request")),
        "{body}"
    );
}

/// Item 3, streamed: the same start-time 5xx is answered before the stream
/// opens - the `primed` count re-raises it before `_sse()` - so it is the 500
/// JSON of the `do_POST` arm (851-856), not a 200 SSE and not the table's 503.
#[tokio::test]
async fn a_start_engine_failure_streamed_answers_500() {
    let server = raised(GoldenBackend::failing_generate(
        vec![DEFAULT_SCRIPT],
        EngineError::Failed {
            status: Some(500),
            kind: "internal_error".to_string(),
            message: "the engine failed the request".to_string(),
        },
    ))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi", "stream": true })
            .to_string()
            .into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        500,
        response.status().as_u16(),
        "handler 851-856: the start-time EngineError is 500 before the stream opens"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
}

/// Item 3, collected: the engine's 4xx at the generation's start is the
/// request's fault. Python raises it as a plain `ValueError` (`request_err`,
/// basalt @ 0db0a4faa `serve/engine/process.py` 200-209), not an
/// `EngineError`, so `primed` re-raises it and `_responses`' own `ValueError`
/// arm answers it 400 with the `input` param, the context code when the
/// message names the context (`serve/handler.py` 1175-1177) - not the
/// `do_POST` arm's 500.
#[tokio::test]
async fn a_start_engine_4xx_answers_400_with_the_input_param() {
    let server = raised(GoldenBackend::failing_generate(
        vec![DEFAULT_SCRIPT],
        EngineError::Failed {
            status: Some(400),
            kind: "invalid_request_error".to_string(),
            message: "the context is too long".to_string(),
        },
    ))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        400,
        response.status().as_u16(),
        "handler 1175-1177: a start-time engine refusal is the ValueError arm's 400"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("invalid_request_error".into()), body["error"]["type"]);
    assert_eq!(Value::String("input".into()), body["error"]["param"]);
    assert_eq!(Value::String("context_length_exceeded".into()), body["error"]["code"]);
    assert_eq!(
        Value::String("the context is too long".into()),
        body["error"]["message"]
    );
}

/// Item 3, streamed: a dead engine at the generation's start is held by the
/// `primed` count and re-raised inside the replay (`serve/prompt.py` 136-162:
/// a `BaseException` waits for `later`), so - the headers already out - it rides
/// the stream: 200, the opening events, then `response.failed` with the
/// `server_error` code and the restart hint (`serve/handler.py` 1226-1227).
#[tokio::test]
async fn a_start_engine_death_streamed_rides_the_answer() {
    let server = raised(GoldenBackend::failing_generate(
        vec![DEFAULT_SCRIPT],
        EngineError::Died {
            note: "exit status 1".to_string(),
        },
    ))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi", "stream": true })
            .to_string()
            .into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        200,
        response.status().as_u16(),
        "the death is held and rides the stream, not a 503 before it (primed, prompt.py 136-162)"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let frames = parse_sse(&String::from_utf8_lossy(&bytes));
    assert!(
        frames.iter().any(|f| f["event"] == "response.created"),
        "the stream opens: {frames:?}"
    );
    assert!(
        frames.iter().any(|f| f["event"] == "response.in_progress"),
        "created then in_progress (asm.start, responses.py 447-449): {frames:?}"
    );
    let failed = frames
        .iter()
        .find(|f| f["event"] == "response.failed")
        .expect("response.failed (handler 1226-1227)");
    assert_eq!(
        Value::String("server_error".into()),
        failed["data"]["response"]["error"]["code"]
    );
    let message = failed["data"]["response"]["error"]["message"]
        .as_str()
        .expect("the message");
    assert!(message.contains("exit status 1"), "the death note: {message}");
    assert!(
        message.contains("; the next request restarts it"),
        "the restart hint of _died (handler 1226-1227): {message}"
    );
}

/// Item 3, collected, the pin: a dead engine at the generation's start is held
/// by the `primed` count and re-raised inside the replay, and the collect arm
/// answers the death 503 with the restart hint (`serve/handler.py`
/// 1181-1183). Holding it changes the path, not this answer.
#[tokio::test]
async fn a_start_engine_death_collected_answers_503_with_the_hint() {
    let server = raised(GoldenBackend::failing_generate(
        vec![DEFAULT_SCRIPT],
        EngineError::Died {
            note: "exit status 1".to_string(),
        },
    ))
    .await;
    let req = server.build_post(
        "/v1/responses",
        json!({ "model": MODEL, "input": "hi" }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(503, response.status().as_u16(), "handler 1181-1183");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(Value::String("server_error".into()), body["error"]["code"]);
    let message = body["error"]["message"].as_str().expect("the message");
    assert!(message.contains("exit status 1"), "the death note: {message}");
    assert!(
        message.contains("; the next request restarts it"),
        "the restart hint of died(): {message}"
    );
}

/// A body that is only the BOM is not empty: the Python's
/// `json.loads(self._body(...) or b"{}")` (`serve/handler.py` 658) reads the
/// BOM as the body - it is not falsy - and the decode fails on the empty
/// document it strips down to: `Expecting value: line 1 column 1 (char 0)`.
#[tokio::test]
async fn a_bom_only_body_is_not_the_empty_object() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let req = server.build_post(
        "/v1/responses",
        vec![0xEF, 0xBB, 0xBF],
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(400, response.status().as_u16());
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        "Expecting value: line 1 column 1 (char 0)",
        body["error"]["message"].as_str().expect("the message"),
        "the BOM is the body, and the stripped document is empty"
    );
}
