//! The generation surface: what a handler submits to one replica's engine and
//! what comes back (`docs/design.md` §3.2, §5.4). Frozen by phase-2 task P0a
//! (`docs/plan.md` §6): the request going down is [`GenRequest`] (a prompt,
//! the cap, the sampling words, the tools, the grammar, the session key and
//! the reasoning spec), and the stream coming back is [`GenEvent`]: a [`Delta`]
//! per engine step (content, reasoning, tool-call fragments, logprobs) and one
//! [`GenEvent::Done`] carrying the finish reason, the usage and the timings.
//!
//! One request owns one **bounded** token channel. The engine side never awaits
//! it: a request whose channel is full is cancelled as too slow, so one stalled
//! client can never stall the session, the stdout reader or the engine's pipe
//! (`docs/design.md` §3.2). Dropping the [`GenStream`] **before its end** is
//! the Python's `chunks.close()` ahead of `router.leave` (`basalt @ 0db0a4faa,
//! serve/handler.py 1128-1130`): a [`GenState::leave`] - the consumer gone,
//! not merely a cancel the still-present consumer raised. A drop **after** the
//! stream delivered its terminal [`GenEvent`] does nothing: Python's
//! `close()` on an exhausted generator raises no `GeneratorExit`. Either way
//! the engine side reports the end once, through [`GenEvent`].
//!
//! This module depends on nothing but [`crate::outcome`], [`crate::media`],
//! `serde_json` (the raw [`ContentPart::Video`] options) and
//! `flowtilla_config::sampling` (the [`SamplingValue`] of [`Sampling::extra`],
//! the config's own typed sampling
//! value), so [`crate::backend`] can build on
//! it without the two modules forming a cycle
//! (`crates/flowtilla-workspace-checks/tests/cycles.rs`). For the same reason
//! [`Lease`] carries the replica and the generation as plain `u64`: the
//! router's `ReplicaId` and `Generation` are newtypes over `u64`, and the lease
//! crosses the crate boundary as the numbers the grant named.
//!
//! Python: `Service.run`'s chunk generator and its `finally` (`serve/service.py`),
//! and the `SwapEngine.generate` reply hold of `serve/tests/test_router.py`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_config::sampling::SamplingValue;
use tokio::sync::{mpsc, Notify};

use crate::media::ImageSources;
use crate::outcome::EngineError;

/// The fixed capacity of one request's token channel.
///
/// Flowtilla choice: `docs/design.md` §3.2 names the bound's kind but not its
/// number. The engine sends one event per decoded token (a buffering shaper's
/// empty deltas and the keepalives included), so the bound is a length of time:
/// 4096 events is about 10 s of a reader's lag at 400 tok/s. It was 64 (T4.5):
/// at `NemoChonk`'s 300-400 tok/s that was about 0.2 s, a scheduling hiccup, and
/// the too-slow cancel ended the reply as `Cancel`, which `OpenAI` writes as
/// `finish_reason: "stop"`: reasoning, then no answer. A reader more than about
/// 10 s behind is still cancelled as too slow, and its reply ends with the
/// cut-off error (`Producer::done_stopped`), never a clean finish; the server's
/// 60 s write bound separately cuts a reader that stops reading. The channel
/// allocates its blocks as they fill, so an idle bound costs nothing.
pub const TOKEN_CHANNEL_CAPACITY: usize = 4096;

/// How often the bounded waits look again.
///
/// The same 10 ms step the fake's gates poll with
/// ([`GATE_WAIT_S`][crate::fake_api::GATE_WAIT_S]): a `Notify` registration can
/// be missed between the check and the wait, so every bounded wait here polls.
const POLL: Duration = Duration::from_millis(10);

/// One request's right to run on one replica, with the generation its engine
/// was started under (`docs/design.md` §3.2: "a session refuses a lease of an
/// older generation").
///
/// Python: adapted: the Python's `Turn` names its `Service` and a bool
/// `generation` (`serve/router.py` L129-136), so it cannot go stale; design.md
/// §4.1 asks for "no turn on a stale generation", and the lease is where the
/// engine checks it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lease {
    /// The replica the request was granted to (the router's `ReplicaId.0`).
    pub replica: u64,
    /// The generation that replica's engine was started under
    /// (the router's `Generation.0`).
    pub generation: u64,
}

// The request going down (P0a freeze).

/// What a request asks the engine to answer: a prompt in one of the three
/// shapes an engine takes it in.
///
/// Python: the three prompt forms `Service.run` answers with — the rendered
/// text (`PromptText`, `serve/prompt.py` L32-39, sent as `GENT` when the
/// engine's `INFO text_prompt=1` allows text prompts, `docs/design.md` §5.1),
/// the message list before the template (`openai_to_messages`,
/// `serve/frontend.py` L669-675; the template itself is the adapter's,
/// `docs/plan.md` §5) and the token ids (`GEN <ids>`, `docs/design.md` §5.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prompt {
    /// The rendered prompt text (`GENT`; the engine must take text prompts).
    Text(String),
    /// The conversation, for the engine or the adapter to render with its
    /// template.
    Messages(Vec<ChatMessage>),
    /// The prompt as token ids (`GEN <ids>`, `docs/design.md` §5.2).
    Tokens(Vec<u32>),
}

/// One message's role, in the `OpenAI` words.
///
/// Python: the role words `openai_to_messages` takes (`serve/frontend.py`
/// L673-678): `system`, `user`, `assistant` and `tool` (the tool result's
/// role, L635-642). The Anthropic route keeps the `developer` word as sent
/// (`serve/frontend.py` 781-783), so the IR carries it beside the four; the
/// `OpenAI` and Responses routes map `developer` to `system` themselves
/// (`serve/frontend.py` 685-686, `serve/api/responses.py` 202) and never
/// build this variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    /// The system turn.
    System,
    /// The `developer` turn: the Anthropic route's own word, kept as sent.
    /// Qwen4 renders it as a system turn at any position
    /// (`serve/models/qwen4_encoding.py` 156-158), and `_late_system_to_user`
    /// (`serve/frontend.py` 557-560) never turns it, for it turns only the
    /// literal `system`.
    Developer,
    /// The user turn.
    User,
    /// The assistant turn.
    Assistant,
    /// The tool result turn.
    Tool,
}

/// One piece of a message's content.
///
/// Python: the items of `_parts_of` (`serve/frontend.py` L206-216): a string
/// without images is text, else its list of text, image and video items. A
/// document part is the API layer's to read - `expand_documents`
/// (`serve/api/documents.py` 52-70) turns it into its text and image items
/// before the template - so the IR carries the text document's read result as
/// [`ContentPart::Document`] (TR2) and the render frames it into the
/// `<document>` text; the parts that stay frozen are text, image and video
/// (IR-13).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    /// A text part.
    Text(String),
    /// An image part, by URL (the `image_url` item; the encoder path of
    /// `ENC`/`GENI`, `docs/design.md` §5.2).
    Image {
        /// The image's URL.
        url: String,
    },
    /// A video part (basalt @ 0db0a4faa serve/frontend.py 106-107 `VIDEO_PARTS` / `VIDEO_OPTIONS`, 182-215
    /// `_video_source` / `_video_item`): its source and the client's own sampling options exactly as sent.
    /// Validation (`fps` above 0 and at most 60, `max_frames` a whole number from 4 to 768, no video in a
    /// system or tool turn - serve/service.py 1455-1464, whose messages repeat the raw value's repr) is the
    /// server's: `flowtilla-server`'s `routes/media.rs` (`MV1a` step 3b), where the no-vision, reads-no-video
    /// and video-state refusals run only on facts the server holds. This type only carries the values
    /// unchanged.
    Video {
        /// `_video_source`: a data: URL, an http(s) URL or a local path; "" when the part names none.
        url: String,
        /// `fps` as the client sent it, raw.
        fps: Option<serde_json::Value>,
        /// `max_frames` as the client sent it, raw.
        max_frames: Option<serde_json::Value>,
    },
    /// A text document part (TR2): the bytes an `input_file` part's `file_data`
    /// carries, read as the text document basalt @ 0db0a4faa
    /// `serve/api/documents.py` reads it (`_document_items` 111-128, `_read`'s
    /// text branch 240-245: a media type read as text, the bytes decoded
    /// UTF-8 with a leading BOM dropped, `_clean` 514-517). The render frames
    /// it as the [`document_frame`] text and sets it off from a part beside it
    /// by blank lines (`expand_documents` 52-70). A PDF, an Office file and a
    /// part named by URL are not one of these - the translation refuses them.
    Document {
        /// The document's name: the part's `filename` when it is a non-empty
        /// string, else `"document"` (`_given(spec.get("filename")) or
        /// "document"`, documents.py 118).
        name: String,
        /// The document's text: the bytes decoded and cleaned, ready to frame.
        text: String,
    },
}

/// A text document's `<document>` frame (TR2): basalt @ 0db0a4faa
/// `serve/api/documents.py` `_wrap` 531-535 over the name `_quoted` 520-522
/// does - the `<document name="...">` header line, the text, the
/// `</document>` close - with no pages, no context and no part count, the text
/// document's shape (`_wrap(name, None, None, body)`). The name is quoted the
/// Python's way: runs of the control characters and DEL become one space, a
/// `"` becomes a `'`, and the whole sits inside double quotes.
#[must_use]
pub fn document_frame(name: &str, text: &str) -> String {
    let mut quoted = String::with_capacity(name.len() + 2);
    quoted.push('"');
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        if is_document_control(c) {
            // `re.sub(r"[\x00-\x1f\x7f]+", " ", name)`: a run is one space.
            quoted.push(' ');
            while chars.peek().is_some_and(|next| is_document_control(*next)) {
                chars.next();
            }
        } else if c == '"' {
            quoted.push('\'');
        } else {
            quoted.push(c);
        }
    }
    quoted.push('"');
    format!("<document name={quoted}>\n{text}\n</document>")
}

/// One character of `[\x00-\x1f\x7f]`, the set `_quoted` collapses (documents.py 520-522).
fn is_document_control(c: char) -> bool {
    c <= '\u{1f}' || c == '\u{7f}'
}

/// `expand_documents` (basalt @ 0db0a4faa, serve/api/documents.py 52-70) for
/// the text documents the IR carries: each [`ContentPart::Document`] becomes
/// its [`document_frame`] text, set off from a part beside it by blank lines -
/// "\n\n" before when a part precedes it, "\n\n" after when a part follows -
/// so a tool result's caption and the document text stay apart. The Python
/// applies the same two rules to the first and the last text item of a
/// document's expanded items; a text document's items are the one frame, so
/// the rules land on the frame as a whole. The other parts pass through.
#[must_use]
pub fn expand_documents(parts: &[ContentPart]) -> Vec<ContentPart> {
    let mut out: Vec<ContentPart> = Vec::with_capacity(parts.len());
    for (index, part) in parts.iter().enumerate() {
        let ContentPart::Document { name, text } = part else {
            out.push(part.clone());
            continue;
        };
        let mut framed = document_frame(name, text);
        if index > 0 {
            framed = format!("\n\n{framed}");
        }
        if index + 1 < parts.len() {
            framed.push_str("\n\n");
        }
        out.push(ContentPart::Text(framed));
    }
    out
}

/// One conversation message.
///
/// Python: the message dict `openai_to_messages` builds (`serve/frontend.py`
/// L673-678: `role` and `content`), with the tool words of the assistant and
/// tool turns (L635-642: `tool_calls` on an assistant message, `tool_call_id`
/// and `name` on a tool result).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    /// The turn's role.
    pub role: Role,
    /// The content parts, in order.
    pub content: Vec<ContentPart>,
    /// The tool calls the assistant made (an assistant turn).
    pub tool_calls: Vec<ToolCall>,
    /// The call this message answers (a tool turn).
    pub tool_call_id: Option<String>,
    /// The tool's name (a tool turn).
    pub name: Option<String>,
    /// The thinking an earlier turn echoed back: Python's `reasoning_content`
    /// message key (basalt @ 0db0a4faa serve/frontend.py 690-695, 803-817;
    /// serve/api/responses.py 175-208). It is carried on ANY role, not only an
    /// assistant's - the read at 690-695 is per message, whatever the role.
    /// `None` = the key is absent; `Some("")` is dropped by the Basalt render's
    /// message dict (render/messages.rs), as Python's `if rc:` (frontend.py
    /// 694) drops the empty string, so it reaches no template.
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    /// A message with only its role and content: `role` and `content` have no
    /// honest default (a message without both is nothing), and the tool words
    /// start empty - no calls made, no call answered, no tool named, and no
    /// echoed thinking.
    #[must_use]
    pub const fn new(role: Role, content: Vec<ContentPart>) -> Self {
        Self {
            role,
            content,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }
}

/// One tool call: what a request's assistant made, whole.
///
/// Python: a completed call (`serve/api/openai.py` L130-145: `id`,
/// `function.name`, `function.arguments` as JSON text).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// The call's id, unique within a reply (`OpenAI`'s `id`).
    pub id: String,
    /// The function's name.
    pub name: String,
    /// The arguments, as JSON text.
    pub arguments: String,
}

/// One fragment of a tool call as it streams.
///
/// Python: the streamed `tool_calls` chunks (`serve/api/openai.py` L132-145:
/// `index`, and on the call's first fragment `id` and `function.name`; the
/// argument text follows in `function.arguments` pieces).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// The call's position in the reply's `tool_calls` array.
    pub index: u32,
    /// The call's id; set on the call's first fragment.
    pub id: Option<String>,
    /// The function's name; set on the call's first fragment.
    pub name: Option<String>,
    /// Argument text appended to the call (may be empty).
    pub arguments: String,
}

/// One tool a request offers.
///
/// Python: the request's `tools` items (`serve/api/grammar.py` L34-38 takes
/// them as received; `OpenAI`'s shape: `function.name`, `function.description`,
/// `function.parameters` as a JSON schema).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSpec {
    /// The function's name.
    pub name: String,
    /// What the function does, for the model.
    pub description: Option<String>,
    /// The parameters, as a JSON schema.
    pub parameters_json: String,
}

impl ToolSpec {
    /// A tool with its name and parameter schema: the name is what the
    /// grammar binds and the schema what the model must satisfy, so neither
    /// has an honest default; the description is optional prose.
    #[must_use]
    pub const fn new(name: String, parameters_json: String) -> Self {
        Self {
            name,
            description: None,
            parameters_json,
        }
    }
}

/// Which tool a request's reply must make, if any.
///
/// Python: `tool_choice_of` (`serve/frontend.py` L970-979): `"auto"`,
/// `"none"`, `"required"` or a named function; `None` in every API's shape is
/// `"auto"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model may call a tool or answer (the default).
    Auto,
    /// No tool call.
    None,
    /// The reply must make a tool call.
    Required,
    /// The reply must make the named tool's call.
    Named(String),
}

/// One token's log probability.
///
/// Python: one entry of the engine's `P` line (`docs/design.md` §5.3:
/// `P <id> <lp> [<id>:<lp>...]`, before its `T`; `serve/engine/process.py`).
/// The API layer turns the id into the token's text (phase 3).
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    /// The token's id.
    pub token: u32,
    /// Its log probability (natural log).
    pub logprob: f32,
}

/// One alternative of a logprobs entry: `OpenAI`'s `top_logprobs` item (serve/api/logprobs.py 58-60 `one`).
#[derive(Debug, Clone, PartialEq)]
pub struct LogprobAlt {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
}

/// `OpenAI`'s logprobs entry for one generated token (serve/api/logprobs.py 56-63 `entry`).
#[derive(Debug, Clone, PartialEq)]
pub struct LogprobEntry {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<LogprobAlt>,
}

/// Which text an entry belongs to (serve/api/logprobs.py 76-79): the thinking, the answer, or tool call `i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpChannel {
    Reasoning,
    Content,
    Tool(u32),
}

/// One `("logprobs", (channel, entry, index))` item of Service.run (serve/service.py 1723-1725).
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelEntry {
    pub channel: LpChannel,
    pub entry: LogprobEntry,
}

/// The sampling words of one request: everything the Python service forwards
/// to the engine, carried whole (P0a round 3, lane-a's LA1 review).
///
/// Every field is an option: `None` leaves the word out and the engine's own
/// default stands (the send predicates of `sampling_keys`,
/// `serve/engine/process.py` L959-1045: temperature only > 0, penalties only
/// with a window, and so on; `docs/design.md` §5.2).
///
/// The numbers are `f64`: the Python sends the sampling keys as JSON doubles,
/// and an `f32` held here and widened back to `f64` for the wire would put
/// `temperature=0.10000000149011612` on the engine's `GEN` line (LA1 maps
/// [`Sampling`] onto the wire; `docs/design.md` §5.2). The whole words are
/// `i64`: Python's `SAMPLING_KEYS` (`serve/config.py` L527-560) admits a
/// `top_k` of -1 (off), a seed from -2^63 up, and a `penalty_last_n` window,
/// and the `u32`/`u64` fields this struct carried before could name none of
/// those.
///
/// Model-file sampling defaults are merged by the ENGINE ADAPTER, not here:
/// the model file is engine-specific (Python's `Service.with_defaults`,
/// `serve/service.py` L344-354: `{**defaults, **req_values}` - the request's
/// values winning, and a greedy request - temperature 0 - dropping the default
/// penalties, `GREEDY_DROPS` L64). The router and the config pass a request's
/// sampling through unmerged; the engine merges the model file's defaults
/// under what the request named.
///
/// The named fields are the common words every adapter reads; [`Self::extra`]
/// is for the engine-specific samplers the rest of `SAMPLING_KEYS` and the
/// model file name, carried as given and never dropped - the adapter maps the
/// ones its engine knows. A key never appears in both: a doc rule, not a
/// constructor - every field is `pub` and every caller builds a [`Sampling`]
/// with a struct literal (as [`GenRequest::text`] and the tests do), so a
/// constructor could not keep the rule; an adapter reads a named field and the
/// map, never a key twice.
///
/// Python: the request's sampling keys (`serve/config.py`'s `SAMPLING_KEYS`
/// and `flowtilla-config`'s `sampling.rs`: `temperature`, `top_p`, `top_k`,
/// `min_p`, `repetition_penalty` (the engine's `penalty_repeat`),
/// `presence_penalty` (`penalty_present`), `frequency_penalty`
/// (`penalty_freq`), `penalty_last_n`, `seed`, `logit_bias=id:v,...`),
/// merged with the model file's defaults by `Service.with_defaults`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sampling {
    /// The temperature; absent = greedy (the engine's own default).
    pub temperature: Option<f64>,
    /// The nucleus cut, `0 < top_p <= 1`.
    pub top_p: Option<f64>,
    /// The top-k cut; 0 or -1 is no cut - every token (`serve/config.py`
    /// L534: "an integer >= 0 (0 or -1 = off: every token)").
    pub top_k: Option<i64>,
    /// The minimum probability cut, `0 <= min_p <= 1`.
    pub min_p: Option<f64>,
    /// The repetition penalty (the engine's `penalty_repeat`).
    pub repeat_penalty: Option<f64>,
    /// The presence penalty (the engine's `penalty_present`).
    pub presence_penalty: Option<f64>,
    /// The frequency penalty (the engine's `penalty_freq`).
    pub frequency_penalty: Option<f64>,
    /// The penalty window the three penalties count over (the engine's
    /// `penalty_last_n`; Python's `SAMPLING_KEYS`: a whole number
    /// `0..4096`, `serve/config.py`'s `PENALTY_WINDOW_MAX`).
    pub penalty_last_n: Option<i64>,
    /// The seed, for a repeatable reply; Python's seeds run from -2^63 up
    /// (`SAMPLING_KEYS`: `-2**63 <= v < 2**64`), so the field is an `i64` and
    /// carries the low end of the range whole.
    pub seed: Option<i64>,
    /// The logit bias, `(token, bias)` pairs (the engine's `logit_bias=id:v`).
    pub logit_bias: Vec<(u32, f64)>,
    /// The engine-specific samplers the request or the model file names and no
    /// named field is: `tfs`, `typical`, `top_a`, `xtc_probability`,
    /// `xtc_threshold`, `dynatemp_min`, `dynatemp_max`, `dynatemp_exponent`,
    /// `smoothing_factor`, `smoothing_curve`, `relaxed_drafting`,
    /// `experimental_speed_projection`, ... (`serve/config.py`'s `SAMPLING_KEYS`
    /// past the common ones). Carried as the config's own [`SamplingValue`],
    /// as given, never dropped; the adapter maps the ones its engine knows.
    pub extra: BTreeMap<String, SamplingValue>,
}

/// The reasoning words of one request.
///
/// Python: the thinking budget (`Service.reasoning_budget`,
/// `serve/service.py` L345-373 at 0db0a4faa: `reasoning_budget_tokens`,
/// `thinking_budget_tokens`, llama.cpp's `reasoning_budget`, Anthropic's
/// `thinking.budget_tokens`; 0 or less is none) and the effort
/// (L1344-1404, `template_args` to `thinking_kwargs`: the request's `reasoning_effort` or the server's default,
/// `EFFORT_TEXT` L55-58), the thinking switch (`thinking`: the request's explicit off, `thinking_on` L1383-1389)
/// and `raw` (a completions request's one text, no thinking split).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningSpec {
    /// The reasoning effort (`"low"`, `"medium"`, ...; the template's words).
    pub effort: Option<String>,
    /// The thinking budget in tokens. `None` is no budget field in the request
    /// and no server default; `Some(0)` is an explicit opt-out (the request
    /// named a budget of 0 or less: `reasoning_budget` returns None then and
    /// does not fall back to the default, S345-373, and `answer_budget` treats
    /// explicit-and-None as the opt-out, S400-423); `Some(n)`, n >= 1, is a
    /// real budget.
    pub budget_tokens: Option<u32>,
    /// The request leaves thinking ON: Python's `kwargs.get("enable_thinking", True) is not False` after
    /// `thinking_kwargs` (serve/service.py 1383-1403; the off switches of serve/frontend.py 726-742). `false` when the
    /// request turned thinking off (`enable_thinking: false`, `reasoning.enabled: false`, `chat_template_kwargs`
    /// `enable_thinking`/`thinking` false, an effort level that means off) and for a completions request, which runs
    /// raw (`run_raw`, serve/handler.py 1430). The engine side combines it with the dialect: a template with its own
    /// `none` level still opens a short block (`thinking_on`'s `dialect.none_effort`). Default `true`.
    /// `minimal` is off only for a template without that level (basalt @ 0db0a4faa, serve/service.py 1391-1395,
    /// `minimal_off`): the mapper cannot know the template, so it leaves `thinking` true for `minimal` and the
    /// engine side applies `minimal_off` with the dialect.
    pub thinking: bool,
    /// The reply is one text, with no thinking split: an engine that splits
    /// thinking from the answer leaves a `raw` request whole, in
    /// `Delta::content` (golden 030 carries the `</think>` inside its `text`;
    /// Python: `serve/handler.py` `_completions`). Default `false`.
    pub raw: bool,
    /// `chat_template_kwargs.preserve_reasoning` as the client sent it
    /// (`serve/frontend.py` 155-161, 743): None = absent, the template's
    /// default; `Some(true)`/`Some(false)` name the ask. The Qwen4 template
    /// reads it as `preserve_thinking`, whose default is true when absent
    /// (`serve/models/qwen4_encoding.py` 147-151); false clears every
    /// ASSISTANT message's thinking before the last user turn (170-183).
    /// Only the `OpenAI` chat translation sets it; every other route leaves
    /// it None.
    pub preserve: Option<bool>,
}

impl Default for ReasoningSpec {
    // `thinking: true` is Python's `thinking_on` default (serve/service.py 1387: `enable_thinking` absent counts as
    // on): it means "the request did not turn thinking off", NOT "force thinking on". The template keeps its own
    // default, and nothing in this crate or the API layer sends `enable_thinking: true` because of it - the field
    // is only read to decide whether a reply may open a thinking block.
    fn default() -> Self {
        Self {
            effort: None,
            budget_tokens: None,
            thinking: true,
            raw: false,
            preserve: None,
        }
    }
}

/// What one request asks the engine to generate.
///
/// Python: the arguments of `Service.run`'s `generate` call
/// (`serve/service.py`), frozen as the one request shape every backend takes
/// (P0a): the prompt, the cap, the sampling words, the stop strings, the
/// logprob ask, the tools, the grammar, the session key and the reasoning
/// spec. The shaping of a reply against them (stop strings, answer room,
/// thinking budget and its wrap-up, the thinking-loop guard) is the home named
/// in [`crate::shaping`], engine-neutral.
/// The per-request answer-now flag (P4.10 step A): shared between the route
/// (step B) that sets it and the sink that polls it before each token.
/// Clones share one `AtomicBool`. Equality is by pointer: two distinct
/// flags are unequal even when both are unset; clones of one flag are equal.
#[derive(Debug, Clone, Default)]
pub struct AnswerNow(Arc<AtomicBool>);

impl AnswerNow {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    pub fn set(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    #[must_use]
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

impl PartialEq for AnswerNow {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for AnswerNow {}

#[derive(Debug, Clone, PartialEq)]
pub struct GenRequest {
    /// The prompt: text, messages or token ids.
    pub input: Prompt,
    /// The most new tokens to generate; 0 means the rest of the context.
    pub max_new: u32,
    /// The sampling words; every field `None` is the engine's default.
    pub sampling: Sampling,
    /// The stop strings: the reply ends at the first one.
    pub stop: Vec<String>,
    /// How many logprob candidates per token (`top-n`); `None` is none.
    pub logprobs: Option<u8>,
    /// The tools the request offers.
    pub tools: Vec<ToolSpec>,
    /// Which tool the reply must make, if any.
    pub tool_choice: ToolChoice,
    /// The grammar (compact JSON, `docs/design.md` §5.2); `None` is none.
    pub grammar: Option<String>,
    /// The request's JSON response format in chat shape (`{"type":
    /// "json_object"}` or `{"type": "json_schema", "json_schema":
    /// {"schema": ...}}`); `None` for plain text.
    ///
    /// Python passes this to `dialect.format_kwargs` (the chat handler's
    /// `serve/handler_chat.py::ChatRoutes._openai`, the base
    /// `serve/models/__init__.py::Dialect.format_kwargs`); a family that
    /// states the schema in its prompt reads it from here.
    pub response_format: Option<serde_json::Value>,
    /// The session affinity key: the conversation cache's handle, for the
    /// engines that keep one (`pin_session`, `docs/design.md` §5.4).
    pub session: Option<String>,
    /// Whether this session is pinned to a single slot: the per-request
    /// opt-in `x-session-conversations: 1` (`affinity::pin_session`). Default
    /// `false`.
    ///
    /// Python: `Service.run`'s `pin_session` argument (serve/service.py 1718,
    /// the `if pin_session: more = {**more, "pin_session": True}` of 1923-1927
    /// that hands it to `engine.generate`), asked by the three generation
    /// routes from their headers (`serve/handler.py` 185-188 `_pin_session`,
    /// used at 1116 chat, 1157 Responses and 1617 Anthropic messages). The
    /// completions route runs raw (`run_raw`, serve/handler.py 1429) and has
    /// no pin. The engine's slot core is where the pin acts
    /// (`basalt/session/board.rs` `pick_slot`); this field only carries it.
    pub pin_session: bool,
    /// The reasoning effort and budget.
    pub reasoning: ReasoningSpec,
    /// Whether a tool call streams as it is written (`tool_start` +
    /// `tool_args`) or arrives whole at its close (the parser's non-stream
    /// `tool_call` event).
    ///
    /// Python: `Service.run`'s `stream_tools` argument (IR-9), the parser flag
    /// of `serve/service.py` 1719 (`stream_tools: bool = True`). The `OpenAI`
    /// chat route passes `bool(req.get("stream"))` (`serve/api/openai.py` 106)
    /// and the Anthropic route the same (`serve/api/anthropic.py` 47); the
    /// Responses route keeps the default true (`serve/handler.py` 1155).
    pub stream_tools: bool,
    /// The server's opaque owner tag for this request (its `TurnId`), so the
    /// engine's slot rows can name their owner (TG1b-2). Internal only: never
    /// sent to an engine, never logged; `None` from every caller but the
    /// server's turn path.
    pub tag: Option<u64>,
    /// Whether an engine-side chat render may render this request's message
    /// list. A route sets it only when its translation carries everything
    /// Python's render reads; every other request (`false`, the default) keeps
    /// a message list refused on an engine that renders. The routes that have
    /// earned it (lane D's LD-R) are Anthropic (`anthropic/request.rs`, slice b),
    /// Responses (`responses/request.rs`, slice c1) and `OpenAI` chat
    /// (`openai/request.rs`, P4.1 W1: a document part is expanded by
    /// `parts_of`); the remaining `false` producers are test/fake defaults
    /// and the completions route. Its
    /// last step removes this field, or keeps it with the reason if a route still
    /// can't carry everything.
    pub render_ok: bool,
    /// What this request's images and videos may name: the server's image-source
    /// policy with the request's own connection folded in (`MV1b` slice 1).
    ///
    /// Python: `handler.py` 320-323 `_image_access` - `replace(shared.image_sources,
    /// local=not why, why=why, peer=peer_of(self.client_address))` - handed to
    /// `Service.prepare` as its `image_access` argument (`serve/service.py` 1471:
    /// "`image_access`: what this request's ... "), which the media read
    /// (`serve/engine/image_source.py` `load_image`, slice 2) enforces. The server
    /// routes stamp it per connection (`flowtilla-server`'s `media` module, the port
    /// of `_image_access`); the API translations leave the default, the remote policy
    /// with nothing allowed (`image_source.py` 3-5), which reads no file and fetches
    /// no URL.
    pub image_access: ImageSources,
    /// The most image tokens one video may take over all its frames
    /// (`--video-max-tokens`), `None` when the server named none.
    ///
    /// Python: `serve/server.py` 503 - `video_max_tokens=a.video_max_tokens or
    /// dialect.video_max_tokens or VIDEO_MAX_TOKENS` - the server option first, then
    /// the dialect's own budget (`serve/models/qwen4.py` 117: 12288; the base
    /// dialect's is 0, `serve/models/__init__.py` 32), then the module default
    /// (`serve/engine/vision.py` 32: 8192). This field carries the OPTION only; the
    /// resolution chain belongs to the media path (`MV1b` later slices), which is where
    /// the dialect and the default live.
    pub video_max_tokens: Option<u32>,
    /// The answer-now flag (P4.10): `Some` when the request may be asked to
    /// close its thinking early; `None` (every existing constructor) never is.
    pub answer_now: Option<AnswerNow>,
}

impl GenRequest {
    /// A request with the given prompt and cap, every other field at its
    /// default. `input` has no honest default (an empty prompt is not a
    /// request) and `max_new` has none either (0 means "the rest of the
    /// context", which is a choice, not a default).
    #[must_use]
    pub fn new(input: Prompt, max_new: u32) -> Self {
        Self {
            input,
            max_new,
            sampling: Sampling::default(),
            stop: Vec::new(),
            logprobs: None,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            grammar: None,
            response_format: None,
            session: None,
            pin_session: false,
            reasoning: ReasoningSpec::default(),
            // S1719: `Service.run`'s default is `stream_tools: bool = True`.
            stream_tools: true,
            tag: None,
            render_ok: false,
            // MV1b slice 1: the remote policy with nothing allowed (the
            // `ImageSources()` default, `serve/engine/image_source.py` 3-5), and no
            // video budget until the server's option resolves (its chain is the
            // media path's, `serve/server.py` 503).
            image_access: ImageSources::default(),
            video_max_tokens: None,
            answer_now: None,
        }
    }

    /// A text request with every other field at its default: today's callers
    /// build one call instead of a whole struct.
    #[must_use]
    pub fn text(prompt: String, max_new: u32) -> Self {
        Self::new(Prompt::Text(prompt), max_new)
    }
}

/// Why a generation stopped, in the engine's own words.
///
/// Python: the `finish` field of the engine's `DONE` line, which is
/// `stop|length|cancel|error|room` (`docs/design.md` §5.3,
/// `serve/engine/process.py` L739-756). The `OpenAI` mapping (`"length"` for
/// the cap and the room, `"stop"` for everything else) is
/// `serve/api/openai.py` L52-55 and belongs to the API layer, not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The engine reached the end of the reply.
    Stop,
    /// The token cap or the context room ran out.
    Length,
    /// The request was cancelled: the client went away or the channel filled.
    Cancel,
    /// The engine failed the request.
    Error,
    /// The reply ended on a tool call the engine made.
    ///
    /// Python: no `DONE` word: the engine's line still says `stop`, and the
    /// `OpenAI` layer answers `"tool_calls"` when the reply holds whole calls
    /// (`serve/api/openai.py` L150: `finish = "tool_calls" if whole and
    /// x["finish"] == "stop" else ...`). The engine session reports this after
    /// its dialect's parser closed the last call.
    ToolCalls,
}

impl FinishReason {
    /// The word the engine's `DONE` line carries.
    ///
    /// [`FinishReason::ToolCalls`] carries `"stop"`: the engine's line says
    /// `stop` even when the reply ended on a tool call
    /// (`serve/api/openai.py` L150 reads `x["finish"] == "stop"` for it); the
    /// `"tool_calls"` word belongs to the `OpenAI` layer.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop | Self::ToolCalls => "stop",
            Self::Length => "length",
            Self::Cancel => "cancel",
            Self::Error => "error",
        }
    }
}

/// What one generation cost.
///
/// Python: the counts of the engine's `DONE` line (`serve/engine/process.py`
/// L748-756: `generated` f[1], `prompt_tokens` f[2], and `reused` f[8] of a
/// long line), which `serve/api/openai.py` L152-155 answers as `usage` with
/// `cached_tokens` the reused prompt tokens. Zeros where the engine reported
/// none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// The prompt's tokens.
    pub prompt_tokens: u32,
    /// The reply's tokens.
    pub completion_tokens: u32,
    /// The prompt tokens served from the conversation cache (`reused`).
    pub cached_tokens: u32,
    /// The reply's reasoning tokens: `thinking_n`, the tokens written while the
    /// parser state was reasoning (IR-2).
    ///
    /// Python: `thinking_n += parser.state == "reasoning"` per token
    /// (`serve/service.py` 2011), answered as `done["reasoning_tokens"]`
    /// (S2381), which the Responses route puts in
    /// `output_tokens_details.reasoning_tokens` (`serve/api/responses.py`
    /// 622-625). The engine's `DONE` line reports none: the session's sink
    /// counts them (the `SinkEnd` of `crate::basalt::backend::session_task`).
    pub reasoning_tokens: u32,
}

/// How long one generation took.
///
/// Python: the timings of the engine's `DONE` line (`serve/engine/process.py`
/// L750-751: `prompt_ms` f[3], `decode_ms` f[4]). Zeros where the engine
/// reported none.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timings {
    /// The prompt read's milliseconds.
    pub prompt_ms: f64,
    /// The decode's milliseconds.
    pub generate_ms: f64,
}

/// One step of a reply: what the engine decoded since the last delta.
///
/// Python: what `Service.run`'s chunk generator yields between its `DONE`
/// (`serve/service.py`: the content, the reasoning and the tool-call events
/// `serve/api/openai.py` L120-145 turns into chunks), plus the token's
/// logprob when the request asked for one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Delta {
    /// The answer text decoded.
    pub content: String,
    /// The reasoning text decoded (a thinking model's block).
    pub reasoning: String,
    /// The tool-call fragments decoded, in order.
    pub tool_calls: Vec<ToolCallDelta>,
    /// The tokens' logprobs, when the request asked for them.
    pub logprobs: Vec<TokenLogprob>,
    /// The generated tokens' logprob entries, each with the text it belongs to, in the order
    /// `Service.run` yields its `(\"logprobs\", (channel, entry, index))` items (basalt @ 0db0a4faa
    /// serve/service.py 2017-2021, 2231-2233, 2370-2374): empty unless the request asked for logprobs.
    pub lp: Vec<ChannelEntry>,
    /// The engine's prompt read time at the first delivered token, in ms: set
    /// only on the FIRST Delta that carries a token or text (Python's `_note`,
    /// basalt @ 0db0a4faa `serve/service.py` 1637-1643), `None` on every other
    /// Delta and from an engine that does not know it. Internal: never part of
    /// an API answer (TG1b-2).
    pub prompt_ms: Option<f64>,
    /// The prompt tokens reused from the cache, as the engine told them before
    /// the first delivered token: set only on that FIRST Delta (`_note`,
    /// `serve/service.py` 1644-1645), `None` otherwise. Internal (TG1b-2).
    pub reused: Option<u32>,
}

/// One thing a generation reports.
///
/// Python: what `Service.run` yields — a delta, the end, or the error — and the
/// `("gen", name)` / `("done", name)` pair the Python's fake engines record
/// around it (`serve/tests/test_router.py` L74-88).
#[derive(Debug, Clone)]
pub enum GenEvent {
    /// One engine step: content, reasoning, tool-call fragments and logprobs.
    Delta(Delta),
    /// The request ended and the engine released it: the word the router's
    /// `RequestEnded` is sent on (`docs/design.md` §3.2), with what it cost
    /// and how long it took.
    Done {
        /// Why.
        finish_reason: FinishReason,
        /// What the generation cost.
        usage: Usage,
        /// How long it took.
        timings: Timings,
        /// The stop string that ended the reply (IR-1), `None` when something
        /// else ended it.
        ///
        /// Python: `done["stop_sequence"] = stops.hit`
        /// (`basalt @ 0db0a4faa, serve/service.py` 2383), which the Anthropic
        /// route reads as the `stop_sequence` end reason
        /// (`serve/api/anthropic.py` 96-98).
        stop_sequence: Option<String>,
    },
    /// The engine failed the request.
    Error(EngineError),
    /// The engine counted the prompt: Python's `tokens_known(prompt)` turning true, which `primed` waits for before
    /// a stream's headers go out (basalt @ 0db0a4faa, serve/prompt.py 136-162). At most once per request, before any
    /// Delta. A refusal the count finds (a prompt over the context) arrives as Error(Failed{status: Some(400), ..})
    /// and no Counted. An engine that cannot tell skips it: a consumer holding headers stops waiting at the first
    /// Delta, Done or Error.
    Counted {
        /// What the engine counted the prompt to be.
        prompt_tokens: u32,
    },
}

/// [`GenState::stopped`]'s bit for "asked to stop": the client went away, the
/// handler let go, or the token channel filled. The session task delivers it as
/// [`Input::Cancel`](crate::basalt::session::Input::Cancel).
pub(crate) const STOP_CANCEL: u8 = 1;

/// [`GenState::stopped`]'s bit for "the stream itself is gone": Python's
/// `chunks.close()` raising `GeneratorExit` at the generator's current yield
/// (`serve/handler.py` L1108) rather than a cancel the still-present consumer
/// raised. The session task delivers it as
/// [`Input::ConsumerLeft`](crate::basalt::session::Input::ConsumerLeft).
pub(crate) const STOP_LEFT: u8 = 2;

/// [`GenState`]-independent delivery bit: a sink's soft stop (`wants_stop_soon`)
/// handed to the core as `Input::StopSoon` (P4.10). Never a cancel.
pub(crate) const STOP_SOON: u8 = 4;

/// The shared half of one request: the cancel the consumer raises, the end
/// the engine side reports, and the **terminal event carried outside the
/// bounded token channel**.
///
/// The terminal event rides beside the channel and not only through it
/// (review item 2): a producer whose channel is full drops its tokens as too
/// slow, as the bound is there to do, but "ended, and why" must never be the
/// event that gets dropped - Python's per-request queue is unbounded and its
/// stream always ends (`serve/handler.py` 1070-1083 always writes `[DONE]`).
/// The [`GenStream`] reads this slot at its tail, after the channel is spent.
///
/// The two ways out are kept apart (`stopped`'s bits): a `cancel()` the
/// consumer raised while it still reads, and a `leave()` - the stream dropped
/// and with it the consumer. An engine adapter acts on them differently
/// (LA4's session core takes `Input::Cancel` for the first, `Input::ConsumerLeft`
/// for the second, mirroring the Python's cancel event vs `gen.close()`).
#[derive(Debug, Default)]
pub struct GenState {
    stopped: AtomicU8,
    ended: AtomicBool,
    notify: Notify,
    terminal: std::sync::OnceLock<GenEvent>,
    /// The [`Producer::counted`] guard's bits: whether a `Counted` went out,
    /// and whether a `Delta` did. Both atomics - the workspace bans locks.
    counted_sent: AtomicBool,
    delta_sent: AtomicBool,
    /// Whether the producer found the token channel full and cancelled the request as too slow (T4.5): the end it reports is then the cut-off error, never a clean finish.
    too_slow: AtomicBool,
}

/// The error a request cancelled as too slow ends with (T4.5): the reply was cut off,
/// and the client must see that, not a clean finish. Counts only.
fn too_slow_error() -> EngineError {
    EngineError::Failed {
        status: Some(503),
        kind: "server_error".to_string(),
        message: format!(
            "the reply was cut off: the client fell {TOKEN_CHANNEL_CAPACITY} events behind and the request was cancelled as too slow"
        ),
    }
}

impl GenState {
    /// A fresh, un-cancelled, un-ended state.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Ask the request to stop: the client went away, the handler let go, or
    /// the token channel filled.
    pub fn cancel(&self) {
        self.stopped.fetch_or(STOP_CANCEL, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether a cancel was asked for.
    #[must_use]
    pub fn cancelled(&self) -> bool {
        self.stopped.load(Ordering::SeqCst) & STOP_CANCEL != 0
    }

    /// The consumer left: the [`GenStream`] was dropped, cancel included. The
    /// Python's `chunks.close()` ahead of `router.leave` (`serve/handler.py`
    /// L1108): the request does not merely stop, its generator is gone.
    pub fn leave(&self) {
        self.stopped.fetch_or(STOP_CANCEL | STOP_LEFT, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether the consumer left (a plain [`Self::cancel`] says nothing here).
    #[must_use]
    pub fn consumer_left(&self) -> bool {
        self.stopped.load(Ordering::SeqCst) & STOP_LEFT != 0
    }

    /// Whether the request was cancelled as too slow: its token channel filled (T4.5).
    #[must_use]
    pub fn too_slow(&self) -> bool {
        self.too_slow.load(Ordering::SeqCst)
    }

    /// A notification waited for when the request was stopped or ended.
    ///
    /// The engine side's way to watch for the stop without polling. The rule:
    /// the returned [`Notified`](tokio::sync::futures::Notified) **must be
    /// [`enable`](tokio::sync::futures::Notified::enable)d before the caller
    /// reads the bits** ([`cancelled`](Self::cancelled),
    /// [`consumer_left`](Self::consumer_left)) - `notify_waiters` wakes only
    /// already-registered waits and stores no permit, so a wait registered
    /// after a `cancel`/`leave`/`end` sleeps through it. The pattern:
    ///
    /// ```text
    /// let mut stopped = std::pin::pin!(state.stopped_notify());
    /// stopped.as_mut().enable(); // 1. register the wait
    /// if state.cancelled() || state.consumer_left() {
    ///     return; // 2. a stop that landed before the check
    /// }
    /// stopped.await; // 3. a stop that lands from here on wakes it
    /// ```
    ///
    /// The session task's one use follows this exact order: `stop_wake`
    /// (`crate::basalt::backend::session_run`) `enable()`s every watched
    /// request's wait, then reads the bits, then polls. A caller that will
    /// not register first rechecks the bits itself instead, polling bounded
    /// like [`wait_ended`](Self::wait_ended) does.
    pub fn stopped_notify(&self) -> tokio::sync::futures::Notified<'_> {
        self.notify.notified()
    }

    /// Report that the engine has released the request, whatever ended it.
    pub fn end(&self) {
        self.ended.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether the engine has released the request.
    #[must_use]
    pub fn ended(&self) -> bool {
        self.ended.load(Ordering::SeqCst)
    }

    /// Mark that a `Delta` went out: the count is too late from here on
    /// ([`Producer::counted`] will not send).
    pub(crate) fn note_delta_sent(&self) {
        self.delta_sent.store(true, Ordering::SeqCst);
    }

    /// Whether the count may still go out: no `Counted` sent yet, no `Delta`
    /// gone out, and the request not ended (terminal reported or released).
    pub(crate) fn count_can_send(&self) -> bool {
        !self.counted_sent.load(Ordering::SeqCst)
            && !self.delta_sent.load(Ordering::SeqCst)
            && self.terminal.get().is_none()
            && !self.ended()
    }

    /// Mark the `Counted` as sent - only ever called when it went out.
    pub(crate) fn note_counted_sent(&self) {
        self.counted_sent.store(true, Ordering::SeqCst);
    }

    /// Wait, bounded by `limit`, for the engine to release the request.
    ///
    /// `docs/design.md` §3.2: the turn ends when the engine says the request
    /// ended, so a handler that let go must still learn *that* before it tells
    /// the router. Past the bound the answer is `false` and the caller decides
    /// (the router's own bound then applies).
    pub async fn wait_ended(&self, limit: Duration) -> bool {
        let deadline = std::time::Instant::now() + limit;
        loop {
            if self.ended() {
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            let _ = tokio::time::timeout(POLL, self.notify.notified()).await;
        }
    }
}

/// A generation in flight: the tokens as they come, and the end the engine
/// reports.
///
/// Dropping it **before its end** is the Python's `chunks.close()` -
/// [`GenState::leave`], the consumer gone, not a plain cancel the
/// still-present consumer raised (`basalt @ 0db0a4faa, serve/handler.py
/// 1128-1130`; `docs/design.md` §3.2: dropping the handler's guard only
/// signals the leaving; the engine side still reports the end and owns the
/// request from then on). Dropping it **after** it delivered
/// [`GenEvent::Done`] or [`GenEvent::Error`] does nothing: the request has
/// ended, and Python's `close()` on an exhausted generator raises no
/// `GeneratorExit`.
#[derive(Debug)]
pub struct GenStream {
    events: mpsc::Receiver<GenEvent>,
    state: Arc<GenState>,
    /// Whether a terminal event has been handed out - through the channel or
    /// from [`GenState`]'s slot. The slot is read once, after the channel is
    /// spent, and never twice. [`Drop`] reads it: an end already handed out
    /// means the request has ended, so the drop is silent.
    terminal_delivered: bool,
}

impl GenStream {
    /// The shared half, so a caller can wait for the engine's end after it
    /// stopped reading.
    #[must_use]
    pub fn state(&self) -> &Arc<GenState> {
        &self.state
    }

    /// The next event, or `None` once the engine side is gone without reporting
    /// an end (which [`GenState::wait_ended`] then answers).
    ///
    /// A terminal event the full channel could not carry is read from
    /// [`GenState`]'s slot at the tail, so the stream's last event is the
    /// engine's own end whenever the engine reported one.
    pub async fn next(&mut self) -> Option<GenEvent> {
        if let Some(event) = self.events.recv().await {
            if matches!(event, GenEvent::Done { .. } | GenEvent::Error(_)) {
                self.terminal_delivered = true;
            }
            return Some(event);
        }
        if self.terminal_delivered {
            return None;
        }
        let late = self.state.terminal.get().cloned();
        if late.is_some() {
            self.terminal_delivered = true;
        }
        late
    }

    /// Ask the engine to stop decoding this request.
    pub fn cancel(&self) {
        self.state.cancel();
    }

    /// Wait, bounded by `limit`, for the engine to release the request.
    pub async fn wait_ended(&self, limit: Duration) -> bool {
        self.state.wait_ended(limit).await
    }
}

impl Drop for GenStream {
    /// Dropping a stream that has not delivered its end is the Python's
    /// `chunks.close()` (`basalt @ 0db0a4faa, serve/handler.py 1128-1130`):
    /// the consumer is gone, not merely asking to stop - [`GenState::leave`].
    /// After a [`GenEvent::Done`] or [`GenEvent::Error`] was handed out the
    /// request has ended and the drop does nothing: Python's `close()` on an
    /// exhausted generator raises no `GeneratorExit` (the responses path's
    /// `closing`, L1155, closes the ended generator silently).
    fn drop(&mut self) {
        if !self.terminal_delivered {
            self.state.leave();
        }
    }
}

/// Why the engine side stopped producing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stopped {
    /// The consumer went away, or the request was cancelled.
    Cancelled,
    /// The request's token channel is full: cancelled as too slow
    /// (`docs/design.md` §3.2: "a request whose channel is full is cancelled as
    /// too slow, so one stalled client can never stall the session").
    TooSlow,
}

/// The engine side of one request: the tokens out and the cancel and the end.
///
/// Every send is a `try_send`: the engine side never awaits a per-request
/// channel (`docs/design.md` §3.2).
///
/// One writer: a `Producer` is `Send` (it moves into the task that writes the
/// request) but not `Sync`, so a `&Producer` never reaches two threads and its
/// once-guards (`counted`, the terminal) are check-then-act safe. Never wrap
/// it in Arc to share it.
///
/// A `Producer` is `Send`: it moves into the task that writes the request.
///
/// ```
/// fn send<T: Send>() {}
/// send::<flowtilla_engine::generate::Producer>();
/// ```
///
/// A `Producer` is not `Sync`: a `&Producer` never reaches two threads.
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<flowtilla_engine::generate::Producer>();
/// ```
#[derive(Debug)]
pub struct Producer {
    tx: mpsc::Sender<GenEvent>,
    state: Arc<GenState>,
    /// IR-11b: `Cell<()>` is `Send` but `!Sync`, so this marker keeps the
    /// `Send` it needs (it moves into the writing task) while making the
    /// struct `!Sync`: its once-guards are single-writer by type.
    _one_writer: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl Producer {
    /// One decoded token: a content-only [`Delta`].
    ///
    /// # Errors
    ///
    /// [`Stopped::Cancelled`] when the consumer went away or a cancel was
    /// asked for, [`Stopped::TooSlow`] when the channel is full — in which case
    /// the cancel is raised here, so the request really is over.
    pub fn token(&self, text: &str) -> Result<(), Stopped> {
        self.delta(&Delta {
            content: text.to_string(),
            ..Delta::default()
        })
    }

    /// One engine step as it decoded it.
    ///
    /// # Errors
    ///
    /// [`Stopped::Cancelled`] when the consumer went away or a cancel was
    /// asked for, [`Stopped::TooSlow`] when the channel is full — in which case
    /// the cancel is raised here, so the request really is over.
    pub fn delta(&self, delta: &Delta) -> Result<(), Stopped> {
        if self.state.cancelled() {
            return Err(Stopped::Cancelled);
        }
        match self.tx.try_send(GenEvent::Delta(delta.clone())) {
            Ok(()) => {
                self.state.note_delta_sent();
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                tracing::warn!(
                    target: "flowtilla::too_slow",
                    capacity = TOKEN_CHANNEL_CAPACITY,
                    "request cancelled as too slow: its token channel is full"
                );
                self.state.too_slow.store(true, Ordering::SeqCst);
                self.state.cancel();
                Err(Stopped::TooSlow)
            }
            Err(mpsc::error::TrySendError::Closed(_)) => Err(Stopped::Cancelled),
        }
    }

    /// Send `Counted` once. Returns false and sends nothing when one was already sent, a Delta already went out, or
    /// the request already ended.
    #[must_use]
    pub fn counted(&self, prompt_tokens: u32) -> bool {
        if !self.state.count_can_send() {
            return false;
        }
        if self.tx.try_send(GenEvent::Counted { prompt_tokens }).is_err() {
            return false;
        }
        self.state.note_counted_sent();
        true
    }

    /// Report the end of the request, with why, what it cost and how long it
    /// took.
    ///
    /// The event goes into [`GenState`]'s terminal slot first and into the
    /// channel as far as it fits: a full channel may drop it there, never
    /// from the request's end.
    pub fn done(&self, finish_reason: FinishReason, usage: Usage, timings: Timings) {
        self.done_stopped(finish_reason, usage, timings, None);
    }

    /// Report the end with the stop string that ended the reply (IR-1): the
    /// sink's `stop_sequence`, `None` when something else ended it.
    ///
    /// Carried like [`Self::done`]: the slot first, the channel after.
    /// A request cancelled as too slow ends with the cut-off error instead (T4.5).
    pub fn done_stopped(
        &self,
        finish_reason: FinishReason,
        usage: Usage,
        timings: Timings,
        stop_sequence: Option<String>,
    ) {
        let event = if self.state.too_slow() {
            GenEvent::Error(too_slow_error())
        } else {
            GenEvent::Done {
                finish_reason,
                usage,
                timings,
                stop_sequence,
            }
        };
        let _ = self.state.terminal.set(event.clone());
        let _ = self.tx.try_send(event);
    }

    /// Report the end with no usage and no timings: the zeros of
    /// [`Usage::default`] and [`Timings::default`], for an engine that
    /// reports neither yet.
    pub fn done_simple(&self, finish_reason: FinishReason) {
        self.done(finish_reason, Usage::default(), Timings::default());
    }

    /// Report that the engine failed the request.
    ///
    /// Carried like [`Producer::done`]: the slot first, the channel after.
    pub fn error(&self, error: EngineError) {
        let event = GenEvent::Error(error);
        let _ = self.state.terminal.set(event.clone());
        let _ = self.tx.try_send(event);
    }

    /// Whether a cancel was asked for: check between tokens and stop.
    #[must_use]
    pub fn cancelled(&self) -> bool {
        self.state.cancelled()
    }

    /// The shared half, so the engine side can report its own end.
    #[must_use]
    pub fn state(&self) -> &Arc<GenState> {
        &self.state
    }

    /// Report that the engine has released the request. Call this whatever
    /// ended the production: a `DONE`, an error, a cancel or a too-slow channel.
    pub fn end(&self) {
        self.state.end();
    }
}

/// One request's bounded token channel: the consumer's [`GenStream`] and the
/// engine side's [`Producer`].
///
/// Python: the per-request queue the Python's `ProcessEngine` answers each
/// `generate` into (`serve/engine/process.py`), which the handler reads and
/// closes.
#[must_use]
pub fn channel() -> (GenStream, Producer) {
    let (tx, rx) = mpsc::channel(TOKEN_CHANNEL_CAPACITY);
    let state = GenState::new();
    (
        GenStream {
            events: rx,
            state: Arc::clone(&state),
            terminal_delivered: false,
        },
        Producer {
            tx,
            state,
            _one_writer: std::marker::PhantomData,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `GenRequest::new` builds exactly what `GenRequest::text` builds today,
    /// field by field.
    #[test]
    fn gen_request_new_equals_the_text_literal() {
        let built = GenRequest::new(Prompt::Text("p".into()), 7);
        let literal = GenRequest {
            input: Prompt::Text("p".into()),
            max_new: 7,
            sampling: Sampling::default(),
            stop: Vec::new(),
            logprobs: None,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            grammar: None,
            response_format: None,
            session: None,
            pin_session: false,
            reasoning: ReasoningSpec::default(),
            stream_tools: true,
            tag: None,
            render_ok: false,
            image_access: ImageSources::default(),
            video_max_tokens: None,
            answer_now: None,
        };
        assert_eq!(built, literal);
        assert_eq!(built, GenRequest::text("p".into(), 7));
        assert_eq!(built.input, Prompt::Text("p".into()));
        assert_eq!(built.max_new, 7);
        assert_eq!(built.sampling, Sampling::default());
        assert_eq!(built.stop, Vec::<String>::new());
        assert_eq!(built.logprobs, None);
        assert_eq!(built.tools, Vec::<ToolSpec>::new());
        assert_eq!(built.tool_choice, ToolChoice::Auto);
        assert_eq!(built.grammar, None);
        assert_eq!(built.session, None);
        assert!(!built.pin_session, "`new` pins no session: the S1718 default is false");
        assert_eq!(built.reasoning, ReasoningSpec::default());
        assert!(built.stream_tools, "`new` keeps the S1719 default: stream_tools true");
        assert_eq!(
            built.image_access,
            ImageSources::default(),
            "`new` carries the remote policy with nothing allowed (MV1b)"
        );
        assert_eq!(
            built.video_max_tokens, None,
            "`new` names no video budget until the server's option resolves (MV1b)"
        );
    }

    /// `ChatMessage::new` builds a message whose tool words are all empty.
    #[test]
    fn chat_message_new_equals_the_full_literal() {
        let built = ChatMessage::new(Role::User, vec![ContentPart::Text("hi".into())]);
        let literal = ChatMessage {
            role: Role::User,
            content: vec![ContentPart::Text("hi".into())],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        };
        assert_eq!(built, literal);
        assert_eq!(built.role, Role::User);
        assert_eq!(built.content, vec![ContentPart::Text("hi".into())]);
        assert_eq!(built.tool_calls, Vec::<ToolCall>::new());
        assert_eq!(built.tool_call_id, None);
        assert_eq!(built.name, None);
    }

    /// `counted` sends the event once: the second call answers `false` and
    /// sends nothing.
    #[test]
    fn counted_is_sent_once() {
        let (mut stream, producer) = channel();
        assert!(producer.counted(11));
        assert!(!producer.counted(12));
        assert!(matches!(
            stream.events.try_recv(),
            Ok(GenEvent::Counted { prompt_tokens: 11 })
        ));
        assert!(matches!(
            stream.events.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    /// A `counted` after a delta went out is not sent: the guard sees the
    /// delta.
    #[test]
    fn counted_after_a_delta_is_not_sent() {
        let (mut stream, producer) = channel();
        assert!(producer.token("x").is_ok());
        assert!(!producer.counted(3));
        assert!(matches!(stream.events.try_recv(), Ok(GenEvent::Delta(_))));
        assert!(matches!(
            stream.events.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    /// A `counted` after the request ended is not sent.
    #[test]
    fn counted_after_the_end_is_not_sent() {
        let (mut stream, producer) = channel();
        producer.done_simple(FinishReason::Stop);
        producer.end();
        assert!(!producer.counted(5));
        assert!(matches!(stream.events.try_recv(), Ok(GenEvent::Done { .. })));
        assert!(matches!(
            stream.events.try_recv(),
            Err(mpsc::error::TryRecvError::Empty)
        ));
    }

    /// `ToolSpec::new` builds a tool with no description.
    #[test]
    fn tool_spec_new_equals_the_full_literal() {
        let built = ToolSpec::new("f".into(), "{}".into());
        let literal = ToolSpec {
            name: "f".into(),
            description: None,
            parameters_json: "{}".into(),
        };
        assert_eq!(built, literal);
        assert_eq!(built.name, "f");
        assert_eq!(built.description, None);
        assert_eq!(built.parameters_json, "{}");
    }

    /// The read of one stream's terminal event, bounded (no test without a bound).
    async fn terminal(stream: &mut GenStream) -> GenEvent {
        match tokio::time::timeout(std::time::Duration::from_secs(5), stream.next()).await {
            Ok(Some(event)) => event,
            Ok(None) => panic!("the stream ended without the producer's end"),
            Err(elapsed) => panic!("the terminal event did not arrive in {elapsed:?}"),
        }
    }

    /// IR-1: `Producer::done` is the unchanged door: the `Done` it sends carries
    /// no stop string (`None`).
    #[tokio::test]
    async fn done_sends_no_stop_sequence() {
        let (mut stream, producer) = channel();
        producer.done(FinishReason::Stop, Usage::default(), Timings::default());
        match terminal(&mut stream).await {
            GenEvent::Done { stop_sequence, .. } => {
                assert_eq!(stop_sequence, None, "`done` sends no stop string");
            }
            other @ (GenEvent::Delta(_) | GenEvent::Error(_) | GenEvent::Counted { .. }) => {
                panic!("the end was {other:?}")
            }
        }
    }

    /// IR-1: `Producer::done_stopped` carries the stop string that ended the
    /// reply (service.py 2383, anthropic.py 96-98) on the `Done`.
    #[tokio::test]
    async fn done_stopped_sends_it() {
        let (mut stream, producer) = channel();
        producer.done_stopped(
            FinishReason::Stop,
            Usage::default(),
            Timings::default(),
            Some("END".to_string()),
        );
        match terminal(&mut stream).await {
            GenEvent::Done { stop_sequence, .. } => {
                assert_eq!(stop_sequence.as_deref(), Some("END"), "`done_stopped` sends it");
            }
            other @ (GenEvent::Delta(_) | GenEvent::Error(_) | GenEvent::Counted { .. }) => {
                panic!("the end was {other:?}")
            }
        }
    }

    /// TR2: `document_frame` is the Python's `_wrap` over `_quoted`
    /// (documents.py 520-535), checked against the reference tree's own words:
    /// the header line, the text, the close, the name quoted - a `"` a `'`, a
    /// run of control characters and DEL one space.
    #[test]
    fn document_frame_is_the_python_wrap_over_the_quoted_name() {
        assert_eq!(
            document_frame("a.txt", "hello document"),
            "<document name=\"a.txt\">\nhello document\n</document>"
        );
        assert_eq!(
            document_frame("wei\"rd", "x"),
            "<document name=\"wei'rd\">\nx\n</document>"
        );
        assert_eq!(
            document_frame("na\tme\x00here", "y"),
            "<document name=\"na me here\">\ny\n</document>"
        );
        assert_eq!(
            document_frame("del\x7fete", "z"),
            "<document name=\"del ete\">\nz\n</document>"
        );
    }

    /// TR2: `expand_documents` turns each document part into its frame, set off
    /// from a part beside it by blank lines (documents.py 52-70), and leaves
    /// the other parts as they are.
    #[test]
    fn expand_documents_frames_each_document_and_sets_it_off() {
        let document = || ContentPart::Document {
            name: "a.txt".into(),
            text: "hello document".into(),
        };
        let frame = "<document name=\"a.txt\">\nhello document\n</document>";
        // The alone document: the frame, no blank lines.
        assert_eq!(expand_documents(&[document()]), vec![ContentPart::Text(frame.into())]);
        // A part before: the frame carries "\n\n" before; a part after: "\n\n"
        // after; both: each.
        let text = || ContentPart::Text("t".into());
        assert_eq!(
            expand_documents(&[text(), document()]),
            vec![ContentPart::Text("t".into()), ContentPart::Text(format!("\n\n{frame}"))]
        );
        assert_eq!(
            expand_documents(&[document(), text()]),
            vec![ContentPart::Text(format!("{frame}\n\n")), ContentPart::Text("t".into())]
        );
        assert_eq!(
            expand_documents(&[text(), document(), text()]),
            vec![
                ContentPart::Text("t".into()),
                ContentPart::Text(format!("\n\n{frame}\n\n")),
                ContentPart::Text("t".into()),
            ]
        );
        // An image part is not a document and passes through.
        let image = ContentPart::Image { url: "u".into() };
        assert_eq!(
            expand_documents(&[image.clone(), document()]),
            vec![image, ContentPart::Text(format!("\n\n{frame}"))]
        );
    }
}
