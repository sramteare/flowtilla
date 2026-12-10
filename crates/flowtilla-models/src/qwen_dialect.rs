//! The generic Qwen dialect of BASALT: the `Qwen` class of
//! `serve/models/qwen.py` (basalt @ 0db0a4faa), the `Dialect` base attributes
//! it inherits unchanged from `serve/models/__init__.py`, and the two frontend
//! pieces it delegates to - the Jinja `ChatTemplate` and the `OutputParser` -
//! which are [`crate::jinja`] and [`crate::parse`] respectively. Text and
//! events only: no tokenizer work.
//!
//! Every citation is to basalt @ 0db0a4faa.

use serde_json::{Map, Value};

use crate::jinja::{ChatTemplate, TemplateError};
use crate::parse::{Event, OutputParser, ParserConfig, ParserState, CALL_START};
use crate::qwen4_dialect::EffortInput;

// ---------------------------------------------------------------- class attributes

/// Python `Qwen.name` (basalt @ 0db0a4faa `serve/models/qwen.py:11`).
pub const NAME: &str = "qwen";
/// Python `Qwen.stop_texts` (basalt @ 0db0a4faa `serve/models/qwen.py:12`),
/// with `IM_END` spelled out from `serve/util/text.py:7`.
pub const STOP_TEXTS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];
/// Python `Qwen.reasoning_close` (basalt @ 0db0a4faa `serve/models/qwen.py:13`).
pub const REASONING_CLOSE: &str = "\n</think>\n\n";
/// Python `Qwen.reasoning_wrap_up` (basalt @ 0db0a4faa `serve/models/qwen.py:14`).
pub const REASONING_WRAP_UP: &str = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";
/// Python `Qwen.effort_turn` (basalt @ 0db0a4faa `serve/models/qwen.py:15`).
pub const EFFORT_TURN: &str = "<|im_start|>system\n{}<|im_end|>\n";
/// Python `Qwen.video_pad` (basalt @ 0db0a4faa `serve/models/qwen.py:16`).
pub const VIDEO_PAD: &str = "<|video_pad|>";
/// Python `Qwen.video_marker` (basalt @ 0db0a4faa `serve/models/qwen.py:17`).
pub const VIDEO_MARKER: &str = "<|vision_start|><|video_pad|><|vision_end|>";
/// Python `Qwen.grammar_bans_thinking` (basalt @ 0db0a4faa `serve/models/qwen.py:18`).
pub const GRAMMAR_BANS_THINKING: bool = true;

/// Python `Dialect.answer_lead` (basalt @ 0db0a4faa `serve/models/__init__.py:23`),
/// inherited unchanged by `Qwen`.
pub const ANSWER_LEAD: &str = "";
/// Python `Dialect.reasoning_ban` (basalt @ 0db0a4faa `serve/models/__init__.py:24`),
/// inherited unchanged by `Qwen`.
pub const REASONING_BAN: &str = "";
/// Python `Dialect.forced_call_ends_reply` (basalt @ 0db0a4faa
/// `serve/models/__init__.py:25`), inherited unchanged by `Qwen`.
pub const FORCED_CALL_ENDS_REPLY: bool = false;
/// Python `Dialect.nothink_lead` (basalt @ 0db0a4faa `serve/models/__init__.py:26`),
/// inherited unchanged by `Qwen`.
pub const NOTHINK_LEAD: &str = "";
/// Python `Dialect.call_newlines` (basalt @ 0db0a4faa `serve/models/__init__.py:27`),
/// inherited unchanged by `Qwen`.
pub const CALL_NEWLINES: i32 = 2;
/// Python `Dialect.image_pad` (basalt @ 0db0a4faa `serve/models/__init__.py:28`),
/// inherited unchanged by `Qwen`.
pub const IMAGE_PAD: &str = "<|image_pad|>";
/// Python `Dialect.image_start` (basalt @ 0db0a4faa `serve/models/__init__.py:29`),
/// inherited unchanged by `Qwen`.
pub const IMAGE_START: &str = "<|vision_start|>";
/// Python `Dialect.video_max_tokens` (basalt @ 0db0a4faa `serve/models/__init__.py:32`),
/// inherited unchanged by `Qwen`.
pub const VIDEO_MAX_TOKENS: i32 = 0;
/// Python `Dialect.in_engine_vision` (basalt @ 0db0a4faa `serve/models/__init__.py:33`),
/// inherited unchanged by `Qwen`.
pub const IN_ENGINE_VISION: bool = false;
/// Python `Dialect.marked_controls` (basalt @ 0db0a4faa `serve/models/__init__.py:35`),
/// inherited unchanged by `Qwen`: the empty tuple.
pub const MARKED_CONTROLS: [&str; 0] = [];
/// Python `Dialect.thinks_in_blocks` (basalt @ 0db0a4faa `serve/models/__init__.py:36`),
/// inherited unchanged by `Qwen`.
pub const THINKS_IN_BLOCKS: bool = false;
/// Python `Dialect.minimal_effort` (basalt @ 0db0a4faa `serve/models/__init__.py:38`),
/// inherited unchanged by `Qwen`.
pub const MINIMAL_EFFORT: bool = false;
/// Python `Dialect.none_effort` (basalt @ 0db0a4faa `serve/models/__init__.py:39`),
/// inherited unchanged by `Qwen`.
pub const NONE_EFFORT: bool = false;

/// Python `Dialect.caps` as the `Qwen` class sets it (basalt @ 0db0a4faa
/// `serve/models/qwen.py:21-22`): what the model's template does with a
/// conversation, as llama.cpp's `/props` `chat_template_caps` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // the five bools are the Python's five capability questions, each its own switch
pub struct Caps {
    /// `supports_tool_calls`
    pub supports_tool_calls: bool,
    /// `supports_parallel_tool_calls`
    pub supports_parallel_tool_calls: bool,
    /// `supports_reasoning_effort`
    pub supports_reasoning_effort: bool,
    /// `supports_system_role`
    pub supports_system_role: bool,
    /// `supports_preserve_reasoning`
    pub supports_preserve_reasoning: bool,
}

/// Python `Qwen.caps` (basalt @ 0db0a4faa `serve/models/qwen.py:21-22`).
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

// ---------------------------------------------------------------- pure functions

/// Python `Dialect.effort_level` (basalt @ 0db0a4faa
/// `serve/models/__init__.py:53-57`), which `Qwen` inherits unchanged: the
/// frontend's reasoning level as this model's template takes it. An `int` is
/// what Python's `ValueError` rejects; `"high"` and `"max"` become `"xhigh"`;
/// any other string is returned unchanged.
///
/// # Errors
///
/// Python's `ValueError` message for an int:
/// `f"unknown reasoning effort {level!r}: use none, low, medium, high or max"`,
/// whose `{level!r}` of an int is its decimal.
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        EffortInput::Int(n) => Err(format!(
            "unknown reasoning effort {n}: use none, low, medium, high or max"
        )),
        EffortInput::Str(s) => Ok(if s == "high" || s == "max" {
            "xhigh".to_string()
        } else {
            s.clone()
        }),
    }
}

/// Python `Dialect.template_kwargs` (basalt @ 0db0a4faa
/// `serve/models/__init__.py:44-51`), which `Qwen` inherits unchanged: the
/// frontend's template kwargs as this model's template names them.
/// `preserve_reasoning` (keep earlier turns' thinking in the prompt) becomes
/// the template's own `preserve_thinking` switch; a dict without it is
/// returned unchanged, and an existing `preserve_thinking` key keeps its
/// position (Python updates it in place).
///
/// Python's `dict.pop` leaves the other keys in order and appends the new one,
/// so the removal is a `shift_remove`: with `serde_json`'s `preserve_order`
/// feature, the plain `remove` is a swap-remove and would move the map's last
/// entry into the removed slot.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    if !kwargs.contains_key("preserve_reasoning") {
        return kwargs.clone();
    }
    let mut out = kwargs.clone();
    if let Some(value) = out.shift_remove("preserve_reasoning") {
        out.insert("preserve_thinking".to_string(), value);
    }
    out
}

/// Python `Qwen.forced_opening` (basalt @ 0db0a4faa `serve/models/qwen.py:38-39`):
/// the text that opens a call to tool `name` (`None` or empty: any tool), for
/// a forced tool choice. `frontend.CALL_START` is `<tool_call>`
/// (basalt @ 0db0a4faa `serve/frontend.py:858`).
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{CALL_START}\n<function={n}>\n"),
        _ => format!("{CALL_START}\n"),
    }
}

/// Python's `f"{x:.1f}"` for a finite-or-not float: Rust's `{:.1}` agrees with
/// Python for every finite value and for both infinities; only NaN differs
/// (Python spells it `nan`, Rust `NaN`).
fn py_fixed_1(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    format!("{x:.1}")
}

/// Python `Qwen.video_text` (basalt @ 0db0a4faa `serve/models/qwen.py:33-36`):
/// the prompt text for a video in place of `video_marker` - per two-frame
/// group its time (seconds, `f"{t:.1f}"`) and its run of `rows` `video_pad`
/// tokens between its own `<|vision_start|>` and `<|vision_end|>`.
#[must_use]
pub fn video_text(times: &[f64], rows: usize) -> String {
    let mut out = String::new();
    for &t in times {
        out.push('<');
        out.push_str(&py_fixed_1(t));
        out.push_str(" seconds><|vision_start|>");
        out.push_str(&VIDEO_PAD.repeat(rows));
        out.push_str("<|vision_end|>");
    }
    out
}

/// Python `frontend.LITERAL_TAGS` (basalt @ 0db0a4faa `serve/frontend.py:258-266`),
/// the union of `THINK_TAGS` (258), `VISION_TAGS` (260-261) and
/// `TOOL_LITERAL_TAGS` (264-265), in the dict order the two merges give.
const LITERAL_TAGS: [(&str, char); 10] = [
    ("<think>", '\u{F0E01}'),
    ("</think>", '\u{F0E02}'),
    ("<|vision_start|>", '\u{F0E03}'),
    ("<|image_pad|>", '\u{F0E04}'),
    ("<|vision_end|>", '\u{F0E05}'),
    ("<|video_pad|>", '\u{F0E06}'),
    ("</tool_call>", '\u{F0E07}'),
    ("<tool_call>", '\u{F0E08}'),
    ("<tool_response>", '\u{F0E09}'),
    ("</tool_response>", '\u{F0E0A}'),
];

/// Python `frontend.CONTROL_MARK0` (basalt @ 0db0a4faa `serve/frontend.py:268`):
/// control-token marks start here.
const CONTROL_MARK0: u32 = 0xF0E10;

/// Python `frontend.literal_tags` (basalt @ 0db0a4faa `serve/frontend.py:271-275`),
/// which `Qwen.literal_tags` (basalt @ 0db0a4faa `serve/models/qwen.py:30-31`)
/// delegates to: `LITERAL_TAGS` plus a mark for each control token's text in
/// `controls` that is not already one, the marks `chr(CONTROL_MARK0 + k)` over
/// the filtered order, then every tag sorted longest-first (Python's stable
/// `sorted` keeps ties in insertion order: `LITERAL_TAGS` first, then the new
/// controls).
///
/// Python builds a dict, so a control listed twice stays ONE entry: it keeps
/// the position of its first appearance and takes the mark of its LAST one,
/// while `k` still advances over every occurrence (the `enumerate` runs over
/// the filtered sequence, duplicates included).
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags: Vec<(String, char)> = LITERAL_TAGS.iter().map(|(t, m)| ((*t).to_string(), *m)).collect();
    let mut k = 0u32;
    for &c in controls {
        if LITERAL_TAGS.iter().any(|(t, _)| *t == c) {
            continue;
        }
        let mark = char::from_u32(CONTROL_MARK0 + k).unwrap_or(char::REPLACEMENT_CHARACTER);
        k += 1;
        match tags.iter_mut().find(|(t, _)| t == c) {
            Some(slot) => slot.1 = mark,
            None => tags.push((c.to_string(), mark)),
        }
    }
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}

// ---------------------------------------------------------------- template

/// The kwargs of one Python `ChatTemplate.render` call beyond `messages` and
/// `tools`: `add_generation_prompt` and the template's own variables
/// (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, ...).
#[derive(Debug, Clone)]
pub struct RenderOptions {
    /// Python `render`'s `add_generation_prompt` (basalt @ 0db0a4faa
    /// `serve/frontend.py:68`).
    pub add_generation_prompt: bool,
    /// The `**kwargs` of the same call, in request order.
    pub extra: Map<String, Value>,
}

/// Python `Qwen.template` (basalt @ 0db0a4faa `serve/models/qwen.py:24-25`):
/// the model's Jinja chat template, rendered with the `ChatTemplate` of
/// [`crate::jinja`] (basalt @ 0db0a4faa `serve/frontend.py:47-71`).
#[derive(Debug)]
pub struct QwenTemplate {
    inner: ChatTemplate,
}

impl QwenTemplate {
    /// `frontend.ChatTemplate(source)` (basalt @ 0db0a4faa
    /// `serve/frontend.py:54-66`).
    ///
    /// # Errors
    ///
    /// [`TemplateError::Template`] when the source does not parse.
    pub fn new(source: &str) -> Result<Self, TemplateError> {
        Ok(Self {
            inner: ChatTemplate::new(source)?,
        })
    }

    /// Python `ChatTemplate.render(messages, tools=, add_generation_prompt=,
    /// **kwargs)` (basalt @ 0db0a4faa `serve/frontend.py:68-71`): the prompt
    /// text for `messages`, `opts`' kwargs passed through as the template
    /// variables.
    ///
    /// # Errors
    ///
    /// [`TemplateError::Request`] when the template raises its exception
    /// (`raise_exception`), [`TemplateError::Template`] for any other render
    /// error.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        opts: &RenderOptions,
    ) -> Result<String, TemplateError> {
        self.inner
            .render(messages, tools, opts.add_generation_prompt, &opts.extra)
    }
}

// ---------------------------------------------------------------- parser

/// Python `Qwen.parser` (basalt @ 0db0a4faa `serve/models/qwen.py:27-28`):
/// the `OutputParser` of [`crate::parse`] with its default `ParserConfig`
/// (basalt @ 0db0a4faa `serve/frontend.py`), the same surface as
/// [`crate::qwen4_dialect::Qwen4Parser`] but without that dialect's mark
/// rewriting - this dialect's events are the parser's own.
#[derive(Debug, Clone)]
pub struct QwenParser {
    inner: OutputParser,
}

impl QwenParser {
    /// `frontend.OutputParser(thinking=..., tools=..., stream_tools=...)` as
    /// the model class builds it (basalt @ 0db0a4faa `serve/models/qwen.py:28`).
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        Self {
            inner: OutputParser::with_config(ParserConfig::default(), thinking, tools, stream_tools),
        }
    }

    /// Python `feed` (basalt @ 0db0a4faa `serve/frontend.py`), passed through.
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        self.inner.feed(delta, final_)
    }

    /// Python `finish` (basalt @ 0db0a4faa `serve/frontend.py`), passed through.
    pub fn finish(&mut self) -> Vec<Event> {
        self.inner.finish()
    }

    /// The `buf` property's setter, passed through: it returns no events.
    pub fn set_buf(&mut self, value: String) {
        self.inner.set_buf(value);
    }

    /// The parser's state, passed through: Python's `self.state`.
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.inner.state()
    }

    /// The `buf` property's getter, passed through. It keeps `&mut self` only
    /// because `OutputParser::buf` takes it: reading the buffer materializes
    /// the buffered call parts into it, as Python's property does.
    pub fn buf(&mut self) -> &str {
        self.inner.buf()
    }

    /// The code tracker's current, unfinished line, passed through: Python
    /// `self.line` of the `CodeTracker` mixin.
    #[must_use]
    pub fn code_line(&self) -> &str {
        self.inner.code_line()
    }

    /// The unescaped double quotes on the finished lines, passed through:
    /// Python `self.dquotes` of the `CodeTracker` mixin.
    #[must_use]
    pub fn code_dquotes(&self) -> usize {
        self.inner.code_dquotes()
    }

    /// The answer so far ends just inside a quote the model opened, passed
    /// through: Python `ends_in_a_quote(parser)`.
    #[must_use]
    pub fn ends_in_a_quote(&self) -> bool {
        self.inner.ends_in_a_quote()
    }
}
