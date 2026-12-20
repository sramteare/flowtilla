//! What the server writes when a thinking pass ends: the close-plan block of
//! `Service.run` (`BASALT/serve/service.py` S2161-2222; the flags that pick
//! the branch are set by the pass and the token loop, S2140-2156).
//!
//! The block decides what the next pass's prompt is extended with, or whether
//! the request ends here. Everything it reads is a per-pass flag or a dialect
//! attribute, so [`plan_close`] takes them as data and returns one of three
//! outcomes:
//!
//! - [`CloseOutcome::Write`]: write the extra ids between the reply so far
//!   and the next pass (`extra`, `close_n`, `closed_early`);
//! - [`CloseOutcome::Stop`]: S2172-2174 (the thinking ended and the close
//!   leaves no room) and S2206-2208 (the quoted marker leaves no room):
//!   Python sets `finish = "stop"` and breaks;
//! - [`CloseOutcome::Length`]: S2191-2192 and S2221-2222: Python breaks with
//!   the finish left at "length" (no room to answer / no room for the call).
//!
//! What stays with the caller (the loop around this block):
//!
//! - the `force = None` resets: Python clears the forced call at the end of
//!   the ended-thinking (S2171), wrap (S2190) and call-open (S2220) branches,
//!   never on resume or quote; `plan_close` takes the live `force` and cannot
//!   clear the caller's copy, so the caller resets it the same way;
//! - `forced_here` (S2160) and the `budget = None` of S2177: other concerns
//!   of the loop;
//! - the prints S2175/S2193-2200/S2209: log only. The `reopened` flag (S2197)
//!   only picks which of those lines prints, so [`PassEnd`] carries no field
//!   for it;
//! - the close's own ids (Python's `close_ids`, S2165/S2181/S2185/S2214):
//!   the outcome carries their count, and a caller that has the outcome and
//!   the dialect can re-derive them with [`ShapeEncode::encode`].
//!
//! Two Python details the port keeps:
//!
//! - `force` is only ever tested for truthiness (`if force` S2164/S2181,
//!   `force or ...` S2169/S2184): an empty forced-call text behaves exactly
//!   like none;
//! - the tail's trailing-newline count of S2218 counts CHARS (Python `len`
//!   over `rstrip("\n")`).
//!
//! `PassEnd::CallOpen` is the final `else` of S2210-2222. Python reaches it
//! only through `opens`, and `opens` is set only while a call is forced
//! (S1987-1991, S2085-2093), so its `+ force` of S2218 and its
//! `encode(force, ...)` of S2216 always hold a string there; a `None` force
//! with `CallOpen` is a caller error Python answers with a `TypeError` - this
//! pure port cannot raise, so it encodes an empty forced text in that case
//! and otherwise follows the branch exactly.

use flowtilla_models::bpe::Bpe;
use flowtilla_models::byte_tok::ByteTokenizer;

use crate::family::DialectSpec;

/// The tokenizer seam of the close plan: Python's
/// `self.tok.encode(text, parse_special=...)` - every call of S2165-2219
/// leaves the `plain` ranges and the `cuts` at their defaults, so this seam
/// has none either.
pub trait ShapeEncode {
    /// `encode(text, parse_special)`: the ids of `text`, its special tokens
    /// read as tokens only when `parse_special` (the quoted marker of S2205
    /// is the block's one plain encode).
    fn encode(&self, text: &str, parse_special: bool) -> Vec<u32>;
}

impl ShapeEncode for ByteTokenizer {
    fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        // Empty plain/cuts: `ByteTokError::BadOffset` needs an offset in one
        // of them, so the Ok arm is the only one reachable (the Err arm is
        // the documented never-answer, an empty token list).
        ByteTokenizer::encode(self, text, parse_special, &[], &[]).unwrap_or_default()
    }
}

impl ShapeEncode for Bpe {
    fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        // Empty plain/cuts, as every Python call of this block has them. A
        // `BpeError` here (a failed pre-tokenizer or literal-alternation
        // match) is a point where the Python raises out of `encode`; the
        // port answers with the empty token list instead of panicking. The
        // corpus pins the `ByteTokenizer` path.
        Bpe::encode(self, text, parse_special, &[], &[]).unwrap_or_default()
    }
}

/// The dialect attributes the close plan reads
/// (`BASALT/serve/models/__init__.py` L20-35).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialectTexts {
    /// `reasoning_close` (L20): closes the thinking the model left open or
    /// that repeats one token.
    pub reasoning_close: String,
    /// `reasoning_wrap_up` (L21): closes the thinking that reached its
    /// budget; empty means the dialect has none (S2178-2179 falls back to
    /// the bare close).
    pub reasoning_wrap_up: String,
    /// `answer_lead` (L22): opens the next block after the close when no
    /// call is forced.
    pub answer_lead: String,
    /// `call_newlines` (L26): the newlines the model writes between its
    /// thinking and a call (S2218 tops the written run up to this).
    pub call_newlines: usize,
    /// `thinks_in_blocks` (L35): the thinking is a block of the reply, so a
    /// forced close ends the block and the forced call follows it.
    pub thinks_in_blocks: bool,
}

impl DialectTexts {
    /// Build the value from Python's dialect attributes, as a [`DialectSpec`].
    #[must_use]
    pub fn of(spec: &DialectSpec) -> Self {
        Self {
            reasoning_close: spec.reasoning_close.to_string(),
            reasoning_wrap_up: spec.reasoning_wrap_up.to_string(),
            answer_lead: spec.answer_lead.to_string(),
            call_newlines: spec.call_newlines,
            thinks_in_blocks: spec.thinks_in_blocks,
        }
    }

    /// The Qwen values (`BASALT/serve/models/qwen.py` L13-14) over the base
    /// class: no answer lead (L22) and two call newlines (L26).
    #[must_use]
    pub fn qwen() -> Self {
        Self {
            reasoning_close: "\n</think>\n\n".to_string(),
            reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
                .to_string(),
            answer_lead: String::new(),
            call_newlines: 2,
            thinks_in_blocks: false,
        }
    }

    /// The Qwen4 values (`BASALT/serve/models/qwen4.py` L113-114) over the
    /// base class: no answer lead (L22) and two call newlines (L26).
    #[must_use]
    pub fn qwen4() -> Self {
        Self {
            reasoning_close: "</think>".to_string(),
            reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.</think>".to_string(),
            answer_lead: String::new(),
            call_newlines: 2,
            thinks_in_blocks: false,
        }
    }

    /// The DeepSeek-V4.1 values (`BASALT/serve/models/deepseek41.py`
    /// L237-262) over the base class: the close `"\n</think>"` (L257,
    /// `flowtilla_models::deepseek41_dialect::REASONING_CLOSE`), and the
    /// base class's own for the rest - no wrap-up (L21), no answer lead
    /// (L22), two call newlines (L26) and no thinking blocks (L35);
    /// DeepSeek sets none of them.
    #[must_use]
    pub fn deepseek41() -> Self {
        Self {
            reasoning_close: flowtilla_models::deepseek41_dialect::REASONING_CLOSE.to_string(),
            reasoning_wrap_up: String::new(),
            answer_lead: String::new(),
            call_newlines: 2,
            thinks_in_blocks: false,
        }
    }

    /// The Gemma 4 values (`BASALT/serve/models/gemma4.py` L388-399) over the
    /// base class: the close `"<channel|>"` (L391,
    /// `flowtilla_models::gemma4_dialect::REASONING_CLOSE`), and the base
    /// class's own for the rest - no wrap-up (L21), no answer lead (L22) and
    /// no thinking blocks (L35) - except `call_newlines` `0` (L392: a call
    /// follows the thinking's close or the answer directly).
    #[must_use]
    pub fn gemma4() -> Self {
        Self {
            reasoning_close: flowtilla_models::gemma4_dialect::REASONING_CLOSE.to_string(),
            reasoning_wrap_up: String::new(),
            answer_lead: String::new(),
            call_newlines: 0,
            thinks_in_blocks: false,
        }
    }

    /// The Muse Glimmer values (`BASALT/serve/models/museglimmer.py`
    /// L241-243) over the base class: the close is `EOM + START + ROLE`
    /// (L241, `flowtilla_models::museglimmer_dialect::REASONING_CLOSE`) -
    /// reasoning that reached its budget ends its message, the next message
    /// opens and the model names its recipient - and the base class's own for
    /// the rest: no wrap-up (L21), no answer lead (L22), zero call newlines
    /// (L243) and no thinking blocks (L35).
    #[must_use]
    pub fn museglimmer() -> Self {
        Self {
            reasoning_close: flowtilla_models::museglimmer_dialect::REASONING_CLOSE.to_string(),
            reasoning_wrap_up: String::new(),
            answer_lead: String::new(),
            call_newlines: 0,
            thinks_in_blocks: false,
        }
    }
}

/// Which branch of S2161-2222 the pass ended in (the flags of S2140-2156 and
/// the token loop pick it, S2156-2157 breaks when none is set). The `reopened`
/// flag of S2197 only changes the log line, so it is not here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PassEnd {
    /// The model ended its turn while still thinking (S2162-2175).
    EndedThinking,
    /// The thinking's budget, the answer-now request or the loop guard ends
    /// the thinking (S2176-2200): `looped` is the repeated-token guard
    /// (S2042), `asked` the answer-now request (S2083, S2153).
    Wrap { looped: bool, asked: bool },
    /// A split tag or character, or the thinking ended meanwhile
    /// (S2201-2202): nothing is inserted.
    Resumed,
    /// The answer ended inside a quote (S2203-2209): `marker` is the decoded
    /// end token (S1998), written back as plain text.
    Quoted { marker: String },
    /// The thinking closed itself and the forced call opens (S2210-2222):
    /// `tail` is the last written characters (S2013), `parser_in_content`
    /// says whether the parser state is "content" (S2213).
    CallOpen { tail: String, parser_in_content: bool },
}

/// What S2161-2222 decided: write and continue, or break with a finish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CloseOutcome {
    /// The block fell through: the next pass's prompt extends this reply with
    /// `extra`. `close_n` ids at its front are the written close
    /// (S2166/S2183/S2215), `closed_early` is set only when the server closed
    /// thinking the model had not ended (S2163).
    Write {
        extra: Vec<u32>,
        close_n: usize,
        closed_early: bool,
    },
    /// S2172-2174 / S2206-2208: Python sets `finish = "stop"` and breaks.
    Stop,
    /// S2191-2192 / S2221-2222: Python breaks with the finish left at
    /// "length".
    Length,
}

/// S2161-2222: what to write when a pass ended in one of the [`PassEnd`]
/// branches. `force` is the live forced-call text, `max_new` and `n` the
/// loop's token bounds (every room check of the block is
/// `max_new - n - len(extra) < 1`), and `wrap_up_fits` is the result of
/// `shaping::wrap_up_fits` for `max_new` (Python's `self.wrap_up_fits(max_new)`
/// of S2187).
///
/// The `force` reset (S2171/S2190/S2220) stays with the caller.
#[must_use]
pub fn plan_close(
    end: &PassEnd,
    dialect: &DialectTexts,
    force: Option<&str>,
    tok: &dyn ShapeEncode,
    max_new: i64,
    n: i64,
    wrap_up_fits: bool,
) -> CloseOutcome {
    // Python only ever tests `force` for truthiness (S2164/S2169/S2181/S2184/
    // S2218), so an empty forced text behaves exactly like none.
    let forced = force.unwrap_or_default();
    // Every room check of the block is `max_new - n - len(extra) < 1`.
    let room = max_new - n;
    match end {
        PassEnd::EndedThinking => ended_thinking(dialect, forced, tok, room),
        PassEnd::Wrap { looped, asked } => wrap(dialect, forced, tok, room, *looped, *asked, wrap_up_fits),
        PassEnd::Resumed => {
            // S2201-2202: the next pass simply goes on with what it holds.
            CloseOutcome::Write {
                extra: Vec::new(),
                close_n: 0,
                closed_early: false,
            }
        }
        PassEnd::Quoted { marker } => quoted(tok, marker, room),
        PassEnd::CallOpen {
            tail,
            parser_in_content,
        } => call_open(dialect, forced, tok, room, tail, *parser_in_content),
    }
}

/// S2162-2175: close the thinking the model ended on and let the next pass
/// answer; when the close leaves no room the request ends with "stop".
fn ended_thinking(dialect: &DialectTexts, forced: &str, tok: &dyn ShapeEncode, room: i64) -> CloseOutcome {
    let (close_n, extra) = if dialect.thinks_in_blocks && !forced.is_empty() {
        let close_ids = tok.encode(&dialect.reasoning_close, true);
        let close_n = close_ids.len();
        let mut extra = close_ids;
        extra.extend(tok.encode(forced, true));
        (close_n, extra)
    } else {
        let mut text = dialect.reasoning_close.clone();
        text.push_str(py_or(forced, &dialect.answer_lead));
        (0, tok.encode(&text, true))
    };
    if room - ilen(&extra) < 1 {
        return CloseOutcome::Stop;
    }
    CloseOutcome::Write {
        extra,
        close_n,
        closed_early: true,
    }
}

/// S2176-2200: the budget's close. A repeated token or an answer-now demand
/// closes plainly; else the dialect's wrap-up when it has one, and the
/// wrap-up falls back to the bare close when it leaves no room or does not
/// fit the answer's room (S2186-2200).
fn wrap(
    dialect: &DialectTexts,
    forced: &str,
    tok: &dyn ShapeEncode,
    room: i64,
    looped: bool,
    asked: bool,
    wrap_up_fits: bool,
) -> CloseOutcome {
    // S2178-2179: `wrap_up or reasoning_close` - an empty wrap-up is the
    // bare close too, and looped/asked never take the wrap-up.
    let close = if !looped && !asked && !dialect.reasoning_wrap_up.is_empty() {
        dialect.reasoning_wrap_up.clone()
    } else {
        dialect.reasoning_close.clone()
    };
    // S2180-2184's `closing` helper; Python's first return value is the
    // close's own ids, which the outcome does not carry (their count does).
    let closing = |text: &str| -> (usize, Vec<u32>) {
        if dialect.thinks_in_blocks && !forced.is_empty() {
            let ids = tok.encode(text, true);
            let close_n = ids.len();
            let mut extra = ids;
            extra.extend(tok.encode(forced, true));
            (close_n, extra)
        } else {
            let mut full = text.to_string();
            full.push_str(py_or(forced, &dialect.answer_lead));
            (0, tok.encode(&full, true))
        }
    };
    let (mut close_n, mut extra) = closing(&close);
    if close != dialect.reasoning_close && (room - ilen(&extra) < 1 || !wrap_up_fits) {
        // S2186-2189: the wrap-up must not cost the answer its room: a small
        // cap closes the thinking plainly.
        let (plain_n, plain) = closing(&dialect.reasoning_close);
        close_n = plain_n;
        extra = plain;
    }
    if room - ilen(&extra) < 1 {
        return CloseOutcome::Length;
    }
    CloseOutcome::Write {
        extra,
        close_n,
        closed_early: false,
    }
}

/// S2203-2209: the marker as text, so the prompt does not hand the model its
/// own turn-end token (`parse_special=False`); no room for it ends the
/// request with "stop".
fn quoted(tok: &dyn ShapeEncode, marker: &str, room: i64) -> CloseOutcome {
    let extra = tok.encode(marker, false);
    if room - ilen(&extra) < 1 {
        return CloseOutcome::Stop;
    }
    CloseOutcome::Write {
        extra,
        close_n: 0,
        closed_early: false,
    }
}

/// S2210-2222: the call opens after the blank line the template puts before
/// it (or after closing an open block on a block-structured dialect); no room
/// for the call leaves the finish at "length".
fn call_open(
    dialect: &DialectTexts,
    forced: &str,
    tok: &dyn ShapeEncode,
    room: i64,
    tail: &str,
    parser_in_content: bool,
) -> CloseOutcome {
    let (close_n, extra) = if dialect.thinks_in_blocks && parser_in_content {
        let close_ids = tok.encode(&dialect.reasoning_close, true);
        let close_n = close_ids.len();
        let mut extra = close_ids;
        extra.extend(tok.encode(forced, true));
        (close_n, extra)
    } else {
        // S2218: `len(tail) - len(tail.rstrip("\n"))`, the tail's trailing
        // newlines, counted in CHARS.
        let trailing = tail.chars().count() - tail.trim_end_matches('\n').chars().count();
        let mut text = "\n".repeat(dialect.call_newlines.saturating_sub(trailing));
        text.push_str(forced);
        (0, tok.encode(&text, true))
    };
    if room - ilen(&extra) < 1 {
        return CloseOutcome::Length;
    }
    CloseOutcome::Write {
        extra,
        close_n,
        closed_early: false,
    }
}

/// `len(extra)` for the block's `max_new - n - len(extra) < 1`: Python's
/// ints are unbounded, the id list's length is not.
fn ilen(ids: &[u32]) -> i64 {
    i64::try_from(ids.len()).unwrap_or(i64::MAX)
}

/// Python's `force or fallback` (S2169/S2184): `force` is only tested for
/// truthiness, so an empty forced-call text picks the fallback.
fn py_or<'a>(forced: &'a str, fallback: &'a str) -> &'a str {
    if forced.is_empty() {
        fallback
    } else {
        forced
    }
}
