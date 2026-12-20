//! The Shaper core: the reply loop of `BASALT/serve/service.py`
//! (`Service.run`, S1718-2386) as a state machine. The design is
//! `logs/briefs/DESIGN-shaping.md`, section "Shaper design".
//!
//! This file is the vocabulary - the design's API types and the Shaper's
//! state - and `shaper_pass.rs` is the port: the setup (S1736-1747,
//! S1768-1773, S1895-1903), the per-pass cap and `capped` (S1914-1922), the
//! PT settle (S1946-1971) and the finish (S2367-2384). `on_token` landed in
//! run 8b (`shaper_token.rs`, S1980-2093); `end_pass` lands in run 8c and
//! answers with a [`ShaperError::NotYet`] instead of panicking.
//!
//! The [`Shaper`] is generic over the tokenizer (`ShapeTok` + `ShapeEncode`,
//! the seams of `detok.rs` and `close.rs`) and over the reply parser
//! ([`ShapeParser`] of `parse_seam.rs`). The driver counts nothing:
//! `completion_tokens` is the Shaper's `n`, extras included (the design's
//! "The driver").

use flowtilla_models::parse::Event;

use crate::family::DialectSpec;
use crate::shaping::budget::{AnswerRoom, RequestBudget};
use crate::shaping::close::{DialectTexts, ShapeEncode};
use crate::shaping::detok::{Detokenizer, ShapeTok};
use crate::shaping::parse_seam::{PState, ShapeParser};
use crate::shaping::stops::StopMatcher;
use crate::shaping::tool_calls::CallTally;

/// `serve/prompt.py` L12: the engine rejects `prompt + max_new + 8 > context`.
pub const CTX_SLACK: i64 = 8;

/// The dialect attributes the loop reads on top of [`DialectTexts`] (the base
/// class `BASALT/serve/models/__init__.py` L20-35, `serve/models/qwen.py`).
#[derive(Clone, Debug)]
pub struct ShapeDialect {
    /// the close plan's texts, including `thinks_in_blocks` (S1918).
    pub texts: DialectTexts,
    /// `dialect.stop_texts` encoded `parse_special=True` (the `stop_ids`
    /// property, S156-161): the token ids that end a reply.
    pub stop_ids: Vec<u32>,
    /// `reasoning_ban` (L24): the token text banned after a forced close;
    /// empty means the dialect bans nothing.
    pub reasoning_ban: String,
    /// `forced_call_ends_reply` (L25): a named `tool_choice` ends the reply
    /// after its one call (S1768's `one_call`).
    pub forced_call_ends_reply: bool,
    /// the no-think lead (BASALT `serve/models/__init__.py` L26): the text
    /// between a no-thinking prompt and a forced call's opening (S1771).
    /// Python spells it `no_think` + `_lead`; the `typos` checker reads the
    /// joined name as a misspelling, so the port writes it apart.
    pub no_think_lead: String,
}

impl ShapeDialect {
    /// Build the value from Python's dialect attributes, as a [`DialectSpec`].
    #[must_use]
    pub fn of(spec: &DialectSpec, stop_ids: Vec<u32>) -> Self {
        Self {
            texts: DialectTexts::of(spec),
            stop_ids,
            reasoning_ban: spec.reasoning_ban.to_string(),
            forced_call_ends_reply: spec.forced_call_ends_reply,
            no_think_lead: spec.nothink_lead.to_string(),
        }
    }

    /// The DeepSeek-V4.1 dialect's values (`BASALT/serve/models/deepseek41.py`
    /// L237-262) over the base class, built from MF2's constants:
    /// `reasoning_ban` stays the base class's empty (L24: DeepSeek sets
    /// none), `forced_call_ends_reply` is `FORCED_CALL_ENDS_REPLY` (L258) and
    /// `no_think_lead` is `NOTHINK_LEAD` (L259, the `CALLS_GAP` `"\n\n"`).
    /// The `stop_ids` are the caller's: the dialect's one stop text
    /// (`STOP_TEXTS = (EOS,)`, L256) encoded `parse_special=True` by the
    /// `stop_ids` property (`serve/service.py` 156-161) needs the model's
    /// tokenizer, which only the kit's caller holds.
    #[must_use]
    pub fn deepseek41(stop_ids: Vec<u32>) -> Self {
        Self {
            texts: DialectTexts::deepseek41(),
            stop_ids,
            reasoning_ban: String::new(),
            forced_call_ends_reply: flowtilla_models::deepseek41_dialect::FORCED_CALL_ENDS_REPLY,
            no_think_lead: flowtilla_models::deepseek41_dialect::NOTHINK_LEAD.to_string(),
        }
    }

    /// The Gemma 4 dialect's values (`BASALT/serve/models/gemma4.py`
    /// L388-399) over the base class: `reasoning_ban` stays the base class's
    /// empty (L24: Gemma4 sets none), `forced_call_ends_reply` is the base
    /// class's `false` (L25) and `no_think_lead` the base class's `""` (L26).
    /// The `stop_ids` are the caller's: the dialect's three stop texts
    /// (`STOP_TEXTS = (END_TURN, EOS, RESPONSE)`, L390) encoded
    /// `parse_special=True` by the `stop_ids` property (`serve/service.py`
    /// 156-161) need the model's tokenizer, which only the kit's caller holds.
    #[must_use]
    pub fn gemma4(stop_ids: Vec<u32>) -> Self {
        Self {
            texts: DialectTexts::gemma4(),
            stop_ids,
            reasoning_ban: flowtilla_models::gemma4_dialect::REASONING_BAN.to_string(),
            forced_call_ends_reply: flowtilla_models::gemma4_dialect::FORCED_CALL_ENDS_REPLY,
            no_think_lead: flowtilla_models::gemma4_dialect::NOTHINK_LEAD.to_string(),
        }
    }

    /// The Muse Glimmer dialect's values (`BASALT/serve/models/museglimmer.py`
    /// L238-243, the base class `BASALT/serve/models/__init__.py` L20-35):
    /// the texts of [`DialectTexts::museglimmer`], `reasoning_ban` stays the
    /// base class's empty (L24: Muse Glimmer sets none),
    /// `forced_call_ends_reply` is the base class's false (L25) and
    /// `no_think_lead` the base class's empty (L26). The `stop_ids` are the
    /// caller's: the dialect's stop texts (`STOP_TEXTS = (EOT, END_TEXT)`,
    /// L239) encoded `parse_special=True` by the `stop_ids` property
    /// (`serve/service.py` 156-161) need the model's tokenizer, which only
    /// the kit's caller holds.
    #[must_use]
    pub fn museglimmer(stop_ids: Vec<u32>) -> Self {
        Self {
            texts: DialectTexts::museglimmer(),
            stop_ids,
            reasoning_ban: String::new(),
            forced_call_ends_reply: false,
            no_think_lead: String::new(),
        }
    }
}

/// Everything the Shaper needs from the request and the service, as data.
#[derive(Clone, Debug)]
pub struct ShapeConfig {
    /// the request's `thinking`.
    pub thinking: bool,
    /// the output cap `max_new` (S1718's argument; lowered by the settle).
    pub max_new: i64,
    /// the service's `answer_room` (S275): `"auto"` or a fixed reserve.
    pub answer_room: AnswerRoom,
    /// the sampling dict as `answer_budget` reads its budget fields
    /// (`RequestBudget`, S400-411, `budget.rs`).
    pub req_budget: RequestBudget,
    /// `budget_asked` (S1737): the request's own budget, the service default
    /// included, before the answer room and before any settle.
    pub budget: Option<i64>,
    /// `thinking_loop_tokens` (S277, default 256): the loop guard's run length.
    pub thinking_loop_tokens: i64,
    /// the request's stop strings (`stop_strings`, already validated: no
    /// empties).
    pub stops: Vec<String>,
    /// the forced call's opening text, `force` (S1718's argument).
    pub force: Option<String>,
    /// the engine's capabilities (clippy keeps the bools apart from the rest).
    pub caps: ShapeCaps,
    /// the prompt's shape: its length, the engine's context, and whether the
    /// engine may clip it.
    pub prompt: ShapePrompt,
}

/// The engine and service capabilities of [`ShapeConfig`] (S1897, S2241-2245,
/// S2263).
#[derive(Clone, Copy, Debug)]
pub struct ShapeCaps {
    /// whether the engine's `generate` takes `stop_soon` (S1897).
    pub soft_stops: bool,
    /// whether the engine takes a `logit_bias` (the S2241-2245 tests: not a
    /// batch engine, no context info without bias support).
    pub ban_allowed: bool,
    /// the service has a grammar for this request (`has_grammar`, S2263).
    pub has_grammar: bool,
}

/// The prompt half of [`ShapeConfig`]: what kind of prompt the run drives and
/// how much room the engine sees around it.
#[derive(Clone, Copy, Debug)]
pub struct ShapePrompt {
    /// the prompt's token count at the start of the reply.
    pub prompt_len: i64,
    /// the engine's reported context (`self.engine.max_context or known_ctx`,
    /// S1949/S1963), 0 when the engine reports none.
    pub max_context: i64,
    /// the prompt is a text prompt the engine may clip: Python's
    /// `isinstance(ids, PromptText) and ids.clip` (S1914, S1951, S1962).
    pub clip_text_prompt: bool,
    /// the grammar's prompt offset the prompt assembly leaves behind
    /// (`gprompt0`, S1868-1880): the driver passes `len(ids) - tail_n` per
    /// S1869-1880, or 0 for Python's `None` (S1877-1880 drop it when it is
    /// not inside the prompt).
    pub grammar_at0: i64,
}

/// What `begin_pass` hands the driver for one engine pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassPlan {
    /// the ids the driver appends to the prompt before this pass (S2258:
    /// prompt + seg + extra); empty for the first pass.
    pub prompt_extension: Vec<u32>,
    /// the cap to run the engine with (S1920-1922).
    pub cap: i64,
    /// the driver offers the engine a `stop_soon` event this pass (S1911).
    pub soft_stop_capable: bool,
    /// the prompt length where the reply's own tokens begin (S2260), 0 while
    /// unset (Python's `None`).
    pub reply_at: i64,
    /// the grammar's prompt offset (S2263-2272, Python's `gprompt0`), 0 while
    /// unset (Python's `None`).
    pub grammar_at: i64,
    /// the ids to ban via `logit_bias` this pass (S2241-2249's decision, as
    /// `PassPlan.ban_ids` of the design).
    pub ban_ids: Vec<u32>,
}

/// The action the Shaper asks the driver to take after a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// keep feeding.
    Continue,
    /// set the pass's `stop_soon` event once and keep feeding (S2053-2056).
    SoftStop,
    /// STOP the engine: the pass ends here.
    EndPass,
}

/// One token's worth of parser events plus the driver action (the logprob
/// seam rides on `state_before`/`state_after`, OUT for these runs).
#[derive(Clone, Debug)]
pub struct Step {
    /// the cut events the driver yields for this token.
    pub events: Vec<Event>,
    /// what the driver does next.
    pub action: Action,
    /// `parser.state` before this token's feed (S1980-2093 reads it).
    pub state_before: PState,
    /// `parser.state` after this token's feed.
    pub state_after: PState,
}

/// The engine's answer to a pass ending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Next {
    /// another pass: extend the prompt with `extra_ids` (S2258).
    Continue { extra_ids: Vec<u32> },
    /// the reply is over; call [`Shaper::finish`].
    Done,
}

/// The finish info of S2379-2384 (the timings and the prompt count stay with
/// the driver and the API layer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoneInfo {
    /// the finish word the reply ends on: `"stop"`, `"length"` or `"cancel"`
    /// (S1741, S2368-2369, S2274-2275); `ends_on_tool_calls` answers true
    /// only for `"stop"`.
    pub finish: String,
    /// `n`: the engine tokens of the reply, extras included (S2381).
    pub completion_tokens: i64,
    /// `thinking_n`: the tokens written while thinking (S2382).
    pub reasoning_tokens: i64,
    /// the stop string that ended the reply, S2383-2384.
    pub stop_sequence: Option<String>,
    /// whether a stop string was hit (the `stop_hit` seam of the design).
    pub stop_hit: bool,
    /// Python's `whole` (basalt @ 0db0a4faa, serve/api/openai.py 148): the reply yielded at least one tool call,
    /// and every call that streamed (`tool_start`) also got its closing `tool_call`.
    pub tool_calls_whole: bool,
}

/// The Shaper's error surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaperError {
    /// the PT settle overflowed the context (S1951's `overflow_error`): the
    /// counted prompt, the cap and the engine's context.
    Overflow {
        /// the prompt the engine counted.
        counted: i64,
        /// the output cap.
        max_new: i64,
        /// the engine's reported context (> 0).
        ctx: i64,
    },
    /// a stub of a later run, returned instead of a panic.
    NotYet {
        /// which entry point, and its run.
        feature: &'static str,
    },
}

impl std::fmt::Display for ShaperError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShaperError::Overflow { counted, max_new, ctx } => write!(
                f,
                "request exceeds the context window: prompt ({counted} tokens) + max tokens \
                 ({max_new}) exceeds the context ({ctx})",
            ),
            ShaperError::NotYet { feature } => write!(f, "{feature} lands in a later run"),
        }
    }
}

impl std::error::Error for ShaperError {}

/// The per-reply flags of S1895-1903 and the pass bookkeeping of the token
/// loop: set by the ports of 8a, read and rewritten by the token loop (run
/// 8b) and the close (run 8c), and readable by the driver. `None` in Python
/// is `0` (the counters and offsets) or `None` (the texts and ids). The
/// bools are grouped (clippy `struct_excessive_bools`).
#[derive(Debug, Default)]
pub struct ReplyFlags {
    /// `one_call` (S1768): a named `tool_choice`; the reply is that one call.
    pub one_call: bool,
    /// `answered` (S1744): any content or tool event emitted.
    pub answered: bool,
    /// the flags set once per reply (S1898, S1900).
    pub once: OnceFlags,
    /// `force` (S1773): the live forced-call text; `new` cleared it when the
    /// opening went into the parser, the close resets it per branch (the
    /// design's "The force resets belong to the Shaper").
    pub force: Option<String>,
    /// `run_id` (S1901): the token the thinking is repeating.
    pub run_id: Option<u32>,
    /// `run_n` (S1901): how often it repeated in a row.
    pub run_n: i64,
    /// the quoted-marker state of S1899.
    pub quote: QuoteFlags,
    /// the thinking-budget flags the token loop reads (S1917-1930).
    pub budget: BudgetFlags,
    /// the pass flags of the running pass (the `soft` event S1911/S2053).
    pub pass: PassFlags,
    /// `answer_now` (S2049/S2054): the sticky answer-now flag; unlike the
    /// `soft` event it survives the pass, so it lives here, not in
    /// [`PassFlags`].
    pub answer_now: bool,
}

/// The flags a reply sets at most once: S1898's `closed_early` (the thinking
/// was already closed once, the close of run 8c reads it) and S1900's
/// `pt_settled` (the PT line was applied to the total cap).
#[derive(Debug, Default)]
pub struct OnceFlags {
    /// `closed_early` (S1898): the thinking was already closed once.
    pub closed_early: bool,
    /// `pt_settled` (S1900): the PT line was applied to the total cap.
    pub pt_settled: bool,
}

/// `quoted`, `quoted_n` and `marker` (S1899): the answer ended inside a
/// quote, its marker is text, and the continuation count.
#[derive(Debug, Default)]
pub struct QuoteFlags {
    /// `quoted`: the answer ended inside a quote.
    pub quoted: bool,
    /// `quoted_n`: the quoted-marker continuations so far.
    pub quoted_n: i64,
    /// `marker`: the quoted marker's text.
    pub marker: String,
}

/// The thinking-budget flags: `may_think` (S1917) recomputed at `begin_pass`
/// and read by the settle, `capped` (S1920/S1971) and `wrap` (S1930).
#[derive(Debug, Default)]
pub struct BudgetFlags {
    /// `may_think` (S1917): the pass could still think.
    pub may_think: bool,
    /// `capped` (S1920/S1971): this pass runs on the thinking budget.
    pub capped: bool,
    /// `wrap` (S1930): the budget was reached in a pass it caps.
    pub wrap: bool,
}

/// The running pass's flags: the per-pass `soft` event and its overshoot
/// state, and the ban decision for the next pass.
#[derive(Debug, Default)]
pub struct PassFlags {
    /// the `stop_soon` event was raised this pass (per pass, S2053/S2146).
    pub soft_seen: bool,
    /// `over` (S1930): the budget was reached in a pass it does not cap, so
    /// the engine was asked to stop soon and the hard bound guards on.
    pub over: bool,
    /// S2241-2249 decided to ban the thinking's reopen for the next pass.
    pub ban_next: bool,
}

/// The reason the running pass broke (run 8b): a `break` in the token loop
/// sets exactly one of these and stops the loop, so they are mutually
/// exclusive (`end_pass`, run 8c, reads them in the S2145-2150 priority
/// order). `looped`/`asked` refine the `wrap` flag (Python's `wrap = looped`,
/// S1929-S1933); Python's fourth refiner `reopened` (S1932) has no variant:
/// no ported dialect can set it, the reopen block S2044-2055 being OUT (the
/// design's "OUT" list).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PassBreak {
    /// the pass still runs, or it ended without a break (a drained engine, a
    /// stop or a one-call finish).
    #[default]
    Running,
    /// `looped` (S1931): a repeated token ended the thinking.
    Looped,
    /// `asked` (S1933): the client's answer-now closed the thinking with no
    /// soft stop to wait for.
    Asked,
    /// `ended_thinking` (S1936): the turn ended inside the thinking.
    EndedThinking,
    /// `opens` (S1937): the thinking is over: write the forced call's opening.
    Opens,
}

/// The Shaper's state: the reply loop's locals, ported one Python line each
/// (the line tags live with the setters in `shaper_pass.rs`).
#[derive(Debug)]
pub struct Shaper<'a, T: ShapeTok + ShapeEncode, P: ShapeParser> {
    pub(crate) cfg: ShapeConfig,
    pub(crate) dialect: ShapeDialect,
    pub(crate) tok: &'a T,
    pub(crate) parser: P,
    pub(crate) detok: Detokenizer<'a, T>,
    /// `stops` (S1746-1747): the stop-string matcher, None without stop strings.
    pub(crate) stops: Option<StopMatcher>,
    /// `budget` (S1736): the live thinking limit, None when the thinking has
    /// no limit or, after a wrap (S2177), no limit any more.
    pub(crate) budget: Option<i64>,
    /// `budget_asked` (S1737).
    pub(crate) budget_asked: Option<i64>,
    /// `budget_ready` (S1738).
    pub(crate) budget_ready: bool,
    /// `n` (S1741): the engine tokens of the reply, extras included.
    pub(crate) n: i64,
    /// `finish` (S1741): the finish reason, "length" until a stop says else.
    pub(crate) finish: String,
    /// `thinking_n` (S1743): the tokens written while thinking.
    pub(crate) thinking_n: i64,
    /// `thought` (S1895): the reasoning tokens so far.
    pub(crate) thought: i64,
    /// `reply_at` (S1902): the prompt length where the reply begins, 0 for
    /// Python's None.
    pub(crate) reply_at: i64,
    /// `gprompt0` (S2263): the grammar offset, 0 for Python's None; `new`
    /// seeds it from `ShapePrompt.grammar_at0` (S1868-1880).
    pub(crate) gprompt0: i64,
    /// the cap of the pass the driver is running (S1920's `cap`, rewritten by
    /// the settle's clip at S1955).
    pub(crate) cap: i64,
    /// `n_pass0` (S1928): `n` when the current pass began.
    pub(crate) n_pass0: i64,
    /// the close's ids `end_pass` queues for the next pass (S2258).
    pub(crate) pending_ext: Vec<u32>,
    /// the running `len(prompt)` (S2257): starts at the prompt's length and
    /// grows by every extension `end_pass` hands the next pass.
    pub(crate) prompt_len: i64,
    /// `raw_ids` (S1786): every generated id, the stop ids included (the
    /// `--debug` raw print S2351-2352; run 8c appends the extras there too).
    pub(crate) raw_ids: Vec<u32>,
    /// `seg` (S1929): this pass's tokens; the stop id never enters it
    /// (S2004-2005), it resets per pass.
    pub(crate) seg: Vec<u32>,
    /// `tail` (S1782): the last 2 characters written, engine tokens only -
    /// the extras never feed it (S2013).
    pub(crate) tail: String,
    /// the reason the running pass broke, once one did (run 8b; the per-pass
    /// flags of S1929-1937 minus `wrap`, which rides on `reply.budget`).
    pub(crate) pass_break: PassBreak,
    /// whether the token loop broke this pass (S2094-2095): Python's
    /// `drained = True` sits in the loop's `else:`, so any `break` leaves the
    /// pass not drained, whatever the driver's stream-end flag says.
    pub(crate) broke: bool,
    /// the per-reply flags of S1895-1903 and the loop bookkeeping.
    pub reply: ReplyFlags,
    /// `calls`/`streamed`/`finished` (serve/api/openai.py 131-148): the tool-call tally behind `DoneInfo::tool_calls_whole`.
    pub(crate) tally: CallTally,
}
