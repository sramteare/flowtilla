//! The home of `Service.py`'s generation logic (P0a names it; task LA7 ports
//! it, `docs/plan.md` §6 rows P0a and LA7).
//!
//! What lives here is the shaping of a reply between the engine's raw token
//! stream and the API layer's translation: the stop strings that cut the
//! answer, the answer room a thinking reply keeps, the thinking budget and
//! its wrap-up, and the thinking-loop guard. It is engine-neutral on purpose:
//! every one of these rules acts on the reply's text and the request's
//! [`GenRequest`](crate::generate::GenRequest), never on how the tokens
//! arrived - Basalt's wire session, the generic OpenAI-HTTP child and the mock
//! all feed the same shaping, and the Python's own `Service.run` loop
//! (`serve/service.py`) is one loop over every engine kind for the same
//! reason. The dialect's output parser (which splits a reply into thinking,
//! answer and tool-call spans) is `flowtilla-models`' and lands with LA5;
//! this module drives it, it does not own it.
//!
//! The Python lines LA7 ports (`serve/service.py`, the live tree
//! `basalt-live-main` 0db0a4faa):
//!
//! - **stop strings**: the answer cut at the first one and the held tail
//!   released only when it is not a stop (`cut`, S1747-1764 and S2367-2383;
//!   `StopMatcher`, `serve/util/text.py` T108-140);
//! - **answer room**: `answer_reserve` (S380-388) - a thinking reply's cap
//!   keeps `max(512, cap // 4)` tokens for the answer, at most half the cap,
//!   and a cap below `ANSWER_ROOM_MIN_CAP` (32, S65) is left as it is;
//! - **thinking budget and wrap-up**: `reasoning_budget` (S345-373),
//!   `wrap_up_cost`/`wrap_up_fits`/`answer_budget` (S390-423), the wrap-up
//!   text `REASONING_WRAP_UP` (L61) and the wrap the run loop writes when the
//!   budget is reached (the budget check S2057-2078, after the pass
//!   S2140-2151, choosing the close S2168-2200, writing it S2223-2236: the
//!   engine stops soon, the overshoot is not re-read through the prompt
//!   path); a wrap that stops the engine softly may keep `WRAP_SOFT_MAX`
//!   (S67) tokens past the budget;
//! - **thinking-loop guard**: `thinking_loop_tokens` (S277, default 256) -
//!   one token repeated that often in the thinking ends it with the repeated-
//!   token wrap (`run_id`, S1901).
//!
//! `budget.rs` is landed: the pure half of the answer room and the thinking
//! budget. The shaping counts token ids. Engines that return only text use
//! the model's local tokenizer when there is one; otherwise the id-counted
//! guards are off, with a one-time log line, wired by LC5 or the LB
//! adapters.

mod budget;
mod close;
mod detok;
mod gprompt0;
mod logprobs;
mod parse_seam;
mod shaper;
mod shaper_end;
mod shaper_pass;
mod shaper_token;
mod sink;
mod stops;
mod think_guard;
mod tool_calls;

pub use budget::{
    answer_budget, answer_reserve, reasoning_budget, request_budget, wrap_up_fits, AnswerRoom, RequestBudget,
    ANSWER_RESERVE_MIN, ANSWER_ROOM_MIN_CAP, WRAP_SOFT_MAX,
};
pub use close::{plan_close, CloseOutcome, DialectTexts, PassEnd, ShapeEncode};
pub use detok::{Detokenizer, ShapeTok, Utf8Inc};
pub use logprobs::{entry as logprob_entry, Channels as LogprobChannels};
pub use parse_seam::{PState, ShapeParser};
pub use shaper::{
    Action, BudgetFlags, DoneInfo, Next, OnceFlags, PassFlags, PassPlan, QuoteFlags, ReplyFlags, ShapeCaps,
    ShapeConfig, ShapeDialect, ShapePrompt, Shaper, ShaperError, Step, CTX_SLACK,
};
pub use sink::{shaper_sinks, ShapeModel, ShaperSink};
pub use stops::{cut, finish_stops, StopMatcher};
pub use think_guard::{think_off_grammar, ThinkGuard};
