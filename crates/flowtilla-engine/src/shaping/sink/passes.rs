//! The pass half of `LE1b` r2's sink (`LE1b r2s`, split out of `sink.rs` for the rules'
//! 400-line cap): the words one pass goes out with, and the pass-end rule the two hooks and
//! `finish` share. Both are free functions of the Shaper's own state, so neither needs the
//! sink's generics beyond the [`Shaper`] it reads.

use flowtilla_models::parse::Event;

use crate::basalt::backend::session_task::PassWords;
use crate::generate::FinishReason;
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::ShapeTok;
use crate::shaping::parse_seam::ShapeParser;
use crate::shaping::shaper::{Next, PassPlan, Shaper};

/// The words of one pass (Python's per-pass `engine.generate(prompt, cap, sampling, ...)`,
/// `basalt @ 0db0a4faa, serve/service.py` 1925-1927): the plan's cap, the ban (EMPTY on a
/// batched engine, S2241: one bias map serves every slot of the batch) and the two offsets,
/// 0 being Python's None (`REPLY_KEY` S2259-2260, `GPROMPT_KEY` S2261-2272 - an offset
/// outside the prompt is not sent, S2270-2271).
pub(super) fn pass_words(plan: &PassPlan, batched: bool, prompt: Option<Vec<u32>>) -> PassWords {
    PassWords {
        prompt,
        cap: u32::try_from(plan.cap.max(0)).unwrap_or(u32::MAX),
        ban_ids: if batched { Vec::new() } else { plan.ban_ids.clone() },
        reply_at: u32::try_from(plan.reply_at).ok().filter(|at| *at > 0),
        grammar_at: u32::try_from(plan.grammar_at).ok().filter(|at| *at > 0),
    }
}

/// The pass this engine's end leaves (S2094-2095, S2274-2275): `drained` is the engine's own
/// end with no ask of the sink's, and a sink stop is NOT a client cancel - `cancelled` needs
/// the engine's `Cancel` and no ask of the sink's own. `next_pass` and `finish` take the same
/// rule, so the two never disagree, and `finish` takes it only when `next_pass` never ran.
pub(super) fn end_of_pass<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static>(
    shaper: &mut Shaper<'static, T, P>,
    engine: FinishReason,
    stop_asked: bool,
) -> (Vec<Event>, Next) {
    let drained = matches!(engine, FinishReason::Stop | FinishReason::Length) && !stop_asked;
    let cancelled = engine == FinishReason::Cancel && !stop_asked;
    shaper
        .end_pass(drained, cancelled)
        .unwrap_or_else(|_| (Vec::new(), Next::Done))
}
