//! `ShaperSink`: the production [`TokenSink`] over LA7's [`Shaper`] (LE1, run
//! `le1-r2`). One sink serves one request: it is made per request from a
//! [`ShapeModel`] built once per configured model, and it turns the engine's
//! token ids into [`Delta`]s exactly the way the Python's run loop turns the
//! Shaper's events into chunks (`basalt @ 0db0a4faa, serve/api/openai.py
//! 125-145` for the event-to-chunk mapping, `serve/service.py` S2094-2386 for
//! the loop it drives).
//!
//! The sink drives the Shaper's passes (`LE1b` r2): `first_pass` hands the session pass 1's
//! [`PassPlan`](crate::shaping::shaper::PassPlan) - or nothing when that plan answers the
//! request's own words, so a single-pass request stays byte-identical on the wire - and
//! `next_pass` runs `end_pass` and answers with the next pass's words on `Next::Continue`
//! (S2258's `prompt + seg + extra`). `Action::SoftStop` latches the pass's soft flag and
//! `wants_stop_soon` reports it: the session hands the core `Input::StopSoon`
//! (P4.10) instead of ignoring the soft stop. A `Continue` the session cannot run - a text prompt,
//! where it holds no ids - closes the reply at `"length"` (S2191-2192, S2221-2222), and an
//! `end_pass` the hooks already took is never taken twice.
//!
//! The LA8 precondition rides on every path: every event the Shaper hands
//! back - `Shaper::new`'s opening, each `Step.events`, `end_pass`'s extras
//! and `finish`'s events - goes into a yielded Delta, because
//! `ends_on_tool_calls` is only right when nothing was dropped
//! ([`DoneInfo::ends_on_tool_calls`](crate::shaping::DoneInfo)).

use std::collections::VecDeque;
use std::sync::Arc;

use flowtilla_models::parse::Event;

use crate::basalt::backend::session_task::{
    PassStep, PassWords, PromptIdsCell, SinkEnd, SinkFacts, SinkMaker, TokenSink,
};
use crate::basalt::wire::Logprobs;
use crate::generate::{AnswerNow, ChannelEntry, Delta, FinishReason, GenRequest};
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::ShapeTok;
use crate::shaping::parse_seam::{PState, ShapeParser};
use crate::shaping::shaper::{Action, Next, PassPlan, Shaper, Step};
use crate::shaping::LogprobChannels;

mod config;
mod deltas;
mod lp;
mod passes;
mod raw;
mod trace;

// The kit type `config::request_shape` reads, exported from here so the module
// graph stays a tree (`config` must not import this module back).
pub use config::ShapeModel;
use config::{request_shape, RequestShape};
use deltas::CallStream;
use passes::{end_of_pass, pass_words};
use raw::RawSink;
use trace::{empty_reply_trace, remember_push, Delivered, TraceFacts};

/// The shaped variant's state: the Shaper, the opening events held until the
/// first `push` (or `finish`), the stop flag and the tool-call index table - plus the
/// `LE1b` r2 pass state the session's loop drives: pass 1's plan and the request's own
/// words, the facts the continuations are built from, the ids and the prompt each pass
/// extends, and the `end_pass` the hooks already took.
/// How pass 1's words are chosen for a prompt the session holds no ids for (C1a round 3b run 2b,
/// `basalt @ 0db0a4faa, serve/service.py` 1910-1916).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassOne {
    /// The request's own words and cap: a text prompt with no cell, or a rendered one that clips
    /// (it learns its budget from the engine's count, 1966-1971).
    Own,
    /// The plan's words, the budget's cap included: a rendered prompt that does not clip.
    Planned,
}

/// What the session does with a rendered text prompt before the first GEN:
/// `RequestShape::forced_grammar`, `serve/service.py::Service.run`'s
/// `forced_now and has_grammar`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FirstPrompt {
    /// Leave the prompt as it is.
    AsIs,
    /// Resolve it to ids before the first GEN, as Python's `PromptText.resolve`.
    ResolveToIds,
}

#[derive(Default)]
struct SoftPass {
    /// The answer-now flag was passed to `Shaper::answer_now` this pass.
    passed: bool,
    /// A `SoftStop` was returned this pass.
    asked: bool,
}

struct ShapedSink<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> {
    shaper: Shaper<'static, T, P>,
    /// `Shaper::new`'s opening events: the forced call's announced opening,
    /// held for the first Delta (the Python yields them before its first
    /// token, S1771-1773).
    opening: Vec<Event>,
    opening_out: bool,
    /// the sink asked the engine to STOP (a real driver stops feeding after `EndPass`;
    /// the engine's later tokens are dropped here). Per pass: a continuation clears it,
    /// as the session clears its own `sink_stop`.
    stop_asked: bool,
    /// The request's answer-now flag (P4.10), polled before each `on_token`.
    answer_now: Option<AnswerNow>,
    /// This pass's soft-stop state, grouped (the lint's bool threshold):
    /// whether the answer-now flag was passed on and whether a `SoftStop`
    /// was returned - `wants_stop_soon` reports the second.
    soft: SoftPass,
    /// the openai.py 131-144 `streamed`/`calls` tables behind the Delta map.
    calls: CallStream,
    /// Pass 1's plan: the `begin_pass` of S1910-1930 `for_request` ran; the session takes
    /// it from `first_pass` (`LE1b` r2), a driver that asks no pass never sees it.
    plan: PassPlan,
    /// The request's own words (`PassWords::of_request`): a plan answering them
    /// changes nothing on the wire, so `first_pass` leaves the request alone.
    own: PassWords,
    /// The guarded grammar when the thinking-off guard changed the request's
    /// (`RequestShape::grammar` differing from `GenRequest::grammar`); `None`
    /// keeps the request's own. `guarded_grammar` hands it to the session.
    guarded_grammar: Option<String>,
    /// `RequestShape::forced_grammar`; `forced_call_under_grammar` hands it to the session.
    first_prompt: FirstPrompt,
    /// `SinkFacts.prompt_ids`: S2258's `prompt`. None for a text prompt, where the sink has
    /// nothing to extend and the reply ends as the single-pass one does (LE4 brings ids).
    prompt_ids: Option<Vec<u32>>,
    /// C1a round 3b: `SinkFacts.prompt_ids_later` - a rendered prompt's ids, filled in the
    /// background by the session. The sink reads the cell at a pass end that may continue and
    /// parks on it (`pass_step`/`resume_pass`) until the ids are there.
    prompt_ids_later: Option<PromptIdsCell>,
    /// C1a round 3b run 2b: how `first_pass` picks pass 1's words for a prompt the session holds
    /// no ids for, decided once from `SinkFacts.prompt_ids_later` and `SinkFacts.prompt_clips`.
    pass_one: PassOne,
    /// The engine finish remembered while `pass_step` parked on an empty cell (C1a round 3b):
    /// `resume_pass` re-runs `pass_step` with it once the cell is filled.
    waiting: Option<FinishReason>,
    /// `SinkFacts.batched`: the reasoning ban is skipped on a batched engine (S2241).
    batched: bool,
    /// This pass's generated ids as pushed (S2258's `seg`; the stop id never enters).
    pass_ids: Vec<u32>,
    /// The prompt the running pass extends (S2257's `len(prompt)`): `prompt_ids`
    /// for pass 2, then the extension itself for pass 3 and on.
    running: Option<Vec<u32>>,
    /// `end_pass`'s `Next` once `next_pass` took it: `finish` never takes it twice.
    ended: Option<Next>,
    /// An ended pass's extra events, held for the next Delta (S2236-2237: the driver yields
    /// them before its next request, S2254-2256 even when a stop hit ends the reply).
    held: Vec<Event>,
    /// `serve/service.py::Service.run`: the tracker exists only when the request asked for logprobs.
    lp: Option<LogprobChannels>,
    /// The ended pass's extras' entries, riding the next Delta ahead of its own, as `held` does.
    held_lp: Vec<ChannelEntry>,
    recent: VecDeque<u32>,
    passes: u32,
    delivered: Delivered,
}

/// The request's path: the shaped reply or the raw completion (step 3). Both
/// states ride behind a `Box`: the Shaper's is the large one, and the raw one
/// carries the dialect's `stop_ids` list since `LE1` run `r4`.
enum Inner<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> {
    Shaped(Box<ShapedSink<T, P>>),
    Raw(Box<RawSink<T>>),
}

/// The production sink: [`Shaper`] (or the raw path) behind [`TokenSink`].
pub struct ShaperSink<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> {
    /// taken out by `finish`; a sink that already finished yields empties.
    inner: Option<Inner<T, P>>,
}

impl<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> ShaperSink<T, P> {
    /// The sink of one request: its `ShapeConfig` from [`request_shape`],
    /// the model's parser built `(thinking, tools, true)` and the Shaper it
    /// feeds, then `begin_pass` - pass 1's plan, which `first_pass` hands the session
    /// (`LE1b` r2) and a driver that asks no pass never sees.
    #[must_use]
    pub fn for_request(model: &ShapeModel<T, P>, req: &GenRequest, facts: &SinkFacts) -> Self {
        if req.reasoning.raw {
            return Self {
                inner: Some(Inner::Raw(Box::new(RawSink::new(
                    // S2494: the raw path stops on the dialect's stop ids too
                    // (the Shaper reads the same list, `shaper_token.rs` 71).
                    model.tok,
                    model.dialect.stop_ids.clone(),
                    non_empty(&req.stop),
                )))),
            };
        }
        let RequestShape {
            cfg,
            tools,
            grammar,
            forced_grammar,
        } = request_shape(model, req, facts);
        let thinking = cfg.thinking;
        // S1719: `Service.run`'s parser flag `stream_tools` defaults to True;
        // IR-9 carries the request's own word (S1719 default, the routes'
        // `bool(req.get("stream"))`: serve/api/openai.py 106, serve/api/anthropic.py 47).
        let parser = (model.parser)(cfg.thinking, tools.as_ref(), req.stream_tools);
        let (mut shaper, opening) = Shaper::new(cfg, model.dialect.clone(), model.tok, model.marks.clone(), parser);
        // S1910-1930: pass 1's plan. `LE1b` r2's `first_pass` is where the session takes
        // it; a driver that asks no pass still gets its pass state from this call.
        let plan = shaper.begin_pass();
        Self {
            inner: Some(Inner::Shaped(Box::new(ShapedSink {
                shaper,
                opening,
                opening_out: false,
                stop_asked: false,
                answer_now: req.answer_now.clone(),
                soft: SoftPass::default(),
                calls: CallStream::new(),
                plan,
                own: PassWords::of_request(req),
                guarded_grammar: if grammar == req.grammar { None } else { grammar },
                first_prompt: if forced_grammar {
                    FirstPrompt::ResolveToIds
                } else {
                    FirstPrompt::AsIs
                },
                prompt_ids: facts.prompt_ids.as_deref().map(<[u32]>::to_vec),
                prompt_ids_later: facts.prompt_ids_later.clone(),
                pass_one: if facts.prompt_ids_later.is_some() && !facts.prompt_clips {
                    PassOne::Planned
                } else {
                    PassOne::Own
                },
                waiting: None,
                batched: facts.batched,
                pass_ids: Vec::new(),
                running: None,
                ended: None,
                held: Vec::new(),
                lp: req.logprobs.map(|_| LogprobChannels::new(thinking)),
                held_lp: Vec::new(),
                recent: VecDeque::with_capacity(64),
                passes: 1,
                delivered: Delivered::default(),
            }))),
        }
    }
}

/// The request's stop strings without the empties (`stop_strings` drops them,
/// `basalt @ 0db0a4faa, serve/util/text.py 89-105`; the matcher debug-asserts).
fn non_empty(stops: &[String]) -> Vec<String> {
    stops.iter().filter(|s| !s.is_empty()).cloned().collect()
}

/// The Step an unreachable [`ShaperError`] stands in for: `on_token` and
/// `end_pass` read no fallible source (their docs), so the engine's token
/// stream never produces one; the sink must not panic, so it yields nothing.
fn no_step() -> Step {
    Step {
        events: Vec::new(),
        action: Action::Continue,
        state_before: PState::Content,
        state_after: PState::Content,
    }
}

/// The `DoneInfo`'s `thinking_n` (an `i64`, S2382) and `completion_tokens` (the
/// loop's own `n`, S2381/S2633) as the [`SinkEnd`]'s `u32`: clamped at 0 and
/// `u32::MAX` (the counts only grow in Python's loop; a bound outside the `u32`
/// is carried to the bound, never wrapped).
fn count_u32(n: i64) -> u32 {
    u32::try_from(n.clamp(0, i64::from(u32::MAX))).unwrap_or(u32::MAX)
}

impl<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> TokenSink
    for ShaperSink<T, P>
{
    fn push(&mut self, id: u32, logprobs: Option<Logprobs>) -> Delta {
        match self.inner.as_mut() {
            None => Delta::default(),
            Some(Inner::Shaped(s)) => {
                if s.stop_asked {
                    return Delta::default();
                }
                // P4.10: poll the answer-now flag before the token, as Python
                // polls `live.answer_now` per token; pass it on once per pass.
                if !s.soft.passed && s.answer_now.as_ref().is_some_and(AnswerNow::is_set) {
                    s.shaper.answer_now();
                    s.soft.passed = true;
                }
                let is_stop = s.shaper.dialect.stop_ids.contains(&id);
                remember_push(&mut s.recent, id);
                let step = s.shaper.on_token(id).unwrap_or_else(|_| no_step());
                let mut lp = std::mem::take(&mut s.held_lp);
                lp.extend(lp::token_entries(
                    s.lp.as_mut(),
                    s.shaper.tok,
                    id,
                    logprobs,
                    is_stop,
                    &step,
                ));
                // S2258's `seg`, as the Shaper counts it: the stop id never enters
                // (S2004-2005), so it never enters the next pass's prompt either.
                if !s.shaper.dialect.stop_ids.contains(&id) {
                    s.pass_ids.push(id);
                }
                let mut events = Vec::new();
                if !s.opening_out {
                    events.append(&mut s.opening);
                    s.opening_out = true;
                }
                // The ended pass's extras go out ahead of this pass's tokens (S2236-2237).
                events.append(&mut s.held);
                events.extend(step.events);
                if step.action == Action::EndPass {
                    s.stop_asked = true;
                }
                if step.action == Action::SoftStop {
                    s.soft.asked = true;
                }
                let mut delta = Delta::default();
                s.calls.apply(events, &mut delta);
                delta.lp = lp;
                s.delivered.add(&delta);
                delta
            }
            Some(Inner::Raw(r)) => {
                if r.stop_asked() {
                    return Delta::default();
                }
                Delta {
                    content: r.push(id),
                    ..Delta::default()
                }
            }
        }
    }

    fn wants_stop(&self) -> bool {
        match self.inner.as_ref() {
            Some(Inner::Shaped(s)) => s.stop_asked,
            Some(Inner::Raw(r)) => r.stop_asked(),
            None => false,
        }
    }

    fn wants_stop_soon(&self) -> bool {
        match self.inner.as_ref() {
            Some(Inner::Shaped(s)) => s.soft.asked,
            Some(Inner::Raw(_)) | None => false,
        }
    }

    /// The thinking-off guard's grammar (S57-64), when it changed the request's.
    fn guarded_grammar(&self) -> Option<String> {
        match self.inner.as_ref() {
            Some(Inner::Shaped(s)) => s.guarded_grammar.clone(),
            Some(Inner::Raw(_)) | None => None,
        }
    }

    fn forced_call_under_grammar(&self) -> bool {
        match self.inner.as_ref() {
            Some(Inner::Shaped(s)) => s.first_prompt == FirstPrompt::ResolveToIds,
            Some(Inner::Raw(_)) | None => false,
        }
    }

    /// `LE1b` r2: pass 1's words are the Shaper's own plan (S1910-1930, run at
    /// `for_request`); a plan answering the request's own words changes nothing on the wire,
    /// so a single-pass request stays byte-identical. The session drops a `Some` prompt
    /// anyway: pass 1 IS the request's prompt.
    fn first_pass(&mut self) -> Option<PassWords> {
        let Some(Inner::Shaped(s)) = self.inner.as_mut() else {
            return None;
        };
        // A prompt the session holds no ids for keeps the request's own words and cap - UNLESS it is
        // a rendered one that may continue AND does not clip: Python's budget rule runs for it
        // exactly as for an ids prompt (`basalt @ 0db0a4faa, serve/service.py` 1910-1916: the rule's
        // third arm is `not (isinstance(ids, PromptText) and ids.clip)`), so pass 1 takes the plan's
        // words and the budget's cap. A prompt that CLIPS learns its budget from the engine's count
        // instead (1966-1971, at the settle) and keeps the request's own cap here; a text prompt with
        // no cell is a pass this sink could never continue, and a budget's cap would stop pass 1 with
        // no answer and no way to go on.
        let continues = s.pass_one == PassOne::Planned;
        if s.prompt_ids.is_none() && !continues {
            return None;
        }
        let words = pass_words(&s.plan, s.batched, None);
        (words != s.own).then_some(words)
    }

    /// `LE1b` r2: a pass ended. Run the Shaper's `end_pass` under the same drained /
    /// cancelled rule `finish` uses, hold its extras for the next Delta (S2236-2237), and
    /// answer with the next pass's words on `Next::Continue`: S2258's `prompt + seg + extra`,
    /// then `begin_pass` for the new cap, ban and offsets. `None` ends the reply here.
    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let Some(Inner::Shaped(s)) = self.inner.as_mut() else {
            return None;
        };
        let (extras, next) = end_of_pass(&mut s.shaper, engine, s.stop_asked);
        s.held.extend(extras);
        let steps = s.shaper.take_extra_steps();
        s.held_lp.extend(lp::extra_entries(s.lp.as_mut(), steps));
        let words = match &next {
            // A text prompt: the session holds no ids to extend (LE4 brings the rendered
            // ones), so the reply ends here as the single-pass sink ends it.
            Next::Continue { .. } if s.prompt_ids.is_none() => None,
            Next::Continue { extra_ids } => {
                // S2257-2258: the prompt this pass extends - the session's ids for pass 2,
                // the running prompt for pass 3 and on - plus what the pass generated and
                // the close.
                let mut prompt = s.running.take().or_else(|| s.prompt_ids.clone()).unwrap_or_default();
                prompt.extend_from_slice(&s.pass_ids);
                prompt.extend_from_slice(extra_ids);
                // S1910-1930: the next pass's own plan, and a fresh pass state - the stop
                // ask of the pass that just ended belongs to it alone.
                let plan = s.shaper.begin_pass();
                s.running = Some(prompt.clone());
                s.pass_ids.clear();
                s.stop_asked = false;
                s.soft = SoftPass::default();
                s.passes += 1;
                Some(pass_words(&plan, s.batched, Some(prompt)))
            }
            Next::Done => None,
        };
        // `ended` keeps the `Next` ONLY when the reply ends here: a `Some` answer hands the
        // session a pass that has not run yet, and the `finish` of a reply cancelled between
        // the two must take the `end_pass` of the pass that IS current - a stale `Continue`
        // would close a cancelled reply at length instead of `cancel` (S2274-2275).
        s.ended = if words.is_some() { None } else { Some(next) };
        words
    }

    /// C1a round 3b: what a pass end asks of the session. A token prompt answers exactly today's
    /// `next_pass`; a rendered prompt reads the session's ids cell - `Ok` sets the shaper's base
    /// length (Python's `len(prompt.ids())`, S2257) and continues with the ids, `Err` fails the
    /// reply, and an empty cell parks the pass (`Wait`, the shaper untouched) when it may
    /// continue, or answers today's `next_pass` when it surely ends without ids. A text prompt
    /// with no cell keeps today's `next_pass`: its continuation still ends at a gap (a later
    /// plan row).
    fn pass_step(&mut self, engine: FinishReason) -> PassStep {
        shaped_pass_step(self, engine)
    }

    /// C1a round 3b: asked after a `Wait`, once the session filled the cell: the parked pass
    /// step runs again with the engine it remembered. An empty cell parks again.
    fn resume_pass(&mut self) -> PassStep {
        let parked = match self.inner.as_mut() {
            Some(Inner::Shaped(s)) => s.waiting.take(),
            _ => None,
        };
        match parked {
            Some(engine) => shaped_pass_step(self, engine),
            None => PassStep::End,
        }
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        let Some(inner) = self.inner.take() else {
            return SinkEnd {
                delta: Delta::default(),
                finish: engine,
                reasoning_tokens: 0,
                stop_sequence: None,
                // A sink that already finished has no count left to hand over: the
                // backend keeps the engine's own count.
                completion_tokens: None,
            };
        };
        match inner {
            Inner::Raw(r) => {
                // IR-1: the matcher's hit string, None on a stop-id end
                // (service.py 2635-2636); the raw path counts no reasoning
                // (S2633-2634: its `done` carries no `reasoning_tokens`).
                let (tail, hit, stop_sequence, n) = r.finish();
                let delta = Delta {
                    content: tail,
                    ..Delta::default()
                };
                SinkEnd {
                    delta,
                    finish: if hit { FinishReason::Stop } else { engine },
                    reasoning_tokens: 0,
                    stop_sequence,
                    // IR-12: the raw sink's own n (S2633's `done["completion_tokens"]`,
                    // the count of S2494-2498 that never took the end token).
                    completion_tokens: Some(count_u32(n)),
                }
            }
            Inner::Shaped(s) => {
                let mut s = *s;
                if engine == FinishReason::Error {
                    // S2131-2138: the driver raises on the engine's error
                    // before the pass end; the Shaper never sees it.
                    // IR-1/2/9 r2: the Basalt session no longer reaches this branch with an
                    // engine error - `session_run_steps.rs::finish` turns a DONE `finish` of
                    // "error"/"room" into the Error terminal before calling `sink.finish`.
                    return SinkEnd {
                        delta: Delta::default(),
                        finish: FinishReason::Error,
                        reasoning_tokens: 0,
                        stop_sequence: None,
                        // IR-12: the n so far (Python raises before its `done`, S2131-2138;
                        // the Shaper's `n` of S1980 is what the loop had counted).
                        completion_tokens: Some(count_u32(s.shaper.n)),
                    };
                }
                // `LE1b` r2: when the session asked `next_pass`, that call already took this
                // pass's `end_pass` - its `Next` is in `ended`, its extras in `held`. Only a
                // sink nothing asked about the passes reaches the `end_pass` of its own.
                let (extras, next) = match s.ended.take() {
                    Some(taken) => (Vec::new(), taken),
                    None => end_of_pass(&mut s.shaper, engine, s.stop_asked),
                };
                let extra_lp = lp::extra_entries(s.lp.as_mut(), s.shaper.take_extra_steps());
                // The `Continue` of a pass this sink cannot continue - a text prompt, where
                // the session holds no ids (LE4 brings them) - still closes at length
                // (S2191-2192 / S2221-2222); one the session DID run ends on its last pass.
                let continue_gap = matches!(next, Next::Continue { .. }) && s.prompt_ids.is_none();
                let trace_tok = s.shaper.tok;
                let trace_state = (s.shaper.n > 0 && s.delivered.content_chars == 0 && s.delivered.tool_events == 0)
                    .then(|| {
                        let facts = TraceFacts {
                            n: s.shaper.n,
                            thinking_n: s.shaper.thinking_n,
                            delivered: s.delivered,
                            passes: s.passes,
                            closed_early: s.shaper.reply.once.closed_early,
                            parser_state: format!("{:?}", s.shaper.parser.state()),
                            parser_buf_chars: s.shaper.parser.buf().chars().count(),
                            detok_pending: s.shaper.detok.pending(),
                            finish: String::new(),
                        };
                        let recent = s.recent.iter().copied().collect::<Vec<_>>();
                        (facts, recent)
                    });
                let (fin_events, done) = s.shaper.finish();
                let fin_lp = lp::finish_entries(s.lp.as_mut(), &fin_events, done.stop_hit, done.parser_events);
                let mut delta = Delta::default();
                if !s.opening_out {
                    s.calls.apply(std::mem::take(&mut s.opening), &mut delta);
                }
                // The ended pass's held extras, ahead of the finish's own (S2236-2256).
                s.calls.apply(std::mem::take(&mut s.held), &mut delta);
                s.calls.apply(extras, &mut delta);
                s.calls.apply(fin_events, &mut delta);
                let mut delta_lp = std::mem::take(&mut s.held_lp);
                delta_lp.extend(extra_lp);
                delta_lp.extend(fin_lp);
                delta.lp = delta_lp;
                s.delivered.add(&delta);
                let reason = if continue_gap {
                    // A pass the sink cannot run: Python's no-room close keeps the finish at
                    // length (S2191-2192 / S2221-2222).
                    FinishReason::Length
                } else if done.ends_on_tool_calls() {
                    FinishReason::ToolCalls
                } else {
                    match done.finish.as_str() {
                        "stop" => FinishReason::Stop,
                        "cancel" => FinishReason::Cancel,
                        _ => FinishReason::Length,
                    }
                };
                if let Some((mut trace_facts, recent)) = trace_state {
                    trace_facts.delivered = s.delivered;
                    trace_facts.finish = reason.as_str().to_string();
                    if let Some(trace) = empty_reply_trace(trace_tok, &recent, trace_facts) {
                        trace.log();
                    }
                }
                // IR-1 / IR-2: the `DoneInfo`'s `thinking_n` and `stop_sequence`
                // (S2381-2383) ride on the `SinkEnd` on every path, the
                // Continue->Length one included (the `done` is read whole).
                // IR-12: so does its `completion_tokens` - the Shaper's `n`
                // (S2381), already with the stop token counted (S1980/S2002) and
                // the taking-back decrements applied (S1984/S1989/S1997).
                SinkEnd {
                    delta,
                    finish: reason,
                    reasoning_tokens: count_u32(done.reasoning_tokens),
                    stop_sequence: done.stop_sequence,
                    completion_tokens: Some(count_u32(done.completion_tokens)),
                }
            }
        }
    }
}

/// The body of [`TokenSink::pass_step`] over the shaped state (C1a round 3b): the ids cell is
/// the shaped sink's only reason to wait, so a token prompt and a prompt without a cell both
/// answer today's `next_pass`, and the cell's three answers ride on top of it.
///
/// C1a round 3b run 3b: the cell is consulted ONLY where the pass MAY continue. Python calls
/// `PromptText.ids()` on the continuation path alone (basalt @ 0db0a4faa, `serve/service.py`
/// 2257, after the `stops.hit` break), so a prompt the tokenizer cannot encode whose reply ends
/// normally returns its reply: an encode nobody asked for fails nobody.
fn shaped_pass_step<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static>(
    sink: &mut ShaperSink<T, P>,
    engine: FinishReason,
) -> PassStep {
    let Some(Inner::Shaped(s)) = sink.inner.as_mut() else {
        return PassStep::End;
    };
    if s.prompt_ids.is_none() {
        if let Some(cell) = &s.prompt_ids_later {
            // The drained/cancelled rule `end_of_pass` uses, asked FIRST: the cell answers only a
            // pass that goes on (S2257's `ids()` runs on the continuation path alone).
            let drained = matches!(engine, FinishReason::Stop | FinishReason::Length) && !s.stop_asked;
            let cancelled = engine == FinishReason::Cancel && !s.stop_asked;
            if s.shaper.may_continue(drained, cancelled) {
                match cell.get() {
                    // S2257/S2260: the base length the first extension's `reply_at` lands on, set
                    // BEFORE `end_pass` so `reply_at = base_len` exactly as Python's. `prompt_ids`
                    // Some from here on makes every later pass the token-prompt path, so this runs
                    // once per sink.
                    Some(Ok(ids)) => {
                        s.shaper.set_base_len(i64::try_from(ids.len()).unwrap_or(i64::MAX));
                        s.prompt_ids = Some(ids.to_vec());
                    }
                    Some(Err(text)) => return PassStep::Fail(text.clone()),
                    // The ids are not there yet: park ONLY when the pass may continue - the same
                    // drained/cancelled rule `end_of_pass` uses - and never run `end_pass` on a
                    // parked pass (the shaper keeps the state the resume runs on).
                    None => {
                        s.waiting = Some(engine);
                        return PassStep::Wait;
                    }
                }
            }
        }
    }
    match sink.next_pass(engine) {
        Some(words) => PassStep::Next(words),
        None => PassStep::End,
    }
}

/// The [`SinkMaker`] of one configured model: `ShaperSink::for_request` per
/// request, the model shared behind the [`Arc`].
#[must_use]
pub fn shaper_sinks<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static>(
    model: Arc<ShapeModel<T, P>>,
) -> SinkMaker {
    Arc::new(move |req: &GenRequest, facts: &SinkFacts| {
        Box::new(ShaperSink::for_request(&model, req, facts)) as Box<dyn TokenSink>
    })
}
