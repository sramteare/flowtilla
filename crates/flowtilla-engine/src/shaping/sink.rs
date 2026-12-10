//! `ShaperSink`: the production [`TokenSink`] over LA7's [`Shaper`] (LE1, run
//! `le1-r2`). One sink serves one request: it is made per request from a
//! [`ShapeModel`] built once per configured model, and it turns the engine's
//! token ids into [`Delta`]s exactly the way the Python's run loop turns the
//! Shaper's events into chunks (`basalt @ 0db0a4faa, serve/api/openai.py
//! 125-145` for the event-to-chunk mapping, `serve/service.py` S2094-2386 for
//! the loop this single-pass sink flattens).
//!
//! The sink is a SINGLE-PASS driver: the GEN was built from the request, so
//! the plan `begin_pass` hands back is not applied (`LE1b` wires the multi-pass
//! prompt extension), `Action::SoftStop` is ignored (no `stop_soon` door on
//! this seam yet: `LE1b`), and a `Next::Continue` from `end_pass` closes the
//! reply with `"length"` - Python's no-room close keeps the finish at length
//! (`basalt @ 0db0a4faa, serve/service.py 2191-2192` and `2221-2222`).
//!
//! The LA8 precondition rides on every path: every event the Shaper hands
//! back - `Shaper::new`'s opening, each `Step.events`, `end_pass`'s extras
//! and `finish`'s events - goes into a yielded Delta, because
//! `ends_on_tool_calls` is only right when nothing was dropped
//! ([`DoneInfo::ends_on_tool_calls`](crate::shaping::DoneInfo)).

use std::sync::Arc;

use flowtilla_models::parse::Event;

use crate::basalt::backend::session_task::{SinkEnd, SinkFacts, SinkMaker, TokenSink};
use crate::basalt::wire::Logprobs;
use crate::generate::{Delta, FinishReason, GenRequest};
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::ShapeTok;
use crate::shaping::parse_seam::{PState, ShapeParser};
use crate::shaping::shaper::{Action, Next, Shaper, Step};

mod config;
mod deltas;
mod raw;

// The kit type `config::request_shape` reads, exported from here so the module
// graph stays a tree (`config` must not import this module back).
pub use config::ShapeModel;
use config::{request_shape, RequestShape};
use deltas::CallStream;
use raw::RawSink;

/// The shaped variant's state: the Shaper, the opening events held until the
/// first `push` (or `finish`), the stop flag and the tool-call index table.
struct ShapedSink<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> {
    shaper: Shaper<'static, T, P>,
    /// `Shaper::new`'s opening events: the forced call's announced opening,
    /// held for the first Delta (the Python yields them before its first
    /// token, S1771-1773).
    opening: Vec<Event>,
    opening_out: bool,
    /// the sink asked the engine to STOP (a real driver stops feeding after
    /// `EndPass`; the engine's later tokens are dropped here).
    stop_asked: bool,
    /// the openai.py 131-144 `streamed`/`calls` tables behind the Delta map.
    calls: CallStream,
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
    /// feeds, then `begin_pass` - whose plan a single-pass sink does not apply
    /// (the GEN was built from the request; `LE1b` runs the extra passes).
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
        let RequestShape { cfg, tools } = request_shape(model, req, *facts);
        // S1719: `Service.run`'s parser flag `stream_tools` defaults to True;
        // IR-9 carries the request's own word (S1719 default, the routes'
        // `bool(req.get("stream"))`: serve/api/openai.py 106, serve/api/anthropic.py 47).
        let parser = (model.parser)(cfg.thinking, tools.as_ref(), req.stream_tools);
        let (mut shaper, opening) = Shaper::new(cfg, model.dialect.clone(), model.tok, model.marks.clone(), parser);
        let _plan = shaper.begin_pass();
        Self {
            inner: Some(Inner::Shaped(Box::new(ShapedSink {
                shaper,
                opening,
                opening_out: false,
                stop_asked: false,
                calls: CallStream::new(),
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
        // The crate has no conversion from the wire's `Logprobs` (a `P` line:
        // one id, its lp and the alternates) to `TokenLogprob`s, so the
        // Delta's logprobs stay empty (the le1-r2 report says so).
        let _ = logprobs;
        match self.inner.as_mut() {
            None => Delta::default(),
            Some(Inner::Shaped(s)) => {
                if s.stop_asked {
                    return Delta::default();
                }
                let step = s.shaper.on_token(id).unwrap_or_else(|_| no_step());
                let mut events = Vec::new();
                if !s.opening_out {
                    events.append(&mut s.opening);
                    s.opening_out = true;
                }
                events.extend(step.events);
                if step.action == Action::EndPass {
                    s.stop_asked = true;
                }
                // `Action::SoftStop` is ignored: no `stop_soon` door on this
                // seam yet (LE1b, see the module doc).
                let mut delta = Delta::default();
                s.calls.apply(events, &mut delta);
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
                // The engine ended on its own (Stop or Length) and the sink
                // did not ask for a stop: `drained`. A sink stop is NOT a
                // client cancel: `cancelled` needs the engine's Cancel and no
                // ask of the sink's own.
                let drained = matches!(engine, FinishReason::Stop | FinishReason::Length) && !s.stop_asked;
                let cancelled = engine == FinishReason::Cancel && !s.stop_asked;
                let (extras, next) = s
                    .shaper
                    .end_pass(drained, cancelled)
                    .unwrap_or_else(|_| (Vec::new(), Next::Done));
                let continue_gap = matches!(next, Next::Continue { .. });
                let (fin_events, done) = s.shaper.finish();
                let mut delta = Delta::default();
                if !s.opening_out {
                    s.calls.apply(std::mem::take(&mut s.opening), &mut delta);
                }
                s.calls.apply(extras, &mut delta);
                s.calls.apply(fin_events, &mut delta);
                let reason = if continue_gap {
                    // The single-pass sink cannot run the next pass: Python's
                    // no-room close keeps the finish at length (S2191-2192 /
                    // S2221-2222). LE1b turns this into the wrap-up pass.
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
