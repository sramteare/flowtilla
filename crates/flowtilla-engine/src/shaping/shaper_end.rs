//! End-of-pass handling for the Shaper: `end_pass` and its helpers
//! (BASALT serve/service.py S2094-S2275; the S-tags are the real lines of
//! 0db0a4faa, checked with `sed -n` - in this range they match the brief and
//! the tags close.rs cites).

use flowtilla_models::parse::{Event, EventKind};

use crate::shaping::budget::wrap_up_fits;
use crate::shaping::close::{plan_close, CloseOutcome, PassEnd, ShapeEncode};
use crate::shaping::detok::ShapeTok;
use crate::shaping::parse_seam::{PState, ShapeParser};
use crate::shaping::shaper::{DoneInfo, Next, PassBreak, Shaper, ShaperError};
use crate::shaping::stops::cut;

/// `ends_on_tool_calls` of the done info, moved out of `shaper.rs` in r3 to keep
/// that file under the rules' 400-line cap: `tool_calls.rs` cannot hold it (the
/// `cycles` gate forbids `shaping::shaper <-> shaping::tool_calls`), and this
/// module already reads `shaper` one way.
impl DoneInfo {
    /// basalt @ 0db0a4faa, serve/api/openai.py 150: `whole and finish == "stop"` - the reply ends as
    /// `FinishReason::ToolCalls`. The answer is right only when the caller yields every event the Shaper
    /// hands back: `Shaper::new`'s opening events, each `Step.events` from `on_token`, `end_pass`'s extras
    /// and `finish`'s events - a sink that drops any of them can get a wrong answer.
    #[must_use]
    pub fn ends_on_tool_calls(&self) -> bool {
        self.tool_calls_whole && self.finish == "stop"
    }
}

impl<T: ShapeTok + ShapeEncode, P: ShapeParser> Shaper<'_, T, P> {
    /// What follows an ended pass (S2145-2275): the flags the pass and the
    /// token loop left decide whether the reply goes on with a new pass - the
    /// thinking closed, a quote continued, a call opens - or ends here.
    /// `drained` is true when the engine's stream ended (DONE/BDONE) without
    /// the Shaper asking to end; a pass whose token loop broke was never
    /// drained (S2094-2095), whatever the driver's flag says.
    /// The `Vec` is the extras' cut events (S2223-2237), which the driver
    /// yields before its next request: Python yields them even when a stop
    /// hit in the extras ends the reply (S2254-2256). [`Next::Done`] means
    /// the driver stops requesting passes and calls [`Shaper::finish`].
    ///
    /// What the Python wraps around this block stays with the driver:
    /// S2096-2113 - the engine's exceptions and the `gen.close()` that drains
    /// the STOP; S2114-2130 - the status counters (`run_windows`, `decode_ms`);
    /// S2131-2138 - the engine's own "error"/"room" finish: the driver raises
    /// on the pass record BEFORE calling `end_pass`, so a pass that ended that
    /// way never reaches this function; S2139-2144 - `reused0` and
    /// `prompt_ms0`, status. The extras' logprob entries (S2231-2233), the
    /// `_note` rate bookkeeping (S2234), the prints (S2175, S2194-2200, S2209)
    /// and `live.state` (S2251-2253) are OUT.
    ///
    /// # Errors
    ///
    /// None on this path: like [`Shaper::on_token`], `end_pass` reads no
    /// fallible source; the `Result` keeps the seam uniform ([`ShaperError`]).
    pub fn end_pass(&mut self, drained: bool, cancelled: bool) -> Result<(Vec<Event>, Next), ShaperError> {
        let (events, next) = self.end_pass_inner(drained, cancelled);
        self.tally.note(&events); // openai.py 131-144: the extras' events are counted too
        Ok((events, next))
    }

    /// The pass-end block of S2145-2275 (`end_pass` notes its events).
    fn end_pass_inner(&mut self, drained: bool, cancelled: bool) -> (Vec<Event>, Next) {
        // S2094-2095: Python's `drained = True` sits in the token loop's
        // `else:` - any `break` leaves it False, and the driver's stream-end
        // flag cannot make the broken pass drained again.
        let drained = drained && !self.broke;
        // S2145-2155: the drained pass that ran to its cap, or saw the soft
        // stop, closes the thinking at a clean point or goes on.
        let (resumed, asked_now) = self.drain_flags(drained, cancelled);
        let ended = self.pass_break == PassBreak::EndedThinking;
        let opens = self.pass_break == PassBreak::Opens;
        let wrap = self.reply.budget.wrap;
        // S2156-2157: nothing to close and no cancel - the reply ends with the
        // finish it has (S2274-2275 relabels a cancelled reply).
        if !(wrap || opens || ended || resumed || self.reply.quote.quoted) || cancelled {
            return (Vec::new(), self.done_after_pass(cancelled, false));
        }
        // S2160: a forced call rides on the close of the thinking.
        let forced_here = self.reply.force.as_deref().is_some_and(|f| !f.is_empty()) && (ended || wrap);
        // S2162-2222 in Python's priority: ended_thinking > wrap > resumed >
        // quoted > opens. `asked` is the token loop's (S2083) or S2153's.
        let end = if ended {
            PassEnd::EndedThinking
        } else if wrap {
            PassEnd::Wrap {
                looped: self.pass_break == PassBreak::Looped,
                asked: self.pass_break == PassBreak::Asked || asked_now,
            }
        } else if resumed {
            PassEnd::Resumed
        } else if self.reply.quote.quoted {
            PassEnd::Quoted {
                marker: self.reply.quote.marker.clone(),
            }
        } else {
            PassEnd::CallOpen {
                tail: self.tail.clone(),
                parser_in_content: self.parser.state() == PState::Content,
            }
        };
        if ended {
            self.reply.once.closed_early = true; // S2163: before the room check
        }
        if wrap {
            self.budget = None; // S2177
        }
        let outcome = plan_close(
            &end,
            &self.dialect.texts,
            self.reply.force.as_deref(),
            self.tok,
            self.cfg.max_new,
            self.n,
            wrap_up_fits(self.cfg.answer_room, self.cfg.max_new, self.wrap_up_cost()),
        );
        // The `force` reset (S2171/S2190/S2220): the close carried the forced
        // opening away, whatever the room said.
        if matches!(
            end,
            PassEnd::EndedThinking | PassEnd::Wrap { .. } | PassEnd::CallOpen { .. }
        ) {
            self.reply.force = None;
        }
        let (extra, close_n) = match outcome {
            CloseOutcome::Write { extra, close_n, .. } => {
                match &end {
                    PassEnd::EndedThinking => {
                        tracing::info!("the model ended while thinking, closing it for an answer");
                    }
                    PassEnd::Wrap { looped, asked } => {
                        if *asked {
                            tracing::info!(
                                thinking_n = self.thinking_n,
                                "answer now: closing the thinking after {} tokens",
                                self.thinking_n
                            );
                        } else if !*looped {
                            tracing::info!(
                                thought = self.thought,
                                "thinking budget reached ({} tokens), wrapping up",
                                self.thought
                            );
                        }
                    }
                    PassEnd::Resumed | PassEnd::Quoted { .. } | PassEnd::CallOpen { .. } => {}
                }
                (extra, close_n)
            }
            // S2172-2174 / S2206-2208: no room to answer - "stop".
            CloseOutcome::Stop => return (Vec::new(), self.done_after_pass(cancelled, true)),
            // S2191-2192 / S2221-2222: no room to answer - "length" stays.
            CloseOutcome::Length => return (Vec::new(), self.done_after_pass(cancelled, false)),
        };
        let events = self.feed_extras(&extra);
        // S2241-2249: the forced close opened the answer block, but the model
        // can still write the thinking header itself - ban it for the rest of
        // the reply. Sticky: Python's `sampling` keeps the bias, and
        // `begin_pass` turns it into `ban_ids` on every later pass (the
        // engine capability checks of S2242-2243 are `caps.ban_allowed` there).
        if (ended || wrap) && !self.dialect.reasoning_ban.is_empty() {
            self.reply.pass.ban_next = true;
        }
        // S2251-2253: `live.state` is OUT (status).
        // S2254-2256: a stop hit in the extras ends the reply - and the
        // driver still yields the extras' events.
        if self.stops.as_ref().is_some_and(|s| s.hit().is_some()) {
            return (events, self.done_after_pass(cancelled, true));
        }
        self.extend_prompt(&extra, close_n, resumed, opens, forced_here);
        // S2273: one continuation per marker, not one per pass.
        self.reply.quote.quoted = false;
        (events, Next::Continue { extra_ids: extra })
    }

    /// Whether this pass's end MAY continue (C1a round 3b): a side-effect-free answer to what
    /// `end_pass(drained, cancelled)` will do, for the sink that parks on a rendered prompt's
    /// ids cell instead of ending a pass that could go on. A conservative superset: `true` may
    /// still end (the close's no-room `Stop`/`Length` of S2172-2174/S2191-2192 and a stop hit in
    /// the extras of S2254-2256 come after the guard), `false` ONLY when `end_pass` surely does
    /// NOT continue.
    ///
    /// It mirrors the S2156-2157 guard of `end_pass_inner` -
    /// `!(wrap || opens || ended || resumed || quoted) || cancelled` ends the reply - with the
    /// two flags `drain_flags` would compute WITH a side effect (S2147/S2152 flip `wrap`,
    /// S2149/S2155 set `resumed`) answered conservatively: whenever the drained pass ran to its
    /// cap or saw the soft stop, the guard passes whatever the clean-point rule answers, so the
    /// answer is `true` without reading the parser or the detokenizer.
    #[must_use]
    pub fn may_continue(&self, drained: bool, cancelled: bool) -> bool {
        // S2156-2157: a cancelled reply ends whatever the flags say (S2274-2275 relabels the
        // finish, not the branch).
        if cancelled {
            return false;
        }
        // S2094-2095: a broken pass was never drained, whatever the driver's flag says.
        let drained = drained && !self.broke;
        if self.reply.budget.wrap
            || self.pass_break == PassBreak::Opens
            || self.pass_break == PassBreak::EndedThinking
            || self.reply.quote.quoted
        {
            return true;
        }
        // `drain_flags`'s two `resumed` paths (S2149/S2155) and the `wrap` they flip on a clean
        // point (S2147/S2152): either way the guard passes.
        (drained
            && self.reply.budget.capped
            && !self.reply.budget.wrap
            && self.n - self.n_pass0 >= self.cap
            && self.n < self.cfg.max_new)
            || (drained && self.cfg.caps.soft_stops && self.reply.pass.soft_seen && self.n < self.cfg.max_new)
    }

    /// The starting `prompt_len` (C1a round 3b): Python's `len(prompt.ids())` - the length the
    /// first extension's `base_len` reads (S2257), which S2260 lands on `reply_at`. Called once,
    /// before the first `end_pass` that can extend, when the prompt's ids were not known at
    /// start: a text prompt the engine counted, whose ids the session encoded in the background.
    pub fn set_base_len(&mut self, base: i64) {
        self.prompt_len = base;
    }

    /// S2145-2155: what a drained pass leaves - `resumed` and, for the soft
    /// stop's close, Python's per-pass `asked` of S2153.
    fn drain_flags(&mut self, drained: bool, cancelled: bool) -> (bool, bool) {
        let mut resumed = false;
        let mut asked_now = false;
        // S2145-2149: a capped pass that drained to its cap - at a clean point
        // in the reasoning the budget's last token closes it, else the next
        // pass simply goes on (a split tag or character, or the thinking
        // ended on it).
        if drained
            && self.reply.budget.capped
            && !self.reply.budget.wrap
            && self.n - self.n_pass0 >= self.cap
            && self.n < self.cfg.max_new
            && !cancelled
        {
            if self.parser.state() == PState::Reasoning
                && self.thought >= self.budget.unwrap_or(0)
                && self.parser.buf().is_empty()
                && !self.detok.pending()
            {
                self.reply.budget.wrap = true; // S2147
            } else {
                resumed = true; // S2149
            }
        }
        // S2150-2155: the soft stop the pass was offered (`soft_stops`) and
        // saw (`soft_seen`) - the same clean-point rule; the close is an
        // answer-now unless the budget was already over (the wrap bounded by
        // `WRAP_SOFT_MAX` is the engine's, not an ask).
        if drained && self.cfg.caps.soft_stops && self.reply.pass.soft_seen && self.n < self.cfg.max_new && !cancelled {
            if self.parser.state() == PState::Reasoning && self.parser.buf().is_empty() && !self.detok.pending() {
                self.reply.budget.wrap = true; // S2152
                asked_now = !self.reply.pass.over; // S2153
            } else {
                resumed = true; // S2155
            }
        }
        (resumed, asked_now)
    }

    /// The `Done` the reply ends on, with S2274-2275 relabelled: a cancelled
    /// reply says "cancel" wherever `end_pass` ends it; else `stop` is the
    /// close's no-room finish (S2172/S2206/S2255) and `length` stays as
    /// S1741 left it (S2192/S2222).
    fn done_after_pass(&mut self, cancelled: bool, stop: bool) -> Next {
        if cancelled {
            self.finish = "cancel".to_string();
        } else if stop {
            self.finish = "stop".to_string();
        }
        Next::Done
    }

    /// Takes the per-extra-token parser states and cut events recorded by `feed_extras` (`serve/service.py::Service.run`).
    pub fn take_extra_steps(&mut self) -> Vec<(PState, PState, Vec<Event>)> {
        std::mem::take(&mut self.extra_steps)
    }

    /// S2223-2237: the extras feed through parser and detokenizer like a
    /// token - but they are not the model's: `tail`, `seg` and the loop
    /// guard's run never see them. Returns the cut events the driver yields.
    fn feed_extras(&mut self, extra: &[u32]) -> Vec<Event> {
        self.extra_steps.clear();
        let mut events = Vec::new();
        for t in extra {
            self.n += 1; // S2224
            self.raw_ids.push(*t); // S2225
            if self.parser.state() == PState::Reasoning {
                self.thinking_n += 1; // S2226: the state BEFORE the feed
            }
            let state0 = self.parser.state();
            let piece = self.detok.push(*t); // S2228
            let evs = cut(self.stops.as_mut(), self.parser.feed(&piece, false));
            if !self.reply.answered
                && evs.iter().any(|ev| {
                    ev.kind == EventKind::Content || ev.kind == EventKind::ToolStart || ev.kind == EventKind::ToolCall
                })
            {
                self.reply.answered = true; // S2229-2230
            }
            self.extra_steps.push((state0, self.parser.state(), evs.clone()));
            events.extend(evs); // S2235-2236 (the yields; S2231-2234 OUT)
        }
        events
    }

    /// S2257-2271: the next pass extends this prompt with `seg + extra`; the
    /// reply begins at the length this prompt had before; the grammar reads
    /// its prompt from where the close starts - a continued pass keeps its
    /// offset (or takes `base_len`), the call opens where the forced opening
    /// starts, a thinking closed without a forced call has none - and an
    /// offset that is not inside the extended prompt is not sent (0, the key
    /// removed: S2270-2271).
    fn extend_prompt(&mut self, extra: &[u32], close_n: usize, resumed: bool, opens: bool, forced_here: bool) {
        let base_len = self.prompt_len; // S2257: `len(prompt)` before the extension
        let seg_len = i64::try_from(self.seg.len()).unwrap_or(i64::MAX);
        let extra_len = i64::try_from(extra.len()).unwrap_or(i64::MAX);
        let mut pending = self.seg.clone(); // S2258: `prompt + seg + extra`
        pending.extend_from_slice(extra);
        self.pending_ext = pending;
        self.prompt_len = base_len + seg_len + extra_len;
        if self.reply_at == 0 {
            self.reply_at = base_len; // S2260
        }
        if self.cfg.caps.has_grammar {
            let mut gp = self.gprompt0;
            if resumed || self.reply.quote.quoted {
                if gp == 0 {
                    gp = base_len; // S2265
                }
            } else if opens || forced_here {
                // S2267
                gp = base_len + seg_len + i64::try_from(close_n).unwrap_or(i64::MAX);
            } else {
                gp = 0; // S2269: Python's None
            }
            self.gprompt0 = if gp > 0 && gp < base_len + seg_len + extra_len {
                gp // S2270
            } else {
                0 // S2271
            };
        }
    }
}
