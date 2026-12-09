//! `Shaper::on_token` — the per-token port of `BASALT/serve/service.py`
//! S1980-2093 (run 8b). The Shaper's state fields carry the Python's loop
//! locals; the S-tags live with the lines that write them.
//!
//! S-line map of the piece (the brief's line tags verified against
//! `basalt-live-main` 0db0a4faa; where the brief's range is off, the real
//! line is used):
//! - S1980 `n += 1` BEFORE the stop-id test.
//! - S1981-2003 the stop-id branch, reading the parser BEFORE this token's
//!   feed: `ended_thinking` (S1982-1986), the blocks-dialect `opens`
//!   (S1987-1991), the quoted marker (S1992-2000, `QUOTE_CONTINUE_MAX` S68
//!   and `buf.strip("\n")`), and the plain stop (S2001-2003) that keeps `n`;
//!   the stop id enters `raw_ids` but never `seg`.
//! - S2004-2005 `raw_ids` and `seg`.
//! - S2006-2011 `run_n`/`run_id` and `thinking_n` from the state BEFORE the feed.
//! - S2012-2013 the detok push and `tail` (last 2 chars, engine tokens only).
//! - S2014-2017 `state0`, `cut(parser.feed(piece))` and `answered`.
//! - S2017-2020 logprobs: OUT (Step carries `state_before/state_after`).
//! - S2021-2034 status/progress/pings: OUT.
//! - S2037-2039 the stop hit ends the pass with finish "stop".
//! - S2040-2043 the loop guard (`wrap = looped`).
//! - S2044-2055 the reopen block: dropped, no `thinks_in_blocks` dialect is
//!   ported (the design's "OUT"); the Between arms of the OTHER conditions
//!   stay exactly as the Python reads them (see the S1987/S2088 branches).
//! - S2056-2058 `one_call`.
//! - S2059-2074 the budget block: `thought` counted after the feed, only
//!   while budget is truthy; the wrap only at a clean point and not on a
//!   capped pass's last token (S2064); `soft.set()` -> `Action::SoftStop`,
//!   returned once per pass; `over`; the hard bound `budget + WRAP_SOFT_MAX`.
//! - S2075-2078 `live.state`: OUT (status; the design wants a `phase()` getter).
//! - S2079-2084 answer-now: sticky; `SoftStop` when soft-capable, else
//!   `wrap = asked` at a clean point.
//! - S2085-2093 force: `opens` at a clean point right after the thinking.
//!
//! A `break` returns `Action::EndPass` and records the pass-end reason in
//! `pass_break` / the quote flags / `finish` (`end_pass`, run 8c, reads them).

use flowtilla_models::parse::{Event, EventKind};

use crate::shaping::budget::WRAP_SOFT_MAX;
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::ShapeTok;
use crate::shaping::parse_seam::{PState, ShapeParser};
use crate::shaping::shaper::{Action, PassBreak, Shaper, ShaperError, Step};
use crate::shaping::shaper_pass::budget_truthy;
use crate::shaping::stops::cut;

/// `QUOTE_CONTINUE_MAX` (S68): the marker-in-quote continuations one reply
/// goes on past.
const QUOTE_CONTINUE_MAX: i64 = 8;

impl<T: ShapeTok + ShapeEncode, P: ShapeParser> Shaper<'_, T, P> {
    /// Feed one sampled engine token (S1980-2093): `n` counts it, the parser
    /// and detokenizer see it, and the cut events come back with the action
    /// the driver takes after this token.
    ///
    /// # Errors
    ///
    /// None on this path: the token loop reads no fallible source, so
    /// `on_token` is always `Ok`; the `Result` keeps the seam uniform with
    /// the neighbouring run pieces ([`ShaperError`]).
    pub fn on_token(&mut self, t: u32) -> Result<Step, ShaperError> {
        let step = self.on_token_inner(t);
        self.tally.note(&step.events); // openai.py 131-144: the reply's events are counted once
        Ok(step)
    }

    /// The token loop body of S1980-2093 (`on_token` notes its events).
    fn on_token_inner(&mut self, t: u32) -> Step {
        self.n += 1; // S1980: BEFORE the stop-id test; the taking-back branches decrement
        if self.dialect.stop_ids.contains(&t) {
            return self.stop_id_break(t); // S1981-2003
        }
        // S2004-2005: `raw_ids` and `seg`; the stop id never enters `seg`.
        self.raw_ids.push(t);
        self.seg.push(t);
        // S2006-2011: the loop guard's run and `thinking_n` read the parser
        // state BEFORE this token's feed.
        if self.parser.state() == PState::Reasoning {
            self.reply.run_n = if self.reply.run_id == Some(t) {
                self.reply.run_n + 1 // S2007
            } else {
                1
            };
            self.reply.run_id = Some(t); // S2008
            self.thinking_n += 1; // S2011
        } else {
            self.reply.run_n = 0; // S2010
        }
        let piece = self.detok.push(t); // S2012
        let joined: Vec<char> = self.tail.chars().chain(piece.chars()).collect();
        self.tail = joined[joined.len().saturating_sub(2)..].iter().collect(); // S2013: last 2 chars
        let state_before = self.parser.state(); // S2014
        let evs = cut(self.stops.as_mut(), self.parser.feed(&piece, false)); // S2015
        if !self.reply.answered
            && evs.iter().any(|ev| {
                ev.kind == EventKind::Content || ev.kind == EventKind::ToolStart || ev.kind == EventKind::ToolCall
            })
        {
            self.reply.answered = true; // S2016-2017
        }
        // S2018-2036: logprobs (S2017-2020), `_note`/reused/progress and the
        // event yields and keepalive pings (S2021-2036) are OUT: the driver
        // takes `evs` from the Step and owns its status, prints and pings.
        if self.stops.as_ref().is_some_and(|s| s.hit().is_some()) {
            self.finish = "stop".to_string(); // S2038: the driver STOPs the engine
            return self.end_pass_step(evs, state_before); // S2039
        }
        if self.cfg.thinking_loop_tokens != 0
            && self.reply.run_n >= self.cfg.thinking_loop_tokens
            && self.parser.state() == PState::Reasoning
            && self.parser.buf().is_empty()
            && !self.detok.pending()
        {
            self.reply.budget.wrap = true; // S2042: `wrap = looped = True`
            self.pass_break = PassBreak::Looped;
            return self.end_pass_step(evs, state_before); // S2043
        }
        // S2044-2055: the reopen block (`reopen_force`/`left_thinking`/
        // `was_thinking`) is DROPPED - it needs a thinks_in_blocks dialect
        // and none is ported (the design's "OUT" list). The Between arms of
        // the S1987 and S2088 conditions stay as the Python reads them;
        // `PassBreak` has no `reopened` variant (no ported dialect sets it).
        if self.reply.one_call && evs.iter().any(|ev| ev.kind == EventKind::ToolCall) {
            self.finish = "stop".to_string(); // S2057: no second call after a forced one
            return self.end_pass_step(evs, state_before); // S2058
        }
        let mut action = Action::Continue;
        if let Some(step) = self.budget_gate(&evs, state_before, &mut action) {
            return step; // S2067/S2074
        }
        // S2075-2078: `live.state` is OUT (status; the design exposes a
        // `phase()` getter for it instead).
        if self.reply.answer_now && self.parser.state() == PState::Reasoning {
            if self.cfg.caps.soft_stops {
                // S2080-2081: the close follows the engine's last token; the
                // event is set again on every token after, which is a no-op -
                // the driver hears SoftStop once per pass.
                if !self.reply.pass.soft_seen {
                    self.reply.pass.soft_seen = true;
                    action = Action::SoftStop;
                }
            } else if self.parser.buf().is_empty() && !self.detok.pending() {
                self.reply.budget.wrap = true; // S2083: `wrap = asked = True`
                self.pass_break = PassBreak::Asked;
                return self.end_pass_step(evs, state_before); // S2084
            }
        }
        if self.reply.force.as_deref().is_some_and(|f| !f.is_empty()) {
            if evs
                .iter()
                .any(|ev| ev.kind == EventKind::ToolStart || ev.kind == EventKind::ToolCall)
            {
                self.reply.force = None; // S2087: the model is writing a call of its own
            } else if (self.parser.state() == PState::Content
                || (self.dialect.texts.thinks_in_blocks
                    && state_before == PState::Reasoning
                    && self.parser.state() == PState::Between))
                && self.parser.buf().is_empty()
                && !self.detok.pending()
            {
                // S2088-2092: at a clean point right after the thinking. The
                // Between arm stays as the Python reads it; no ported dialect
                // has thinks_in_blocks (the design's "OUT").
                self.pass_break = PassBreak::Opens;
                return self.end_pass_step(evs, state_before); // S2093
            }
        }
        Step {
            events: evs,
            action,
            state_before,
            state_after: self.parser.state(),
        }
    }

    /// S1981-2003: the stop-id branch, reading the parser BEFORE this
    /// token's feed - the token never reaches the detokenizer or the parser.
    fn stop_id_break(&mut self, t: u32) -> Step {
        let state = self.parser.state();
        if state == PState::Reasoning
            && !self.reply.once.closed_early
            && self.parser.buf().is_empty()
            && !self.detok.pending()
        {
            self.n -= 1; // S1984: the end token is not part of the reply
            self.pass_break = PassBreak::EndedThinking; // S1985
            return self.break_step(state); // S1986
        }
        if self.reply.force.as_deref().is_some_and(|f| !f.is_empty())
            && self.dialect.texts.thinks_in_blocks
            && self.parser.buf().is_empty()
            && !self.detok.pending()
            && matches!(state, PState::Between | PState::Content)
        {
            // S1987-1988: the Between arm stays as the Python reads it;
            // no ported dialect has thinks_in_blocks (the design's "OUT").
            self.n -= 1; // S1989
            self.pass_break = PassBreak::Opens; // S1990
            return self.break_step(state); // S1991
        }
        if state == PState::Content
            && self.reply.quote.quoted_n < QUOTE_CONTINUE_MAX
            && !self.detok.pending()
            && self.parser.buf().trim_matches('\n').is_empty()
            && self.parser.ends_in_a_quote()
        {
            // S1992-1996: the marker is the text the model writes about,
            // not the end of its turn: the reply goes on with it as text.
            self.n -= 1; // S1997
            self.reply.quote.quoted = true; // S1998
            self.reply.quote.marker = self.tok.decode(&[t]); // S1998
            self.reply.quote.quoted_n += 1; // S1999
            return self.break_step(state); // S2000
        }
        self.finish = "stop".to_string(); // S2001
        self.raw_ids.push(t); // S2002: the plain stop KEEPS n
        self.break_step(state) // S2003
    }

    /// S2059-2074: the budget block after the feed. `Some` is the wrap
    /// (`EndPass`); else the token's action goes back in `action`.
    fn budget_gate(&mut self, evs: &[Event], state_before: PState, action: &mut Action) -> Option<Step> {
        let budget = self.budget.unwrap_or(0);
        if budget_truthy(self.budget) && self.parser.state() == PState::Reasoning {
            // S2060: counted after the feed, only while the budget is truthy.
            self.thought += 1;
            // S2063-2064: only at a clean point - no held tag, no split
            // character; a pass the budget caps drains to its own DONE/BDONE
            // and wraps after it (below, in end_pass): no wrap on a capped
            // pass's last token.
            if self.thought >= budget
                && !self.reply.pass.over
                && self.parser.buf().is_empty()
                && !self.detok.pending()
                && !(self.reply.budget.capped && self.n - self.n_pass0 >= self.cap)
            {
                if self.reply.budget.capped
                    || !self.cfg.caps.soft_stops
                    || self.cfg.max_new - self.n - self.wrap_up_cost() < 2 * WRAP_SOFT_MAX
                {
                    self.reply.budget.wrap = true; // S2066
                    return Some(self.end_pass_step(evs.to_vec(), state_before));
                    // S2067
                }
                // S2068-2071: the pass goes on past the budget: the engine
                // stops at its own pace and the tokens it still writes are
                // kept, so the next pass extends what it holds.
                if !self.reply.pass.soft_seen {
                    self.reply.pass.soft_seen = true;
                    *action = Action::SoftStop; // `soft.set()`, reported once per pass
                }
                self.reply.pass.over = true; // S2071
            } else if self.reply.pass.over
                && self.thought >= budget + WRAP_SOFT_MAX
                && self.parser.buf().is_empty()
                && !self.detok.pending()
            {
                self.reply.budget.wrap = true; // S2073: the engine did not stop soon enough
                return Some(self.end_pass_step(evs.to_vec(), state_before)); // S2074
            }
        }
        None
    }

    /// The Step of a break AFTER the feed: the token's cut events, `EndPass`
    /// and the parser states around this token's feed. The break leaves
    /// `broke` set (S2094-2095: Python's `drained = True` sits in the loop's
    /// `else:`, so a broken pass never drained).
    fn end_pass_step(&mut self, events: Vec<Event>, state_before: PState) -> Step {
        self.broke = true; // S2094-2095
        Step {
            events,
            action: Action::EndPass,
            state_before,
            state_after: self.parser.state(),
        }
    }

    /// The Step of a break before the feed (S1986/S1991/S2000/S2003): no
    /// events, the parser state on both sides, and `broke` set (S2094-2095).
    fn break_step(&mut self, state: PState) -> Step {
        self.broke = true; // S2094-2095
        Step {
            events: Vec::new(),
            action: Action::EndPass,
            state_before: state,
            state_after: state,
        }
    }
}
