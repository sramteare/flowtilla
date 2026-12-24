//! The Shaper port (run 8a): the setup (`new`: S1736-1747, S1768-1773,
//! S1895-1903), `begin_pass` (the budget-ready rule and the per-pass cap,
//! S1914-1922), `on_settled_cap` (the PT settle, S1946-1971), the sticky
//! `answer_now`, the finish (S2367-2384) and the run-8b/8c stubs. The types
//! it builds live in `shaper.rs`; this module is the only direction of the
//! dependency (no module cycles, `workspace-checks`).

use std::cmp::min;
use std::collections::HashMap;

use flowtilla_models::parse::Event;

use crate::shaping::budget::answer_budget;
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::{Detokenizer, ShapeTok};
use crate::shaping::parse_seam::{PState, ShapeParser};
use crate::shaping::shaper::{
    DoneInfo, PassBreak, PassPlan, ReplyFlags, ShapeConfig, ShapeDialect, Shaper, ShaperError, CTX_SLACK,
};
use crate::shaping::stops::{cut, finish_stops, StopMatcher};
use crate::shaping::tool_calls::CallTally;

impl<'a, T: ShapeTok + ShapeEncode, P: ShapeParser> Shaper<'a, T, P> {
    /// The start of one engine pass (S1910-1930): the budget's ready rule for
    /// a prompt the engine cannot clip, the cap `max_new - n`, `may_think`
    /// with its Between arm (OUT dialects, S1918-1919) and `capped` with the
    /// `<` of S1920: a pass that runs on the thinking budget caps itself to
    /// `max(1, budget - thought)`.
    #[must_use]
    pub fn begin_pass(&mut self) -> PassPlan {
        if self.cfg.thinking && !self.budget_ready && !self.cfg.prompt.clip_text_prompt {
            // S1914-1916: a text prompt the engine may clip learns its budget
            // from the engine's count, at the settle (S1967) - not here.
            self.budget = answer_budget(
                self.cfg.answer_room,
                self.cfg.max_new,
                self.wrap_up_cost(),
                &self.cfg.req_budget,
                self.budget,
            );
            self.budget_ready = true;
        }
        let mut cap = self.cfg.max_new - self.n;
        let state = self.parser.state();
        self.reply.budget.may_think = state == PState::Reasoning
            || (self.dialect.texts.thinks_in_blocks
                && state == PState::Between
                && self.thought == 0
                && !self.reply.answered);
        self.reply.budget.capped =
            budget_truthy(self.budget) && self.reply.budget.may_think && self.budget.unwrap_or(0) - self.thought < cap; // S1920: `<`
        if self.reply.budget.capped {
            cap = (self.budget.unwrap_or(0) - self.thought).max(1); // S1921-1922
        }
        self.cap = cap;
        self.n_pass0 = self.n; // S1928
        self.reply.pass.soft_seen = false; // the `soft` event is per pass (S1911)
        self.seg.clear(); // S1929 (`leaving` is the driver's cancel, S2274)
        self.reply.budget.wrap = false; // S1929
        self.reply.pass.over = false; // S1930
        self.pass_break = PassBreak::Running; // S1931-S1933, S1936-S1937
        self.broke = false; // S2094-2095: a fresh token loop drains unless a token breaks it
        let mut ban_ids = Vec::new();
        if self.cfg.caps.ban_allowed && self.reply.pass.ban_next && !self.dialect.reasoning_ban.is_empty() {
            ban_ids = self.tok.encode(&self.dialect.reasoning_ban, true); // S2241-2246
        }
        PassPlan {
            prompt_extension: std::mem::take(&mut self.pending_ext),
            cap,
            soft_stop_capable: self.cfg.caps.soft_stops, // S1911: the `stop_soon` event
            reply_at: self.reply_at,
            grammar_at: self.gprompt0,
            ban_ids,
        }
    }

    /// The engine's PT settle of the current pass (S1946-1971), once per
    /// reply: `counted` is `ids.n` (the prompt the engine counted) and
    /// `max_new_engine` its `ids.max_new` (0 for Python's None). The overflow
    /// is a [`ShaperError::Overflow`] (Python raises the 400); the clip
    /// lowers `max_new` and takes the cap from it; the budget the clip
    /// invalidated is rebuilt from the cut cap, and `capped` is recomputed
    /// with the `>=` of S1971. Returns the pass's live cap (S1955).
    ///
    /// # Errors
    ///
    /// [`ShaperError::Overflow`] when an unclipped prompt plus the cap passes
    /// the engine's context (S1951).
    pub fn on_settled_cap(&mut self, counted: i64, max_new_engine: i64) -> Result<i64, ShaperError> {
        if self.reply.once.pt_settled {
            return Ok(self.cap); // S1945: the settle is applied once per reply
        }
        self.reply.once.pt_settled = true; // S1947
        let ctx = self.cfg.prompt.max_context; // S1949
        if !self.cfg.prompt.clip_text_prompt && ctx > 0 && counted + CTX_SLACK + self.cfg.max_new > ctx {
            return Err(ShaperError::Overflow {
                counted,
                max_new: self.cfg.max_new,
                ctx,
            }); // S1950-1951
        }
        if max_new_engine != 0 && max_new_engine < self.cap {
            // S1952-1956: the engine cut this pass's cap.
            self.cfg.max_new = min(self.cfg.max_new, self.n_pass0 + max_new_engine);
            self.cap = max_new_engine;
            if self.cfg.thinking && self.budget_ready {
                // a budget set from the cap the engine cut is stale: the
                // answer room applies again on the rebuilt cap.
                self.budget = self.budget_asked;
                self.budget_ready = false;
            }
        }
        if self.cfg.prompt.clip_text_prompt {
            // S1962-1965: pass 1 came back unclipped and `max_new` stayed at
            // `ctx - CTX_SLACK`; lower it to the room left after `ids.n`.
            let room = ctx - CTX_SLACK - counted;
            if room >= 1 {
                self.cfg.max_new = min(self.cfg.max_new, self.n_pass0 + room);
            }
        }
        if self.cfg.thinking && !self.budget_ready {
            // S1967-1969: the prompt the engine settled learns its budget
            // here (`not isinstance(ids, PromptText) or ids.n is not None` is
            // this function's guard: `ids.n` is not None).
            self.budget = answer_budget(
                self.cfg.answer_room,
                self.cfg.max_new,
                self.wrap_up_cost(),
                &self.cfg.req_budget,
                self.budget,
            );
            self.budget_ready = true;
            self.reply.budget.capped = budget_truthy(self.budget)
                && self.reply.budget.may_think
                && self.budget.unwrap_or(0) - self.thought >= self.cap; // S1971: `>=`
        }
        Ok(self.cap)
    }

    /// The sticky answer-now flag (S2049/S2054): its use is the token loop of
    /// run 8b. Unlike the `soft` event, it survives the pass.
    pub fn answer_now(&mut self) {
        self.reply.answer_now = true;
    }

    /// The live output cap `max_new` (S1718, lowered by the settle's clips):
    /// the driver reads it for its status line (S1980).
    #[must_use]
    pub fn max_new(&self) -> i64 {
        self.cfg.max_new
    }

    /// `wrap_up_cost` (S390-393): the tokens of the wrap-up the server writes
    /// when the thinking reaches its budget.
    pub(crate) fn wrap_up_cost(&self) -> i64 {
        if self.dialect.texts.reasoning_wrap_up.is_empty() {
            0
        } else {
            let text = format!(
                "{}{}",
                self.dialect.texts.reasoning_wrap_up, self.dialect.texts.answer_lead
            );
            i64::try_from(self.tok.encode(&text, true).len()).unwrap_or(i64::MAX)
        }
    }
    /// The reply starts here: S1736-1747 (the budget, the detokenizer and the
    /// stop matcher), S1768-1773 (`one_call` and the forced opening fed to
    /// the parser) and S1895-1903 (the per-reply state). The opening events
    /// skip `cut` and `n` (the design's traps): `new` returns them, the driver
    /// yields them as they are.
    #[must_use]
    pub fn new(
        cfg: ShapeConfig,
        dialect: ShapeDialect,
        tok: &'a T,
        marks: HashMap<u32, String>,
        mut parser: P,
    ) -> (Self, Vec<Event>) {
        let budget = if cfg.thinking { cfg.budget } else { None };
        let stops = if cfg.stops.is_empty() {
            None
        } else {
            Some(StopMatcher::new(cfg.stops.clone()))
        };
        let prompt_len0 = cfg.prompt.prompt_len; // S2257: the running `len(prompt)` starts here
        let gprompt0 = cfg.prompt.grammar_at0; // S1868-1880: the driver's initial grammar offset
        let force = cfg.force.clone();
        let one_call = dialect.forced_call_ends_reply
            && force
                .as_deref()
                .is_some_and(|f| !f.is_empty() && f.trim_end().ends_with('>'));
        let forced_now = force.as_deref().is_some_and(|f| !f.is_empty()) && !cfg.thinking;
        let (opening, live_force) = if forced_now {
            let opening_text = dialect.no_think_lead.clone() + force.as_deref().unwrap_or_default();
            (parser.feed(&as_written(tok, &marks, &opening_text), false), None)
        } else {
            (Vec::new(), force)
        };
        let mut tally = CallTally::default();
        tally.note(&opening); // openai.py 131-144 counts the opening events too
        (
            Self {
                detok: Detokenizer::new(tok, marks),
                cfg,
                dialect,
                tok,
                parser,
                stops,
                budget,
                budget_asked: budget,
                budget_ready: false,
                n: 0,
                finish: "length".to_string(),
                thinking_n: 0,
                thought: 0,
                reply_at: 0,
                gprompt0, // S1868-1880: pass 0 keeps the offset prompt assembly left (0 = None)
                cap: 0,
                n_pass0: 0,
                pending_ext: Vec::new(),
                extra_steps: Vec::new(),
                prompt_len: prompt_len0,
                raw_ids: Vec::new(), // S1786
                seg: Vec::new(),     // S1929 (the first pass starts empty)
                tail: String::new(), // S1782
                pass_break: PassBreak::Running,
                broke: false,
                reply: ReplyFlags {
                    one_call,
                    force: live_force,
                    ..ReplyFlags::default()
                },
                tally,
            },
            opening,
        )
    }

    /// The detokenizer the token loop pushes ids through (S1741; run 8b owns
    /// its use).
    pub fn detok_mut(&mut self) -> &mut Detokenizer<'a, T> {
        &mut self.detok
    }

    /// The reason a pass break left with (S2157/S2174/S2192/S2208/S2222 - run
    /// 8c): "stop" ends the reply, "length" is where S1741 started.
    pub fn set_finish(&mut self, reason: &str) {
        self.finish = reason.to_string();
    }

    /// The final cut and the done dict of S2367-2384: `cut(parser.finish())`,
    /// the stop-hit reason update (S2368-2369: a stop hit while the reason is
    /// still "length" makes it "stop"), the held tail that was not a stop
    /// (S2377-2378) and the finish info. Returns the events to yield before
    /// the done, in the Python's order.
    pub fn finish(mut self) -> (Vec<Event>, DoneInfo) {
        let mut evs = cut(self.stops.as_mut(), self.parser.finish());
        let parser_events = evs.len();
        let stop_hit = self.stops.as_ref().is_some_and(|s| s.hit().is_some());
        let finish = if stop_hit && self.finish == "length" {
            "stop".to_string()
        } else {
            self.finish
        };
        let stop_sequence = self.stops.as_ref().and_then(|s| s.hit()).map(str::to_owned);
        if let Some(ev) = finish_stops(self.stops.as_mut()) {
            evs.push(ev);
        }
        self.tally.note(&evs); // openai.py 131-144 counts the final events too
        let done = DoneInfo {
            finish,
            completion_tokens: self.n,
            reasoning_tokens: self.thinking_n,
            stop_sequence,
            stop_hit,
            tool_calls_whole: self.tally.whole(),
            parser_events,
        };
        (evs, done)
    }
}

/// `Service.as_written` (S149-154): `text` as the reply parser reads the
/// model's tokens of it - control tokens as their marks.
fn as_written<T: ShapeTok + ShapeEncode>(tok: &T, marks: &HashMap<u32, String>, text: &str) -> String {
    let ids = tok.encode(text, true);
    let mut d = Detokenizer::new(tok, marks.clone());
    ids.iter().map(|id| d.push(*id)).collect()
}

/// Python's `bool(budget)` (S1920, S1971, S2059): a budget of 0 is falsy, a
/// negative one is truthy - `Option` alone would cap a pass that Python
/// leaves uncapped at a budget of 0.
pub(crate) fn budget_truthy(budget: Option<i64>) -> bool {
    budget.is_some_and(|v| v != 0)
}
