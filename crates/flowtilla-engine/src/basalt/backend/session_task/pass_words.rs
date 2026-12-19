//! The [`PassWords`] of one pass (`LE1b` r1a), split out of [`super`] for the 400-line rule;
//! re-exported there, so `session_task::PassWords` is its path.

use crate::generate::GenRequest;

/// One pass's GEN words (Python's per-pass `engine.generate(prompt, cap, sampling, ...)`,
/// `basalt @ 0db0a4faa, serve/service.py` 1925-1927): the `LE1b` hook the sink hands the session
/// for a pass of a multi-pass turn (`LE1b` r1b runs the loop; r1a only the shapes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassWords {
    /// None = the request's own prompt (pass 1); Some = a continuation's whole prompt as ids
    /// (S2258 `prompt + seg + extra`).
    pub prompt: Option<Vec<u32>>,
    /// This pass's cap (S1917-1922 `cap`).
    pub cap: u32,
    /// Token ids banned for this pass at logit bias -100.0 (the reasoning ban, S2241-2249);
    /// empty = none.
    pub ban_ids: Vec<u32>,
    /// `REPLY_KEY` (S2259): where the reply starts in the prompt; None = not sent.
    pub reply_at: Option<u32>,
    /// `GPROMPT_KEY` (S2261-2268): the grammar's prompt offset; None = not sent. Sent only with
    /// a grammar.
    pub grammar_at: Option<u32>,
}

impl PassWords {
    /// The words of the request itself: its own prompt (`None`), its own cap, no ban, no
    /// `REPLY_KEY`, no `GPROMPT_KEY`.
    #[must_use]
    pub fn of_request(req: &GenRequest) -> Self {
        Self {
            prompt: None,
            cap: req.max_new,
            ban_ids: Vec::new(),
            reply_at: None,
            grammar_at: None,
        }
    }
}
