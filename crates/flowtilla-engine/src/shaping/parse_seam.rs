//! The parser seam the Shaper reads through: `trait ShapeParser` of the LA7
//! design, implemented for the models crate's output parsers
//! (`flowtilla_models::parse::OutputParser`) using their public
//! getters (state, buf, `ends_in_a_quote`; BASALT `serve/frontend.py`
//! 1466-1520, `serve/models/qwen4.py` 88-106,
//! `serve/models/deepseek41.py`, `serve/models/gemma4.py`,
//! `serve/models/museglimmer.py`).
//!
//! Python spells the parser's `state` as the strings `"reasoning"`,
//! `"content"` and `"call"` (frontend.py 1470, 1779); `"between"` is the state
//! a thinking-in-blocks dialect's parser holds before its thinking block
//! opens, and the Muse Glimmer parser adds `"header"` - between a message's
//! start and its `<|message|>` (museglimmer.py 74-79), equal to none of the
//! other states as the Python string comparisons read it. Inkling 2 is also a
//! thinking-in-blocks dialect (`thinks_in_blocks`), so [`PState::Between`] is
//! reachable through its implementation; it exists so the `may_think` rule
//! (S1918-1919) keeps its Between arm exactly as the Python reads it.

use flowtilla_models::parse::{Event, OutputParser, ParserState};

/// The parser's state as the Shaper reads it: the Python `parser.state`
/// strings (`"reasoning"`, `"content"`, `"call"`) plus the `"between"` of a
/// thinking-in-blocks dialect and the Muse Glimmer `"header"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PState {
    /// `"reasoning"`: the model is inside its thinking.
    Reasoning,
    /// `"content"`: the model is writing the answer.
    Content,
    /// `"call"`: the model is inside a tool call.
    Call,
    /// `"between"`: a block dialect, between blocks, thinking block not open.
    Between,
    /// `"header"`: the Muse Glimmer parser between a message's start and its
    /// `<|message|>` (museglimmer.py 74-79). Python compares the state
    /// against `"reasoning"`, `"content"`, `"between"` and `"call"` only
    /// (service.py 225-548), so Header equals none of the other states.
    Header,
    /// `"literal_call"`: the Inkling 2 block parser inside a call the request
    /// cannot make, passed on as text (`serve/models/inkling2.py::_Blocks`).
    /// Python's logprob channels read it with `"content"` when a block ends
    /// (`serve/api/logprobs.py::Channels.token`); every other comparison sees it equal to
    /// none of the other states.
    LiteralCall,
}

/// What the Shaper needs from the reply parser: the two feeds, the state, the
/// buffered text and the quote test of the quoted-marker rule.
pub trait ShapeParser {
    /// `parser.feed(delta)`: the text of one token (or of the forced opening),
    /// `final_` for the run's last feed.
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event>;

    /// `parser.finish()`: the events the parser still holds at the end.
    fn finish(&mut self) -> Vec<Event>;

    /// `parser.state`: the state before/after the feeds, as the loop reads it.
    fn state(&self) -> PState;

    /// `parser.buf`: the text the parser holds back. Python's property
    /// materializes the buffered call parts into it, so this takes `&mut self`
    /// as the models getters do.
    fn buf(&mut self) -> &str;

    /// `ends_in_a_quote(parser)` (frontend.py 1444): the answer so far ends
    /// just inside a quote the model opened.
    fn ends_in_a_quote(&self) -> bool;
}

impl ShapeParser for OutputParser {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        OutputParser::feed(self, delta, final_)
    }

    fn finish(&mut self) -> Vec<Event> {
        OutputParser::finish(self)
    }

    fn state(&self) -> PState {
        match OutputParser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        OutputParser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        OutputParser::ends_in_a_quote(self)
    }
}
