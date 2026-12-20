//! The parser seam the Shaper reads through: `trait ShapeParser` of the LA7
//! design, implemented for the models crate's output parsers
//! (`flowtilla_models::parse::OutputParser`,
//! `flowtilla_models::qwen4_dialect::Qwen4Parser`,
//! `flowtilla_models::deepseek41_dialect::DeepseekParser` and
//! `flowtilla_models::gemma4_dialect::Gemma4Parser` and
//! `flowtilla_models::museglimmer_dialect::GlimmerParser`) using their public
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
//! other states as the Python string comparisons read it. No ported dialect
//! has a `"between"` parser (`thinks_in_blocks` is false for every one of
//! them, `shaping/close.rs`), so [`PState::Between`] is not reachable through
//! these implementations - it exists so the `may_think` rule (S1918-1919)
//! keeps its Between arm exactly as the Python reads it.

use flowtilla_models::deepseek41_dialect::DeepseekParser;
use flowtilla_models::gemma4_dialect::Gemma4Parser;
use flowtilla_models::museglimmer_dialect::{GlimmerParser, GlimmerState};
use flowtilla_models::parse::{Event, OutputParser, ParserState};
use flowtilla_models::qwen4_dialect::Qwen4Parser;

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

impl ShapeParser for Qwen4Parser {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        Qwen4Parser::feed(self, delta, final_)
    }

    fn finish(&mut self) -> Vec<Event> {
        Qwen4Parser::finish(self)
    }

    fn state(&self) -> PState {
        match Qwen4Parser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        Qwen4Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        Qwen4Parser::ends_in_a_quote(self)
    }
}

impl ShapeParser for DeepseekParser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        // Python's `DeepseekParser.feed(delta)` (deepseek41.py 202-213)
        // takes no final flag: the parser holds text back while it may still
        // be the start of a marker and `finish` (deepseek41.py 215-233)
        // flushes what is left, whatever the run's end says.
        DeepseekParser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        DeepseekParser::finish(self)
    }

    fn state(&self) -> PState {
        match DeepseekParser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        DeepseekParser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        // Python's `ends_in_a_quote` (frontend.py 1444-1465) reads the
        // parser's `line` through a `getattr` default of `""`, and a parser
        // without a `line` never ends in a quote: the DeepSeek parser holds
        // no `line` (deepseek41.py 71-233), so every answer answers false.
        false
    }
}

impl ShapeParser for Gemma4Parser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        // Python's `Gemma4Parser.feed(delta)` (gemma4.py 323-334) takes no
        // final flag: the parser holds text back while it may still be the
        // start of a marker and `finish` (gemma4.py 336-353) flushes what is
        // left, whatever the run's end says.
        Gemma4Parser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        Gemma4Parser::finish(self)
    }

    fn state(&self) -> PState {
        match Gemma4Parser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        Gemma4Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        // As the DeepSeek parser: `ends_in_a_quote` (frontend.py 1444-1465)
        // reads the parser's `line` through a `getattr` default of `""`, and
        // the Gemma parser holds no `line` (gemma4.py 120-353), so every
        // answer answers false.
        false
    }
}

impl ShapeParser for GlimmerParser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        // Python's `GlimmerParser.feed(delta)` (museglimmer.py 155-166)
        // takes no final flag: like the DeepSeek parser, it holds text back
        // while it may still be the start of a marker and `finish`
        // (museglimmer.py 168-183) flushes what is left, whatever the run's
        // end says.
        GlimmerParser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        GlimmerParser::finish(self)
    }

    fn state(&self) -> PState {
        match GlimmerParser::state(self) {
            GlimmerState::Reasoning => PState::Reasoning,
            GlimmerState::Content => PState::Content,
            GlimmerState::Call => PState::Call,
            GlimmerState::Header => PState::Header,
        }
    }

    fn buf(&mut self) -> &str {
        GlimmerParser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        // output_parser.py 299: `ends_in_a_quote` reads
        // `getattr(parser, "line", "")`, and a parser without a `line` never
        // ends in a quote: GlimmerParser has no `line`
        // (museglimmer.py 73-183), so every answer answers false.
        false
    }
}
