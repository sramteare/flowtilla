//! IR-1 / IR-2 / IR-9 run r1: the `SinkEnd` of a finished `ShaperSink` - the
//! Shaper's `reasoning_tokens` (the `thinking_n` of
//! `basalt @ 0db0a4faa, serve/service.py 2011, 2381`) and the stop string that
//! ended the reply (S2383, `serve/api/anthropic.py` 96-98) - and the parser's
//! `stream_tools` from the request (S1719, `serve/api/openai.py` 106).
//! Sibling of `shaping_le1_sink.rs` (that file is at 390 lines; the 400-line
//! cap puts these tests beside it). Same kit: `data/shaping_le1/sink_units.rs`
//! over the corpus's Qwen dialect.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::generate::{Delta, FinishReason, ToolCallDelta};
use flowtilla_models::byte_tok::SPECIALS;
use flowtilla_models::parse::{OutputParser, ParserState};
use sink_units::{
    base_req, budgetless_think_req, drive, end_tok, facts, ids, leaked_tok, model, sink_for, texts, tools,
};

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
#[path = "data/shaping_le1/sink_units.rs"]
mod sink_units;

#[path = "support/dialects.rs"]
mod dialects;

/// A whole zero-argument call of `done` (the LA8 tools), closed on its tags.
const CALL_DONE: &str = "<tool_call>\n<function=done>\n</function>\n</tool_call>";

/// Every `tool_calls` fragment of every Delta (the streamed ones and the
/// finish's), in order.
fn all_tool_calls(deltas: &[Delta], last: &Delta) -> Vec<ToolCallDelta> {
    let mut out: Vec<ToolCallDelta> = deltas.iter().flat_map(|d| d.tool_calls.clone()).collect();
    out.extend(last.tool_calls.iter().cloned());
    out
}

/// Python's `thinking_n` (S2011: `thinking_n += parser.state == "reasoning"`,
/// read BEFORE the token's feed; the stop id breaks the loop at S1981-2003,
/// BEFORE the count): the same reply fed to the same parser token by token,
/// counted by the rule. For `"<think>\nabc\n</think>\n\nhi"` that is the 20
/// bytes from the `<` of `<think>` to the `>` of `</think>`: the parser opens
/// in `reasoning` with `thinking` on (`flowtilla_models` parse.rs, the
/// `ParserState::Reasoning` initial state of `OutputParser::new`) and turns
/// to `content` inside the feed of the `>` that completes `</think>`, so the
/// `\n\n` and `hi` behind it are not counted.
fn python_thinking_n(tok: flowtilla_models::byte_tok::ByteTokenizer, text: &str, stop_id: u32) -> u64 {
    let mut parser = OutputParser::new(true, None, true);
    let mut n = 0_u64;
    for id in ids(tok, text) {
        if id == stop_id {
            break; // S1981-2003: the end token never feeds the parser.
        }
        if parser.state() == ParserState::Reasoning {
            n += 1; // S2011: the state BEFORE the feed.
        }
        // The ByteTokenizer's detok text of the id: the mark for a special,
        // the byte itself for a byte token (SPECIALS, byte_tok.rs 14-23).
        let piece = if let Some(special) = id.checked_sub(256).and_then(|n| usize::try_from(n).ok()) {
            SPECIALS[special].to_string()
        } else {
            char::from(u8::try_from(id).expect("the byte tokenizer's ids are bytes or specials")).to_string()
        };
        parser.feed(&piece, false);
    }
    n
}

/// IR-2: a thinking reply's `SinkEnd` carries the token count Python's
/// `thinking_n` gives (`serve/service.py 2011, 2381`,
/// `serve/api/responses.py 622-625`).
#[tokio::test]
async fn a_thinking_reply_counts_its_reasoning_tokens() {
    let tok = leaked_tok();
    let m = model(tok);
    let reply = "<think>\nabc\n</think>\n\nhi";
    let expected = python_thinking_n(tok, reply, end_tok(tok));
    assert_eq!(
        expected, 20,
        "the 20 bytes from '<think>' to '</think>' are fed while reasoning"
    );
    let req = budgetless_think_req();
    let mut sink = sink_for(&m, &req, facts());
    let deltas = drive(&mut *sink, tok, reply);
    sink.push(end_tok(tok), None);
    let (content, reasoning) = texts(&deltas);
    assert_eq!(
        reasoning, "<think>\nabc\n",
        "the thinking streamed as reasoning: these tokens are counted"
    );
    assert_eq!(
        content, "hi",
        "the answer after the closed thinking is content: not counted"
    );
    let end = sink.finish(FinishReason::Stop);
    assert_eq!(
        u64::from(end.reasoning_tokens),
        expected,
        "the sink's reasoning_tokens is Python's thinking_n (S2011/S2381)"
    );
}

/// IR-1: the stop string that ended the reply rides on the `SinkEnd`
/// (S2383 `done["stop_sequence"] = stops.hit`, `serve/api/anthropic.py 96-98`);
/// a plain end reports none.
#[tokio::test]
async fn a_stop_string_end_reports_its_stop_sequence() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.stop = vec!["END".to_string()];
    let mut sink = sink_for(&m, &req, facts());
    drive(&mut *sink, tok, "abcENDxyz");
    let end = sink.finish(FinishReason::Cancel);
    assert_eq!(end.finish, FinishReason::Stop, "the hit ends on stop, not cancel");
    assert_eq!(
        end.stop_sequence.as_deref(),
        Some("END"),
        "the stop string that ended the reply: {end:?}"
    );
    let mut sink = sink_for(&m, &base_req(), facts());
    drive(&mut *sink, tok, "hi");
    sink.push(end_tok(tok), None);
    let end = sink.finish(FinishReason::Stop);
    assert_eq!(end.stop_sequence, None, "a plain end carries no stop string");
}

/// IR-1 on the raw path: a stop-string hit reports its string, a stop-id end
/// reports none (`serve/service.py 2635-2636`: `done["stop_sequence"]` is set
/// only when `stops.hit is not None`; the stop-id break leaves `hit` None).
#[tokio::test]
async fn a_raw_stop_string_reports_its_stop_sequence_and_a_stop_id_does_not() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.reasoning.raw = true;
    req.stop = vec!["END".to_string()];
    let mut sink = sink_for(&m, &req, facts());
    drive(&mut *sink, tok, "<xENDy");
    let end = sink.finish(FinishReason::Cancel);
    assert_eq!(end.finish, FinishReason::Stop, "the hit ends on stop (S2518/S2636)");
    assert_eq!(
        end.stop_sequence.as_deref(),
        Some("END"),
        "the raw path reports the stop string that hit: {end:?}"
    );
    let mut req = base_req();
    req.reasoning.raw = true;
    let mut sink = sink_for(&m, &req, facts());
    drive(&mut *sink, tok, "ab");
    sink.push(m.dialect.stop_ids[0], None);
    let end = sink.finish(FinishReason::Cancel);
    assert_eq!(end.finish, FinishReason::Stop, "the end token ends the reply on stop");
    assert_eq!(
        end.stop_sequence, None,
        "a stop-id end has no stop string: the matcher never hit (S2635-2636)"
    );
}

/// IR-9: `stream_tools: false` gets each whole call in ONE fragment (name and
/// the whole `json.dumps` arguments - Python's non-stream `tool_call` event,
/// `serve/api/openai.py 141-143`); `stream_tools: true` still streams it as
/// `tool_start` + `tool_args` fragments (openai.py 131-138).
#[tokio::test]
async fn a_non_streamed_request_gets_each_call_whole() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.tools = tools();
    req.stream_tools = false;
    let mut sink = sink_for(&m, &req, facts());
    let mut deltas = drive(&mut *sink, tok, CALL_DONE);
    deltas.push(sink.push(end_tok(tok), None));
    let end = sink.finish(FinishReason::Stop);
    let frags = all_tool_calls(&deltas, &end.delta);
    assert_eq!(
        frags.len(),
        1,
        "a non-streamed call arrives whole in one fragment, not split: {frags:?}"
    );
    assert_eq!(
        frags[0].name.as_deref(),
        Some("done"),
        "the whole fragment names the call: {frags:?}"
    );
    assert_eq!(
        frags[0].arguments, "{}",
        "the whole fragment carries the whole arguments: {frags:?}"
    );

    let mut req = base_req();
    req.tools = tools();
    assert!(
        req.stream_tools,
        "GenRequest::new keeps the S1719 default stream_tools=true"
    );
    let mut sink = sink_for(&m, &req, facts());
    let mut deltas = drive(&mut *sink, tok, CALL_DONE);
    deltas.push(sink.push(end_tok(tok), None));
    let end = sink.finish(FinishReason::Stop);
    let frags = all_tool_calls(&deltas, &end.delta);
    assert!(
        frags.iter().any(|f| f.name.as_deref() == Some("done")),
        "the streamed call announced itself: {frags:?}"
    );
    assert!(
        frags.iter().any(|f| f.name.is_none() && !f.arguments.is_empty()),
        "the streamed call came in tool_args fragments: {frags:?}"
    );
    let args: String = frags.iter().map(|f| f.arguments.as_str()).collect();
    assert_eq!(args, "{}", "the streamed fragments carry the same arguments: {frags:?}");
}
