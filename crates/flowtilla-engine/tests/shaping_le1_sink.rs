//! LE1 run r2: `ShaperSink` - the production `TokenSink` over LA7's Shaper.
//! Driven through the `TokenSink` seam only (push / `wants_stop` / finish).
//! The model kit and drive helpers are `data/shaping_le1/sink_units.rs` over
//! the corpus's Qwen dialect (`data/shaping_la7/shaper_dialect.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::TokenSink;
use flowtilla_engine::generate::{AnswerNow, Delta, FinishReason, ToolCallDelta, ToolChoice};
use flowtilla_engine::shaping::shaper_sinks;

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
#[path = "data/shaping_le1/sink_units.rs"]
mod sink_units;

#[path = "support/dialects.rs"]
mod dialects;
use sink_units::{
    base_req, budgetless_think_req, drive, end_tok, facts, ids, leaked_tok, model, sink_for, texts, thinking_req, tools,
};

/// A whole zero-argument call of `done` (the LA8 tools), closed on its tags.
const CALL_DONE: &str = "<tool_call>\n<function=done>\n</function>\n</tool_call>";

/// The LA8 `CALL_NO_CLOSE`: the search call through `</function>`, its close
/// tag missing (the closing `tool_call` arrives only at the finish flush).
const CALL_NO_CLOSE: &str = concat!(
    "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter",
    ">\n</function>"
);

/// The forced search call's body after the opening the sink feeds: the
/// parameter, its value and the closing tags.
const CALL_TAIL: &str = concat!("<parameter=q>\n2+2\n</parameter", ">\n</function>\n</tool_call>");

/// Every `tool_calls` fragment of every Delta (the streamed ones and the
/// finish's), in order.
fn all_tool_calls(deltas: &[Delta], last: &Delta) -> Vec<ToolCallDelta> {
    let mut out: Vec<ToolCallDelta> = deltas.iter().flat_map(|d| d.tool_calls.clone()).collect();
    out.extend(last.tool_calls.iter().cloned());
    out
}

/// A zero-argument call ends the reply on tool calls.
#[tokio::test]
async fn a_zero_arg_call_ends_on_tool_calls() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.tools = tools();
    let mut sink = sink_for(&m, &req, facts());
    let mut deltas = drive(&mut *sink, tok, CALL_DONE);
    deltas.push(sink.push(end_tok(tok), None));
    let end = sink.finish(FinishReason::Stop);
    let (fin, reason) = (end.delta, end.finish);
    let frags = all_tool_calls(&deltas, &fin);
    let named: Vec<&ToolCallDelta> = frags.iter().filter(|f| f.name.is_some()).collect();
    assert_eq!(named.len(), 1, "the one call announced itself once: {frags:?}");
    assert_eq!(named[0].name.as_deref(), Some("done"), "the call's name: {frags:?}");
    assert!(named[0].id.is_some(), "the first fragment carries the id: {frags:?}");
    let args: String = frags.iter().map(|f| f.arguments.as_str()).collect();
    assert_eq!(
        args, "{}",
        "the streamed fragments carry the arguments Python's json.dumps of the empty object writes: {frags:?}"
    );
    assert_eq!(reason, FinishReason::ToolCalls, "openai.py 150: whole and stop");
}

/// A stop string cuts the content, asks the engine to stop at the hit, and
/// the sink's own stop is NOT a client cancel.
#[tokio::test]
async fn a_stop_string_ends_on_stop_and_asks_the_engine_to_stop() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.stop = vec!["END".to_string()];
    let mut sink = sink_for(&m, &req, facts());
    let mut content = String::new();
    let mut stop_at: Option<char> = None;
    for ch in "abcENDxyz".chars() {
        let id = ids(tok, &ch.to_string())[0];
        let delta = sink.push(id, None);
        content.push_str(&delta.content);
        if sink.wants_stop() && stop_at.is_none() {
            stop_at = Some(ch);
        }
    }
    assert_eq!(stop_at, Some('D'), "wants_stop turns true at the D of END");
    assert_eq!(content, "abc", "the content is cut at the stop string");
    let late = sink.push(ids(tok, "z")[0], None);
    assert!(
        late.content.is_empty() && late.reasoning.is_empty() && late.tool_calls.is_empty(),
        "a later push after the ask is empty: {late:?}"
    );
    let end = sink.finish(FinishReason::Cancel);
    let (fin, reason) = (end.delta, end.finish);
    assert!(fin.content.is_empty(), "nothing is held past the stop: {fin:?}");
    assert_eq!(reason, FinishReason::Stop, "a sink stop is not a client cancel");
}

/// A client cancel mid-stream (no sink stop) ends on Cancel.
#[tokio::test]
async fn a_client_cancel_mid_stream_ends_on_cancel() {
    let tok = leaked_tok();
    let m = model(tok);
    let req = base_req();
    let mut sink = sink_for(&m, &req, facts());
    let deltas = drive(&mut *sink, tok, "hello world");
    assert_eq!(texts(&deltas).0, "hello world", "the content streamed");
    assert!(!sink.wants_stop(), "no stop was asked");
    let end = sink.finish(FinishReason::Cancel);
    let reason = end.finish;
    assert_eq!(reason, FinishReason::Cancel, "the client's cancel stands");
}

/// Every event the Shaper hands back reaches a Delta: the opening in the
/// FIRST push, a late close in the finish's reason, the held stop tail in
/// the finish's content.
#[tokio::test]
async fn every_shaper_event_reaches_a_delta() {
    let tok = leaked_tok();
    let m = model(tok);
    // (a) the forced opening: the tool_start is in the first push's Delta.
    let mut req = base_req();
    req.tools = vec![tools().swap_remove(0)];
    req.tool_choice = ToolChoice::Named("search".to_string());
    let mut sink = sink_for(&m, &req, facts());
    let first = sink.push(ids(tok, "<")[0], None);
    let head = first.tool_calls.clone();
    assert!(
        head.first()
            .is_some_and(|f| f.name.as_deref() == Some("search") && f.id.is_some()),
        "the opening's tool_start is in the first Delta: {head:?}"
    );
    let mut deltas = vec![first];
    // The rest of the tail: its first byte was the first push above.
    deltas.extend(drive(&mut *sink, tok, &CALL_TAIL[1..]));
    deltas.push(sink.push(end_tok(tok), None));
    let end = sink.finish(FinishReason::Stop);
    let (fin, reason) = (end.delta, end.finish);
    assert_eq!(reason, FinishReason::ToolCalls, "the forced call closed on the stop");
    let all = all_tool_calls(&deltas, &fin);
    let joined: String = all.iter().map(|f| f.arguments.as_str()).collect();
    assert!(
        joined.contains("2+2"),
        "the forced call's argument text streamed: {all:?}"
    );
    // (b) a call whose close arrives only at the finish flush: the close is
    // reflected in the finish's reason.
    let mut req = base_req();
    req.tools = tools();
    let mut sink = sink_for(&m, &req, facts());
    let mut deltas = drive(&mut *sink, tok, CALL_NO_CLOSE);
    deltas.push(sink.push(end_tok(tok), None));
    let end = sink.finish(FinishReason::Stop);
    let (fin, reason) = (end.delta, end.finish);
    assert_eq!(
        reason,
        FinishReason::ToolCalls,
        "the close the finish flushed makes the reply end on tool calls"
    );
    let all = all_tool_calls(&deltas, &fin);
    assert!(
        all.iter().any(|f| f.name.as_deref() == Some("search")),
        "the call announced itself: {all:?}"
    );
    // (c) the held stop tail comes out in the FINISH's Delta (S2377-2378).
    let mut req = base_req();
    req.stop = vec!["END".to_string()];
    let mut sink = sink_for(&m, &req, facts());
    let deltas = drive(&mut *sink, tok, "abcE");
    assert_eq!(texts(&deltas).0, "abc", "the possible stop start is held");
    assert!(!sink.wants_stop(), "held is not a hit yet");
    let end = sink.finish(FinishReason::Cancel);
    let (fin, reason) = (end.delta, end.finish);
    assert_eq!(fin.content, "E", "the held tail was not a stop: it is yielded");
    assert_eq!(reason, FinishReason::Cancel, "the client cancelled");
}

/// The thinking and the answer split into `reasoning` and `content`.
#[tokio::test]
async fn reasoning_and_content_split() {
    let tok = leaked_tok();
    let m = model(tok);
    let req = thinking_req();
    let mut sink = sink_for(&m, &req, facts());
    let mut deltas = drive(&mut *sink, tok, "<think>\nhmm\n</think>\n\nhi");
    deltas.push(sink.push(end_tok(tok), None));
    let (content, reasoning) = texts(&deltas);
    assert_eq!(reasoning, "<think>\nhmm\n", "the thinking text is the reasoning Delta");
    assert_eq!(content, "hi", "the answer text after the closed thinking");
}

/// A thinking reply that runs past its budget wants the wrap-up pass; the
/// single-pass sink cannot run it and closes on length (`LE1b` runs it).
///
/// The sink's explicit `Next::Continue -> Length` rule is equivalent to the
/// Shaper's own finish word in this case (it is already "length" when a pass
/// wants to continue, `basalt @ 0db0a4faa, serve/service.py 2191-2192`), so
/// planting the rule away leaves this test green; the rule is kept for clarity
/// and for `LE1b`.
#[tokio::test]
async fn le1b_budget_wrap_up_ends_on_length() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = thinking_req();
    req.reasoning.budget_tokens = Some(4);
    req.max_new = 256; // room for the wrap-up text the budget close writes (S2168-2200)
    let mut sink = sink_for(&m, &req, facts());
    // The budget caps the pass at 4 tokens (S1920-1922): the drained capped
    // pass closes the thinking at the clean budget point (S2145-2147) and
    // wants the wrap-up pass - its wrap-up text rides in the finish's Delta.
    // Five tokens: past the cap, the drain flag's clean budget point (S2145).
    drive(&mut *sink, tok, "<thin");
    let end = sink.finish(FinishReason::Length);
    let (fin, reason) = (end.delta, end.finish);
    assert_eq!(reason, FinishReason::Length, "the single-pass sink keeps length");
    assert!(
        fin.reasoning.contains("I have thought about this long enough"),
        "the wrap-up the wanted pass would write is yielded: {fin:?}"
    );
}

/// A thinking request that names no budget takes the model's default (S274,
/// S358-359); a request budget of 0 names a budget and does not take it (S359).
#[tokio::test]
async fn a_thinking_request_without_a_budget_takes_the_models_default() {
    let tok = leaked_tok();
    let mut m = model(tok);
    m.reasoning_budget_tokens = Some(4);
    let mut sink = sink_for(&m, &budgetless_think_req(), facts());
    drive(&mut *sink, tok, "<thin");
    let end = sink.finish(FinishReason::Length);
    let (fin, reason) = (end.delta, end.finish);
    assert_eq!(reason, FinishReason::Length, "the single-pass sink keeps length");
    let wrapped = fin.reasoning.contains("I have thought about this long enough");
    assert!(wrapped, "the default caps the thinking like a budget: {fin:?}");
    let mut req = budgetless_think_req();
    req.reasoning.budget_tokens = Some(0);
    let mut sink = sink_for(&m, &req, facts());
    drive(&mut *sink, tok, "<thin");
    let end = sink.finish(FinishReason::Length);
    let fin = end.delta;
    let wrapped = fin.reasoning.contains("I have thought about this long enough");
    assert!(!wrapped, "an explicit 0 does not take the model's default: {fin:?}");
}

/// Thinking + a forced call: after the thinking closes, the Shaper wants the
/// forced-call pass; the single-pass sink closes on length (`LE1b`).
#[tokio::test]
async fn le1b_forced_call_after_thinking_ends_on_length() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = thinking_req();
    req.tools = vec![tools().swap_remove(0)];
    req.tool_choice = ToolChoice::Named("search".to_string());
    let mut sink = sink_for(&m, &req, facts());
    drive(&mut *sink, tok, "<think>\nhmm\n</think>\n\n");
    assert!(sink.wants_stop(), "the Shaper wants the forced-call pass");
    let end = sink.finish(FinishReason::Stop);
    let reason = end.finish;
    assert_eq!(reason, FinishReason::Length, "the single-pass sink keeps length");
}

/// A raw request is one text with the stop strings cut: byte for byte the
/// model's text, no parser (Python's `run_raw`, service.py 2387-2411).
#[tokio::test]
async fn a_raw_request_is_one_text_with_stops_cut() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.reasoning.raw = true;
    req.stop = vec!["END".to_string()];
    let mut sink = sink_for(&m, &req, facts());
    let mut content = String::new();
    let mut first_piece = String::new();
    for (n, ch) in "<think>xENDy".char_indices() {
        let delta = sink.push(ids(tok, &ch.to_string())[0], None);
        if n == 0 {
            first_piece.clone_from(&delta.content);
        }
        content.push_str(&delta.content);
    }
    assert_eq!(
        first_piece, "<",
        "the raw text streams as the bytes arrive: no parser holds it"
    );
    assert_eq!(content, "<think>x", "the raw text with the stop cut");
    assert!(sink.wants_stop(), "the stop hit asks the engine to stop");
    let end = sink.finish(FinishReason::Cancel);
    let (fin, reason) = (end.delta, end.finish);
    assert_eq!(reason, FinishReason::Stop, "the hit ends on stop, not cancel");
    assert!(fin.content.is_empty(), "nothing is held past the stop: {fin:?}");
}

/// A raw reply ends at the dialect's stop id (S2494-2496): it is not decoded,
/// not counted; the engine stops and the reply ends on "stop".
#[tokio::test]
async fn a_raw_reply_ends_at_the_end_token_without_its_text() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.reasoning.raw = true;
    let mut sink = sink_for(&m, &req, facts());
    let mut content = String::new();
    for ch in "ab".chars() {
        content.push_str(&sink.push(ids(tok, &ch.to_string())[0], None).content);
    }
    let at_stop = sink.push(m.dialect.stop_ids[0], None);
    assert!(at_stop.content.is_empty(), "the end token is not in the reply");
    assert!(sink.wants_stop(), "the end token stops the engine");
    content.push_str(&sink.push(ids(tok, "c")[0], None).content);
    assert_eq!(content, "ab", "the stop id and what comes after it are out of the text");
    let end = sink.finish(FinishReason::Cancel);
    let (fin, reason) = (end.delta, end.finish);
    assert!(fin.content.is_empty(), "the raw path flushes no detok tail");
    assert_eq!(reason, FinishReason::Stop, "the end token ends the reply on stop");
}

/// IR-6: the request's `ReasoningSpec.thinking` switch decides the sink's
/// thinking, not the effort word: `thinking: false` with effort `None` keeps
/// the text in content; `thinking: true` puts it in reasoning.
#[tokio::test]
async fn the_requests_thinking_switch_decides_thinking() {
    let tok = leaked_tok();
    let m = model(tok);
    let req = base_req();
    let mut sink = sink_for(&m, &req, facts());
    let (content, reasoning) = texts(&drive(&mut *sink, tok, "hi"));
    assert_eq!(content, "hi", "thinking off with effort None keeps the text in content");
    assert_eq!(reasoning, "", "thinking off opens no reasoning");
    let req = thinking_req();
    let mut sink = sink_for(&m, &req, facts());
    let (content, reasoning) = texts(&drive(&mut *sink, tok, "hi"));
    assert_eq!(reasoning, "hi", "thinking on puts the text in reasoning");
    assert_eq!(content, "", "nothing reaches the answer while thinking");
}

/// GAP (LE1 follow-ups): the dialect effort levels are NOT applied -
/// `minimal_off` (`basalt @ 0db0a4faa, serve/service.py 1391-1395`: `minimal`
/// is off for a template without that level) and `none_effort`
/// (`serve/service.py 1388-1389`: a template with its own `none` level still
/// opens a block) are applied by `request_shape` when the kit sets them
/// (`ShapeModel::minimal_off`, `ShapeDialect::none_effort`); this test's kit
/// sets neither, so `minimal` with the switch on is treated as thinking.
#[tokio::test]
async fn le1_gap_dialect_effort_levels_are_not_applied() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = thinking_req();
    req.reasoning.effort = Some("minimal".to_string());
    let mut sink = sink_for(&m, &req, facts());
    let (content, reasoning) = texts(&drive(&mut *sink, tok, "hi"));
    assert_eq!(reasoning, "hi", "minimal with the switch on is treated as thinking");
    assert_eq!(content, "", "nothing reaches the answer while thinking");
}

/// GAP (IR-8): the completions route sends `Prompt::Text`, so `prompt_len`
/// is 0 and the answer room comes from the CAP alone (with `answer_room`
/// auto the thinking's share is `max_new - reserve`, the prompt counting
/// for nothing). Python's single pass instead settles with the engine's
/// counted prompt (`serve/service.py` 1940-1967): the counted prompt lowers
/// the total cap before the room is cut, so the room reflects the real
/// prompt. Here a 40-token thinking runs past the cap-derived room.
#[tokio::test]
async fn le1_gap_text_prompt_has_no_prompt_length() {
    let tok = leaked_tok();
    let mut m = model(tok);
    m.answer_room = flowtilla_engine::shaping::AnswerRoom::Auto;
    let mut req = thinking_req();
    req.max_new = 64;
    let mut facts = facts();
    facts.prompt_len = 0;
    let mut sink = Box::new(flowtilla_engine::shaping::ShaperSink::for_request(&m, &req, &facts));
    drive(&mut *sink, tok, "<think>\nhmm hmm hmm hmm hmm hmm hmm hmm\n");
    let end = sink.finish(FinishReason::Stop);
    let reason = end.finish;
    assert_eq!(
        reason,
        FinishReason::Length,
        "the room is the cap's alone: the thinking runs past it"
    );
}

/// The sink maker makes one independent sink per request.
#[tokio::test]
async fn the_sink_maker_makes_one_sink_per_request() {
    let tok = leaked_tok();
    let maker = shaper_sinks(Arc::new(model(tok)));
    let mut req = base_req();
    req.stop = vec!["x".to_string()];
    let mut s1 = maker(&req, &facts());
    let mut s2 = maker(&req, &facts());
    s1.push(ids(tok, "x")[0], None);
    let y = s2.push(ids(tok, "y")[0], None);
    assert!(s1.wants_stop(), "the first sink hit its stop");
    assert!(!s2.wants_stop(), "the second sink did not");
    s2.push(end_tok(tok), None);
    let r1 = s1.finish(FinishReason::Cancel).finish;
    let r2 = s2.finish(FinishReason::Stop).finish;
    assert_eq!(r1, FinishReason::Stop, "the first ended on its stop");
    assert_eq!(r2, FinishReason::Stop, "the second ended on the engine");
    assert_eq!(y.content, "y", "the second sink kept its own text");
}

/// A soft-stops model for the answer-now tests.
fn soft_model(
    tok: flowtilla_models::byte_tok::ByteTokenizer,
) -> flowtilla_engine::shaping::ShapeModel<
    flowtilla_models::byte_tok::ByteTokenizer,
    flowtilla_models::parse::OutputParser,
> {
    let mut m = model(tok);
    m.caps.soft_stops = true;
    m
}

fn push_ids(sink: &mut Box<dyn TokenSink>, tok: flowtilla_models::byte_tok::ByteTokenizer, text: &str) {
    for id in ids(tok, text) {
        sink.push(id, None);
    }
}

#[tokio::test]
async fn answer_now_set_after_token_k_soft_stops_once_in_the_pass() {
    let tok = leaked_tok();
    let m = soft_model(tok);
    let mut req = thinking_req();
    let flag = AnswerNow::new();
    req.answer_now = Some(flag.clone());
    let mut sink = sink_for(&m, &req, facts());
    push_ids(&mut sink, tok, "ab");
    assert!(!sink.wants_stop_soon(), "flag unset: no soft stop yet");
    flag.set();
    push_ids(&mut sink, tok, "c");
    assert!(sink.wants_stop_soon(), "the token after the set soft-stops");
    assert!(!sink.wants_stop(), "a soft stop is not a hard stop");
    push_ids(&mut sink, tok, "de");
    assert!(sink.wants_stop_soon(), "latched for the rest of the pass");
}

#[tokio::test]
async fn answer_now_set_before_first_token_closes_at_first_reasoning_token() {
    let tok = leaked_tok();
    let m = soft_model(tok);
    let mut req = thinking_req();
    let flag = AnswerNow::new();
    flag.set();
    req.answer_now = Some(flag);
    let mut sink = sink_for(&m, &req, facts());
    assert!(!sink.wants_stop_soon());
    sink.push(ids(tok, "a")[0], None);
    assert!(sink.wants_stop_soon(), "queued request closes at its first token");
}

#[tokio::test]
async fn answer_now_never_set_stays_false() {
    let tok = leaked_tok();
    let m = soft_model(tok);
    let mut req = thinking_req();
    req.answer_now = Some(AnswerNow::new());
    let mut sink = sink_for(&m, &req, facts());
    push_ids(&mut sink, tok, "abcdef");
    assert!(!sink.wants_stop_soon());
    assert!(!sink.wants_stop());
}

#[tokio::test]
async fn answer_now_soft_stop_resets_for_the_next_pass() {
    let tok = leaked_tok();
    let m = soft_model(tok);
    let mut req = thinking_req();
    let flag = AnswerNow::new();
    flag.set();
    req.answer_now = Some(flag);
    let mut f = facts();
    f.prompt_ids = Some(std::sync::Arc::from([97u32, 98, 99, 100].as_slice()));
    let mut sink = sink_for(&m, &req, f);
    sink.push(ids(tok, "a")[0], None);
    assert!(sink.wants_stop_soon(), "pass 1 soft-stops");
    let next = sink.next_pass(FinishReason::Stop);
    assert!(next.is_some(), "the soft-stopped pass continues: {next:?}");
    assert!(!sink.wants_stop_soon(), "soft_asked resets when a new pass begins");
    // The continuation answers (thinking closed), so no second soft stop.
    sink.push(ids(tok, "b")[0], None);
    assert!(!sink.wants_stop_soon(), "the answering pass does not soft-stop");
}
