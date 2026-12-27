//! IR-12: `SinkEnd.completion_tokens` - the sink's own n, Python's
//! `usage.completion_tokens` of the `done` dict (`basalt @ 0db0a4faa,
//! serve/service.py` S2381 chat / S2633 raw). The raw loop tests the stop id
//! BEFORE `n += 1` (S2494-2497: `if t in self.stop_ids: finish = "stop";
//! break`), so the end token is not counted; the chat loop's `n += 1` sits
//! BEFORE the stop-id test (S1980) and the plain stop keeps it (S2002: the end
//! token goes into `raw_ids`, no `n -= 1`). The model/request helpers are the
//! `data/shaping_le1/sink_units.rs` kit's inlined (this target drives only the
//! counts, and loading the whole kit would leave its thinking/tool helpers
//! dead code); the dialect is the corpus's Qwen one, as the kit builds it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::basalt::backend::session_task::{SinkFacts, TokenSink};
use flowtilla_engine::generate::{FinishReason, GenRequest, ReasoningSpec};
use flowtilla_engine::shaping::{AnswerRoom, ShapeCaps, ShapeEncode, ShapeModel, ShaperSink};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{OutputParser, CALL_START};

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_dialect::{marks, qwen_shape_dialect};

/// The unit tokenizer (the byte tokenizer is stateless and `Copy`).
fn leaked_tok() -> ByteTokenizer {
    ByteTokenizer::new()
}

/// The Qwen opening, exactly what `forced_call`'s `None` branch returns
/// (`flowtilla_models::parse::forced_call`).
fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{CALL_START}\n<function={n}>\n"),
        _ => format!("{CALL_START}\n"),
    }
}

/// The test model (the kit's `model`): the corpus's Qwen dialect,
/// `OutputParser::new`, the unit caps (hard stops, ban allowed, no grammar),
/// the S277 loop default and a plain no-reserve answer room.
fn model(tok: ByteTokenizer) -> ShapeModel<ByteTokenizer, OutputParser> {
    // `ShapeModel.tok` is a `&'static` borrow: the `Box::leak` the start-up
    // wiring does, one per configured model.
    let tok: &'static ByteTokenizer = Box::leak(Box::new(tok));
    ShapeModel {
        tok,
        dialect: qwen_shape_dialect(*tok),
        marks: marks(),
        parser: OutputParser::new,
        forced_opening: qwen_forced_opening,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: 256,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Fixed(0),
        grammar_engine: false,
        grammar_bans_thinking: false,
        minimal_off: false,
    }
}

/// The engine facts of an ids prompt: no reported context, a 4-token prompt (the kit's `facts`).
fn facts() -> SinkFacts {
    SinkFacts {
        max_context: 0,
        prompt_len: 4,
        prompt_ids: None,
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    }
}

/// The unit request (the kit's `base_req`): thinking OFF by the request's own
/// switch (`thinking: false`, IR-6), cap 64, no stops, no tools.
fn base_req() -> GenRequest {
    let mut req = GenRequest::text("hi".to_string(), 64);
    req.reasoning = ReasoningSpec {
        thinking: false,
        budget_tokens: None,
        raw: false,
        ..ReasoningSpec::default()
    };
    req
}

/// A sink over the request, driven through `TokenSink` only (the kit's `sink_for`).
fn sink_for(m: &ShapeModel<ByteTokenizer, OutputParser>, req: &GenRequest) -> Box<dyn TokenSink> {
    Box::new(ShaperSink::for_request(m, req, &facts()))
}

/// The ids of `text` (byte tokens, specials parsed, as the LA7 crates feed; the kit's `ids`).
fn ids(tok: ByteTokenizer, text: &str) -> Vec<u32> {
    ShapeEncode::encode(&tok, text, true)
}

/// The dialect's end token as one id (the kit's `end_tok`).
fn end_tok(tok: ByteTokenizer) -> u32 {
    let ids = ids(tok, "<|im_end|>");
    assert_eq!(ids.len(), 1, "the end token is one id");
    ids[0]
}

/// Push `text`'s ids through the sink (the kit's `drive` without the Delta table).
fn push_text(sink: &mut dyn TokenSink, tok: ByteTokenizer, text: &str) {
    for id in ids(tok, text) {
        sink.push(id, None);
    }
}

/// IR-12 (a): the raw reply does not count the stop id that ended it - the
/// sink's n over 3 pushed tokens (2 text + the end id) is 2 (S2494-2497).
#[tokio::test]
async fn a_raw_reply_does_not_count_the_stop_id_that_ended_it() {
    let tok = leaked_tok();
    let m = model(tok);
    let mut req = base_req();
    req.reasoning.raw = true;
    let mut sink = sink_for(&m, &req);
    let text_n = ids(tok, "ab").len();
    push_text(&mut *sink, tok, "ab");
    sink.push(m.dialect.stop_ids[0], None);
    let pushed = u32::try_from(text_n + 1).expect("3 tokens pushed");
    let end = sink.finish(FinishReason::Cancel);
    assert_eq!(
        end.completion_tokens,
        Some(pushed - 1),
        "{pushed} tokens were pushed but the end token breaks before `n += 1` (S2494-2497): {end:?}"
    );
}

/// IR-12 (b): the chat reply counts the stop token that ended it - S1980's
/// `n += 1` sits BEFORE the stop-id test and the plain stop keeps n (S2002,
/// the counter-branches of S1982-1999 are the only `n -= 1`s): 2 text bytes +
/// the end token = 3.
#[tokio::test]
async fn a_chat_reply_counts_the_stop_token_that_ended_it() {
    let tok = leaked_tok();
    let m = model(tok);
    let req = base_req();
    let mut sink = sink_for(&m, &req);
    let text_n = u32::try_from(ids(tok, "hi").len()).expect("2 text ids");
    push_text(&mut *sink, tok, "hi");
    sink.push(end_tok(tok), None);
    let end = sink.finish(FinishReason::Stop);
    assert_eq!(
        end.completion_tokens,
        Some(text_n + 1),
        "S1980 counts the stop token before the break and S2002 keeps it: {end:?}"
    );
}

/// IR-12 (c): the quoted case takes the stop token back - S1992-1997 (the answer ends
/// inside a quote: `n -= 1`, the marker is text and the reply continues). The reply's
/// own `n`: the text's 9 ids, the end token counted by S1980 and taken back by S1997,
/// and the close's extras - S1998's marker is the end token's own text (SPECIALS[1]),
/// `close.rs` `quoted` (S2203-2209) re-enters it as PLAIN text and S2224 counts each of
/// its ids into n: n = 9 + (1 - 1) + 10, one less than the same reply's plain-stop count.
#[tokio::test]
async fn a_reply_ending_inside_a_quote_takes_the_stop_token_back() {
    let tok = leaked_tok();
    let m = model(tok);
    let req = base_req();
    let mut sink = sink_for(&m, &req);
    let text = "he said \"";
    let text_n = u32::try_from(ids(tok, text).len()).expect("9 text ids");
    push_text(&mut *sink, tok, text);
    sink.push(end_tok(tok), None);
    let end = sink.finish(FinishReason::Stop);
    // S1980's +1 and S1997's -1 cancel; the marker's plain bytes ride on n (S2224).
    let marker_extra = u32::try_from("<|im_end|>".len()).expect("10 plain byte ids");
    assert_eq!(
        end.completion_tokens,
        Some(text_n + marker_extra),
        "the stop token is taken back (S1997) and the quoted close's 10 marker bytes count (S2224): {end:?}"
    );
}
