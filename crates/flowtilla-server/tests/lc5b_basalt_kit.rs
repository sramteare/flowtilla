#![allow(clippy::unwrap_used, clippy::expect_used)]
//! `LC5b` step 1: the start-up kit the Basalt arm hands to `shaper_sinks`
//! (`basalt_kit.rs`), against a tiny qwen4 tokenizer dir.
//!
//! The dir (`tests/data/lc5b_tok/`, pattern: `flowtilla-models/tests/
//! qwen4_tokenizer.rs` 20-60): the byte alphabet at ids 0..255, then the type-3
//! controls `<|im_end|>` 256, `<|endoftext|>` 257, `<think>` 258, `</think>`
//! 259, `<tool_call>` 260, `</tool_call>` 261; one merge (`a b`).
//! The rules pinned here, with the Python (`basalt @ 0db0a4faa`): the
//! tokenizer files (`serve/server.py 351-366`), the marks check
//! (`serve/service.py 136-147`), the stop ids (`serve/models/qwen4.py 12`,
//! `serve/service.py 156-161`) and the settings copy (`serve/service.py
//! 274-277`).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::SinkFacts;
use flowtilla_engine::generate::{GenRequest, ReasoningSpec};
use flowtilla_engine::shaping::{shaper_sinks, AnswerRoom, ShapeEncode};
use flowtilla_families::qwen4::dialect::{mark, Qwen4Parser};
use flowtilla_models::parse::OutputParser;
use flowtilla_server::basalt_kit::{KitError, KitSettings};

/// One of the tiny-pack dirs under `tests/data/`.
fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name)
}

/// The dir's tokenizer files as the pack's `tokenizer/*` sections: name ->
/// bytes, the absent ones skipped (the way `tokenizer_files` skips them,
/// `basalt @ 0db0a4faa, serve/engine/modelfile.py 66-69`). PK2 builds the
/// kits off this map, never off a dir.
fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        let path = dir.join(name);
        if let Ok(bytes) = std::fs::read(&path) {
            map.insert(name.to_string(), bytes);
        }
    }
    map
}

/// Unit settings: a loop length and an answer room distinct from the defaults.
fn settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
    }
}

/// The expected stop ids (`<|im_end|>`, `<|endoftext|>`, dialect `stop_texts` of
/// `serve/models/qwen4.py 12`, encoded `parse_special=True` - the `stop_ids`
/// property, `serve/service.py 156-161`).
const STOP_IDS: [u32; 2] = [256, 257];

/// The expected marks: id -> the tag's mark text (Python `MARK`,
/// `serve/models/qwen4.py 19`; `Service.marks`, `serve/service.py 136-147`).
fn expected_marks() -> HashMap<u32, String> {
    [
        (258, "<think>"),
        (259, "</think>"),
        (260, "<tool_call>"),
        (261, "</tool_call>"),
    ]
    .into_iter()
    .map(|(id, tag)| (id, mark(tag).unwrap().to_string()))
    .collect()
}

/// a. The kit builds off the tiny pack: the stop ids, the four marks, the
/// parser, the caps and the copied settings are what the Python puts on the
/// service.
#[test]
fn the_kit_builds_with_the_qwen4_marks_and_stop_ids() {
    let m = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok")), settings())
        .expect("the tiny qwen4 pack builds a kit");
    assert_eq!(m.tok.vocab_size(), 262, "the tiny vocabulary");
    assert_eq!(
        m.dialect.stop_ids, STOP_IDS,
        "the dialect stop ids, qwen4.py 12 + service.py 156-161"
    );
    assert_eq!(m.marks, expected_marks(), "the four control marks, service.py 136-147");
    let want: fn(bool, Option<&serde_json::Value>, bool) -> Qwen4Parser = Qwen4Parser::new;
    assert!(
        std::ptr::fn_addr_eq(m.parser, want),
        "the parser is Qwen4Parser::new (qwen4.py 126-127)"
    );
    assert!(m.caps.soft_stops, "soft_stops on");
    assert!(!m.caps.has_grammar, "has_grammar false");
    assert_eq!(m.thinking_loop_tokens, 64, "the setting copied (service.py 277)");
    assert_eq!(m.answer_room, AnswerRoom::Auto, "the setting copied (service.py 275)");
    assert_eq!(m.reasoning_budget_tokens, None, "no default budget (service.py 274)");
}

/// a. A `pre` the tokenizer itself refuses - a name `bpe.rs` does not cover,
/// here `"nope"` (`tests/data/lc5b_tok_pre_nope`) - is refused as
/// `UnsupportedPre` naming it: the kit maps `BpeError::UnsupportedPre` from
/// `Bpe::from_parts` unchanged, and its text no longer claims the port speaks
/// `"qwen4"` only (integrator decision 2026-12-10: which pres are allowed is
/// the tokenizer's call, not the kit's; more pres are coming).
#[test]
fn a_pre_the_tokenizer_refuses_is_unsupported_pre_naming_it() {
    let err = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok_pre_nope")), settings())
        .err()
        .expect("a nope pack is refused");
    assert!(
        matches!(&err, KitError::UnsupportedPre(pre) if pre.as_str() == "nope"),
        "the refusal is UnsupportedPre naming nope: {err:?}"
    );
    assert!(
        !err.to_string().contains("qwen4"),
        "the text no longer says the port speaks qwen4 only: {err}"
    );
}

/// b. A `pre` the tokenizer builds but this kit has no shaping dialect wired
/// for is refused with the dialect's own words - NOT the tokenizer's
/// `UnsupportedPre` (`flowtilla-models/src/bpe.rs` covers `"qwen4"` and
/// `"qwen35"` as of #76) - and a missing tokenizer file is refused naming
/// the file (`serve/server.py 352-365`).
#[test]
fn an_unwired_dialect_pre_and_a_missing_file_are_refused_by_name() {
    let err = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok_pre35")), settings())
        .err()
        .expect("a qwen35 pack is refused");
    assert!(
        matches!(&err, KitError::NoDialect(pre) if pre.as_str() == "qwen35"),
        "the qwen35 pack is refused as NoDialect naming qwen35, not UnsupportedPre: {err:?}"
    );
    let err = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok_no_merges")), settings())
        .err()
        .expect("a pack without merges.txt is refused");
    assert!(
        err.to_string().contains("merges.txt"),
        "the message names the file: {err}"
    );
}

/// c. A tag that is not one control token - `<think>` here is an ordinary
/// type-1 token, so it encodes to several ids - is refused (the marks check,
/// `serve/service.py 136-147`).
#[test]
fn a_tag_that_is_not_one_control_token_is_refused() {
    let err = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok_two_ids")), settings())
        .err()
        .expect("a tag that is not one control token is refused");
    assert!(err.to_string().contains("<think>"), "the message names the tag: {err}");
}

/// IR-6: through `shaper_sinks(Arc::new(kit))` the request's own thinking
/// switch routes the reply: thinking off (effort `None`) keeps `<think>`-led
/// text in the content with nothing in the reasoning; thinking on puts it in
/// the reasoning (`ReasoningSpec.thinking`, the sink's IR-6 switch).
#[test]
fn ir6_the_kit_sink_routes_thinking_by_the_request_switch() {
    let kit = Arc::new(
        flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok")), settings())
            .expect("the kit builds"),
    );
    let maker = shaper_sinks(Arc::clone(&kit));
    let facts = SinkFacts {
        max_context: 0,
        prompt_len: 4,
        prompt_ids: None,
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    };
    let think = ShapeEncode::encode(kit.tok, "<think>", true);
    assert_eq!(think, vec![258], "the tag is its one control id");
    let text = ShapeEncode::encode(kit.tok, "hi", false);
    assert_eq!(text, vec![104, 105], "the text is its bytes");

    let mut off = GenRequest::text("hi".to_string(), 64);
    off.reasoning = ReasoningSpec {
        thinking: false,
        budget_tokens: None,
        raw: false,
        ..ReasoningSpec::default()
    };
    let mut sink = maker(&off, &facts);
    let mut content = String::new();
    let mut reasoning = String::new();
    for id in think.iter().chain(text.iter()) {
        let delta = sink.push(*id, None);
        content.push_str(&delta.content);
        reasoning.push_str(&delta.reasoning);
    }
    assert!(
        content.contains("hi"),
        "IR-6: thinking off keeps the text in the content"
    );
    assert!(reasoning.is_empty(), "IR-6: thinking off opens no reasoning");

    let on = GenRequest {
        reasoning: ReasoningSpec {
            thinking: true,
            ..ReasoningSpec::default()
        },
        ..GenRequest::text("hi".to_string(), 64)
    };
    let mut sink = maker(&on, &facts);
    let mut content = String::new();
    let mut reasoning = String::new();
    for id in think.iter().chain(text.iter()) {
        let delta = sink.push(*id, None);
        content.push_str(&delta.content);
        reasoning.push_str(&delta.reasoning);
    }
    assert!(
        reasoning.contains("hi"),
        "IR-6: thinking on puts the text in the reasoning"
    );
    assert!(content.is_empty(), "IR-6: nothing reaches the answer while thinking");
}

/// e. The service's default budget of 0 is no default: `Some(0)` becomes
/// `None` (`reasoning_budget_tokens = 0  # (0: none)`, `serve/service.py 274`
/// - `reasoning_budget` reads a 0 as none, S345-373).
#[test]
fn a_zero_default_reasoning_budget_is_no_budget() {
    let zero = KitSettings {
        reasoning_budget_tokens: Some(0),
        ..settings()
    };
    let m = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok")), zero)
        .expect("the kit builds");
    assert_eq!(m.reasoning_budget_tokens, None, "0 is none (service.py 274)");
    let real = KitSettings {
        reasoning_budget_tokens: Some(8),
        ..settings()
    };
    let m = flowtilla_families::qwen4::engines::basalt::shape_model(&files(&dir("lc5b_tok")), real)
        .expect("the kit builds");
    assert_eq!(m.reasoning_budget_tokens, Some(8), "a real default is copied");
}

/// PK2: the plain Qwen kit (`flowtilla_families::qwen::engines::basalt::shape_model`) over the same tiny pack -
/// the dialect `dialect_for` picks for a Qwen pack: the `OutputParser` of
/// `Qwen.parser` (`basalt @ 0db0a4faa, serve/models/qwen.py 27-28`), the
/// `(IM_END, "<|endoftext|>")` stop texts encoded `parse_special=True`
/// (`serve/models/qwen.py 12`, `serve/util/text.py 7`,
/// `serve/service.py 156-161`), NO marks (the Qwen dialect sets no
/// `marked_controls`; the base class's empty tuple,
/// `serve/models/__init__.py 35`, makes `Service.marks` empty,
/// `serve/service.py 136-147`), and the Qwen close texts
/// (`DialectTexts::of`, `serve/models/qwen.py::Qwen` (13-14)). The pre check is
/// the dialect's call now (`PK2`): a qwen4 `pre` builds here too.
#[test]
fn the_qwen_kit_carries_the_qwen_stop_texts_and_no_marks() {
    let m = flowtilla_families::qwen::engines::basalt::shape_model(&files(&dir("lc5b_tok")), settings())
        .expect("the Qwen kit builds");
    assert_eq!(
        m.dialect.stop_ids, STOP_IDS,
        "the Qwen stop ids, qwen.py 12 + service.py 156-161"
    );
    assert!(m.marks.is_empty(), "the Qwen dialect marks nothing (__init__.py 35)");
    let want: fn(bool, Option<&serde_json::Value>, bool) -> OutputParser = OutputParser::new;
    assert!(
        std::ptr::fn_addr_eq(m.parser, want),
        "the parser is OutputParser::new (qwen.py 27-28)"
    );
    assert_eq!(
        m.dialect.texts,
        flowtilla_engine::shaping::DialectTexts::of(&flowtilla_families::qwen::SPEC),
        "the Qwen close texts (qwen.py 13-14)"
    );
    assert!(m.caps.soft_stops, "soft_stops on");
    assert!(!m.caps.has_grammar, "has_grammar false");
}

/// `PK3b`: the DeepSeek-V4.1 kit (`flowtilla_families::deepseek41::engines::basalt::shape_model`) over
/// the same tiny sections with the DeepSeek `pre` (`tokenizer.json` naming
/// `"joyai-llm"`, the pre the real DeepSeek pack carries): the stop ids are
/// the dialect's one stop text (`stop_texts = (EOS,)`,
/// `serve/models/deepseek41.py 256`; MF2's `STOP_TEXTS`) encoded
/// `parse_special=True` (`serve/service.py 156-161`) - the tiny vocab's byte
/// alphabet at ids 0..255 makes that encoding the text's UTF-8 bytes - the
/// dialect carries MF2's `FORCED_CALL_ENDS_REPLY` (deepseek41.py 258) and
/// `NOTHINK_LEAD` (259, `CALLS_GAP`), no reasoning ban (the base class,
/// `serve/models/__init__.py 24`), NO marks (the base class's empty
/// `marked_controls`, `__init__.py 35`), the parser is `DeepseekParser::new`
/// (`deepseek41.py 264-265`) and the close texts are DeepSeek's
/// (`DialectTexts::of`, `deepseek41.py 257`). The pre check is the
/// dialect's call (`PK3a`: the arch decides): a `qwen4` `pre` would build
/// here too, as it does in the Qwen kit.
#[test]
fn the_deepseek41_kit_carries_the_deepseek_dialect() {
    let mut sections = files(&dir("lc5b_tok"));
    sections.insert(
        "tokenizer.json".to_string(),
        serde_json::to_vec(&serde_json::json!({"pre": "joyai-llm"})).expect("the tokenizer.json is JSON"),
    );
    let m = flowtilla_families::deepseek41::engines::basalt::shape_model(&sections, settings())
        .expect("the tiny deepseek41 pack builds a kit");
    let eos = flowtilla_families::deepseek41::dialect::STOP_TEXTS[0];
    let want: Vec<u32> = eos.bytes().map(u32::from).collect();
    assert_eq!(
        m.dialect.stop_ids, want,
        "the stop ids are STOP_TEXTS' encoding (deepseek41.py 256 + service.py 156-161)"
    );
    assert!(
        m.dialect.forced_call_ends_reply,
        "forced_call_ends_reply (deepseek41.py 258)"
    );
    assert_eq!(
        m.dialect.no_think_lead, "\n\n",
        "nothink_lead is CALLS_GAP (deepseek41.py 259, 49)"
    );
    assert!(m.dialect.reasoning_ban.is_empty(), "no reasoning ban (__init__.py 24)");
    assert!(
        m.marks.is_empty(),
        "the DeepSeek41 dialect marks nothing (__init__.py 35)"
    );
    let want: fn(bool, Option<&serde_json::Value>, bool) -> flowtilla_families::deepseek41::dialect::DeepseekParser =
        flowtilla_families::deepseek41::dialect::DeepseekParser::new;
    assert!(
        std::ptr::fn_addr_eq(m.parser, want),
        "the parser is DeepseekParser::new (deepseek41.py 264-265)"
    );
    assert_eq!(
        m.dialect.texts,
        flowtilla_engine::shaping::DialectTexts::of(&flowtilla_families::deepseek41::SPEC),
        "the DeepSeek close texts (deepseek41.py 257)"
    );
    assert!(m.caps.soft_stops, "soft_stops on");
    assert!(!m.caps.has_grammar, "has_grammar false");
    assert_eq!(m.thinking_loop_tokens, 64, "the setting copied (service.py 277)");
    assert_eq!(m.answer_room, AnswerRoom::Auto, "the setting copied (service.py 275)");
    assert_eq!(m.reasoning_budget_tokens, None, "no default budget (service.py 274)");
}

/// `P4`: the Gemma 4 kit (`flowtilla_families::gemma4::engines::basalt::shape_model`) over the same
/// tiny sections: the stop ids are the dialect's three stop texts
/// (`stop_texts = (END_TURN, EOS, RESPONSE)`,
/// `serve/models/gemma4.py::Gemma4.stop_texts` (390); `flowtilla_families::gemma4::dialect::STOP_TEXTS`) encoded
/// `parse_special=True` (`serve/service.py 156-161`) - the tiny vocab's byte
/// alphabet at ids 0..255 makes that encoding the texts' UTF-8 bytes - the
/// dialect carries the base class's `FORCED_CALL_ENDS_REPLY` (false,
/// `serve/models/__init__.py 25`) and `NOTHINK_LEAD` ("" , `__init__.py 26`),
/// no reasoning ban (the base class, `__init__.py 24`), NO marks (the base
/// class's empty `marked_controls`, `__init__.py 35`), the parser is
/// `Gemma4Parser::new` (`gemma4.py 419-420`) and the close texts are Gemma's
/// (`DialectTexts::of`, `gemma4.py 391-392`: the close `<channel|>` and
/// zero call newlines). The pre check is the dialect's call (P4: the arch
/// decides): a `qwen4` `pre` builds here too, as it does in the Qwen kit.
#[test]
fn the_gemma4_kit_carries_the_gemma_dialect() {
    let m = flowtilla_families::gemma4::engines::basalt::shape_model(&files(&dir("lc5b_tok")), settings())
        .expect("the tiny gemma4 pack builds a kit");
    let want: Vec<u32> = flowtilla_families::gemma4::dialect::STOP_TEXTS
        .iter()
        .flat_map(|text| text.bytes().map(u32::from))
        .collect();
    assert_eq!(
        m.dialect.stop_ids, want,
        "the stop ids are STOP_TEXTS' encoding (gemma4.py 390 + service.py 156-161)"
    );
    assert!(
        !m.dialect.forced_call_ends_reply,
        "forced_call_ends_reply false (__init__.py 25)"
    );
    assert!(
        m.dialect.no_think_lead.is_empty(),
        "nothink_lead empty (__init__.py 26)"
    );
    assert!(m.dialect.reasoning_ban.is_empty(), "no reasoning ban (__init__.py 24)");
    assert!(m.marks.is_empty(), "the Gemma4 dialect marks nothing (__init__.py 35)");
    let want: fn(bool, Option<&serde_json::Value>, bool) -> flowtilla_families::gemma4::dialect::Gemma4Parser =
        flowtilla_families::gemma4::dialect::Gemma4Parser::new;
    assert!(
        std::ptr::fn_addr_eq(m.parser, want),
        "the parser is Gemma4Parser::new (gemma4.py 419-420)"
    );
    assert_eq!(
        m.dialect.texts,
        flowtilla_engine::shaping::DialectTexts::of(&flowtilla_families::gemma4::SPEC),
        "the Gemma close texts (gemma4.py 391-392)"
    );
    assert!(m.caps.soft_stops, "soft_stops on");
    assert!(!m.caps.has_grammar, "has_grammar false");
    assert_eq!(m.thinking_loop_tokens, 64, "the setting copied (service.py 277)");
    assert_eq!(m.answer_room, AnswerRoom::Auto, "the setting copied (service.py 275)");
    assert_eq!(m.reasoning_budget_tokens, None, "no default budget (service.py 274)");
}

/// The tiny sections (`tests/data/lc5b_tok/`) with the `museglimmer` pre
/// (`tokenizer.json` naming it, `tools/tokenizer.py:58-66`) and the two Glimmer
/// stop texts as type-3 controls at ids 262 and 263 - exactly as the real pack
/// carries them, the pattern `basalt_s_binary.rs`'s `write_deepseek_pack` uses
/// for the DeepSeek `EOS`. Without them the stop texts would encode byte-wise
/// through the byte alphabet, and those single bytes would stop any reply
/// carrying one of their characters.
fn glimmer_sections() -> BTreeMap<String, Vec<u8>> {
    const EOT_ID: usize = 262;
    const END_ID: usize = 263;
    let mut sections = files(&dir("lc5b_tok"));
    sections.insert(
        "tokenizer.json".to_string(),
        serde_json::to_vec(&serde_json::json!({"pre": "museglimmer"})).expect("the tokenizer.json is JSON"),
    );
    let mut vocab: serde_json::Value =
        serde_json::from_slice(&sections["vocab.json"]).expect("the tiny vocab.json is JSON");
    let vocab_map = vocab.as_object_mut().expect("the vocab is a JSON object");
    vocab_map.insert(
        flowtilla_families::museglimmer::dialect::EOT.to_string(),
        serde_json::json!(EOT_ID),
    );
    vocab_map.insert(
        flowtilla_families::museglimmer::dialect::END_TEXT.to_string(),
        serde_json::json!(END_ID),
    );
    sections.insert(
        "vocab.json".to_string(),
        serde_json::to_vec(&vocab).expect("the vocab is JSON"),
    );
    let mut types: Vec<i64> =
        serde_json::from_slice(&sections["token_type.json"]).expect("the tiny token_type.json is JSON");
    assert_eq!(types.len(), EOT_ID, "the tiny vocab ends where the two controls start");
    types.push(3);
    types.push(3);
    sections.insert(
        "token_type.json".to_string(),
        serde_json::to_vec(&types).expect("the types are JSON"),
    );
    sections
}

/// The Muse Glimmer kit (`flowtilla_families::museglimmer::engines::basalt::shape_model`) over the tiny
/// sections with the `museglimmer` pre: the stop ids are the dialect's two stop
/// texts (`stop_texts = (EOT, END_TEXT)`, basalt @ v0.10.0
/// `serve/models/museglimmer.py` 239) as their one control ids EACH and IN THAT
/// ORDER (`serve/service.py` 156-161), no marks (the base class's empty
/// `marked_controls`, `serve/models/__init__.py` 35), the parser is
/// `GlimmerParser::new`, no reasoning ban and no `nothink_lead` (the base
/// class, `serve/models/__init__.py::Dialect`) and the close texts are the
/// Glimmer ones, with Rust-only `call_closes_message` set for the forced call.
#[test]
fn the_museglimmer_kit_carries_the_glimmer_dialect() {
    let m = flowtilla_families::museglimmer::engines::basalt::shape_model(&glimmer_sections(), settings())
        .expect("the tiny museglimmer pack builds a kit");
    assert_eq!(
        m.dialect.stop_ids,
        vec![262, 263],
        "the stop ids are EOT then END_TEXT, their control ids (museglimmer.py 239 + service.py 156-161)"
    );
    assert!(
        m.marks.is_empty(),
        "the MuseGlimmer dialect marks nothing (__init__.py 35)"
    );
    assert!(m.dialect.reasoning_ban.is_empty(), "no reasoning ban (__init__.py 24)");
    assert!(
        !m.dialect.forced_call_ends_reply,
        "forced_call_ends_reply is the base class's false"
    );
    assert!(
        m.dialect.no_think_lead.is_empty(),
        "nothink_lead is the base class's empty (__init__.py 26)"
    );
    let want: fn(bool, Option<&serde_json::Value>, bool) -> flowtilla_families::museglimmer::dialect::GlimmerParser =
        flowtilla_families::museglimmer::dialect::GlimmerParser::new;
    assert!(
        std::ptr::fn_addr_eq(m.parser, want),
        "the parser is GlimmerParser::new (museglimmer.py 237-243)"
    );
    let mut want_texts = flowtilla_engine::shaping::DialectTexts::of(&flowtilla_families::museglimmer::SPEC);
    want_texts.call_closes_message = true;
    assert_eq!(
        m.dialect.texts, want_texts,
        "the Glimmer close texts (`serve/models/museglimmer.py::MuseGlimmer`), plus the Rust-only message close"
    );
    assert!(m.caps.soft_stops, "soft_stops on");
    assert!(!m.caps.has_grammar, "has_grammar false");
    assert_eq!(m.thinking_loop_tokens, 64, "the setting copied (service.py 277)");
    assert_eq!(m.answer_room, AnswerRoom::Auto, "the setting copied (service.py 275)");
    assert_eq!(m.reasoning_budget_tokens, None, "no default budget (service.py 274)");
}

/// A pack whose vocabulary cannot spell a stop text at all - no control token
/// for it and no byte alphabet to fall back on - is refused, with the VERY
/// error the DeepSeek kit gives over the same sections: both kits read the
/// sections the same way (`tokenizer_of` then `stop_ids_of`,
/// `serve/service.py` 156-161) and map the tokenizer's `KeyError`
/// (`tools/tokenizer.py` 274-279) to `KitError::Tokenizer` unchanged.
///
/// With the tiny byte-alphabet vocabulary a missing stop text is NOT a refusal:
/// it encodes byte-wise (ids 60, 124, 101...), the answer the DeepSeek kit
/// gives for its own missing `EOS` and the one `basalt_s_binary.rs`'s
/// `write_deepseek_pack` doc names - this port carries that, and the refusal
/// above is what a vocabulary with no spelling at all gives.
#[test]
fn a_stop_text_with_no_token_at_all_is_refused_as_the_deepseek_kit_refuses_it() {
    let mut sections = BTreeMap::new();
    sections.insert("vocab.json".to_string(), br#"{"a": 0, "b": 1}"#.to_vec());
    sections.insert("merges.txt".to_string(), b"a b".to_vec());
    sections.insert("token_type.json".to_string(), br"[1, 1]".to_vec());
    sections.insert(
        "tokenizer.json".to_string(),
        serde_json::to_vec(&serde_json::json!({"pre": "museglimmer"})).expect("the tokenizer.json is JSON"),
    );
    let glimmer = flowtilla_families::museglimmer::engines::basalt::shape_model(&sections, settings())
        .err()
        .expect("a vocabulary that cannot spell the stop text is refused");
    let deepseek = flowtilla_families::deepseek41::engines::basalt::shape_model(&sections, settings())
        .err()
        .expect("the DeepSeek kit refuses the same sections");
    assert!(
        matches!(&glimmer, KitError::Tokenizer(_)),
        "the refusal is the tokenizer's own: {glimmer:?}"
    );
    assert_eq!(
        glimmer.to_string(),
        deepseek.to_string(),
        "the DeepSeek kit gives the very same refusal over the same sections"
    );
    assert!(
        glimmer.to_string().contains("outside the vocabulary"),
        "the refusal names what the vocabulary cannot hold: {glimmer}"
    );
}
