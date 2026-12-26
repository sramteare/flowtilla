//! A Gemma 4-shaped pack (the synthetic `SentencePiece` vocabulary of
//! `tools/spm_tokenizer_fixtures.py`: `<0xNN>` byte-fallback tokens, control
//! literals, pre "gemma4") builds through `kit::tokenizer_of` and the Gemma 4
//! kit, which refused the gemma4 pre before the `SentencePiece` path was
//! ported. No Gemma 4 pack exists here, so this is the kit-level check; the
//! real-vocabulary tokenizer corpus is still a gap (`tests/corpus_coverage.rs`).

use std::collections::BTreeMap;

use flowtilla_engine::family::KitSettings;
use flowtilla_engine::shaping::AnswerRoom;
use flowtilla_families::gemma4::engines::basalt::shape_model;
use flowtilla_families::kit::tokenizer_of;
use serde_json::Value;

const CORPUS: &str = include_str!("../../flowtilla-models/tests/data/gemma4/spm_corpus.json");

fn corpus() -> Value {
    serde_json::from_str(CORPUS).unwrap_or_else(|err| panic!("parsing corpus: {err}"))
}

fn pack_sections(corpus: &Value) -> BTreeMap<String, Vec<u8>> {
    let sections = corpus["vocabularies"]["pack"]["sections"]
        .as_object()
        .unwrap_or_else(|| panic!("missing pack sections"));
    let mut packed = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        let text = sections[name]
            .as_str()
            .unwrap_or_else(|| panic!("missing {name} section"));
        packed.insert(name.to_string(), text.as_bytes().to_vec());
    }
    packed
}

fn settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

#[test]
fn gemma4_spm_pack_builds_through_the_kit() {
    let corpus = corpus();
    let sections = pack_sections(&corpus);
    let (_, pre) = match tokenizer_of(&sections) {
        Ok(value) => value,
        Err(err) => panic!("tokenizer_of failed: {err}"),
    };
    assert_eq!(pre, "gemma4");

    let kit = match shape_model(&sections, settings()) {
        Ok(value) => value,
        Err(err) => panic!("shape_model failed: {err}"),
    };
    let expected: Vec<u32> = serde_json::from_value(corpus["kit"]["stop_ids"].clone())
        .unwrap_or_else(|err| panic!("decoding stop_ids: {err}"));
    assert_eq!(kit.dialect.stop_ids, expected);
}

#[test]
fn gemma4_spm_kit_tokenizer_encodes_like_python() {
    let corpus = corpus();
    let sections = pack_sections(&corpus);
    let kit = match shape_model(&sections, settings()) {
        Ok(value) => value,
        Err(err) => panic!("shape_model failed: {err}"),
    };
    let cases = corpus["encode_cases"]
        .as_array()
        .unwrap_or_else(|| panic!("missing encode_cases"));
    let mut count = 0;
    for case in cases {
        if case["vocab"].as_str() != Some("pack") || !case["error"].is_null() {
            continue;
        }
        let text = case["text"]
            .as_str()
            .unwrap_or_else(|| panic!("missing encode case text"));
        let parse_special = case["parse_special"]
            .as_bool()
            .unwrap_or_else(|| panic!("missing parse_special for text {text:?}"));
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone())
            .unwrap_or_else(|err| panic!("decoding ids for text {text:?}: {err}"));
        let actual = match kit.tok.encode(text, parse_special, &[], &[]) {
            Ok(ids) => ids,
            Err(err) => panic!("encoding text {text:?} with parse_special {parse_special}: {err}"),
        };
        assert_eq!(
            actual, expected,
            "encode mismatch for text {text:?} with parse_special {parse_special}"
        );
        count += 1;
    }
    assert_eq!(count, 37);
}
