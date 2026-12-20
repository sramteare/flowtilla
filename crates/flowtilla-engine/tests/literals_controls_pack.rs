#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Pack-gated parity test for `literals::control_literals` and
//! `dialect_base::literal_tags` against the Python-made corpus
//! `tests/data/literals/literals_corpus.json` (basalt @ 0db0a4faa): the real
//! Qwen3.8 pack's four `tokenizer/` sections feed `Bpe::from_parts`, and the
//! control literals must equal the corpus's `qwen38_controls` in order, with
//! `literal_tags` over them equal to the corpus's `qwen38` tag set (each
//! entry `[tag, one-char mark]`). Skips with a note when
//! `FLOWTILLA_QWEN38_PACK` is unset.

use flowtilla_engine::basalt::pack::Pack;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::dialect_base::literal_tags;
use flowtilla_models::literals::control_literals;
use serde_json::Value;
use std::path::PathBuf;

#[test]
fn qwen38_pack_controls_and_tags_match_the_corpus() {
    let Some(path) = std::env::var_os("FLOWTILLA_QWEN38_PACK").map(PathBuf::from) else {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    };
    let pack = Pack::open(&path).unwrap();
    let section = |name: &str| {
        String::from_utf8(pack.read(name).unwrap()).unwrap_or_else(|e| panic!("section {name} is not UTF-8: {e}"))
    };
    let vocab = section("tokenizer/vocab.json");
    let merges = section("tokenizer/merges.txt");
    let types = section("tokenizer/token_type.json");
    let tokenizer_json = section("tokenizer/tokenizer.json");
    let pre = serde_json::from_str::<Value>(&tokenizer_json)
        .unwrap()
        .get("pre")
        .and_then(Value::as_str)
        .unwrap_or("qwen35")
        .to_string();
    let bpe = match Bpe::from_parts(&vocab, &merges, &types, &pre) {
        Ok(bpe) => bpe,
        Err(e) => {
            println!("from_parts refused pre {pre:?}: {e:?}");
            panic!("Bpe::from_parts refused the pack's tokenizer sections");
        }
    };
    let corpus_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/literals/literals_corpus.json"
    );
    let corpus: Value = serde_json::from_str(&std::fs::read_to_string(corpus_path).unwrap()).unwrap();
    let want_controls: Vec<String> = corpus["tag_sets"]["qwen38_controls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let got = control_literals(&bpe);
    assert_eq!(got, want_controls, "control_literals of the qwen38 pack");
    let refs: Vec<&str> = got.iter().map(String::as_str).collect();
    let want_tags: Vec<(String, char)> = corpus["tag_sets"]["qwen38"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| {
            let pair = entry.as_array().unwrap();
            (
                pair[0].as_str().unwrap().to_string(),
                pair[1].as_str().unwrap().chars().next().unwrap(),
            )
        })
        .collect();
    assert_eq!(literal_tags(&refs), want_tags, "literal_tags of the controls");
}
