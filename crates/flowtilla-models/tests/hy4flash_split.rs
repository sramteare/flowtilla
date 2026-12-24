#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for the `hy_v4` pre-tokenizer of
//! `flowtilla_models::bpe`.
//!
//! `hy_v4` shares BASALT's three `JOYAI_PATTERNS` regexes and has
//! `ignore_merges` off (`tools/tokenizer.py:55,91-97`). Every expected value
//! is read only from `tests/data/hy4flash/split_corpus.json`, generated with:
//!
//! ```text
//! $BASALT_REF/.venv/bin/python -I tools/hy4flash_split_fixtures.py
//! ```
//!
//! Three tests pin the table's patterns and merge setting, the sequential
//! split against both `hy_v4` and `joyai-llm`, and the tiny-vocabulary ids.

#[path = "support/split.rs"]
mod split;

use flowtilla_models::bpe::PRE_TOKENIZERS;

const _: fn(&str, &str, &str) = split::assert_pattern_tiles; // used by the one-pattern split tests

const CORPUS: &str = "tests/data/hy4flash/split_corpus.json";

#[test]
fn hy_v4_patterns_match_python() {
    let corpus = split::read_json(CORPUS);
    let recorded = corpus["patterns"]
        .as_array()
        .expect("split_corpus.json names no patterns");
    let recorded: Vec<&str> = recorded
        .iter()
        .map(|pattern| pattern.as_str().expect("pattern is not a string"))
        .collect();
    let hy_v4 = PRE_TOKENIZERS
        .iter()
        .find(|entry| entry.name == "hy_v4")
        .expect("PRE_TOKENIZERS has no hy_v4 entry");
    let joyai = PRE_TOKENIZERS
        .iter()
        .find(|entry| entry.name == "joyai-llm")
        .expect("PRE_TOKENIZERS has no joyai-llm entry");
    assert_eq!(hy_v4.patterns, recorded.as_slice());
    assert!(!hy_v4.ignore_merges);
    assert_eq!(hy_v4.patterns, joyai.patterns);
}

#[test]
fn hy_v4_split_matches_python() {
    split::assert_pres_split(&["hy_v4", "joyai-llm"], CORPUS);
}

#[test]
fn hy_v4_encode_cases_match_python() {
    split::assert_encode_cases(CORPUS);
}
