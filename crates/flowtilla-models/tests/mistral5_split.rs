#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for the `mistral5` and `tekken` pre-tokenizers of
//! `flowtilla_models::bpe`.
//!
//! Both pres are BASALT's one `MISTRAL5_PATTERNS` regex
//! (`tools/tokenizer.py::MISTRAL5_PATTERNS`, Tekken v15) served with
//! `ignore_merges` on (both names are in `tools/tokenizer.py::IGNORE_MERGES`).
//! Three tests, every expected value read only from
//! `tests/data/mistral5/split_corpus.json`:
//!
//! * `mistral5_pattern_matches_python_split`: `MISTRAL5_PATTERN` equals the
//!   pattern the reference recorded, and `fancy_regex` `find_iter` over each
//!   corpus text cuts exactly the recorded pieces - and tiles the text with
//!   them, the way `tests/qwen_tokenizer.rs` holds that of `QWEN35_PATTERN`.
//! * `mistral5_and_tekken_split_match_python`: `Bpe::from_parts` under both
//!   `"mistral5"` and `"tekken"` splits every corpus text into the recorded
//!   pieces (the one-pattern `findall` path of `Bpe::split`).
//! * `mistral5_tekken_encode_cases_match_python`: every `encode_cases` row
//!   on the tiny vocabulary - `mistral5` and `tekken` with `ignore_merges`
//!   on against `qwen35` with it off - encodes to the recorded ids.

#[path = "support/split.rs"]
mod split;

use flowtilla_models::bpe::MISTRAL5_PATTERN;

const SPLIT_CORPUS: &str = "tests/data/mistral5/split_corpus.json";

#[test]
fn mistral5_pattern_matches_python_split() {
    split::assert_pattern_tiles(MISTRAL5_PATTERN, "MISTRAL5_PATTERN", SPLIT_CORPUS);
}

#[test]
fn mistral5_and_tekken_split_match_python() {
    split::assert_pres_split(&["mistral5", "tekken"], SPLIT_CORPUS);
}

#[test]
fn mistral5_tekken_encode_cases_match_python() {
    split::assert_encode_cases(SPLIT_CORPUS);
}
