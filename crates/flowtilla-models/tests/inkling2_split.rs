#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for the `inkling2` and `museglimmer` pre-tokenizers of
//! `flowtilla_models::bpe`.
//!
//! Both pres are BASALT's one `INKLING2_PATTERNS` regex
//! (`tools/tokenizer.py::INKLING2_PATTERNS`, the o200k split) served with
//! `ignore_merges` on (both names are in `tools/tokenizer.py::IGNORE_MERGES`).
//! Three tests, every expected value read only from
//! `tests/data/inkling2/split_corpus.json`:
//!
//! * `inkling2_pattern_matches_python_split`: `MUSEGLIMMER_PATTERN` equals the pattern
//!   the reference recorded, and `fancy_regex` `find_iter` over each corpus
//!   text cuts exactly the recorded pieces - and tiles the text with them.
//! * `inkling2_and_museglimmer_split_match_python`: `Bpe::from_parts` under both
//!   `"inkling2"` and `"museglimmer"` splits every corpus text into the recorded pieces
//!   (the one-pattern `findall` path of `Bpe::split`).
//! * `inkling2_encode_cases_match_python`: every `encode_cases` row on the tiny
//!   vocabulary - `inkling2` and `museglimmer` with `ignore_merges` on against `qwen35`
//!   with it off - encodes to the recorded ids.

#[path = "support/split.rs"]
mod split;

use flowtilla_models::bpe::MUSEGLIMMER_PATTERN;

const SPLIT_CORPUS: &str = "tests/data/inkling2/split_corpus.json";

#[test]
fn inkling2_pattern_matches_python_split() {
    split::assert_pattern_tiles(MUSEGLIMMER_PATTERN, "MUSEGLIMMER_PATTERN", SPLIT_CORPUS);
}

#[test]
fn inkling2_and_museglimmer_split_match_python() {
    split::assert_pres_split(&["inkling2", "museglimmer"], SPLIT_CORPUS);
}

#[test]
fn inkling2_encode_cases_match_python() {
    split::assert_encode_cases(SPLIT_CORPUS);
}
