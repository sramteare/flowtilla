#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for the `glm4` and `glm5` pre-tokenizers of
//! `flowtilla_models::bpe`.
//!
//! Both pres are BASALT's one `GLM4_PATTERNS` regex
//! (`tools/tokenizer.py::GLM4_PATTERNS`, `ChatGLM` 4) served with
//! `ignore_merges` on (both names are in `tools/tokenizer.py::IGNORE_MERGES`).
//! Three tests, every expected value read only from
//! `tests/data/glm/split_corpus.json`:
//!
//! * `glm4_pattern_matches_python_split`: `GLM4_PATTERN` equals the pattern
//!   the reference recorded, and `fancy_regex` `find_iter` over each corpus
//!   text cuts exactly the recorded pieces - and tiles the text with them.
//! * `glm4_and_glm5_split_match_python`: `Bpe::from_parts` under both
//!   `"glm4"` and `"glm5"` splits every corpus text into the recorded pieces
//!   (the one-pattern `findall` path of `Bpe::split`).
//! * `glm_encode_cases_match_python`: every `encode_cases` row on the tiny
//!   vocabulary - `glm4` and `glm5` with `ignore_merges` on against `qwen35`
//!   with it off - encodes to the recorded ids.

#[path = "support/split.rs"]
mod split;

use flowtilla_models::bpe::GLM4_PATTERN;

const SPLIT_CORPUS: &str = "tests/data/glm/split_corpus.json";

#[test]
fn glm4_pattern_matches_python_split() {
    split::assert_pattern_tiles(GLM4_PATTERN, "GLM4_PATTERN", SPLIT_CORPUS);
}

#[test]
fn glm4_and_glm5_split_match_python() {
    split::assert_pres_split(&["glm4", "glm5"], SPLIT_CORPUS);
}

#[test]
fn glm_encode_cases_match_python() {
    split::assert_encode_cases(SPLIT_CORPUS);
}
