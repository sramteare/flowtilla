#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for `Bpe::special_literals` and `literals::control_literals`
//! against the BASALT Python reference (basalt @ 0db0a4faa).
//!
//! Python `tools/tokenizer.py` 142-146 fills `special_tokens` (a dict) in id
//! order from the types 3 and 4 entries, a repeated literal keeping its FIRST
//! place; `serve/util/text.py` 43-49 `control_literals` then keeps the
//! non-empty specials whose encoding differs between `parse_special` off and
//! on. The tiny vocabulary copies the `tiny_parts` helper of
//! `tests/qwen4_tokenizer.rs` (the 256 byte-alphabet chars at ids 0..255 and
//! its `PRE`), so the literals land at ids 256+ - the helper's byte alphabet
//! takes ids 0..255, which is all it allows.

use flowtilla_models::bpe::Bpe;
use flowtilla_models::literals::control_literals;
use serde_json::Value;

/// The pre-tokenizer of `tests/qwen4_tokenizer.rs`: every synthetic
/// `from_parts` call passes it.
const PRE: &str = "qwen4";

fn mapped_alphabet() -> Vec<String> {
    flowtilla_models::bpe::bytes_to_unicode()
        .iter()
        .map(ToString::to_string)
        .collect()
}

/// A tiny vocabulary worked out by hand: the 256 byte-alphabet chars at ids
/// 0..255 (id = byte), then the type-3 literal `<|ctl|>` 256, the type-4
/// literal `<lit>` 257, the second type-3 literal `<|ctl2|>` 258 and the
/// empty type-4 literal 259. The single merge line keeps `Bpe::from_parts`
/// happy (an empty merges file is a bad line there); no rank is exercised by
/// these literals.
fn tiny_parts() -> (String, String, String) {
    let mut tokens = mapped_alphabet();
    for extra in ["<|ctl|>", "<lit>", "<|ctl2|>", ""] {
        tokens.push(extra.to_string());
    }
    let mut vocab = serde_json::Map::new();
    for (id, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), Value::from(id));
    }
    let mut types = vec![1i64; tokens.len()];
    types[256] = 3;
    types[257] = 4;
    types[258] = 3;
    types[259] = 4;
    (
        serde_json::to_string(&vocab).unwrap(),
        "a b".to_string(),
        serde_json::to_string(&types).unwrap(),
    )
}

#[test]
fn special_literals_lists_the_specials_in_id_order() {
    let (vocab, merges, types) = tiny_parts();
    let bpe = Bpe::from_parts(&vocab, &merges, &types, PRE).unwrap();
    // Branch (d)'s input: the Python dict's first-insertion order is the id
    // order of the type 3/4 entries - here the two type-3 literals (ids 256
    // and 258) bracket the two type-4 literals (257 and 259), and the empty
    // literal 259 is kept in the list (Python's dict holds it too).
    let want: Vec<String> = ["<|ctl|>", "<lit>", "<|ctl2|>", ""].map(String::from).to_vec();
    assert_eq!(bpe.special_literals(), want.as_slice());
}

#[test]
fn control_literals_keeps_the_type3_literals_in_id_order() {
    let (vocab, merges, types) = tiny_parts();
    let bpe = Bpe::from_parts(&vocab, &merges, &types, PRE).unwrap();
    // Branch (a): the empty literal 259 is skipped. Branch (b): the type-4
    // `<lit>` 257 encodes the same both ways and is dropped. Branch (c): the
    // type-3 literals differ and are kept. Branch (d): in `special_tokens`
    // (id) order.
    let want: Vec<String> = ["<|ctl|>", "<|ctl2|>"].map(String::from).to_vec();
    assert_eq!(control_literals(&bpe), want);
}

#[test]
fn type4_agrees_and_type3_differs_across_parse_special() {
    let (vocab, merges, types) = tiny_parts();
    let bpe = Bpe::from_parts(&vocab, &merges, &types, PRE).unwrap();
    // Branch (b): a type-4 literal always matches, so both encodings agree
    // and `control_literals` drops it.
    assert_eq!(
        bpe.encode("<lit>", false, &[], &[]).unwrap(),
        bpe.encode("<lit>", true, &[], &[]).unwrap()
    );
    // Branch (c): a type-3 literal matches only with `parse_special`, so the
    // two encodings differ and `control_literals` keeps it.
    assert_ne!(
        bpe.encode("<|ctl|>", false, &[], &[]).unwrap(),
        bpe.encode("<|ctl|>", true, &[], &[]).unwrap()
    );
}
