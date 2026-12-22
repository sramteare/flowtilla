#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::bpe::Bpe;
use serde_json::Value;

pub fn read_json(path: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

pub fn pieces_of(case: &Value) -> Vec<&str> {
    let text = case["text"].as_str().expect("case has no text");
    case["pieces"]
        .as_array()
        .unwrap_or_else(|| panic!("case {text:?} has no pieces"))
        .iter()
        .map(|p| {
            p.as_str()
                .unwrap_or_else(|| panic!("case {text:?} has a non-string piece"))
        })
        .collect()
}

/// The tiny vocabulary the corpus's `encode_cases` were recorded on: the
/// 256 byte-alphabet chars at ids 0..255 (id = byte), then `"123"` 256,
/// `"ab"` 257, `"bc"` 258 and `"abcd"` 259, the one merge `b c` rank 0 and
/// token types all 1.
pub fn tiny_parts() -> (String, String, String) {
    let mut tokens: Vec<String> = flowtilla_models::bpe::bytes_to_unicode()
        .iter()
        .map(ToString::to_string)
        .collect();
    for extra in ["123", "ab", "bc", "abcd"] {
        tokens.push(extra.to_string());
    }
    let mut vocab = serde_json::Map::new();
    for (id, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), Value::from(id));
    }
    let types = vec![1i64; tokens.len()];
    (
        serde_json::to_string(&vocab).unwrap(),
        "b c".to_string(),
        serde_json::to_string(&types).unwrap(),
    )
}

/// The split, pinned against the reference's own `regex.finditer` pieces: the
/// pattern text and the corpus are both in the repo, so this runs wherever
/// the crate's tests run.
pub fn assert_pattern_tiles(pattern: &str, const_name: &str, corpus_path: &str) {
    let corpus = read_json(corpus_path);
    let recorded = corpus["pattern"]
        .as_str()
        .unwrap_or_else(|| panic!("{corpus_path} names no pattern"));
    assert_eq!(
        pattern, recorded,
        "{const_name} is not the pattern the reference recorded"
    );
    let rx = fancy_regex::Regex::new(pattern).unwrap_or_else(|e| panic!("{const_name} does not compile: {e}"));
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("{corpus_path} has no cases"));
    assert!(!cases.is_empty(), "{corpus_path} has no cases");
    for case in cases {
        let text = case["text"].as_str().expect("case has no text");
        let want = pieces_of(case);
        // The pieces, and the tiling the single-pattern `Bpe::split` path
        // relies on: contiguous from 0 to the end, no gap, no tail.
        let mut got: Vec<&str> = Vec::new();
        let mut pos = 0usize;
        let mut first_gap: Option<usize> = None;
        for m in rx.find_iter(text) {
            let m = m.unwrap_or_else(|e| panic!("match attempt on {text:?} failed: {e}"));
            if m.start() > pos {
                first_gap = Some(pos);
                break;
            }
            pos = m.end();
            got.push(m.as_str());
        }
        if first_gap.is_none() && pos < text.len() {
            first_gap = Some(pos);
        }
        if let Some(off) = first_gap {
            panic!(
                "{const_name} does not tile {text:?}: first uncovered byte at \
                 offset {off} of {} (a gap between matches, or a tail after the last match)",
                text.len()
            );
        }
        assert_eq!(got, want, "the pieces of {text:?} differ from {corpus_path}");
    }
}

pub fn assert_pres_split(pres: &[&str], corpus_path: &str) {
    let corpus = read_json(corpus_path);
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("{corpus_path} has no cases"));
    assert!(!cases.is_empty(), "{corpus_path} has no cases");
    let (vocab, merges, types) = tiny_parts();
    for pre in pres {
        let bpe =
            Bpe::from_parts(&vocab, &merges, &types, pre).unwrap_or_else(|e| panic!("Bpe::from_parts {pre}: {e}"));
        for case in cases {
            let text = case["text"].as_str().expect("case has no text");
            let want = pieces_of(case);
            let got: Vec<&str> = bpe
                .split(text)
                .unwrap_or_else(|e| panic!("split of {text:?} under {pre}: {e}"));
            assert_eq!(got, want, "the {pre} pieces of {text:?} differ from {corpus_path}");
        }
    }
}

pub fn assert_encode_cases(corpus_path: &str) {
    let corpus = read_json(corpus_path);
    let rows = corpus["encode_cases"]
        .as_array()
        .unwrap_or_else(|| panic!("{corpus_path} has no encode_cases"));
    assert!(!rows.is_empty(), "{corpus_path} has no encode_cases");
    let (vocab, merges, types) = tiny_parts();
    // One Bpe per pre named by the rows, built once and reused.
    let mut built: Vec<(&str, Bpe)> = Vec::new();
    for row in rows {
        let pre = row["pre"].as_str().expect("encode case has no pre");
        let text = row["text"].as_str().expect("encode case has no text");
        let want: Vec<u32> = row["ids"]
            .as_array()
            .unwrap_or_else(|| panic!("encode case {pre} {text:?} has no ids"))
            .iter()
            .map(|v| {
                u32::try_from(v.as_u64().unwrap_or_else(|| panic!("id not an integer: {v}")))
                    .unwrap_or_else(|_| panic!("id out of range: {v}"))
            })
            .collect();
        let bpe = if let Some((_, bpe)) = built.iter_mut().find(|(name, _)| *name == pre) {
            bpe
        } else {
            let bpe =
                Bpe::from_parts(&vocab, &merges, &types, pre).unwrap_or_else(|e| panic!("Bpe::from_parts {pre}: {e}"));
            built.push((pre, bpe));
            &mut built.last_mut().expect("just pushed a Bpe").1
        };
        let got = bpe
            .encode(text, false, &[], &[])
            .unwrap_or_else(|e| panic!("encode of {text:?} under {pre}: {e}"));
        assert_eq!(got, want, "the {pre} ids of {text:?} differ from {corpus_path}");
    }
}
