#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for the `museglimmer` pre-tokenizer of `flowtilla_models::bpe`.
//!
//! `museglimmer` is BASALT's `INKLING2_PATTERNS` pre (`tools/tokenizer.py:58-66`,
//! the o200k split `OpenAI`'s `tokenizer.json` carries, which llama.cpp maps to
//! `LLAMA_VOCAB_PRE_TYPE_GPT4O`) served with `ignore_merges` on (it is in
//! `IGNORE_MERGES`, `tools/tokenizer.py:97`). Three tests:
//!
//! * `museglimmer_pattern_matches_python_split` (always runs, no pack):
//!   `MUSEGLIMMER_PATTERN` equals the pattern `tests/data/museglimmer/gen_split_corpus.py`
//!   recorded from the reference, and `fancy_regex` `find_iter` over each corpus
//!   text cuts exactly the recorded pieces - and tiles the text with them, the
//!   way `tests/qwen_tokenizer.rs` holds that of `QWEN35_PATTERN`.
//! * `museglimmer_keeps_a_whole_vocabulary_piece` (always runs, no pack): the
//!   whole-piece lookup of `ignore_merges` on a tiny vocabulary - the pack
//!   corpus cannot show it, every whole-vocabulary piece of its cases BPEs
//!   back to itself.
//! * `tokenizer_corpus_matches_pack` (gated on `FLOWTILLA_MUSEGLIMMER_PACK`):
//!   the pack's sections hash to the `tokenizer_corpus.json` header, and
//!   `Bpe::from_parts(vocab, merges, token_type, "museglimmer")` answers the
//!   ids of every case (both `parse_special` values) and of the `image_ids`
//!   and `special_ids` sections.

use flowtilla_models::bpe::{Bpe, MUSEGLIMMER_PATTERN};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const SPLIT_CORPUS: &str = "tests/data/museglimmer/split_corpus.json";
const PACK_CORPUS: &str = "tests/data/museglimmer/tokenizer_corpus.json";

fn read_json(path: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

/// The split, pinned against the reference's own `regex.finditer` pieces: the
/// pattern text and the corpora are both in the repo, so this runs wherever
/// the crate's tests run.
#[test]
fn museglimmer_pattern_matches_python_split() {
    let corpus = read_json(SPLIT_CORPUS);
    let pattern = corpus["pattern"].as_str().expect("split_corpus.json names no pattern");
    assert_eq!(
        MUSEGLIMMER_PATTERN, pattern,
        "MUSEGLIMMER_PATTERN is not the pattern the reference recorded"
    );
    let rx = fancy_regex::Regex::new(MUSEGLIMMER_PATTERN)
        .unwrap_or_else(|e| panic!("MUSEGLIMMER_PATTERN does not compile: {e}"));
    let cases = corpus["cases"].as_array().expect("split_corpus.json has no cases");
    assert!(!cases.is_empty(), "split_corpus.json has no cases");
    for case in cases {
        let text = case["text"].as_str().expect("case has no text");
        let want: Vec<&str> = case["pieces"]
            .as_array()
            .unwrap_or_else(|| panic!("case {text:?} has no pieces"))
            .iter()
            .map(|p| {
                p.as_str()
                    .unwrap_or_else(|| panic!("case {text:?} has a non-string piece"))
            })
            .collect();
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
                "MUSEGLIMMER_PATTERN does not tile {text:?}: first uncovered byte at \
                 offset {off} of {} (a gap between matches, or a tail after the last match)",
                text.len()
            );
        }
        assert_eq!(got, want, "the pieces of {text:?} differ from {SPLIT_CORPUS}");
    }
}

// ------------------------------------------------------------- the pack side

/// A tiny vocabulary worked out by hand and checked against the Python
/// `Tokenizer` (the shape of `tests/qwen_tokenizer.rs`'s): the 256
/// byte-alphabet chars at ids 0..255 (id = byte), then `ab` 256, `bc` 257,
/// `abcd` 258, the type-4 literal `hello` 259 and the type-3 literal `<|s|>`
/// 260. The ONE merge is `b c` rank 0: `bc` merges, but `ab` and `abcd` never
/// merge to themselves, so they tell `ignore_merges` on from off.
fn tiny_parts() -> (String, String, String) {
    let mut tokens: Vec<String> = flowtilla_models::bpe::bytes_to_unicode()
        .iter()
        .map(ToString::to_string)
        .collect();
    for extra in ["ab", "bc", "abcd", "hello", "<|s|>"] {
        tokens.push(extra.to_string());
    }
    let mut vocab = serde_json::Map::new();
    for (id, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), Value::from(id));
    }
    let mut types = vec![1i64; tokens.len()];
    types[259] = 4;
    types[260] = 3;
    (
        serde_json::to_string(&vocab).unwrap(),
        "b c".to_string(),
        serde_json::to_string(&types).unwrap(),
    )
}

/// The whole-piece lookup of `ignore_merges` (the Python's
/// `whole = self.ids.get(mapped) if self.ignore_merges else None`,
/// `tools/tokenizer.py:287`), pinned on the tiny vocabulary with no pack:
/// `museglimmer` is in `IGNORE_MERGES` (`tools/tokenizer.py:97`), so a piece
/// that is a vocabulary entry is that token, even though its merges would
/// answer something else. The pack corpus cannot show this - every
/// whole-vocabulary piece of its 30 cases BPEs back to itself, so the
/// shortcut is invisible there - this test is what kills an `ignore_merges`
/// plant. The expected ids are the Python `Tokenizer`'s own on this exact
/// vocabulary with `pre="museglimmer"` ([258], [256], [259]); the same Python
/// with `ignore_merges` off answers [97, 257, 100] for "abcd" and [97, 98]
/// for "ab".
#[test]
fn museglimmer_keeps_a_whole_vocabulary_piece() {
    let (vocab, merges, types) = tiny_parts();
    let bpe =
        Bpe::from_parts(&vocab, &merges, &types, "museglimmer").unwrap_or_else(|e| panic!("Bpe::from_parts: {e}"));
    // "abcd" is the entry 258: the whole-piece lookup keeps it one token;
    // without it the `b c` merge (rank 0) fires and the answer is
    // [97, 257, 100] (a, bc, d).
    assert_eq!(bpe.encode("abcd", false, &[], &[]).unwrap(), vec![258]);
    // "ab" is the entry 256 and its pair (a, b) has no rank at all: [256]
    // with the lookup, [97, 98] without it.
    assert_eq!(bpe.encode("ab", false, &[], &[]).unwrap(), vec![256]);
    // The type-4 literal matches before any of this, whatever the lookup does.
    assert_eq!(bpe.encode("hello", false, &[], &[]).unwrap(), vec![259]);
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// The `BASALTMF` v2 index: header at 0 (magic, version, section count, file
/// size, 40 bytes padding), entries at 64 + i*128 (64-byte NUL-padded name,
/// u64 offset, u64 size, 32-byte sha256, 16 bytes padding). Sections are read
/// by seek, so a pack's weights never reach memory.
fn section_of(pack_path: &Path, want: &str) -> Result<Vec<u8>, String> {
    let mut file = File::open(pack_path).map_err(|e| format!("open {}: {e}", pack_path.display()))?;
    let mut head = [0u8; 64];
    file.read_exact(&mut head)
        .map_err(|e| format!("header of {}: {e}", pack_path.display()))?;
    if &head[0..8] != b"BASALTMF" {
        return Err(format!("{}: not a BASALTMF file", pack_path.display()));
    }
    let version = u32_at(&head, 8);
    if version != 2 {
        return Err(format!(
            "{}: BASALTMF version {version}, expected 2",
            pack_path.display()
        ));
    }
    let count = u32_at(&head, 12);
    let mut entry = [0u8; 128];
    for idx in 0..u64::from(count) {
        file.read_exact(&mut entry)
            .map_err(|e| format!("entry {idx} of {}: {e}", pack_path.display()))?;
        let name_end = entry[..64].iter().position(|&c| c == 0).unwrap_or(64);
        if &entry[..name_end] != want.as_bytes() {
            continue;
        }
        let offset = u64_at(&entry, 64);
        let size = usize::try_from(u64_at(&entry, 72)).map_err(|_| "section size too large")?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek {want}: {e}"))?;
        let mut data = vec![0u8; size];
        file.read_exact(&mut data).map_err(|e| format!("read {want}: {e}"))?;
        return Ok(data);
    }
    Err(format!("{}: no section {want}", pack_path.display()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(&mut out, "{byte:02x}").expect("writing into a String cannot fail");
    }
    out
}

fn section_text(pack_path: &Path, name: &str) -> String {
    let bytes = section_of(pack_path, name).unwrap_or_else(|e| panic!("{e}"));
    String::from_utf8(bytes).unwrap_or_else(|e| panic!("section {name} is not UTF-8: {e}"))
}

fn ids_of(value: &Value) -> Vec<u32> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("ids is not a list: {value}"))
        .iter()
        .map(|v| {
            u32::try_from(v.as_u64().unwrap_or_else(|| panic!("id not an integer: {v}")))
                .unwrap_or_else(|_| panic!("id out of range: {v}"))
        })
        .collect()
}

fn report_and_fail(fails: &[String]) {
    for line in fails {
        println!("{line}");
    }
    assert!(fails.is_empty(), "{} mismatch(es)", fails.len());
}

/// The `Tokenizer` of the `FLOWTILLA_MUSEGLIMMER_PACK` sections against the
/// golden corpus: every section the corpus header names hashes to it, then
/// `from_parts` under `"museglimmer"` answers the ids of every case and of
/// the `image_ids` and `special_ids` sections. The pack itself is read
/// through the env var and never copied here.
#[test]
fn tokenizer_corpus_matches_pack() {
    let Some(raw) = std::env::var_os("FLOWTILLA_MUSEGLIMMER_PACK") else {
        println!("skipped: FLOWTILLA_MUSEGLIMMER_PACK is not set");
        return;
    };
    let pack_path = Path::new(&raw);
    let corpus = read_json(PACK_CORPUS);

    // Every section the corpus header names: a mismatch fails naming it.
    let sections = corpus["header"]["sections_sha256"]
        .as_object()
        .expect("the corpus header names no sections_sha256");
    assert!(!sections.is_empty(), "the corpus header names no sections");
    for (name, want) in sections {
        let want = want.as_str().unwrap_or_else(|| panic!("section {name} has no sha256"));
        let got = sha256_hex(&section_of(pack_path, name).unwrap_or_else(|e| panic!("{e}")));
        assert_eq!(
            got, want,
            "section {name}: sha256 {got} does not match the corpus header's {want}"
        );
    }

    let vocab = section_text(pack_path, "tokenizer/vocab.json");
    let merges = section_text(pack_path, "tokenizer/merges.txt");
    let types = section_text(pack_path, "tokenizer/token_type.json");
    let bpe =
        Bpe::from_parts(&vocab, &merges, &types, "museglimmer").unwrap_or_else(|e| panic!("Bpe::from_parts: {e}"));

    let mut fails: Vec<String> = Vec::new();

    // The cases: both `parse_special` values, ids compared in full.
    let cases = corpus["cases"].as_array().expect("the corpus has no cases");
    for (idx, case) in cases.iter().enumerate() {
        let text = case["text"].as_str().unwrap_or_default();
        let parse_special = case["parse_special"].as_bool().unwrap_or(false);
        let want = ids_of(&case["ids"]);
        let got = bpe
            .encode(text, parse_special, &[], &[])
            .unwrap_or_else(|e| panic!("encode of {text:?}: {e}"));
        if got != want {
            let first = got
                .iter()
                .zip(&want)
                .position(|(g, w)| g != w)
                .unwrap_or_else(|| got.len().min(want.len()));
            fails.push(format!(
                "case {idx} {text:?} (parse_special {parse_special}): first difference at \
                 index {first}, got {} ids, want {} ids",
                got.len(),
                want.len()
            ));
        }
    }

    // The special literals: each encodes, with parse_special on, to exactly its id.
    let specials = corpus["special_ids"]
        .as_object()
        .expect("the corpus has no special_ids section");
    for (name, sid) in specials {
        let want = ids_of(&Value::Array(vec![sid.clone()]));
        let got = bpe
            .encode(name, true, &[], &[])
            .unwrap_or_else(|e| panic!("encode of {name:?}: {e}"));
        if got != want {
            fails.push(format!("special {name:?}: got {got:?}, want {want:?}"));
        }
    }

    // The image rows: image_start, one patch per row, image_end.
    let images = corpus["image_ids"]
        .as_array()
        .expect("the corpus has no image_ids section");
    for (idx, row) in images.iter().enumerate() {
        let rows = row["rows"]
            .as_u64()
            .unwrap_or_else(|| panic!("image_ids[{idx}] has no rows"));
        let text = format!(
            "<|image_start|>{}<|image_end|>",
            "<|patch|>".repeat(usize::try_from(rows).unwrap_or_else(|_| panic!("rows out of range: {rows}")))
        );
        let want = ids_of(&row["ids"]);
        let got = bpe
            .encode(&text, true, &[], &[])
            .unwrap_or_else(|e| panic!("encode of {text:?}: {e}"));
        if got != want {
            fails.push(format!("image_ids[{idx}] ({rows} rows): got {got:?}, want {want:?}"));
        }
    }

    println!(
        "compared {} cases, {} specials, {} image row sets",
        cases.len(),
        specials.len(),
        images.len()
    );
    report_and_fail(&fails);
}
