// Tests for `flowtilla_engine::shaping::detok` (BASALT `serve/util/text.py`
// T36-40 and T52-84, `tools/tokenizer.py:343`).
//
// `detok_corpus_replay` replays the sessions of
// `tests/data/shaping_la7/detok_corpus.jsonl`, recorded from the real Python
// (see that directory's README): the (a) incremental-decoder sessions (every
// decode's output and `getstate()[0] != b""` after it, the last decode with
// final=True), the (b) re-decode-path `Detokenizer` sessions over the models
// `ByteTokenizer` (the corpus records Python's ids, so the same ids go in: a
// matching replay also pins the id -> byte/special mapping) and the (c)
// inc-path sessions over the stub table below, mirrored from the generator's
// STUB_TABLE. Every push's output and pending() after it are checked exact.
// The reader refuses unknown shapes: unknown session kinds, missing fields,
// out-of-range bytes and ids.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Detokenizer, ShapeTok, Utf8Inc};
use flowtilla_models::byte_tok::{ByteTokenizer, SPECIALS};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

fn corpus_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("shaping_la7")
        .join("detok_corpus.jsonl")
}

fn as_obj<'a>(v: &'a Value, line: usize, what: &str) -> &'a Map<String, Value> {
    let Value::Object(map) = v else {
        panic!("line {line}: {what} must be a JSON object");
    };
    map
}

fn field<'a>(map: &'a Map<String, Value>, key: &str, line: usize, what: &str) -> &'a Value {
    match map.get(key) {
        Some(v) => v,
        None => panic!("line {line}: {what} has no \"{key}\""),
    }
}

fn as_str<'a>(v: &'a Value, line: usize, what: &str) -> &'a str {
    let Value::String(s) = v else {
        panic!("line {line}: {what} must be a string");
    };
    s.as_str()
}

fn as_str_vec(v: &Value, line: usize, what: &str) -> Vec<String> {
    let Value::Array(items) = v else {
        panic!("line {line}: {what} must be a list of strings");
    };
    items.iter().map(|i| as_str(i, line, what).to_string()).collect()
}

fn as_bool_vec(v: &Value, line: usize, what: &str) -> Vec<bool> {
    let Value::Array(items) = v else {
        panic!("line {line}: {what} must be a list of booleans");
    };
    items
        .iter()
        .map(|i| {
            let Value::Bool(b) = i else {
                panic!("line {line}: {what} must be a list of booleans");
            };
            *b
        })
        .collect()
}

fn as_byte_lists(v: &Value, line: usize, what: &str) -> Vec<Vec<u8>> {
    let Value::Array(chunks) = v else {
        panic!("line {line}: {what} must be a list of byte lists");
    };
    chunks
        .iter()
        .map(|c| {
            let Value::Array(bytes) = c else {
                panic!("line {line}: {what} must be a list of byte lists");
            };
            bytes
                .iter()
                .map(|b| {
                    let Value::Number(n) = b else {
                        panic!("line {line}: a byte must be a number");
                    };
                    let x = n.as_u64().unwrap_or(u64::MAX);
                    u8::try_from(x).unwrap_or_else(|_| panic!("line {line}: byte value {x} is out of range"))
                })
                .collect()
        })
        .collect()
}

fn as_ids(v: &Value, line: usize, what: &str) -> Vec<u32> {
    let Value::Array(items) = v else {
        panic!("line {line}: {what} must be a list of token ids");
    };
    items
        .iter()
        .map(|i| {
            let Value::Number(n) = i else {
                panic!("line {line}: a token id must be a number");
            };
            let x = n.as_u64().unwrap_or(u64::MAX);
            u32::try_from(x).unwrap_or_else(|_| panic!("line {line}: token id {x} is out of range"))
        })
        .collect()
}

fn as_marks(v: &Value, line: usize, what: &str) -> HashMap<u32, String> {
    let map = as_obj(v, line, &format!("{what} marks map"));
    let mut out = HashMap::new();
    for (k, v) in map {
        let id = k
            .parse::<u32>()
            .unwrap_or_else(|_| panic!("line {line}: marks key {k:?} is not a token id"));
        out.insert(id, as_str(v, line, "a mark text").to_string());
    }
    out
}

/// (c)'s stub `token_bytes` table, mirrored from the generator's `STUB_TABLE`
/// (whole characters AND pieces that split a multi-byte character).
const STUB_TABLE: [(u32, &[u8]); 16] = [
    (0, b"hi"),
    (1, b"\xe4\xb8"),
    (2, b"\xad"),
    (3, "中".as_bytes()),
    (4, b"\xf0\x9f\x98"),
    (5, b"\x80"),
    (6, "😀".as_bytes()),
    (7, "é".as_bytes()),
    (8, b"\xe2\x82"),
    (9, b"\xff"),
    (10, b"A"),
    (11, b"\xed\xa0"),
    (12, b"\xe4"),
    (13, b" "),
    (14, b"\x80\x80"),
    (15, b"\xf0"),
];

struct StubTok;

impl ShapeTok for StubTok {
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        // The table exists, so the answer is always Some. The corpus only
        // pushes table ids and mark ids (a mark never reads token_bytes); any
        // other id is the Python's KeyError, U+FFFD text here like the BPE.
        Some(match STUB_TABLE.iter().find(|(k, _)| *k == id) {
            Some((_, bytes)) => bytes.to_vec(),
            None => vec![0xEF, 0xBF, 0xBD],
        })
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut raw: Vec<u8> = Vec::new();
        for &id in ids {
            raw.extend_from_slice(&self.token_bytes(id).unwrap_or_default());
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

struct Counts {
    utf8_sessions: usize,
    decodes: usize,
    redecode_sessions: usize,
    inc_sessions: usize,
    pushes: usize,
}

/// Replays the corpus: every decode and push output, every pending, exact.
#[test]
fn detok_corpus_replay() {
    let text = fs::read_to_string(corpus_path()).unwrap();
    let mut counts = Counts {
        utf8_sessions: 0,
        decodes: 0,
        redecode_sessions: 0,
        inc_sessions: 0,
        pushes: 0,
    };
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx + 1;
        if line_no == 1 {
            let header: Value = serde_json::from_str(line).unwrap();
            assert!(header.get("header").is_some(), "the first corpus line is the header");
            continue;
        }
        let session: Value = serde_json::from_str(line).unwrap();
        let map = as_obj(&session, line_no, "a session");
        match as_str(field(map, "kind", line_no, "a session"), line_no, "a session kind") {
            "utf8" => {
                counts.utf8_sessions += 1;
                let chunks = as_byte_lists(field(map, "chunks", line_no, "a utf8 session"), line_no, "the chunks");
                let outs = as_str_vec(
                    field(map, "outs", line_no, "a utf8 session"),
                    line_no,
                    "the decode outputs",
                );
                let pending = as_bool_vec(
                    field(map, "pending", line_no, "a utf8 session"),
                    line_no,
                    "the pending flags",
                );
                assert!(
                    !chunks.is_empty(),
                    "line {line_no}: a session decodes at least one chunk"
                );
                assert!(
                    chunks[chunks.len() - 1].is_empty(),
                    "line {line_no}: the last chunk is the final decode"
                );
                assert_eq!(chunks.len(), outs.len(), "line {line_no}: one decode output per chunk");
                assert_eq!(chunks.len(), pending.len(), "line {line_no}: one pending per chunk");
                let mut inc = Utf8Inc::new();
                for (n, chunk) in chunks.iter().enumerate() {
                    counts.decodes += 1;
                    let got = inc.decode(chunk, n + 1 == chunks.len());
                    assert_eq!(got, outs[n], "line {line_no}: decode #{n} of chunks {chunks:?}");
                    assert_eq!(inc.pending(), pending[n], "line {line_no}: pending after decode #{n}");
                }
            }
            "redecode" => {
                counts.redecode_sessions += 1;
                let ids = as_ids(field(map, "ids", line_no, "a redecode session"), line_no, "the ids");
                let marks = as_marks(field(map, "marks", line_no, "a redecode session"), line_no, "the");
                let pushes = as_str_vec(
                    field(map, "pushes", line_no, "a redecode session"),
                    line_no,
                    "the push outputs",
                );
                let pending = as_bool_vec(
                    field(map, "pending", line_no, "a redecode session"),
                    line_no,
                    "the pending flags",
                );
                replay(
                    &ByteTokenizer::new(),
                    &marks,
                    &ids,
                    &pushes,
                    &pending,
                    &mut counts.pushes,
                    line_no,
                );
            }
            "inc" => {
                counts.inc_sessions += 1;
                let ids = as_ids(field(map, "ids", line_no, "an inc session"), line_no, "the ids");
                let marks = as_marks(field(map, "marks", line_no, "an inc session"), line_no, "the");
                let pushes = as_str_vec(
                    field(map, "pushes", line_no, "an inc session"),
                    line_no,
                    "the push outputs",
                );
                let pending = as_bool_vec(
                    field(map, "pending", line_no, "an inc session"),
                    line_no,
                    "the pending flags",
                );
                replay(&StubTok, &marks, &ids, &pushes, &pending, &mut counts.pushes, line_no);
            }
            other => panic!("line {line_no}: unknown session kind {other:?}"),
        }
    }
    println!(
        "detok corpus: {} utf8 sessions, {} decodes; {} redecode sessions, {} inc sessions, {} pushes",
        counts.utf8_sessions, counts.decodes, counts.redecode_sessions, counts.inc_sessions, counts.pushes
    );
}

/// Replays one `Detokenizer` session over `tok`: every push's output and the
/// pending after it, exact against the corpus.
fn replay<T: ShapeTok>(
    tok: &T,
    marks: &HashMap<u32, String>,
    ids: &[u32],
    pushes: &[String],
    pending: &[bool],
    count: &mut usize,
    line_no: usize,
) {
    assert_eq!(ids.len(), pushes.len(), "line {line_no}: one push output per id");
    assert_eq!(ids.len(), pending.len(), "line {line_no}: one pending per id");
    let mut d = Detokenizer::new(tok, marks.clone());
    for (n, (id, want)) in ids.iter().zip(pushes).enumerate() {
        *count += 1;
        assert_eq!(d.push(*id), *want, "line {line_no}: push #{n} of ids {ids:?}");
        assert_eq!(
            d.pending(),
            pending[n],
            "line {line_no}: pending after push #{n} of ids {ids:?}"
        );
    }
}

/// The models `ByteTokenizer` agrees with Python's id table (`text.py:12-13`,
/// `decode` T36-40): special id `256 + k` decodes exactly like the literal's
/// own byte ids - the ids the corpus's redecode sessions recorded.
#[test]
fn byte_tok_special_ids() {
    let tok = ByteTokenizer::new();
    for (k, lit) in SPECIALS.iter().enumerate() {
        let id = 256 + u32::try_from(k).expect("7 specials fit");
        let bytes: Vec<u32> = lit.as_bytes().iter().map(|&b| u32::from(b)).collect();
        assert_eq!(
            ShapeTok::decode(&tok, &[id]),
            ShapeTok::decode(&tok, &bytes),
            "special id {id} is {lit:?}"
        );
    }
}
