#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Parity tests for the `"mistral5"` pre-tokenizer of `flowtilla_models::bpe`
//! against the real Mistral 5 pack.
//!
//! Two tests:
//!
//! * `tokenizer_prompts_match_render_corpus_cases` (always runs, no pack):
//!   the `prompts` names of `tests/data/mistral5/tokenizer_corpus.json` are
//!   exactly the non-error cases of `tests/data/mistral5/render_corpus.json`,
//!   so the two goldens cannot drift.
//! * `tokenizer_corpus_matches_pack` (gated on `FLOWTILLA_MISTRAL5_PACK`):
//!   the pack's `tokenizer/` sections hash to the `tokenizer_corpus.json`
//!   header, and `Bpe::from_parts` under the `pre` of `tokenizer.json`
//!   answers the ids of every `special_ids` row (both `parse_special`
//!   values), every `texts` row (both modes) and every `prompts` row - the
//!   last rendered with `render_spans` from the render corpus's inputs and
//!   encoded with the rendered plain spans and cuts, except the render
//!   corpus's `rust_differs` prompts, whose Rust rendering differs by
//!   design (the shared list in `support/mistral5_rust_differs.rs`).

use flowtilla_families::mistral5::render::render_spans;
use flowtilla_models::bpe::Bpe;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

// `pub`: the shared file holds both lists; each test binary uses one of
// them, and a private module would leave the other dead.
#[path = "support/mistral5_rust_differs.rs"]
pub mod mistral5_rust_differs;

use mistral5_rust_differs::RENDER_RUST_DIFFERS;

const TOKENIZER_CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mistral5/tokenizer_corpus.json");
const RENDER_CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mistral5/render_corpus.json");

fn read_json(path: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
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

/// The `prompts` of the tokenizer corpus are exactly the non-error render
/// cases, in the same order - the two goldens cannot drift apart.
#[test]
fn tokenizer_prompts_match_render_corpus_cases() {
    let tokenizer = read_json(TOKENIZER_CORPUS);
    let render = read_json(RENDER_CORPUS);

    let got: Vec<String> = tokenizer["prompts"]
        .as_array()
        .expect("tokenizer_corpus.json has no prompts")
        .iter()
        .map(|row| row["name"].as_str().unwrap_or("<unnamed>").to_owned())
        .collect();
    let want: Vec<String> = render["cases"]
        .as_array()
        .expect("render_corpus.json has no cases")
        .iter()
        .filter(|case| case.get("error").is_none())
        .map(|case| case["name"].as_str().unwrap_or("<unnamed>").to_owned())
        .collect();

    assert!(!want.is_empty(), "render_corpus.json has no non-error cases");
    assert_eq!(
        got, want,
        "tokenizer_corpus.json prompts are not the non-error render cases"
    );
}

fn check_sections(pack_path: &Path, corpus: &Value) {
    let mut fails: Vec<String> = Vec::new();
    let sections = corpus["header"]["sections"]
        .as_object()
        .expect("the corpus header names no sections");
    assert!(!sections.is_empty(), "the corpus header names no sections");
    for (name, want) in sections {
        let want = want.as_str().unwrap_or_else(|| panic!("section {name} has no sha256"));
        let got = match section_of(pack_path, name) {
            Ok(bytes) => sha256_hex(&bytes),
            Err(e) => {
                fails.push(format!("section {name}: {e}"));
                continue;
            }
        };
        if got != *want {
            fails.push(format!(
                "section {name}: sha256 {got} does not match the corpus header's {want}"
            ));
        }
    }
    report_and_fail(&fails);
}

fn check_rows(bpe: &Bpe, fails: &mut Vec<String>, section: &str, rows: &[Value]) {
    for (idx, row) in rows.iter().enumerate() {
        let text = row["text"].as_str().unwrap_or_default();
        for (parse_special, key) in [(true, "special"), (false, "plain")] {
            let want = ids_of(&row[key]);
            let got = bpe
                .encode(text, parse_special, &[], &[])
                .unwrap_or_else(|e| panic!("encode of {section}[{idx}] {text:?}: {e}"));
            if got != want {
                fails.push(format!(
                    "{section}[{idx}] {text:?} (parse_special {parse_special}): \
                     got {got:?}, want {want:?}"
                ));
            }
        }
    }
}

/// One prompt row: render from the render corpus's inputs (kwargs mapped
/// exactly as `tests/mistral5_render.rs` maps them), check the prompt text,
/// then encode with the rendered plain spans and cuts.
fn check_prompt(bpe: &Bpe, fails: &mut Vec<String>, idx: usize, row: &Value, cases: &[Value]) {
    let name = row["name"].as_str().unwrap_or("<unnamed>");
    let Some(case) = cases.iter().find(|c| c["name"].as_str() == Some(name)) else {
        fails.push(format!("prompts[{idx}] {name}: no case in render_corpus.json"));
        return;
    };
    if case.get("error").is_some() {
        fails.push(format!("prompts[{idx}] {name}: render case is an error case"));
        return;
    }
    let kwargs = case.get("kwargs").cloned().unwrap_or(Value::Null);
    let kw = |key: &str| kwargs.as_object().and_then(|o| o.get(key)).filter(|v| !v.is_null());
    let rendered = render_spans(
        &case["messages"],
        case.get("tools").filter(|t| !t.is_null()),
        kw("enable_thinking").and_then(Value::as_bool),
        kw("reasoning_effort").and_then(Value::as_str),
        kw("preserve_thinking").and_then(Value::as_bool),
        // Not null-filtered, as in `tests/mistral5_render.rs`: an explicit
        // `null` is Python's `None` and reaches `render_spans` as
        // `Some(&Value::Null)`.
        kwargs.as_object().and_then(|o| o.get("json_schema")),
    );
    let Ok((prompt, plain, cuts)) = rendered else {
        fails.push(format!(
            "prompts[{idx}] {name}: render refused: {:?}",
            rendered.unwrap_err()
        ));
        return;
    };
    let Some(want_prompt) = case.get("prompt").and_then(Value::as_str) else {
        fails.push(format!("prompts[{idx}] {name}: render case has no prompt"));
        return;
    };
    if prompt != want_prompt {
        fails.push(format!(
            "prompts[{idx}] {name}: prompt differs:\n got {prompt:?}\nwant {want_prompt:?}"
        ));
        return;
    }
    let want = ids_of(&row["ids"]);
    let got = bpe
        .encode(&prompt, true, &plain, &cuts)
        .unwrap_or_else(|e| panic!("encode of prompts[{idx}] {name}: {e}"));
    if got != want {
        fails.push(format!("prompts[{idx}] {name}: got {got:?}, want {want:?}"));
    }
}

/// The `Tokenizer` of the `FLOWTILLA_MISTRAL5_PACK` sections against the
/// golden corpus: every section the corpus header names hashes to it, then
/// `from_parts` under the `pre` of `tokenizer.json` answers the ids of every
/// `special_ids`, `texts` and `prompts` row. The pack itself is read through
/// the env var and never copied here.
#[test]
fn tokenizer_corpus_matches_pack() {
    let Some(raw) = std::env::var_os("FLOWTILLA_MISTRAL5_PACK") else {
        println!("skipped: FLOWTILLA_MISTRAL5_PACK is not set");
        return;
    };
    let pack_path = Path::new(&raw);
    let corpus = read_json(TOKENIZER_CORPUS);
    let render = read_json(RENDER_CORPUS);
    check_sections(pack_path, &corpus);

    let tokenizer_json: Value = serde_json::from_str(&section_text(pack_path, "tokenizer/tokenizer.json"))
        .unwrap_or_else(|e| panic!("tokenizer/tokenizer.json is not JSON: {e}"));
    let pre = tokenizer_json["pre"]
        .as_str()
        .unwrap_or_else(|| panic!("tokenizer/tokenizer.json names no pre"));
    let bpe = Bpe::from_parts(
        &section_text(pack_path, "tokenizer/vocab.json"),
        &section_text(pack_path, "tokenizer/merges.txt"),
        &section_text(pack_path, "tokenizer/token_type.json"),
        pre,
    )
    .unwrap_or_else(|e| panic!("Bpe::from_parts({pre:?}): {e}"));

    let specials = corpus["special_ids"]
        .as_array()
        .expect("the corpus has no special_ids section")
        .clone();
    let texts = corpus["texts"]
        .as_array()
        .expect("the corpus has no texts section")
        .clone();
    let prompts = corpus["prompts"]
        .as_array()
        .expect("the corpus has no prompts section")
        .clone();
    let cases = render["cases"]
        .as_array()
        .expect("render_corpus.json has no cases")
        .clone();

    let mut fails: Vec<String> = Vec::new();
    check_rows(&bpe, &mut fails, "special_ids", &specials);
    check_rows(&bpe, &mut fails, "texts", &texts);
    for (idx, row) in prompts.iter().enumerate() {
        // The render corpus's rust_differs prompts render differently in
        // Rust by design; their golden ids are Python's prompt's.
        if RENDER_RUST_DIFFERS
            .iter()
            .any(|(name, _)| Some(*name) == row["name"].as_str())
        {
            println!(
                "skipped rust_differs prompt: {}",
                row["name"].as_str().unwrap_or("<unnamed>")
            );
            continue;
        }
        check_prompt(&bpe, &mut fails, idx, row, &cases);
    }
    println!(
        "compared {} specials, {} texts, {} prompts",
        specials.len(),
        texts.len(),
        prompts.len()
    );
    report_and_fail(&fails);
}
