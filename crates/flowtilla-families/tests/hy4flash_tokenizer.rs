#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_families::hy4flash::dialect::Tags;
use flowtilla_families::kit::tokenizer_of;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::literals::control_literals;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

const TOKENIZER_CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/hy4flash/tokenizer_corpus.json");
const RENDER_CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/hy4flash/render_corpus.json");

fn read_json(path: &str) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(&mut out, "{byte:02x}").expect("writing into a String cannot fail");
    }
    out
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

fn offset(value: &Value) -> usize {
    value.as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or_default()
}

fn numbers(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .map(|list| list.iter().map(offset).collect())
        .unwrap_or_default()
}

fn spans(value: &Value) -> Vec<(usize, usize)> {
    value
        .as_array()
        .map(|list| list.iter().map(|pair| (offset(&pair[0]), offset(&pair[1]))).collect())
        .unwrap_or_default()
}

fn cp_to_byte(text: &str, cp_offset: usize) -> usize {
    text.char_indices().nth(cp_offset).map_or(text.len(), |(byte, _)| byte)
}

fn byte_spans(text: &str, value: &Value) -> Vec<(usize, usize)> {
    spans(value)
        .into_iter()
        .map(|(a, b)| (cp_to_byte(text, a), cp_to_byte(text, b)))
        .collect()
}

fn byte_cuts(text: &str, value: &Value) -> Vec<usize> {
    numbers(value)
        .into_iter()
        .map(|offset| cp_to_byte(text, offset))
        .collect()
}

fn report_and_fail(fails: &[String]) {
    for line in fails {
        println!("{line}");
    }
    assert!(fails.is_empty(), "{} mismatch(es)", fails.len());
}

fn check_literal_tags(got: &[(String, char)], want: &[Value], fails: &mut Vec<String>) {
    if got.len() != want.len() {
        fails.push(format!(
            "literal_tags entry count: got {}, want {}",
            got.len(),
            want.len()
        ));
    }
    for (index, (tag, mark)) in got.iter().enumerate() {
        let Some(entry) = want.get(index) else {
            break;
        };
        let want_tag = entry[0].as_str().unwrap_or_default();
        let want_mark = entry[1].as_u64().unwrap_or(u64::MAX);
        if tag != want_tag || u64::from(u32::from(*mark)) != want_mark {
            fails.push(format!(
                "literal_tags[{index}]: got ({tag:?}, {}), want {entry}",
                u32::from(*mark)
            ));
        }
    }
}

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
    let want: Vec<String> = render["official"]["cases"]
        .as_array()
        .expect("render_corpus.json has no official cases")
        .iter()
        .filter(|case| case.get("error").is_none())
        .map(|case| case["name"].as_str().unwrap_or("<unnamed>").to_owned())
        .collect();
    assert!(!want.is_empty(), "render_corpus.json has no non-error cases");
    assert_eq!(
        got, want,
        "tokenizer_corpus.json prompts are not the non-error official render cases"
    );
}

#[test]
fn tokenizer_corpus_header_names_the_release_pack() {
    let corpus = read_json(TOKENIZER_CORPUS);
    assert_eq!(corpus["header"]["pre"], "hy_v4");
    assert_eq!(
        corpus["header"]["source_sha256"],
        "f719c779ed92235e74c40cbb5b1555d6007cf51c073d43ca8ff4eb7e9b340178"
    );
    assert!(corpus["header"]["source"]
        .as_str()
        .unwrap_or_default()
        .contains("Hy4-flash-NVFP4.basalt"));
    for row in corpus["special_ids"]
        .as_array()
        .expect("the corpus has no special_ids section")
    {
        assert_eq!(
            ids_of(&row["special"]).len(),
            1,
            "special_ids row {:?} does not have exactly one special id",
            row["name"]
        );
    }
    assert_eq!(
        corpus["controls"]
            .as_array()
            .expect("the tokenizer corpus carries controls")
            .len(),
        822
    );
}

fn check_sections(dir: &Path, corpus: &Value) {
    let mut fails: Vec<String> = Vec::new();
    let sections = corpus["header"]["sections"]
        .as_object()
        .expect("the corpus header names no sections");
    assert!(!sections.is_empty(), "the corpus header names no sections");
    for (name, want) in sections {
        let want = want.as_str().unwrap_or_else(|| panic!("section {name} has no sha256"));
        let relative = name.strip_prefix("tokenizer/").unwrap_or(name);
        let got = match std::fs::read(dir.join(relative)) {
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

fn read_sections(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut sections = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        let bytes = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("read {}: {e}", dir.join(name).display()));
        sections.insert(name.to_string(), bytes);
    }
    sections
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
                    "{section}[{idx}] {text:?} (parse_special {parse_special}): got {got:?}, want {want:?}"
                ));
            }
        }
    }
}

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
    let Some(text) = case["text"].as_str() else {
        fails.push(format!("prompts[{idx}] {name}: render case has no text"));
        return;
    };
    let plain = byte_spans(text, &case["plain"]);
    let cuts = byte_cuts(text, &case["cuts"]);
    let want = ids_of(&row["ids"]);
    let got = bpe
        .encode(text, true, &plain, &cuts)
        .unwrap_or_else(|e| panic!("encode of prompts[{idx}] {name}: {e}"));
    if got != want {
        fails.push(format!("prompts[{idx}] {name}: got {got:?}, want {want:?}"));
    }
}

#[test]
fn tokenizer_corpus_matches_pack() {
    let Some(raw) = std::env::var_os("FLOWTILLA_HY4FLASH_TOKENIZER_DIR") else {
        println!("skipped: FLOWTILLA_HY4FLASH_TOKENIZER_DIR is not set");
        return;
    };
    let dir = Path::new(&raw);
    let corpus = read_json(TOKENIZER_CORPUS);
    let render = read_json(RENDER_CORPUS);
    check_sections(dir, &corpus);
    let sections = read_sections(dir);
    let (bpe, pre) = tokenizer_of(&sections).unwrap_or_else(|e| panic!("tokenizer_of: {e}"));
    assert_eq!(
        pre, "hy_v4",
        "the extracted tokenizer names an unexpected pre-tokenizer"
    );

    let controls: Vec<String> = corpus["controls"]
        .as_array()
        .expect("the tokenizer corpus carries controls")
        .iter()
        .map(|v| v.as_str().unwrap_or_default().to_string())
        .collect();
    let actual_controls = control_literals(bpe);
    let mut fails: Vec<String> = Vec::new();
    if actual_controls != controls {
        fails.push(format!("control_literals: got {actual_controls:?}, want {controls:?}"));
    }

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
    let cases = render["official"]["cases"]
        .as_array()
        .expect("render_corpus.json has no official cases")
        .clone();
    check_rows(bpe, &mut fails, "special_ids", &specials);
    check_rows(bpe, &mut fails, "texts", &texts);
    for (idx, row) in prompts.iter().enumerate() {
        check_prompt(bpe, &mut fails, idx, row, &cases);
    }
    println!(
        "compared {} specials, {} texts, {} prompts",
        specials.len(),
        texts.len(),
        prompts.len()
    );
    report_and_fail(&fails);
}

#[test]
fn literal_tags_match_the_release_controls() {
    let corpus = read_json(TOKENIZER_CORPUS);
    let suffix = corpus["header"]["suffix"]
        .as_str()
        .unwrap_or_else(|| panic!("the corpus header has no suffix"));
    let tags = Tags::new(suffix);
    let controls: Vec<&str> = corpus["controls"]
        .as_array()
        .expect("the tokenizer corpus carries controls")
        .iter()
        .map(|v| v.as_str().unwrap_or_else(|| panic!("control is not a string")))
        .collect();
    let got = flowtilla_families::hy4flash::dialect::literal_tags(&tags, &controls);
    let want = corpus["literal_tags"]
        .as_array()
        .expect("the corpus has no literal_tags section");
    let mut fails = Vec::new();
    check_literal_tags(&got, want, &mut fails);
    report_and_fail(&fails);
}
