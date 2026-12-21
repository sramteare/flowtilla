//! `BasaltText` over the real Mistral 5 pack, against the text-route format
//! corpus `tools/text_route_format_fixtures.py` generates: the checked
//! `response_format` reaches the render, so `render` answers each prompt
//! row's prompt and `count_tokens` its count.
//!
//! Gated on `FLOWTILLA_MISTRAL5_PACK`: skipped (and passing) when unset, as
//! `crates/flowtilla-families/tests/mistral5_tokenizer.rs` is. The pack is
//! read through its `BASALTMF` sections only, never copied.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use flowtilla_api::anthropic::request::count_tokens_request;
use flowtilla_api::openai::request::{template_request, ChatDefaults};
use flowtilla_families::mistral5::engines::basalt::render_model;
use flowtilla_models::bpe::Bpe;
use flowtilla_server::model_text::{BasaltText, ModelText};
use serde_json::{Map, Value};

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/text_route_format/corpus.json");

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
    if u32_at(&head, 8) != 2 {
        return Err(format!(
            "{}: BASALTMF version {}, expected 2",
            pack_path.display(),
            u32_at(&head, 8)
        ));
    }
    let count = u32_at(&head, 12);
    let mut entry = [0u8; 128];
    for _ in 0..count {
        file.read_exact(&mut entry)
            .map_err(|e| format!("entry of {}: {e}", pack_path.display()))?;
        let name_end = entry[..64].iter().position(|&c| c == 0).unwrap_or(64);
        if &entry[..name_end] != want.as_bytes() {
            continue;
        }
        let offset = u64_at(&entry, 64);
        let size = usize::try_from(u64_at(&entry, 72)).map_err(|_| "section size too large".to_string())?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek {want}: {e}"))?;
        let mut data = vec![0u8; size];
        file.read_exact(&mut data).map_err(|e| format!("read {want}: {e}"))?;
        return Ok(data);
    }
    Err(format!("{}: no section {want}", pack_path.display()))
}

fn section_text(pack_path: &Path, name: &str) -> String {
    let bytes = section_of(pack_path, name).unwrap_or_else(|e| panic!("{e}"));
    String::from_utf8(bytes).unwrap_or_else(|e| panic!("section {name} is not UTF-8: {e}"))
}

fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the request must be a JSON object: {body}")
    }
}

#[test]
fn basalt_text_renders_and_counts_the_format_prompts() {
    let Some(raw) = std::env::var_os("FLOWTILLA_MISTRAL5_PACK") else {
        println!("skipped: FLOWTILLA_MISTRAL5_PACK is not set");
        return;
    };
    let pack_path = Path::new(&raw);
    let corpus = read_json(CORPUS);
    assert_eq!(
        corpus["header"]["pack"].as_str(),
        Some(pack_path.file_name().unwrap().to_str().unwrap()),
        "the corpus is for this pack"
    );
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
    let tok: &'static Bpe = Box::leak(Box::new(bpe));
    let text = BasaltText::new(tok, Some(Arc::new(render_model(tok))));
    let rows = corpus["prompts"].as_array().expect("prompts is a list");
    assert!(!rows.is_empty(), "the corpus holds prompts");
    for row in rows {
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let fields = obj(row["request"].clone());
        let (messages, tools, reasoning, format) = match row["route"].as_str() {
            Some("apply-template") => template_request(&fields, &ChatDefaults::default())
                .unwrap_or_else(|e| panic!("{name}: the request must translate: {e}")),
            Some("count_tokens") => count_tokens_request(&fields, &ChatDefaults::default(), true)
                .unwrap_or_else(|e| panic!("{name}: the request must translate: {e}")),
            other => panic!("{name}: unknown route {other:?}"),
        };
        let wanted = if row["response_format"].is_null() {
            None
        } else {
            Some(row["response_format"].clone())
        };
        assert_eq!(format, wanted, "{name}: the translation");
        assert_eq!(
            text.render(&messages, &tools, &reasoning, format.as_ref())
                .unwrap_or_else(|e| panic!("{name}: the render must answer: {e}")),
            row["prompt"].as_str().unwrap_or(""),
            "{name}: the rendered prompt"
        );
        assert_eq!(
            text.count_tokens(&messages, &tools, &reasoning, format.as_ref())
                .unwrap_or_else(|e| panic!("{name}: the count must answer: {e}")),
            u32::try_from(row["count"].as_u64().unwrap_or(0)).unwrap(),
            "{name}: the token count"
        );
    }
}
