//! The dialect part of the engine's pack-gated parity
//! (`crates/flowtilla-engine/tests/basalt_pk1_pack.rs`): a real pack's
//! `arch`, `chat_template.jinja` and `chat_protocol` through
//! `flowtilla_families::registry::dialect_for` answer the dialect
//! `tests/data/basalt_pk1/packs.json` names. The `PackInfo` parity
//! itself stays in the engine test. Env-gated like that test: each
//! test skips with a note when its pack variable is unset.

use std::path::PathBuf;

use flowtilla_engine::basalt::pack::{pack_info, Pack};
use flowtilla_families::registry::dialect_for;
use serde_json::Value;

fn fixtures() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-engine/tests/data/basalt_pk1/packs.json"
    );
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) => panic!("reading {path}: {err}"),
    };
    match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(err) => panic!("parsing {path}: {err}"),
    }
}

/// The registry's dialect name for the pack at `var`, against the
/// fixture's `dialect` field.
fn parity(var: &str) {
    let Some(path) = std::env::var_os(var).map(PathBuf::from) else {
        println!("skipping {var} parity: {var} is not set");
        return;
    };
    let Some(base) = path.file_name().map(|name| name.to_string_lossy().into_owned()) else {
        panic!("{} has no file name", path.display());
    };
    let fixture = &fixtures()["packs"][&base];
    let pack = match Pack::open(&path) {
        Ok(pack) => pack,
        Err(err) => panic!("opening {}: {err}", path.display()),
    };
    let info = match pack_info(&pack, None) {
        Ok(info) => info,
        Err(err) => panic!("pack_info on {}: {err}", path.display()),
    };
    let template = info
        .tokenizer
        .get("chat_template.jinja")
        .map(|bytes| match String::from_utf8(bytes.clone()) {
            Ok(template) => template,
            Err(err) => panic!("chat_template.jinja of {} is not UTF-8: {err}", path.display()),
        });
    let selected = match dialect_for(info.arch.as_deref(), template.as_deref(), info.chat_protocol.as_deref()) {
        Ok(selected) => selected,
        Err(err) => panic!("dialect_for for {}: {err}", path.display()),
    };
    let Some(dialect) = fixture["dialect"].as_str() else {
        panic!("the fixture for {base} names no dialect");
    };
    let want = match dialect {
        "Qwen" => "qwen",
        "Qwen4" => "qwen4",
        "DeepSeek41" => "deepseek41",
        other => panic!("the fixture names an unknown dialect {other:?}"),
    };
    assert_eq!(selected.family.spec().name, want, "dialect");
}

#[test]
fn qwen4_pack_matches_the_python_fixture() {
    parity("FLOWTILLA_QWEN4_PACK");
}

#[test]
fn qwen38_pack_matches_the_python_fixture() {
    parity("FLOWTILLA_QWEN38_PACK");
}

#[test]
fn deepseek41_pack_matches_the_python_fixture() {
    parity("FLOWTILLA_DEEPSEEK41_PACK");
}
