//! Base tests for `flowtilla_families::deepseek41::encoding`: the special-token
//! and template constants, `Mode::parse` and the task-token lookups.
//!
//! Goldens: `tests/data/deepseek41/dialect.json` (the `constants` block) and
//! `tests/data/deepseek41/encoding_corpus.jsonl` (the `encode_messages`,
//! image and invalid-`thinking_mode` cases). The corpus strings cross-check
//! the constants: every encoded prompt starts with the BOS token and carries
//! the role special tokens, and the image cases carry the image placeholder.

use serde_json::Value;
use std::fs;

use flowtilla_families::deepseek41::encoding::{
    is_valid_task, task_token, Mode, ASSISTANT_SP_TOKEN, BOS_TOKEN, DS_TASK_SP_TOKENS, EOS_TOKEN, IMAGE_PLACEHOLDER,
    THINKING_END_TOKEN, THINKING_START_TOKEN, USER_SP_TOKEN,
};

fn data_path(rel: &str) -> String {
    format!(
        "{}/{}",
        concat!(env!("CARGO_MANIFEST_DIR"), "/../flowtilla-models/tests/data/deepseek41"),
        rel
    )
}

/// Every case line of `encoding_corpus.jsonl`; the `{"header": ...}` line and
/// blanks are skipped.
fn read_cases() -> Vec<Value> {
    let path = data_path("encoding_corpus.jsonl");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("{path}: {e}"));
        if value.get("header").is_none() {
            cases.push(value);
        }
    }
    cases
}

fn string_field<'a>(value: &'a Value, key: &str, what: &str) -> &'a str {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{what}: missing string field '{key}'"))
}

#[test]
fn constants_match_the_goldens() {
    // The dialect golden records the shared tokens; this round asserts only
    // the names it owns (EOS, THINK_END); the DSML ones belong to the dialect
    // round.
    let path = data_path("dialect.json");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let dialect: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    let constants = dialect
        .get("constants")
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{path}: missing 'constants' object"));
    let shared = [("EOS", EOS_TOKEN), ("THINK_END", THINKING_END_TOKEN)];
    let mut checked = 0;
    for (name, expected) in shared {
        let recorded = constants
            .get(name)
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{path}: constants.{name} missing"));
        assert_eq!(recorded, expected, "constants.{name}");
        checked += 1;
    }
    assert!(checked > 0, "no shared constant checked");

    // The strings the corpus checker found: every encoded prompt starts with
    // the BOS token and contains the role tokens; image cases contain the
    // placeholder.
    assert_eq!(BOS_TOKEN, "<｜begin▁of▁sentence｜>");
    assert_eq!(EOS_TOKEN, "<｜end▁of▁sentence｜>");
    assert_eq!(THINKING_START_TOKEN, "<think>");
    assert_eq!(THINKING_END_TOKEN, "</think>");
    assert_eq!(USER_SP_TOKEN, "<｜User｜>");
    assert_eq!(ASSISTANT_SP_TOKEN, "<｜Assistant｜>");
    assert_eq!(IMAGE_PLACEHOLDER, "<｜deepseek_image｜>");

    let cases = read_cases();
    assert!(!cases.is_empty(), "corpus has no cases");

    // The first `encode_messages` result starts with the BOS token and
    // carries both role tokens.
    let first_encode = cases.iter().find(|case| {
        string_field(case, "fn", "case") == "encode_messages" && case.get("result").is_some_and(Value::is_string)
    });
    let first_encode = first_encode.unwrap_or_else(|| panic!("corpus has no encode_messages result"));
    let result = string_field(first_encode, "result", "first encode_messages case");
    assert!(
        result.starts_with(BOS_TOKEN),
        "first encode_messages result does not start with BOS"
    );
    assert!(
        result.contains(USER_SP_TOKEN),
        "first encode_messages result lacks USER_SP_TOKEN"
    );
    assert!(
        result.contains(ASSISTANT_SP_TOKEN),
        "first encode_messages result lacks ASSISTANT_SP_TOKEN"
    );

    // The first image case's result carries the image placeholder.
    let first_image = cases.iter().find(|case| {
        case.get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| id.starts_with("images-"))
            && case
                .get("result")
                .is_some_and(|r| r.to_string().contains(IMAGE_PLACEHOLDER))
    });
    let first_image = first_image.unwrap_or_else(|| panic!("corpus has no image case with the placeholder"));
    let image_id = string_field(first_image, "id", "first image case");
    assert!(
        first_image
            .get("result")
            .is_some_and(|r| r.to_string().contains(IMAGE_PLACEHOLDER)),
        "image case {image_id} lost the placeholder"
    );
}

#[test]
fn mode_parse_matches_the_goldens() {
    match Mode::parse("thinking") {
        Ok(Mode::Thinking) => {}
        other => panic!("Mode::parse(\"thinking\") gave {other:?}"),
    }
    match Mode::parse("chat") {
        Ok(Mode::Chat) => {}
        other => panic!("Mode::parse(\"chat\") gave {other:?}"),
    }

    // Every corpus case whose error message starts with "Invalid
    // thinking_mode": parsing the same value fails with the recorded message.
    let prefix = "Invalid thinking_mode";
    let cases = read_cases();
    let mut checked = 0;
    for case in &cases {
        let message = case.get("error").and_then(|e| e.get("message")).and_then(Value::as_str);
        let Some(message) = message else { continue };
        if !message.starts_with(prefix) {
            continue;
        }
        let id = string_field(case, "id", "case");
        let args = case.get("args").unwrap_or_else(|| panic!("case {id}: missing args"));
        let mode = string_field(args, "thinking_mode", "bad-mode case args");
        match Mode::parse(mode) {
            Ok(m) => panic!("Mode::parse({mode:?}) accepted, got {m:?}"),
            Err(e) => assert_eq!(e.to_string(), message, "Mode::parse({mode:?}) message"),
        }
        checked += 1;
    }
    assert!(checked > 0, "corpus has no invalid-thinking_mode case");
}

#[test]
fn task_tokens_match_the_golden() {
    // The six names in the Python's order, then one unknown.
    let known = [
        ("action", "<｜action｜>"),
        ("query", "<｜query｜>"),
        ("authority", "<｜authority｜>"),
        ("domain", "<｜domain｜>"),
        ("title", "<｜title｜>"),
        ("read_url", "<｜read_url｜>"),
    ];
    assert_eq!(
        DS_TASK_SP_TOKENS, known,
        "DS_TASK_SP_TOKENS must keep the Python's order"
    );
    for (name, token) in known {
        assert_eq!(task_token(name), Some(token), "task_token({name:?})");
        assert!(is_valid_task(name), "is_valid_task({name:?})");
    }
    assert_eq!(task_token("bogus"), None, "task_token of an unknown");
    assert!(!is_valid_task("bogus"), "is_valid_task of an unknown");
}
