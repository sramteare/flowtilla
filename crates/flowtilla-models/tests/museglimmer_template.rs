#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Golden-corpus test for the Muse Glimmer chat template.
//!
//! `tests/data/museglimmer/chat_template.jinja` is the `tokenizer/chat_template.jinja` section of
//! Muse-Glimmer-1.5-30B-NVFP4.basalt, byte for byte. `template_corpus.json` was produced by
//! `tests/data/museglimmer/gen_template_corpus.py` from the Python reference (Basalt v0.10.0's
//! `serve/frontend.py` `ChatTemplate`). Every case must render byte for byte as Python renders
//! it; an `error` case must fail with `TemplateError::Request` whose message equals the Python
//! message when the Python type is `TemplateRequestError`.

use std::fmt::Write;
use std::fs;
use std::path::Path;

use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use serde_json::Value;
use sha2::Digest;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/museglimmer");

#[test]
fn museglimmer_template_corpus() {
    let dir = Path::new(DATA);
    let template_bytes = fs::read(dir.join("chat_template.jinja")).expect("chat_template.jinja");
    let source = String::from_utf8(template_bytes.clone()).expect("chat_template.jinja is UTF-8");
    let corpus: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("template_corpus.json")).expect("template_corpus.json"))
            .expect("template_corpus.json is valid JSON");

    let cases = corpus["cases"].as_array().expect("cases is an array");
    assert!(!cases.is_empty(), "the corpus has no cases");

    // The corpus and the template belong together.
    let mut mismatches: Vec<String> = Vec::new();
    let want_sha = corpus["header"]["template_sha256"].as_str().unwrap_or_default();
    let got_sha = sha256_hex(&template_bytes);
    if got_sha != want_sha {
        mismatches.push(format!(
            "header: template_sha256 is {want_sha}, but chat_template.jinja hashes to {got_sha}"
        ));
    }

    let template = ChatTemplate::new(&source).expect("the template compiles");
    let mut processed = 0usize;

    for case in cases {
        processed += 1;
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let messages = case["messages"].clone();
        let tools = if case["tools"].is_null() {
            None
        } else {
            Some(&case["tools"])
        };
        let kwargs = case["kwargs"].as_object().cloned().unwrap_or_default();
        let add_generation_prompt = case["add_generation_prompt"].as_bool().unwrap_or(false);
        let result = template.render(&messages, tools, add_generation_prompt, &kwargs);

        if let Some(want) = case.get("error") {
            let want_type = want["type"].as_str().unwrap_or_default();
            let want_msg = want["message"].as_str().unwrap_or_default();
            match result {
                Err(TemplateError::Request(msg)) if want_type == "TemplateRequestError" => {
                    if msg != want_msg {
                        mismatches.push(format!(
                            "{name}: wrong error message\n  expected {want_msg:?}\n  got      {msg:?}"
                        ));
                    }
                }
                Err(TemplateError::Request(msg)) => mismatches.push(format!(
                    "{name}: expected a {want_type} error, got TemplateError::Request({msg:?})"
                )),
                Err(other) => mismatches.push(format!(
                    "{name}: expected TemplateError::Request({want_msg:?}), got {other:?}"
                )),
                Ok(got) => mismatches.push(format!(
                    "{name}: expected error {want_msg:?}, got Ok({})",
                    window(&got, 0)
                )),
            }
        } else {
            let want = case["text"].as_str().expect("a case carries its text");
            match result {
                Ok(got) if got == want => {}
                Ok(got) => {
                    let off = first_diff(want, &got);
                    mismatches.push(format!(
                        "{name}: wrong output, first differing byte at offset {off}\n  \
                         expected ...{}\n  got      ...{}",
                        window(want, off),
                        window(&got, off)
                    ));
                }
                Err(err) => {
                    mismatches.push(format!("{name}: expected Ok({}), got Err({err:?})", window(want, 0)));
                }
            }
        }
    }

    for mismatch in &mismatches {
        println!("{mismatch}");
    }
    assert_eq!(processed, cases.len(), "every corpus case was rendered");
    assert!(processed > 0, "no corpus case was rendered");
    assert!(
        mismatches.is_empty(),
        "{} of {} corpus cases mismatch the Python reference",
        mismatches.len(),
        cases.len()
    );
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in sha2::Sha256::digest(bytes) {
        write!(&mut out, "{byte:02x}").expect("writing into a String cannot fail");
    }
    out
}

fn first_diff(expected: &str, got: &str) -> usize {
    expected
        .as_bytes()
        .iter()
        .zip(got.as_bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| expected.len().min(got.len()))
}

fn window(s: &str, off: usize) -> String {
    let bytes = s.as_bytes();
    let lo = off.saturating_sub(40);
    let hi = bytes.len().min(off + 40);
    format!("{:?}", String::from_utf8_lossy(&bytes[lo..hi]))
}
