//! The build's UTF-8 template rule (design section 7) and the render
//! caps rule (design sections 3 and 10, test 5), over the smallest
//! Qwen-style tokenizer sections the server tests use:
//! `crates/flowtilla-server/tests/data/lc5b_tok` (byte alphabet at ids
//! 0..255, then the Qwen stop and marked controls as type-3 tokens).
//!
//! Every `FAMILIES` entry's kit accepts those sections, so every entry
//! is covered below: a `chat_template.jinja` section of invalid UTF-8
//! bytes must still build but give `render: None` (the blanket rule in
//! `DynFamily::build`, before any family's `render_model`), and a valid
//! Qwen3.5 template must give `render: Some(_)` whose `caps` is
//! `caps_json(&spec.caps)`. Qwen and Qwen4 are the exception: their
//! render caps stay the empty map (`rust_differs`, design section 3 -
//! filling them would change `/props` on the live Qwen4), asserted as
//! empty here rather than as `caps_json`.
//! For `hy4flash`, the valid template is prefixed with the official HYTK suffix
//! assignment because the Qwen3.5 template has no HYTK line and rendering needs one.

use std::collections::BTreeMap;
use std::path::Path;

use flowtilla_engine::basalt::render::caps_json;
use flowtilla_engine::family::{DynFamily, KitSettings};
use flowtilla_engine::shaping::AnswerRoom;
use flowtilla_families::registry::FAMILIES;

fn workspace_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The tiny tokenizer sections, keyed the way `kit::tokenizer_of` reads
/// them (unprefixed file names).
fn base_sections() -> BTreeMap<String, Vec<u8>> {
    let dir = workspace_root().join("crates/flowtilla-server/tests/data/lc5b_tok");
    let mut sections = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        let path = dir.join(name);
        match std::fs::read(&path) {
            Ok(bytes) => {
                sections.insert(name.to_string(), bytes);
            }
            Err(err) => panic!("reading {}: {err}", path.display()),
        }
    }
    sections
}

fn settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

/// The Qwen3.5 template, decoded from the `QWEN35_TEMPLATE` constant in
/// `crates/flowtilla-families/tests/registry.rs` (read from disk, never
/// typed here).
fn qwen35_template() -> String {
    let path = workspace_root().join("crates/flowtilla-families/tests/registry.rs");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) => panic!("reading {}: {err}", path.display()),
    };
    let Some(after_name) = text.find("const QWEN35_TEMPLATE") else {
        panic!("no QWEN35_TEMPLATE in {}", path.display());
    };
    let Some(open) = text[after_name..].find('"') else {
        panic!("QWEN35_TEMPLATE has no string literal");
    };
    let body = &text[after_name + open + 1..];
    let mut decoded = String::new();
    let mut chars = body.chars();
    loop {
        let Some(ch) = chars.next() else {
            panic!("QWEN35_TEMPLATE string literal is unterminated");
        };
        if ch == '"' {
            break;
        }
        if ch != '\\' {
            decoded.push(ch);
            continue;
        }
        let Some(esc) = chars.next() else {
            panic!("QWEN35_TEMPLATE string literal ends in a backslash");
        };
        match esc {
            'n' => decoded.push('\n'),
            'r' => decoded.push('\r'),
            't' => decoded.push('\t'),
            '\\' => decoded.push('\\'),
            '"' => decoded.push('"'),
            '\'' => decoded.push('\''),
            '0' => decoded.push('\0'),
            'u' => {
                let mut hex = String::new();
                assert_eq!(chars.next(), Some('{'), "unsupported unicode escape in QWEN35_TEMPLATE");
                for next in chars.by_ref() {
                    if next == '}' {
                        break;
                    }
                    hex.push(next);
                }
                let code = match u32::from_str_radix(&hex, 16) {
                    Ok(code) => code,
                    Err(err) => panic!("bad \\u escape {hex:?}: {err}"),
                };
                match char::from_u32(code) {
                    Some(ch) => decoded.push(ch),
                    None => panic!("bad \\u escape {hex:?}: no such char"),
                }
            }
            other => panic!("unsupported escape \\{other} in QWEN35_TEMPLATE"),
        }
    }
    decoded
}

#[test]
fn invalid_utf8_template_gives_no_render_and_valid_template_gives_the_right_caps() {
    let mut failures: Vec<String> = Vec::new();
    let mut refused: Vec<String> = Vec::new();

    for family in FAMILIES {
        let name = family.spec().name;

        let mut invalid = base_sections();
        invalid.insert("chat_template.jinja".to_string(), vec![0xff, 0xfe]);
        match family.build(&invalid, settings()) {
            Ok(built) => {
                if built.render.is_some() {
                    failures.push(format!(
                        "{name}: invalid-UTF-8 template gave render: Some(_), None was expected"
                    ));
                }
            }
            Err(err) => refused.push(format!("{name}: invalid-UTF-8 build refused: {err}")),
        }

        let mut valid = base_sections();
        let template = if name == "hy4flash" {
            format!("{{%- set HYTK = ':opensource' %}}{}", qwen35_template())
        } else {
            qwen35_template()
        };
        valid.insert("chat_template.jinja".to_string(), template.into_bytes());
        match family.build(&valid, settings()) {
            Ok(built) => match built.render {
                Some(render) => {
                    if name == "qwen" || name == "qwen4" {
                        // rust_differs: design section 3, Qwen and Qwen4
                        // keep the empty render caps through phase 2.
                        if !render.caps.is_empty() {
                            failures.push(format!(
                                "{name}: valid template gave render caps {:?}, empty was expected",
                                render.caps
                            ));
                        }
                    } else {
                        let expected = caps_json(&family.spec().caps);
                        if render.caps != expected {
                            failures.push(format!(
                                "{name}: valid template gave render caps {:?}, {expected:?} was expected",
                                render.caps
                            ));
                        }
                    }
                }
                None => failures.push(format!(
                    "{name}: valid Qwen3.5 template gave render: None, Some(_) was expected"
                )),
            },
            Err(err) => refused.push(format!("{name}: valid-template build refused: {err}")),
        }
    }

    // Every entry's kit accepts the lc5b_tok sections, so no refusal is
    // expected; a refusal here means the coverage above silently shrank.
    if !refused.is_empty() {
        failures.push(format!("kit refused the lc5b_tok sections:\n{}", refused.join("\n")));
    }
    assert!(
        failures.is_empty(),
        "UTF-8 template rule / render caps fail in {} place(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn dyn_family_render_model_refuses_a_non_utf8_template_directly() {
    // DeepSeek41's `Family::render_model` ignores the sections and always
    // answers `Some`, so a `None` here is the `DynFamily::render_model`
    // UTF-8 gate alone, not the family's own template handling.
    let Some(family) = FAMILIES.iter().find(|family| family.spec().name == "deepseek41") else {
        panic!("FAMILIES holds deepseek41");
    };
    let mut invalid = base_sections();
    invalid.insert("chat_template.jinja".to_string(), vec![0xff, 0xfe]);
    let built = match family.build(&base_sections(), settings()) {
        Ok(built) => built,
        Err(err) => panic!("deepseek41 builds the lc5b_tok sections: {err}"),
    };
    assert!(
        DynFamily::render_model(*family, built.tok, &invalid).is_none(),
        "a present non-UTF-8 chat_template.jinja gives DynFamily::render_model None"
    );
}
