//! The test models' parts both `LE4b` render test files use whole (split out of
//! `render_helpers.rs` so neither file carries an unused helper): the Qwen
//! family's forced opening, the byte-per-char stand-in tokenizer and the two
//! dialects' effort hooks.

use flowtilla_models::bpe::{bytes_to_unicode, Bpe};

/// The Qwen family's forced opening (basalt @ 0db0a4faa, serve/models/qwen.py
/// 38-39): `CALL_START` plus the named function's opener, or just `CALL_START`
/// and a newline when no single tool is named.
pub fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{}\n<function={n}>\n", flowtilla_models::parse::CALL_START),
        _ => format!("{}\n", flowtilla_models::parse::CALL_START),
    }
}

// ------------------------------------------------------- the stand-in tokenizer

/// A byte-per-char stand-in tokenizer for the tests that do not assert ids:
/// every byte's `bytes_to_unicode` spelling is its own token (so any text
/// encodes without leaving the vocabulary) plus the two call tags as type-3
/// specials (so the forced opening matches them as literals, as the pack's
/// `token_type.json` does for `<tool_call>`). The ids it yields are not the
/// pack's; only the pack-gated test asserts ids, against this same API's
/// `encode`.
pub fn fake_bpe() -> Bpe {
    let table = bytes_to_unicode();
    let mut vocab = serde_json::Map::new();
    for (id, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::json!(id));
    }
    let tags = ["<tool_call>", "</tool_call>"];
    for (i, tag) in tags.iter().enumerate() {
        vocab.insert((*tag).to_string(), serde_json::json!(256 + i));
    }
    let mut types = vec![0i64; 256];
    types.extend(std::iter::repeat_n(3, tags.len()));
    Bpe::from_parts(
        &serde_json::Value::Object(vocab).to_string(),
        "a a",
        &serde_json::Value::Array(types.iter().map(|t| serde_json::json!(t)).collect::<Vec<_>>()).to_string(),
        "qwen4",
    )
    .expect("the stand-in vocabulary is well-formed")
}

// ----------------------------------------------------------- the effort hooks

/// The Qwen4 dialect's `effort_level` (basalt @ 0db0a4faa, serve/models/qwen4.py
/// 129-133) as `RenderModel::effort_level` takes it.
pub fn qwen4_effort(level: &str) -> Result<String, String> {
    flowtilla_models::qwen4_dialect::effort_level(&flowtilla_models::qwen4_dialect::EffortInput::Str(level.to_string()))
}

/// The base dialect's `effort_level` (basalt @ 0db0a4faa,
/// serve/models/__init__.py 53-57): a number is the dialect's `ValueError`
/// (the API carries a numeric level as its digits), high and max are the
/// template's xhigh, any other level stays as it is.
pub fn base_effort(level: &str) -> Result<String, String> {
    if level.parse::<i64>().is_ok() {
        return Err(format!(
            "unknown reasoning effort {level}: use none, low, medium, high or max"
        ));
    }
    Ok(if matches!(level, "high" | "max") {
        "xhigh"
    } else {
        level
    }
    .to_string())
}
