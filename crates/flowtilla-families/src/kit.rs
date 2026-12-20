use std::collections::BTreeMap;
use std::path::PathBuf;

use flowtilla_engine::family::KitError;
use flowtilla_models::bpe::{Bpe, BpeError};
use serde_json::Value;

/// The tokenizer sections the kits must hold: Python's `TOKENIZER_NEEDED`
/// (`basalt @ 0db0a4faa, serve/server.py 351`); `tokenizer.json` is not
/// needed - the Python reads its `pre` from it only when the pack has it,
/// defaulting to `"qwen35"` when it does not (`serve/server.py 365`).
pub const TOKENIZER_NEEDED: [&str; 3] = ["vocab.json", "merges.txt", "token_type.json"];

/// The `Bpe` the sections describe, leaked ONCE (the kits' one leak: see
/// [`crate::qwen4::engines::basalt::shape_model`]'s docs), plus the `pre` `tokenizer.json` names
/// (`basalt @ 0db0a4faa, serve/server.py 354-366` `tokenizer_of`: the
/// `TOKENIZER_NEEDED` files and the `pre`, defaulting to `"qwen35"` when
/// `tokenizer.json` is absent or names no string `pre`).
///
/// # Errors
///
/// [`KitError::Missing`] when a `TOKENIZER_NEEDED` section is not in the
/// map; [`KitError::Unreadable`] when a section is not UTF-8;
/// [`KitError::BadJson`] when `tokenizer.json` is not JSON;
/// [`KitError::UnsupportedPre`] when the tokenizer refuses the `pre`;
/// [`KitError::Tokenizer`] when the sections do not build a `Bpe`.
pub fn tokenizer_of(tokenizer: &BTreeMap<String, Vec<u8>>) -> Result<(&'static Bpe, String), KitError> {
    // build_model (basalt @ 0db0a4faa, serve/server.py 427-431): a pack
    // without a `TOKENIZER_NEEDED` section is refused with Python's
    // `tokenizer missing: <names>`, the missing names joined by ", ".
    let missing: Vec<String> = TOKENIZER_NEEDED
        .iter()
        .copied()
        .filter(|name| !tokenizer.contains_key(*name))
        .map(str::to_string)
        .collect();
    if !missing.is_empty() {
        return Err(KitError::Missing(missing));
    }
    // The three sections as text: the pack carries them as bytes, the
    // Python decodes them as UTF-8 (`serve/server.py 359-364`).
    let read = |name: &str| -> Result<String, KitError> {
        let Some(bytes) = tokenizer.get(name) else {
            return Err(KitError::Missing(vec![name.to_string()]));
        };
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| KitError::Unreadable {
                file: PathBuf::from(name),
                source: std::io::Error::new(std::io::ErrorKind::InvalidData, e),
            })
    };
    let vocab = read(TOKENIZER_NEEDED[0])?;
    let merges = read(TOKENIZER_NEEDED[1])?;
    let token_type = read(TOKENIZER_NEEDED[2])?;

    // The `pre` field, `serve/server.py 365`: `.get("pre", "qwen35")` - a
    // missing or non-string `pre` is the Python's `"qwen35"` default, and a
    // pack without `tokenizer.json` at all reads the same default.
    let pre = match tokenizer.get("tokenizer.json") {
        Some(bytes) => {
            let value: Value = serde_json::from_slice(bytes).map_err(|e| KitError::BadJson {
                file: PathBuf::from("tokenizer.json"),
                message: e.to_string(),
            })?;
            value.get("pre").and_then(Value::as_str).unwrap_or("qwen35").to_owned()
        }
        None => "qwen35".to_owned(),
    };

    // The tokenizer decides which pres it covers (`Bpe::from_parts`,
    // `flowtilla-models/src/bpe.rs`): its `UnsupportedPre` refusal maps
    // unchanged here, and the kit never hard-codes the list (integrator
    // decision 2026-12-10: more pres are coming, joyai-llm in MF2b).
    let bpe = match Bpe::from_parts(&vocab, &merges, &token_type, &pre) {
        Ok(bpe) => bpe,
        Err(BpeError::UnsupportedPre(pre)) => return Err(KitError::UnsupportedPre(pre)),
        Err(e) => return Err(KitError::Tokenizer(e)),
    };
    // The one leak of the kits: see [`crate::qwen4::engines::basalt::shape_model`]'s docs (the same
    // `Box::leak` the ShapeModel's `tok` doc names for the start-up wiring).
    Ok((Box::leak(Box::new(bpe)), pre))
}

/// The pack's `chat_template.jinja` section as UTF-8, `None` if the section
/// is absent or not UTF-8.
#[must_use]
pub fn template_of(sections: &BTreeMap<String, Vec<u8>>) -> Option<&str> {
    sections
        .get("chat_template.jinja")
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
}

/// The dialect's stop texts encoded `parse_special=True` into ids (the
/// `stop_ids` property, `basalt @ 0db0a4faa, serve/service.py 156-161`):
/// [`crate::qwen::engines::basalt::STOP_TEXTS`] the way both ported Qwen dialects spell them, and
/// [`crate::deepseek41::engines::basalt::DEEPSEEK41_STOP_TEXTS`] for `DeepSeek41`'s one `EOS`.
///
/// # Errors
///
/// [`KitError::Tokenizer`] when a stop text does not encode.
pub fn stop_ids_of(tok: &Bpe, texts: &[&str]) -> Result<Vec<u32>, KitError> {
    let mut stop_ids: Vec<u32> = Vec::with_capacity(texts.len());
    for text in texts {
        stop_ids.extend(tok.encode(text, true, &[], &[]).map_err(KitError::Tokenizer)?);
    }
    Ok(stop_ids)
}
