//! The start-up shaping kit of the Basalt arm (`LC5b`): the [`ShapeModel`]
//! handed to `shaper_sinks`, built the way the Python assembles the service's
//! tokenizer, dialect and marks at start-up.
//!
//! The Python reads its tokenizer from the pack's GGUF metadata
//! (`tokenizer_of`, `basalt @ 0db0a4faa, serve/server.py 351-366`); the
//! Basalt arm here gets the same four sections as files of a tokenizer dir:
//! `vocab.json`, `merges.txt`, `token_type.json` (`TOKENIZER_NEEDED`,
//! `serve/server.py 351`) and the `pre` field of `tokenizer.json`
//! (`serve/server.py 365`, defaulting to `"qwen35"` there).

use std::fmt;
use std::path::{Path, PathBuf};

use flowtilla_engine::shaping::{AnswerRoom, DialectTexts, ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::{Bpe, BpeError};
use flowtilla_models::qwen4_dialect::{mark, Qwen4Parser};
use serde_json::Value;

/// The tokenizer sections [`qwen4_shape_model`] reads from the dir: Python's
/// `TOKENIZER_NEEDED` plus the `tokenizer.json` whose `pre` picks the
/// pre-tokenizer (`basalt @ 0db0a4faa, serve/server.py 351-365`).
const KIT_FILES: [&str; 4] = ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"];

/// The tags the reply parser reads by id, in Python's `MARKED` order
/// (`basalt @ 0db0a4faa, serve/models/qwen4.py 18`); `Service.marks` encodes
/// each one and refuses a pack that has no control token for it
/// (`serve/service.py 136-147`).
const MARKED_TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// The dialect's stop texts as the qwen4 model spells them: `stop_texts =
/// (IM_END, "<|endoftext|>")` (`basalt @ 0db0a4faa, serve/models/qwen4.py
/// 12`), encoded `parse_special=True` into ids by the `stop_ids` property
/// (`serve/service.py 156-161`).
const STOP_TEXTS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// The service-side settings the kit copies into every request's shaping.
#[derive(Debug, Clone, Copy)]
pub struct KitSettings {
    /// `thinking_loop_tokens` (`basalt @ 0db0a4faa, serve/service.py 277`).
    pub thinking_loop_tokens: i64,
    /// `reasoning_budget_tokens` (`serve/service.py 274`): the default
    /// thinking budget; `Some(0)` (Python's `0`: none) is stored as `None`,
    /// the way `reasoning_budget` reads a `0` or less as none (S345-373).
    pub reasoning_budget_tokens: Option<i64>,
    /// `answer_room` (`serve/service.py 275`: `"auto"` or a fixed reserve).
    pub answer_room: AnswerRoom,
}

/// Why [`qwen4_shape_model`] cannot build the kit.
#[derive(Debug)]
pub enum KitError {
    /// A tokenizer file the dir must hold is missing or unreadable
    /// (`tokenizer_of` reads every `TOKENIZER_NEEDED` section,
    /// `basalt @ 0db0a4faa, serve/server.py 357-365`).
    Unreadable {
        /// The file that could not be read.
        file: PathBuf,
        /// The OS error.
        source: std::io::Error,
    },
    /// `tokenizer.json` is not the JSON object holding the `pre` field
    /// (`serve/server.py 365`).
    BadJson {
        /// The file that did not parse.
        file: PathBuf,
        /// Why it did not parse.
        message: String,
    },
    /// The pack's `pre` names a pre-tokenizer the tokenizer port does not
    /// cover: [`Bpe::from_parts`] refuses it ([`BpeError::UnsupportedPre`])
    /// and the kit maps that refusal unchanged. Which pres are allowed is the
    /// tokenizer's call (`flowtilla-models/src/bpe.rs`: `"qwen4"` and
    /// `"qwen35"` today), not this kit's - a new pre needs no change here
    /// (integrator decision 2026-12-10: more pres are coming, joyai-llm in
    /// `MF2b`).
    UnsupportedPre(String),
    /// The pack's `pre` is a pre-tokenizer the tokenizer builds, but this
    /// kit's shaping dialect is qwen4 only (`Qwen4Parser`, the qwen4 marks
    /// and the qwen4 stop texts): a pre whose dialect is not wired here gets
    /// its own refusal, with its own words. The pack's own dialect arrives
    /// with `PK1`/`PK2` (integrator decision 2026-12-10).
    NoDialect(String),
    /// The sections do not build a tokenizer (`Bpe::from_parts`).
    Tokenizer(BpeError),
    /// A tag the reply parser reads by id is not a single control token of
    /// this pack: Python's `ValueError` of the `marks` property
    /// (`basalt @ 0db0a4faa, serve/service.py 136-147`).
    TagNotControl(String),
}

impl fmt::Display for KitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable { file, source } => {
                write!(f, "the tokenizer file {} cannot be read: {source}", file.display())
            }
            Self::BadJson { file, message } => {
                write!(f, "the tokenizer file {} is not valid JSON: {message}", file.display())
            }
            Self::UnsupportedPre(pre) => {
                write!(f, "the pre-tokenizer {pre:?} is not supported by the tokenizer port")
            }
            Self::NoDialect(pre) => write!(
                f,
                "the pre-tokenizer {pre:?} has no shaping dialect wired yet (the pack's dialect arrives with PK1/PK2)"
            ),
            Self::Tokenizer(e) => write!(f, "the tokenizer files do not build a tokenizer: {e}"),
            Self::TagNotControl(tag) => {
                write!(
                    f,
                    "the tokenizer has no control token {tag:?}, which this model's replies are read by"
                )
            }
        }
    }
}

impl std::error::Error for KitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unreadable { source, .. } => Some(source),
            Self::Tokenizer(e) => Some(e),
            Self::BadJson { .. } | Self::UnsupportedPre(_) | Self::NoDialect(_) | Self::TagNotControl(_) => None,
        }
    }
}

/// Build the qwen4 shaping kit of one configured model from its tokenizer
/// dir: the `ShapeModel<Bpe, Qwen4Parser>` to hand to `shaper_sinks`.
///
/// The `Bpe` is leaked ONCE here (`Box::leak`): `ShapeModel.tok` is a
/// `&'static` borrow (the Shaper borrows the tokenizer for the life of a
/// reply), and the caller builds ONE kit per configured model at start-up and
/// reuses it for every request and every model reload - a reload must reuse
/// this same reference and never call this function twice for one dir.
///
/// # Errors
///
/// [`KitError::Unreadable`] when one of [`KIT_FILES`] is missing or
/// unreadable; [`KitError::BadJson`] when `tokenizer.json` is not a JSON
/// object; [`KitError::UnsupportedPre`] when the tokenizer refuses the `pre`
/// ([`BpeError::UnsupportedPre`], mapped unchanged); [`KitError::NoDialect`]
/// when the tokenizer builds the `pre` but no shaping dialect is wired for it
/// yet; [`KitError::Tokenizer`] when the sections do not build a `Bpe`;
/// [`KitError::TagNotControl`] when one of [`MARKED_TAGS`] is not a single
/// control token of the pack.
pub fn qwen4_shape_model(
    tokenizer_dir: &Path,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Qwen4Parser>, KitError> {
    // tokenizer_of (basalt @ 0db0a4faa, serve/server.py 357-365): the three
    // TOKENIZER_NEEDED sections and the tokenizer.json holding `pre`.
    let read = |name: &str| -> Result<String, KitError> {
        let file = tokenizer_dir.join(name);
        std::fs::read_to_string(&file).map_err(|e| KitError::Unreadable { file, source: e })
    };
    let vocab = read(KIT_FILES[0])?;
    let merges = read(KIT_FILES[1])?;
    let token_type = read(KIT_FILES[2])?;
    let tokenizer_json = read(KIT_FILES[3])?;

    // The `pre` field, `serve/server.py 365`: `.get("pre", "qwen35")` - a
    // missing or non-string `pre` is the Python's `"qwen35"` default, which
    // the tokenizer builds and the dialect check below then refuses.
    let value: Value = serde_json::from_str(&tokenizer_json).map_err(|e| KitError::BadJson {
        file: tokenizer_dir.join(KIT_FILES[3]),
        message: e.to_string(),
    })?;
    let pre = value.get("pre").and_then(Value::as_str).unwrap_or("qwen35");

    // The tokenizer decides which pres it covers (`Bpe::from_parts`,
    // `flowtilla-models/src/bpe.rs`): its `UnsupportedPre` refusal maps
    // unchanged here, and the kit never hard-codes the list (integrator
    // decision 2026-12-10: more pres are coming, joyai-llm in MF2b).
    let bpe = match Bpe::from_parts(&vocab, &merges, &token_type, pre) {
        Ok(bpe) => bpe,
        Err(BpeError::UnsupportedPre(pre)) => return Err(KitError::UnsupportedPre(pre)),
        Err(e) => return Err(KitError::Tokenizer(e)),
    };
    // This kit's dialect is qwen4 only (the `Qwen4Parser`, the qwen4 marks
    // and stop texts below): a pre the tokenizer builds but no shaping
    // dialect is wired for gets its own refusal; the pack's own dialect
    // arrives with `PK1`/`PK2`.
    if pre != "qwen4" {
        return Err(KitError::NoDialect(pre.to_string()));
    }
    // The one leak of the kit: see the fn docs (the same `Box::leak` the
    // ShapeModel's `tok` doc names for the start-up wiring).
    let tok: &'static Bpe = Box::leak(Box::new(bpe));

    // The stop ids: dialect stop_texts (serve/models/qwen4.py 12) encoded
    // parse_special=True into ids (serve/service.py 156-161).
    let mut stop_ids: Vec<u32> = Vec::with_capacity(STOP_TEXTS.len());
    for text in STOP_TEXTS {
        stop_ids.extend(tok.encode(text, true, &[], &[]).map_err(KitError::Tokenizer)?);
    }

    // Service.marks (serve/service.py 136-147): every marked tag must be
    // exactly one id AND differ from its parse_special=False encoding (the
    // same bytes either way means the pack has no control token for it); the
    // id maps to the tag's mark text (Python's LITERAL_TAGS, here
    // qwen4_dialect::mark, the MARK dict of serve/models/qwen4.py 19).
    let mut marks = std::collections::HashMap::new();
    for tag in MARKED_TAGS {
        let ids = tok.encode(tag, true, &[], &[]).map_err(KitError::Tokenizer)?;
        let plain = tok.encode(tag, false, &[], &[]).map_err(KitError::Tokenizer)?;
        if ids.len() != 1 || ids == plain {
            return Err(KitError::TagNotControl(tag.to_string()));
        }
        let text = mark(tag).map_or_else(|| tag.to_string(), String::from);
        marks.insert(ids[0], text);
    }

    Ok(ShapeModel {
        tok,
        dialect: ShapeDialect {
            // The qwen4 close texts (serve/models/qwen4.py 113-114).
            texts: DialectTexts::qwen4(),
            stop_ids,
            // The base-class defaults (serve/models/__init__.py 24-26): the
            // qwen4 dialect sets none of the three.
            reasoning_ban: String::new(),
            forced_call_ends_reply: false,
            no_think_lead: String::new(),
        },
        marks,
        // The model's parser factory, `Qwen4.parser` (serve/models/qwen4.py
        // 126-127).
        parser: Qwen4Parser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the per-request
            // grammar flag is overwritten by the sink mapping (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant for qwen4: its `reasoning_ban` is
            // empty, so the S2241-2245 ban never asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277): the loop
        // length and answer room as they are; a 0 default budget is no
        // default (S274's `0: none`, read as none by reasoning_budget
        // S345-373).
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}
