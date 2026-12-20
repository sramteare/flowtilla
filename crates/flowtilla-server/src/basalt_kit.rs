//! The start-up shaping kit of the Basalt arm (`LC5b`, `PK2`): the
//! [`ShapeModel`] handed to `shaper_sinks`, built the way the Python
//! assembles the service's tokenizer, dialect and marks at start-up.
//!
//! The Python reads its tokenizer from the model file's sections
//! (`tokenizer_of`, `basalt @ 0db0a4faa, serve/server.py 354-366`); the
//! Basalt arm here gets the same sections as a file-name -> bytes map off
//! `PackInfo::tokenizer`: `vocab.json`, `merges.txt`, `token_type.json`
//! (`TOKENIZER_NEEDED`, `serve/server.py 351`) and the `pre` field of
//! `tokenizer.json` (`serve/server.py 365`, defaulting to `"qwen35"` there).
//! The kits over `Bpe` - `dialect_for` picks one from the pack
//! (`serve/server.py` 495-498): [`qwen4_shape_model`] over `Qwen4Parser`
//! and [`qwen_shape_model`] over `OutputParser`; [`deepseek41_shape_model`]
//! (`PK3b`) is the `DeepSeek41` kit over `DeepseekParser`,
//! [`gemma4_shape_model`] (P4) the `Gemma4` kit over `Gemma4Parser`, and
//! [`museglimmer_shape_model`] is the `MuseGlimmer` kit over `GlimmerParser`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};

use flowtilla_engine::basalt::pack::{dialect_for, pack_info, DialectKind, Pack};
use flowtilla_engine::basalt::render::{
    deepseek41, gemma4, museglimmer, qwen4_effort_hook, RenderModel, RenderTemplate,
};
use flowtilla_engine::shaping::{AnswerRoom, DialectTexts, ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::{Bpe, BpeError};
use flowtilla_models::deepseek41_dialect::DeepseekParser;
use flowtilla_models::gemma4_dialect::Gemma4Parser;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use flowtilla_models::museglimmer_dialect::GlimmerParser;
use flowtilla_models::parse::{OutputParser, CALL_START};
use flowtilla_models::qwen4_dialect::{mark, EffortInput, Qwen4Parser};
use flowtilla_models::qwen4_encoding::EncodeOptions;
use serde_json::{Map, Value};

/// The tokenizer sections the kits must hold: Python's `TOKENIZER_NEEDED`
/// (`basalt @ 0db0a4faa, serve/server.py 351`); `tokenizer.json` is not
/// needed - the Python reads its `pre` from it only when the pack has it,
/// defaulting to `"qwen35"` when it does not (`serve/server.py 365`).
const TOKENIZER_NEEDED: [&str; 3] = ["vocab.json", "merges.txt", "token_type.json"];

/// The tags the reply parser reads by id, in Python's `MARKED` order
/// (`basalt @ 0db0a4faa, serve/models/qwen4.py 18`); `Service.marks` encodes
/// each one and refuses a pack that has no control token for it
/// (`serve/service.py 136-147`).
const MARKED_TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// The dialect's stop texts both ported Qwen dialects spell: `stop_texts =
/// (IM_END, "<|endoftext|>")` (`basalt @ 0db0a4faa, serve/models/qwen4.py
/// 12` and `serve/models/qwen.py 12`, `IM_END = "<|im_end|>"` being
/// `serve/util/text.py 7`), encoded `parse_special=True` into ids by the
/// `stop_ids` property (`serve/service.py 156-161`).
const STOP_TEXTS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// The `DeepSeek41` dialect's stop texts (`basalt @ 0db0a4faa,
/// serve/models/deepseek41.py` 256: `stop_texts = (EOS,)`, the encoder's
/// `<｜end▁of▁sentence｜>`; MF2's `deepseek41_dialect::STOP_TEXTS`), encoded
/// `parse_special=True` into ids the same way.
const DEEPSEEK41_STOP_TEXTS: [&str; 1] = [flowtilla_models::deepseek41_dialect::EOS];

/// The `Gemma4` dialect's stop texts (`basalt @ 0db0a4faa,
/// serve/models/gemma4.py` 390: `stop_texts = (END_TURN, EOS, RESPONSE)` - the
/// turn's end, the end of text and the wait for the calls' results;
/// `gemma4_dialect::STOP_TEXTS`), encoded `parse_special=True` into ids the
/// same way.
const GEMMA4_STOP_TEXTS: [&str; 3] = [
    flowtilla_models::gemma4_dialect::END_TURN,
    flowtilla_models::gemma4_dialect::EOS,
    flowtilla_models::gemma4_dialect::RESPONSE,
];

/// The `MuseGlimmer` dialect's stop texts (`basalt @ v0.10.0,
/// serve/models/museglimmer.py` 239: `stop_texts = (EOT, END_TEXT)`, the
/// `museglimmer_dialect::EOT` `<|eot|>` and `museglimmer_dialect::END_TEXT`
/// `<|end_of_text|>`), encoded `parse_special=True` into ids the same way -
/// in that order, `EOT` first.
const MUSEGLIMMER_STOP_TEXTS: [&str; 2] = [
    flowtilla_models::museglimmer_dialect::EOT,
    flowtilla_models::museglimmer_dialect::END_TEXT,
];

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
    /// The pack's sections miss a `TOKENIZER_NEEDED` file: Python's
    /// `ModelError` of `build_model` (`basalt @ 0db0a4faa,
    /// serve/server.py 428-431`: `tokenizer missing: <names>`, the missing
    /// `TOKENIZER_NEEDED` names joined by ", ").
    Missing(Vec<String>),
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
            Self::Missing(names) => write!(f, "tokenizer missing: {}", names.join(", ")),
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
            Self::Missing(_)
            | Self::BadJson { .. }
            | Self::UnsupportedPre(_)
            | Self::NoDialect(_)
            | Self::TagNotControl(_) => None,
        }
    }
}

/// The `Bpe` the sections describe, leaked ONCE (the kits' one leak: see
/// [`qwen4_shape_model`]'s docs), plus the `pre` `tokenizer.json` names
/// (`basalt @ 0db0a4faa, serve/server.py 354-366` `tokenizer_of`: the
/// `TOKENIZER_NEEDED` files and the `pre`, defaulting to `"qwen35"` when
/// `tokenizer.json` is absent or names no string `pre`).
fn tokenizer_of(tokenizer: &BTreeMap<String, Vec<u8>>) -> Result<(&'static Bpe, String), KitError> {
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
    // The one leak of the kits: see [`qwen4_shape_model`]'s docs (the same
    // `Box::leak` the ShapeModel's `tok` doc names for the start-up wiring).
    Ok((Box::leak(Box::new(bpe)), pre))
}

/// The dialect's stop texts encoded `parse_special=True` into ids (the
/// `stop_ids` property, `basalt @ 0db0a4faa, serve/service.py 156-161`):
/// [`STOP_TEXTS`] the way both ported Qwen dialects spell them, and
/// [`DEEPSEEK41_STOP_TEXTS`] for `DeepSeek41`'s one `EOS`.
fn stop_ids_of(tok: &Bpe, texts: &[&str]) -> Result<Vec<u32>, KitError> {
    let mut stop_ids: Vec<u32> = Vec::with_capacity(texts.len());
    for text in texts {
        stop_ids.extend(tok.encode(text, true, &[], &[]).map_err(KitError::Tokenizer)?);
    }
    Ok(stop_ids)
}

/// Build the qwen4 shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, Qwen4Parser>` to hand to
/// `shaper_sinks`.
///
/// The `Bpe` is leaked ONCE here (`Box::leak`): `ShapeModel.tok` is a
/// `&'static` borrow (the Shaper borrows the tokenizer for the life of a
/// reply), and the caller builds ONE kit per configured model at start-up and
/// reuses it for every request and every model reload - a reload must reuse
/// this same reference and never call this function twice for one pack.
///
/// # Errors
///
/// [`KitError::Missing`] when a [`TOKENIZER_NEEDED`] section is not in the
/// map; [`KitError::BadJson`] when `tokenizer.json` is not a JSON object;
/// [`KitError::UnsupportedPre`] when the tokenizer refuses the `pre`
/// ([`BpeError::UnsupportedPre`], mapped unchanged); [`KitError::NoDialect`]
/// when the tokenizer builds the `pre` but this kit's shaping dialect is
/// qwen4 only; [`KitError::Tokenizer`] when the sections do not build a
/// `Bpe`; [`KitError::TagNotControl`] when one of [`MARKED_TAGS`] is not a
/// single control token of the pack.
pub fn qwen4_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Qwen4Parser>, KitError> {
    let (tok, pre) = tokenizer_of(tokenizer)?;
    // This kit's dialect is qwen4 only (the `Qwen4Parser`, the qwen4 marks
    // and stop texts below): a pre the tokenizer builds but this kit cannot
    // shape gets its own refusal. Which dialect a model runs is `dialect_for`'s
    // call (`PK2`, `serve/server.py 495-498`); this kit only answers the
    // qwen4 one.
    if pre != "qwen4" {
        return Err(KitError::NoDialect(pre));
    }
    let stop_ids = stop_ids_of(tok, &STOP_TEXTS)?;

    // Service.marks (serve/service.py 136-147): every marked tag must be
    // exactly one id AND differ from its parse_special=False encoding (the
    // same bytes either way means the pack has no control token for it); the
    // id maps to the tag's mark text (Python's LITERAL_TAGS, here
    // qwen4_dialect::mark, the MARK dict of serve/models/qwen4.py 19).
    let mut marks = HashMap::new();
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

/// The Qwen4 dialect's `forced_opening` (`basalt @ 0db0a4faa, serve/models/qwen.py`
/// 38-39): `CALL_START + "\n<function=" + name + ">\n"` when a single tool is
/// named (a non-empty name), `CALL_START + "\n"` otherwise.
fn qwen4_forced_opening(name: Option<&str>) -> String {
    match name.filter(|name| !name.is_empty()) {
        Some(name) => format!("{CALL_START}\n<function={name}>\n"),
        None => format!("{CALL_START}\n"),
    }
}

/// One Qwen4 model's chat render: the dialect's six values (`basalt @
/// 0db0a4faa, serve/models/qwen4.py` 109-133, `serve/models/qwen.py` 38-39,
/// `serve/models/__init__.py` 24-38) over the model's own leaked tokenizer -
/// the [`RenderModel`] `ServedBasalt::with_render` takes (the C1a hook).
fn qwen4_render_model(tok: &'static Bpe) -> RenderModel {
    RenderModel {
        // `Qwen4Template()`: the segment encoder's default keyword options
        // (`serve/models/qwen4.py` 35-58).
        template: RenderTemplate::Qwen4(EncodeOptions::default()),
        tok,
        // `no_think_lead` "" (`serve/models/__init__.py` 26): the Qwen
        // family's lead, which Qwen4 does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/qwen.py` 38-39).
        forced_opening: qwen4_forced_opening,
        // `fit_max_tokens` false: Python's default; the config cannot set it
        // yet.
        fit_max_tokens: false,
        // `effort_level` (`serve/models/qwen4.py` 129-133).
        effort_level: qwen4_effort_hook,
        // `minimal_off` true: `minimal_effort = False`
        // (`serve/models/__init__.py` 38), not overridden by Qwen4.
        minimal_off: true,
        literal_tags: Vec::new(),
        // The Qwen4 caps are not ported yet (no constant over MF2's values):
        // the empty map is today's answer, and the facts table carries no
        // entry for it.
        caps: Map::new(),
    }
}

/// The pack's dialect and template text (`basalt @ 0db0a4faa,
/// serve/server.py` 494-496): the pack's `tokenizer/chat_template.jinja`
/// section as UTF-8 when the pack has it - a read or UTF-8 failure refuses
/// the whole answer - and `dialect_for(arch, template, chat_protocol)` over
/// the pack's arch and chat protocol.
///
/// Only the header and the index are read at [`Pack::open`], the small `meta`
/// section at [`pack_info`], and the template section when the pack has one -
/// never the tensors.
fn pack_dialect(pack: &Path) -> Option<(DialectKind, Option<String>)> {
    let pack = Pack::open(pack).ok()?;
    let info = pack_info(&pack, None).ok()?;
    // The pack's template (`serve/server.py` 494-495): the
    // `tokenizer/chat_template.jinja` section as UTF-8 when the pack has it;
    // a read or UTF-8 failure refuses the whole answer.
    let template = if pack.section("tokenizer/chat_template.jinja").is_some() {
        Some(String::from_utf8(pack.read("tokenizer/chat_template.jinja").ok()?).ok()?)
    } else {
        None
    };
    // `serve/server.py` 496-497: the dialect per model from the pack.
    let dialect = dialect_for(info.arch.as_deref(), template.as_deref(), info.chat_protocol.as_deref()).ok()?;
    Some((dialect, template))
}

/// The chat render of a Qwen4 pack, `None` for anything else.
///
/// Python picks the dialect per model from the pack (`basalt @ 0db0a4faa,
/// serve/server.py` 494-498): the template is the pack's `chat_template.jinja`
/// when it has one - the bundled `serve/chat_template.jinja` is NOT a Qwen4
/// template, so a pack without the section decides exactly as if `template`
/// were `None` - and `dialect_for(arch, template, chat_protocol)` answers.
/// This port reads the pack's template section the same way, asks [`dialect_for`]
/// the same question, and answers the [`RenderModel`] only for
/// [`DialectKind::Qwen4`]: any other dialect (`Qwen`, a known-but-unported
/// architecture, an unknown one) or a pack this cannot read gets no render, so
/// its message lists stay refused until that dialect is ported.
#[must_use]
pub fn qwen4_render_of(pack: &Path, tok: &'static Bpe) -> Option<RenderModel> {
    let (dialect, _template) = pack_dialect(pack)?;
    // `serve/server.py` 496-498: the dialect per model from the pack; only
    // Qwen4's answer gets a render here.
    if dialect == DialectKind::Qwen4 {
        Some(qwen4_render_model(tok))
    } else {
        None
    }
}

/// Build the plain Qwen shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, OutputParser>` the Qwen dialect
/// shapes with (`basalt @ 0db0a4faa, serve/models/qwen.py 9-31`: the
/// `OutputParser` of its `parser` (27-28), its `(IM_END, "<|endoftext|>")`
/// `stop_texts` (12), and NO `marked_controls` of its own - the base class's
/// empty tuple (`serve/models/__init__.py 35`) - so `Service.marks`
/// (`serve/service.py 136-147`) is empty for every Qwen model).
///
/// The one leak is the same as [`qwen4_shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`qwen4_shape_model`] minus [`KitError::NoDialect`] and
/// [`KitError::TagNotControl`]: the Qwen dialect reads no marked tag, and
/// the pre check is the dialect's call (`dialect_for`, `PK2`), not this
/// kit's - every pre the tokenizer builds is a Qwen pre here.
pub fn qwen_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, OutputParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        dialect: ShapeDialect {
            // The Qwen close texts (serve/models/qwen.py 13-14, over the
            // base class: no answer lead and two call newlines).
            texts: DialectTexts::qwen(),
            stop_ids,
            // The base-class defaults (serve/models/__init__.py 24-26): the
            // Qwen dialect sets none of the three.
            reasoning_ban: String::new(),
            forced_call_ends_reply: false,
            no_think_lead: String::new(),
        },
        // The Qwen dialect marks nothing: `marked_controls` is the base
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Qwen.parser` (serve/models/qwen.py
        // 27-28): the plain `OutputParser`.
        parser: OutputParser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the Qwen dialect's
            // `reasoning_ban` is empty (serve/models/__init__.py 24), so the
            // S2241-2245 ban never asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`qwen4_shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// The Qwen dialect's `effort_level` (`basalt @ 0db0a4faa,
/// serve/models/__init__.py` 53-57, the base class Qwen does not override):
/// the frontend's level as this model's template takes it, through
/// `flowtilla_models::qwen_dialect::effort_level` of [`EffortInput::Str`]
/// (the module path: the name `effort_level` here is Qwen4's); the `Err` is
/// Python's `ValueError`, which a string level never raises.
fn qwen_effort(level: &str) -> Result<String, String> {
    flowtilla_models::qwen_dialect::effort_level(&EffortInput::Str(level.to_string()))
}

/// Build the DeepSeek-V4.1 shaping kit of one configured model from its
/// pack's tokenizer sections: the `ShapeModel<Bpe, DeepseekParser>` the
/// `DeepSeek41` dialect shapes with (`basalt @ 0db0a4faa,
/// serve/models/deepseek41.py` 237-268: the `DeepseekParser` of its
/// `parser` (264-265), its `(EOS,)` `stop_texts` (256), its
/// `forced_call_ends_reply` (258) and `nothink_lead` (259), and NO
/// `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks`
/// (`serve/service.py` 136-147) is empty for every `DeepSeek41` model).
///
/// The one leak is the same as [`qwen4_shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`qwen_shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `DeepSeek41` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`, `PK3a`: the arch
/// `deepseek41` decides), not this kit's - every pre the tokenizer builds is
/// a `DeepSeek41` pre here, exactly as every pre is a Qwen pre there.
pub fn deepseek41_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, DeepseekParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &DEEPSEEK41_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The DeepSeek41 dialect's values (`ShapeDialect::deepseek41`: the
        // MF2 constants over the base class) with these stop ids.
        dialect: ShapeDialect::deepseek41(stop_ids),
        // The DeepSeek41 dialect marks nothing: `marked_controls` is the
        // base class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `DeepSeek41.parser`
        // (serve/models/deepseek41.py 264-265): the `DeepseekParser`.
        parser: DeepseekParser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the DeepSeek41
            // dialect's `reasoning_ban` is empty (the base class,
            // serve/models/__init__.py 24), so the S2241-2245 ban never
            // asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`qwen4_shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// Build the Gemma 4 shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, Gemma4Parser>` the `Gemma4`
/// dialect shapes with (`basalt @ 0db0a4faa, serve/models/gemma4.py`
/// 388-420: the `Gemma4Parser` of its `parser` (419-420), its
/// `(END_TURN, EOS, RESPONSE)` `stop_texts` (390), its `call_newlines` 0
/// (392), and NO `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks` (`serve/service.py`
/// 136-147) is empty for every `Gemma4` model).
///
/// The one leak is the same as [`qwen4_shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`qwen_shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `Gemma4` dialect reads no marked tag either, and the
/// pre check is the dialect's call (`dialect_for`, P4: the arch `gemma4`
/// decides), not this kit's - every pre the tokenizer builds is a `Gemma4`
/// pre here, exactly as every pre is a Qwen pre there. (The `gemma4` pack's
/// own pre - the Python's `SentencePiece` path, `tools/tokenizer.py` 88 - is
/// the tokenizer port's refusal, [`KitError::UnsupportedPre`], until that
/// path lands.)
pub fn gemma4_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Gemma4Parser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &GEMMA4_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The Gemma4 dialect's values (`ShapeDialect::gemma4`: the P4
        // constants over the base class) with these stop ids.
        dialect: ShapeDialect::gemma4(stop_ids),
        // The Gemma4 dialect marks nothing: `marked_controls` is the base
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Gemma4.parser`
        // (serve/models/gemma4.py 419-420): the `Gemma4Parser`.
        parser: Gemma4Parser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the Gemma4 dialect's
            // `reasoning_ban` is empty (the base class,
            // serve/models/__init__.py 24), so the S2241-2245 ban never
            // asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`qwen4_shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// Build the Muse Glimmer shaping kit of one configured model from its
/// pack's tokenizer sections: the `ShapeModel<Bpe, GlimmerParser>` the
/// `MuseGlimmer` dialect shapes with (`basalt @ v0.10.0,
/// serve/models/museglimmer.py` 237-243: the `GlimmerParser` of its
/// `parser`, its `(EOT, END_TEXT)` `stop_texts` (239), and NO
/// `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks`
/// (`serve/service.py` 136-147) is empty for every `MuseGlimmer` model).
///
/// The one leak is the same as [`qwen4_shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`qwen_shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `MuseGlimmer` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`, `PK3a`: the arch
/// `museglimmer` decides), not this kit's - every pre the tokenizer builds is
/// a `MuseGlimmer` pre here, exactly as every pre is a Qwen pre there.
pub fn museglimmer_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, GlimmerParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &MUSEGLIMMER_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The MuseGlimmer dialect's values (`ShapeDialect::museglimmer`: the
        // v0.10.0 constants over the base class) with these stop ids.
        dialect: ShapeDialect::museglimmer(stop_ids),
        // The MuseGlimmer dialect marks nothing: `marked_controls` is the
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `MuseGlimmer.parser`
        // (serve/models/museglimmer.py 237-243): the `GlimmerParser`.
        parser: GlimmerParser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the MuseGlimmer
            // dialect's `reasoning_ban` is empty (the base class,
            // serve/models/__init__.py 24), so the S2241-2245 ban never
            // asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`qwen4_shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// One Qwen-dialect model's chat render: the pack's own Jinja chat template
/// and the Qwen dialect's values (`basalt @ 0db0a4faa, serve/models/qwen.py`
/// 11-39, `serve/models/__init__.py` 24-38, `serve/service.py` 181) over the
/// model's own leaked tokenizer. A template that does not compile gets no
/// render: Python's `Qwen.template(source)` is `frontend.ChatTemplate(source)`
/// (`serve/models/qwen.py`), and the compile happens the same way here
/// ([`ChatTemplate::new`]).
fn qwen_render_model(tok: &'static Bpe, template_source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(template_source).ok()?;
    // `serve/service.py` 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        // `Qwen.template(source) = frontend.ChatTemplate(source)`
        // (`serve/models/qwen.py`): the pack's own Jinja template.
        template: RenderTemplate::Jinja(template),
        tok,
        // `nothink_lead` "" (`serve/models/__init__.py` 26): the Qwen
        // family's lead, which Qwen does not set.
        no_think_lead: String::new(),
        // `forced_opening` (`serve/models/qwen.py` 38-39).
        forced_opening: flowtilla_models::qwen_dialect::forced_opening,
        // `fit_max_tokens` false: Python's default; the config cannot set it
        // yet.
        fit_max_tokens: false,
        // `effort_level` (the base class, `serve/models/__init__.py` 53-57).
        effort_level: qwen_effort,
        // `minimal_off` true: `minimal_effort = False`
        // (`serve/models/__init__.py` 38), not overridden by Qwen.
        minimal_off: true,
        literal_tags: flowtilla_models::qwen_dialect::literal_tags(&refs),
        // The Qwen caps are not wired into the facts table yet: the empty map
        // is today's answer.
        caps: Map::new(),
    })
}

/// The chat render of a pack by the pack's dialect, as Python picks it
/// (`basalt @ 0db0a4faa, serve/server.py` 494-498): the template is the
/// pack's `chat_template.jinja` when it has one, then
/// `dialect_for(arch, template, chat_protocol)` answers. Qwen4 keeps the
/// Qwen4 render ([`qwen4_render_of`]'s); the Qwen dialect gets
/// [`qwen_render_model`] over the pack's own template;
/// `DeepSeek41` gets the `DeepseekTemplate` render
/// ([`deepseek41::render_model`], which ignores the pack's template as
/// Python's `DeepSeek41.template` does, serve/models/deepseek41.py 260-261);
/// `Gemma4` gets [`gemma4::render_model`] over the pack's own template;
/// `MuseGlimmer` gets [`museglimmer::render_model`] over the pack's own
/// template (Python's `MuseGlimmer.template(source)` compiles it,
/// serve/models/museglimmer.py 274-275), so a template-less `MuseGlimmer`
/// pack gets no render either; a template-less Qwen, Gemma or `MuseGlimmer`
/// pack or any other answer gets no render, so its message lists stay
/// refused.
#[must_use]
pub fn render_of(pack: &Path, tok: &'static Bpe) -> Option<RenderModel> {
    let (dialect, template) = pack_dialect(pack)?;
    match dialect {
        DialectKind::Qwen4 => Some(qwen4_render_model(tok)),
        DialectKind::Qwen => match template {
            Some(template) => qwen_render_model(tok, &template),
            // rust_differs: Python falls back to the bundled
            // `serve/chat_template.jinja` for a pack without its own template
            // (`serve/server.py` 496-497, basalt @ 0db0a4faa); this port has no
            // copy of it, so such a pack's message lists stay refused until the
            // plan row that vendors the template lands.
            None => None,
        },
        // The DeepSeek41 chat render (lane E, PK3b's waiting half): MF2's
        // `DeepseekTemplate` over the model's own leaked tokenizer, with the
        // dialect's values and the identity effort (deepseek41::render_model).
        // Python's `DeepSeek41.template` ignores the pack's template (basalt @
        // 0db0a4faa, serve/models/deepseek41.py 260-261), so this reads the
        // template no more than the dialect check above does.
        DialectKind::DeepSeek41 => Some(deepseek41::render_model(tok)),
        // The Gemma 4 chat render (P4): the pack's own Jinja template behind
        // the dialect's `_Renderer` (gemma4::render_model), with the dialect's
        // values, the identity effort and the caps. Python's `Gemma4.template`
        // compiles the pack's template (basalt @ 0db0a4faa,
        // serve/models/gemma4.py 416-417).
        DialectKind::Gemma4 => match template {
            Some(template) => gemma4::render_model(tok, &template),
            // rust_differs: as the Qwen family's arm above - Python falls back
            // to the bundled `serve/chat_template.jinja` for a pack without
            // its own template (`serve/server.py` 496-497); this port has no
            // copy of it, so such a pack's message lists stay refused.
            None => None,
        },
        // The Muse Glimmer chat render (museglimmer::render_model): the
        // pack's own Jinja template compiled behind the dialect's values.
        // Python's `MuseGlimmer.template(source)` compiles the pack's own
        // template (basalt @ v0.10.0, serve/models/museglimmer.py 274-275),
        // so - as the Qwen arm above - a pack without one gets no render.
        DialectKind::MuseGlimmer => template.and_then(|t| museglimmer::render_model(tok, &t)),
    }
}
