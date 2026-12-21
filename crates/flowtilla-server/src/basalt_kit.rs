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

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::SinkMaker;
use flowtilla_engine::basalt::pack::{dialect_for, pack_info, DialectKind, Pack, PackInfo};
use flowtilla_engine::basalt::render::RenderModel;
pub use flowtilla_engine::family::{KitError, KitSettings};
use flowtilla_engine::shaping::{shaper_sinks, ShapeModel};
use flowtilla_families::deepseek41::dialect::DeepseekParser;
use flowtilla_families::gemma4::dialect::Gemma4Parser;
use flowtilla_families::museglimmer::dialect::GlimmerParser;
use flowtilla_families::qwen4::dialect::Qwen4Parser;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::parse::OutputParser;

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
/// [`KitError::Missing`] when a [`flowtilla_families::kit::TOKENIZER_NEEDED`] section is not in the
/// map; [`KitError::BadJson`] when `tokenizer.json` is not a JSON object;
/// [`KitError::UnsupportedPre`] when the tokenizer refuses the `pre`
/// ([`flowtilla_models::bpe::BpeError::UnsupportedPre`], mapped unchanged); [`KitError::NoDialect`]
/// when the tokenizer builds the `pre` but this kit's shaping dialect is
/// qwen4 only; [`KitError::Tokenizer`] when the sections do not build a
/// `Bpe`; [`KitError::TagNotControl`] when one of the marked tags is not a
/// single control token of the pack.
///
/// A wrapper over the families crate, until T2.6
pub fn qwen4_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Qwen4Parser>, KitError> {
    flowtilla_families::qwen4::engines::basalt::shape_model(tokenizer, settings)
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
        Some(flowtilla_families::qwen4::engines::basalt::render_model(tok))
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
///
/// A wrapper over the families crate, until T2.6
pub fn qwen_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, OutputParser>, KitError> {
    flowtilla_families::qwen::engines::basalt::shape_model(tokenizer, settings)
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
///
/// A wrapper over the families crate, until T2.6
pub fn deepseek41_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, DeepseekParser>, KitError> {
    flowtilla_families::deepseek41::engines::basalt::shape_model(tokenizer, settings)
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
///
/// A wrapper over the families crate, until T2.6
pub fn gemma4_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Gemma4Parser>, KitError> {
    flowtilla_families::gemma4::engines::basalt::shape_model(tokenizer, settings)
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
///
/// A wrapper over the families crate, until T2.6
pub fn museglimmer_shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, GlimmerParser>, KitError> {
    flowtilla_families::museglimmer::engines::basalt::shape_model(tokenizer, settings)
}

/// The chat render of a pack by the pack's dialect, as Python picks it
/// (`basalt @ 0db0a4faa, serve/server.py` 494-498): the template is the
/// pack's `chat_template.jinja` when it has one, then
/// `dialect_for(arch, template, chat_protocol)` answers. Qwen4 keeps the
/// Qwen4 render ([`qwen4_render_of`]'s); the Qwen dialect gets
/// [`flowtilla_families::qwen::engines::basalt::render_model`] over the pack's own template;
/// `DeepSeek41` gets the `DeepseekTemplate` render
/// ([`flowtilla_families::deepseek41::engines::basalt::render_model`], which ignores the pack's template as
/// Python's `DeepSeek41.template` does, serve/models/deepseek41.py 260-261);
/// `Gemma4` gets [`flowtilla_families::gemma4::engines::basalt::render_model`] over the pack's own template;
/// `MuseGlimmer` gets [`flowtilla_families::museglimmer::engines::basalt::render_model`] over the pack's own
/// template (Python's `MuseGlimmer.template(source)` compiles it,
/// serve/models/museglimmer.py 274-275), so a template-less `MuseGlimmer`
/// pack gets no render either; a template-less Qwen, Gemma or `MuseGlimmer`
/// pack or any other answer gets no render, so its message lists stay
/// refused.
#[must_use]
pub fn render_of(pack: &Path, tok: &'static Bpe) -> Option<RenderModel> {
    let (dialect, template) = pack_dialect(pack)?;
    match dialect {
        DialectKind::Qwen4 => Some(flowtilla_families::qwen4::engines::basalt::render_model(tok)),
        DialectKind::Qwen => match template {
            Some(template) => flowtilla_families::qwen::engines::basalt::render_model(tok, &template),
            // rust_differs: Python falls back to the bundled
            // `serve/chat_template.jinja` for a pack without its own template
            // (`serve/server.py` 496-497, basalt @ 0db0a4faa); this port has no
            // copy of it, so such a pack's message lists stay refused until the
            // plan row that vendors the template lands.
            None => None,
        },
        // The DeepSeek41 chat render (lane E, PK3b's waiting half): MF2's
        // `DeepseekTemplate` over the model's own leaked tokenizer, with the
        // dialect's values and the identity effort (flowtilla_families::deepseek41::engines::basalt::render_model).
        // Python's `DeepSeek41.template` ignores the pack's template (basalt @
        // 0db0a4faa, serve/models/deepseek41.py 260-261), so this reads the
        // template no more than the dialect check above does.
        DialectKind::DeepSeek41 => Some(flowtilla_families::deepseek41::engines::basalt::render_model(tok)),
        // The Gemma 4 chat render (P4): the pack's own Jinja template behind
        // the dialect's `_Renderer` (flowtilla_families::gemma4::engines::basalt::render_model), with the dialect's
        // values, the identity effort and the caps. Python's `Gemma4.template`
        // compiles the pack's template (basalt @ 0db0a4faa,
        // serve/models/gemma4.py 416-417).
        DialectKind::Gemma4 => match template {
            Some(template) => flowtilla_families::gemma4::engines::basalt::render_model(tok, &template),
            // rust_differs: as the Qwen family's arm above - Python falls back
            // to the bundled `serve/chat_template.jinja` for a pack without
            // its own template (`serve/server.py` 496-497); this port has no
            // copy of it, so such a pack's message lists stay refused.
            None => None,
        },
        // The Muse Glimmer chat render (flowtilla_families::museglimmer::engines::basalt::render_model): the
        // pack's own Jinja template compiled behind the dialect's values.
        // Python's `MuseGlimmer.template(source)` compiles the pack's own
        // template (basalt @ v0.10.0, serve/models/museglimmer.py 274-275),
        // so - as the Qwen arm above - a pack without one gets no render.
        DialectKind::MuseGlimmer => {
            template.and_then(|t| flowtilla_families::museglimmer::engines::basalt::render_model(tok, &t))
        }
    }
}

/// Python's truth of a decoded JSON value, for
/// `(meta.get("gguf_kv") or {}).get(key)` - the same rule the pack reader's own
/// helper applies (`flowtilla-engine/src/basalt/pack/file.rs:186-196`, private
/// there, so repeated here): null, false, 0, "" , [] and {} are all falsy.
fn python_truthy(value: Option<&serde_json::Value>) -> bool {
    match value {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Bool(b)) => *b,
        Some(serde_json::Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(serde_json::Value::String(s)) => !s.is_empty(),
        Some(serde_json::Value::Array(a)) => !a.is_empty(),
        Some(serde_json::Value::Object(o)) => !o.is_empty(),
    }
}

/// The Muse Glimmer in-engine vision check (basalt @ v0.10.0
/// `serve/engine/modelfile.py:125-131`, refused at `serve/server.py:303`): the
/// dialect encodes images in the engine (`IN_ENGINE_VISION`), so a model that
/// asks for vision must ask for `dynamic`, and the pack must carry the encoder's
/// block count under `museglimmer_dialect::VISION_LAYERS_KEY` in its `gguf_kv`.
///
/// `mode` is the raw `--vision` word ([`basalt_vision_word`]); `None` or `"off"`
/// is Python's falsy `vision` (`serve/server.py:295-297`) and skips the check.
/// `meta` is the pack's whole `meta` section, read the way Python reads it:
/// `(meta.get("gguf_kv") or {}).get(key)` - a missing key, null, 0, false and ""
/// are all "no encoder". A `gguf_kv` that is truthy but not an object would be an
/// `AttributeError` in Python; [`pack_info`] refuses that pack first
/// (`flowtilla-engine/src/basalt/pack/file.rs:224-229`), so this answers the
/// "no encoder" msg for it.
///
/// Called ONLY for [`DialectKind::MuseGlimmer`]: Python's `DeepSeek41` is
/// in-engine too (`deepseek41_dialect::IN_ENGINE_VISION`), but its check is NOT
/// ported here and `DeepSeek41`'s behaviour stays exactly as it was.
///
/// # Errors
///
/// Python's `ValueError` text verbatim and bare - the caller names the model
/// (`--config: model {name}: {msg}`).
pub fn museglimmer_vision_check(mode: Option<&str>, meta: &serde_json::Value) -> Result<(), String> {
    // `if vision and ...`: no word at all and `"off"` are both falsy.
    let Some(vision) = mode.filter(|word| !word.is_empty() && *word != "off") else {
        return Ok(());
    };
    // `if vision != "dynamic": raise ValueError(...)`.
    if vision != "dynamic" {
        return Err(format!(
            "this model's images are encoded in the engine: --vision dynamic, not {vision}"
        ));
    }
    // `if dialect.vision_layers_key:` - the Muse Glimmer dialect's key, and
    // `if not (meta.get("gguf_kv") or {}).get(key)`.
    if !python_truthy(
        meta.get("gguf_kv")
            .and_then(|kv| kv.get(flowtilla_families::museglimmer::dialect::VISION_LAYERS_KEY)),
    ) {
        return Err("this model file has no image encoder; drop --vision".to_string());
    }
    Ok(())
}

/// One model's selection, built once at start-up by [`select_and_build`].
pub struct Selection {
    /// The dialect's name, spelled as `DialectKind`'s `Debug` text.
    pub dialect_name: &'static str,
    /// The shaping kit's sink maker, for every request of this model.
    pub sinks: SinkMaker,
    /// The kit's leaked tokenizer.
    pub tok: &'static Bpe,
    /// The chat render, when the pack's dialect has one.
    pub render: Option<Arc<RenderModel>>,
    /// Whether the dialect reads video (its `video_pad` is non-empty).
    pub reads_video: bool,
}

/// The dialect, the Muse Glimmer vision check, the shaping kit and the
/// chat render of one opened pack - `basalt_backend`'s steps 4, 4b and 5
/// and its `reads_video`/`render_of` lines, moved unchanged. `vision_word`
/// is the raw `--vision` word the caller resolved; `settings` is the
/// caller's `kit_settings`.
///
/// # Errors
///
/// The bare refusals, without the `--config: model {name}: ` prefix the
/// caller adds: the `dialect_for` refusal, the Muse Glimmer vision
/// check's, and `the pack's tokenizer: {err}` for a kit the pack's
/// tokenizer cannot build.
pub fn select_and_build(
    pack_path: &Path,
    info: &PackInfo,
    settings: KitSettings,
    vision_word: Option<&str>,
) -> Result<Selection, String> {
    // 4. The dialect (`serve/server.py:495-498`): the pack's
    // `chat_template.jinja` when it has one (UTF-8), else `None` - the
    // Python falls back to its bundled template there (`serve/server.py:496-497`),
    // and `dialect_for` reads only the template's ending - with the pack's
    // architecture and chat protocol.
    let template = info
        .tokenizer
        .get("chat_template.jinja")
        .and_then(|bytes| std::str::from_utf8(bytes).ok());
    let dialect =
        dialect_for(info.arch.as_deref(), template, info.chat_protocol.as_deref()).map_err(|err| err.to_string())?;
    // 4b. The Muse Glimmer in-engine vision check (basalt @ v0.10.0
    // `serve/engine/modelfile.py:125-131`, refused at `serve/server.py:303`),
    // called right here where the dialect is known. ONLY this dialect gets the
    // check: Python's `DeepSeek41` is in-engine too, but its check is not
    // ported, so its behaviour is unchanged.
    if dialect == DialectKind::MuseGlimmer {
        museglimmer_vision_check(vision_word, &info.meta)?;
    }
    // 5. The shaping kit, built ONCE per model here (PK2): the tokenizer is
    // the pack's `tokenizer/*` sections by file name
    // (`serve/server.py:419-434`), and the kit leaks the tokenizer once by
    // design (`basalt_kit::qwen4_shape_model`, `basalt_kit::qwen_shape_model`).
    // `--tokenizer` is no longer read for a Basalt model.
    // The kit's tokenizer rides out of the match too: LC5c's chat render
    // (`render_of`) reads the pack's messages with it.
    let (sinks, kit_tok) = match dialect {
        DialectKind::Qwen4 => {
            let kit =
                qwen4_shape_model(&info.tokenizer, settings).map_err(|err| format!("the pack's tokenizer: {err}"))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        DialectKind::Qwen => {
            let kit =
                qwen_shape_model(&info.tokenizer, settings).map_err(|err| format!("the pack's tokenizer: {err}"))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        // PK3b: the DeepSeek41 kit over MF2's `DeepseekParser` (the one
        // `basalt_kit::deepseek41_shape_model` builds); the chat render is
        // lane E's now: `render_of` answers the `DeepseekTemplate` render
        // for this dialect.
        DialectKind::DeepSeek41 => {
            let kit = deepseek41_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("the pack's tokenizer: {err}"))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        // P4: the Gemma4 kit over `Gemma4Parser` (the one
        // `basalt_kit::gemma4_shape_model` builds); the chat render is
        // `render_of`'s: the pack's own Jinja template behind the dialect's
        // `_Renderer`.
        DialectKind::Gemma4 => {
            let kit =
                gemma4_shape_model(&info.tokenizer, settings).map_err(|err| format!("the pack's tokenizer: {err}"))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
        // The MuseGlimmer kit over `GlimmerParser` (the one
        // `basalt_kit::museglimmer_shape_model` builds), built like the
        // DeepSeek41 arm above; the chat render is `render_of`'s now: it
        // answers the MuseGlimmer render over the pack's own template for this
        // dialect.
        DialectKind::MuseGlimmer => {
            let kit = museglimmer_shape_model(&info.tokenizer, settings)
                .map_err(|err| format!("the pack's tokenizer: {err}"))?;
            let tok = kit.tok;
            (shaper_sinks(Arc::new(kit)), tok)
        }
    };
    // MV1b slice 1: whether the model's dialect reads video - the dialect's
    // `video_pad` non-empty (Python `self.dialect.video_pad`,
    // `serve/service.py` 1451-1452; `DialectKind::video_pad`'s port of the
    // family's attribute).
    let reads_video = !dialect.video_pad().is_empty();
    // The chat render, by the pack's dialect. Python picks the dialect per model from the pack
    // (basalt @ 0db0a4faa serve/server.py 495-498: `dialect_for(arch, template, chat_protocol)`);
    // any other dialect, or a pack this cannot read, gets no render, so its message lists stay
    // refused until that dialect is ported.
    // B2: the render is leaked ONCE behind an `Arc` and SHARED - the served
    // backend renders with it (`ServedBasalt::with_render`) and the model's
    // [`ModelText`] port below reads the same one, so the tokenizer and the
    // template are never built twice for one model.
    let render = render_of(pack_path, kit_tok).map(Arc::new);
    let dialect_name = match dialect {
        DialectKind::Qwen => "Qwen",
        DialectKind::Qwen4 => "Qwen4",
        DialectKind::DeepSeek41 => "DeepSeek41",
        DialectKind::Gemma4 => "Gemma4",
        DialectKind::MuseGlimmer => "MuseGlimmer",
    };
    Ok(Selection {
        dialect_name,
        sinks,
        tok: kit_tok,
        render,
        reads_video,
    })
}

#[cfg(test)]
mod tests {
    use super::museglimmer_vision_check;

    /// The meta of one Muse Glimmer pack with the encoder's block count under
    /// `museglimmer_dialect::VISION_LAYERS_KEY` (`museglimmer.vision.block_count`).
    fn glimmer_meta(blocks: &serde_json::Value) -> serde_json::Value {
        serde_json::json!({"gguf_kv": {flowtilla_families::museglimmer::dialect::VISION_LAYERS_KEY: blocks}})
    }

    /// Python's `if vision and ...` (`serve/engine/modelfile.py:125`): no
    /// `--vision` word at all and `"off"` are the falsy `vision`
    /// (`serve/server.py:295-297`), so the in-engine check never runs for them -
    /// whatever the pack carries.
    #[test]
    fn the_museglimmer_vision_check_skips_an_off_or_absent_mode() {
        assert!(
            museglimmer_vision_check(None, &glimmer_meta(&serde_json::json!(0))).is_ok(),
            "no --vision word is Python's falsy vision: the check is skipped"
        );
        assert!(
            museglimmer_vision_check(Some("off"), &glimmer_meta(&serde_json::json!(0))).is_ok(),
            "off is Python's falsy vision: the check is skipped"
        );
    }

    /// `--vision dynamic` with the encoder's block count in `gguf_kv`
    /// (`serve/engine/modelfile.py:128-130`): the pack carries the tower, so
    /// the engine's own encoder launches and nothing is refused.
    #[test]
    fn the_museglimmer_vision_check_passes_dynamic_with_the_encoder_key() {
        assert!(
            museglimmer_vision_check(Some("dynamic"), &glimmer_meta(&serde_json::json!(50))).is_ok(),
            "dynamic with a block count of 50 launches"
        );
    }

    /// `--vision dynamic` on a pack whose `gguf_kv` holds no truthy block count:
    /// a missing key, `0`, `null`, `false`, `""` are all Python's falsy
    /// `(meta.get("gguf_kv") or {}).get(key)` (`serve/engine/modelfile.py:129`),
    /// and the start is refused with the "no image encoder" text.
    #[test]
    fn the_museglimmer_vision_check_refuses_dynamic_without_a_truthy_encoder_key() {
        let want = "this model file has no image encoder; drop --vision";
        let missing = serde_json::json!({"gguf_kv": {"general.architecture": "museglimmer"}});
        assert_eq!(
            museglimmer_vision_check(Some("dynamic"), &missing).err().as_deref(),
            Some(want),
            "a gguf_kv without the key is no encoder"
        );
        for falsy in [
            serde_json::json!(0),
            serde_json::json!(null),
            serde_json::json!(false),
            serde_json::json!(""),
        ] {
            let meta = glimmer_meta(&falsy);
            assert_eq!(
                museglimmer_vision_check(Some("dynamic"), &meta).err().as_deref(),
                Some(want),
                "a {falsy} block count is no encoder"
            );
        }
    }

    /// Any mode that is not `dynamic` on an in-engine dialect
    /// (`serve/engine/modelfile.py:126-127`): the sidecar modes cannot encode
    /// in the engine, so the refusal names the mode - and the pack's key does
    /// not save it.
    #[test]
    fn the_museglimmer_vision_check_refuses_every_mode_that_is_not_dynamic() {
        for mode in ["cpu", "0", "1"] {
            assert_eq!(
                museglimmer_vision_check(Some(mode), &glimmer_meta(&serde_json::json!(50)))
                    .err()
                    .as_deref(),
                Some(format!("this model's images are encoded in the engine: --vision dynamic, not {mode}").as_str()),
                "the {mode} mode is refused by name even with the encoder key"
            );
        }
    }
}
