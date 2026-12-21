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
use flowtilla_engine::basalt::pack::{pack_info, Pack, PackInfo};
use flowtilla_engine::basalt::render::RenderModel;
pub use flowtilla_engine::family::{KitError, KitSettings};
use flowtilla_engine::shaping::ShapeModel;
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

/// Open a pack, read its info, and select its family through the registry:
/// the template is the pack's `chat_template.jinja` from `info.tokenizer` as
/// UTF-8 when it has one (a non-UTF-8 section decides as if there were none,
/// and the render gate in [`flowtilla_families::registry::render_model`]
/// refuses it), then `registry::dialect_for(arch, template, chat_protocol)`
/// answers. Only the header, the index and the small `meta` and tokenizer
/// sections are read - never the tensors.
fn selected_pack(pack: &Path) -> Option<(flowtilla_families::registry::Selected, PackInfo)> {
    let pack = Pack::open(pack).ok()?;
    let info = pack_info(&pack, None).ok()?;
    let template = info
        .tokenizer
        .get("chat_template.jinja")
        .and_then(|bytes| std::str::from_utf8(bytes).ok());
    let selected =
        flowtilla_families::registry::dialect_for(info.arch.as_deref(), template, info.chat_protocol.as_deref())
            .ok()?;
    Some((selected, info))
}

/// The chat render of a Qwen4 pack, `None` for anything else.
///
/// Python picks the dialect per model from the pack (`serve/server.py::dialect_for`):
/// the template is the pack's `chat_template.jinja` when it has one - the
/// bundled `serve/chat_template.jinja` is NOT a Qwen4 template, so a pack
/// without the section decides exactly as if `template` were `None` - and
/// the registry's `dialect_for(arch, template, chat_protocol)` answers. This
/// port reads the pack's info the same way, asks the registry the same
/// question, and answers the selected family's render only when it is Qwen4:
/// any other family (a known-but-unported architecture, an unknown one) or
/// a pack this cannot read gets no render, so its message lists stay refused
/// until that dialect is ported.
#[must_use]
pub fn qwen4_render_of(pack: &Path, tok: &'static Bpe) -> Option<RenderModel> {
    let (selected, info) = selected_pack(pack)?;
    if selected.family.spec().name != "qwen4" {
        return None;
    }
    flowtilla_families::registry::render_model(selected.family, tok, &info.tokenizer)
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

/// The chat render of a pack by the pack's family, as Python picks it
/// (`serve/server.py::dialect_for`): the registry selects the family from
/// the pack's arch, `chat_template.jinja` (when it has one, as UTF-8) and
/// chat protocol, and the selected family's render is built from the
/// tokenizer sections already read (`info.tokenizer`). Qwen4 and DeepSeek41
/// ignore the pack's template, but a present non-UTF-8 template gives no
/// render for every family; Qwen, Gemma4 and MuseGlimmer render over the
/// pack's own template, so a template-less pack of theirs gets no render
/// either. A pack this cannot read gets no render, so its message lists
/// stay refused.
///
/// rust_differs: Python falls back to the bundled `serve/chat_template.jinja`
/// for a pack without its own template (`serve/server.py::dialect_for`); this
/// port has no copy of it, so such a pack's message lists stay refused until
/// the plan row that vendors the template lands.
#[must_use]
pub fn render_of(pack: &Path, tok: &'static Bpe) -> Option<RenderModel> {
    let (selected, info) = selected_pack(pack)?;
    flowtilla_families::registry::render_model(selected.family, tok, &info.tokenizer)
}

/// One model's selection, built once at start-up by [`select_and_build`].
pub struct Selection {
    /// The selected family's `spec().name`.
    pub dialect_name: &'static str,
    /// The shaping kit's sink maker, for every request of this model.
    pub sinks: SinkMaker,
    /// The kit's leaked tokenizer.
    pub tok: &'static Bpe,
    /// The chat render, when the pack's family has one.
    pub render: Option<Arc<RenderModel>>,
    /// Whether the family reads video (its `video_pad` is non-empty).
    pub reads_video: bool,
}

/// The selected family, its pack check, the shaping kit and the chat render
/// of one opened pack. `vision_word` is the raw `--vision` word the caller
/// resolved; `settings` is the caller's `kit_settings`. The render is built
/// from the sections already read in `info.tokenizer` (which holds
/// `chat_template.jinja`), not by re-opening the pack.
///
/// # Errors
///
/// The bare refusals, without the `--config: model {name}: ` prefix the
/// caller adds: the registry's `dialect_for` refusal, the selected family's
/// `check_pack` refusal, and `the pack's tokenizer: {err}` for a kit the
/// pack's tokenizer cannot build.
pub fn select_and_build(
    _pack_path: &Path,
    info: &PackInfo,
    settings: KitSettings,
    vision_word: Option<&str>,
) -> Result<Selection, String> {
    // The registry's `dialect_for` (`serve/server.py::dialect_for`): the
    // pack's `chat_template.jinja` when it has one (UTF-8), else `None`,
    // with the pack's architecture and chat protocol.
    let template = info
        .tokenizer
        .get("chat_template.jinja")
        .and_then(|bytes| std::str::from_utf8(bytes).ok());
    let selected =
        flowtilla_families::registry::dialect_for(info.arch.as_deref(), template, info.chat_protocol.as_deref())
            .map_err(|err| err.to_string())?;
    // The family's pack check, for every family: only Muse Glimmer
    // refuses (its in-engine vision check); the others accept by default.
    selected.family.check_pack(vision_word, &info.meta)?;
    let built = selected
        .family
        .build(&info.tokenizer, settings)
        .map_err(|err| format!("the pack's tokenizer: {err}"))?;
    Ok(Selection {
        dialect_name: selected.family.spec().name,
        sinks: built.sinks,
        tok: built.tok,
        render: built.render,
        reads_video: !selected.family.spec().video_pad.is_empty(),
    })
}
