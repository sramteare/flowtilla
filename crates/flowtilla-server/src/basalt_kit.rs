//! The start-up shaping kit of the Basalt arm (`LC5b`, `PK2`): the
//! [`flowtilla_engine::shaping::ShapeModel`] handed to `shaper_sinks`, built the way the Python
//! assembles the service's tokenizer, dialect and marks at start-up.
//!
//! The Python reads its tokenizer from the model file's sections
//! (`tokenizer_of`, `basalt @ 0db0a4faa, serve/server.py 354-366`); the
//! Basalt arm here gets the same sections as a file-name -> bytes map off
//! `PackInfo::tokenizer`: `vocab.json`, `merges.txt`, `token_type.json`
//! (`TOKENIZER_NEEDED`, `serve/server.py 351`) and the `pre` field of
//! `tokenizer.json` (`serve/server.py 365`, defaulting to `"qwen35"` there).
//! The kits over `Bpe` live in the families crate, as
//! `flowtilla_families::<family>::engines::basalt::shape_model` - the qwen4
//! kit over `Qwen4Parser` and the plain qwen kit over `OutputParser`
//! (`serve/server.py::dialect_for`), the `DeepSeek41` kit over `DeepseekParser`
//! (`PK3b`), the `Gemma4` kit over `Gemma4Parser` (P4), and the
//! `MuseGlimmer` kit over `GlimmerParser` - and the server selects one
//! through [`select_and_build`].

use std::path::Path;
use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::SinkMaker;
use flowtilla_engine::basalt::pack::{pack_info, Pack, PackInfo};
use flowtilla_engine::basalt::render::RenderModel;
pub use flowtilla_engine::family::{KitError, KitSettings};
use flowtilla_models::bpe::Bpe;

/// Open a pack, read its info, and select its family through the registry:
/// the template is the pack's `chat_template.jinja` from `info.tokenizer` as
/// UTF-8 when it has one (a non-UTF-8 section decides as if there were none,
/// and the render gate in `DynFamily::render_model` refuses it), then
/// `registry::dialect_for(arch, template, chat_protocol)`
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
    selected.family.render_model(tok, &info.tokenizer)
}

/// The chat render of a pack by the pack's family, as Python picks it
/// (`serve/server.py::dialect_for`): the registry selects the family from
/// the pack's arch, `chat_template.jinja` (when it has one, as UTF-8) and
/// chat protocol, and the selected family's render is built from the
/// tokenizer sections already read (`info.tokenizer`). Qwen4 and `DeepSeek41`
/// ignore the pack's template, but a present non-UTF-8 template gives no
/// render for every family; Qwen, Gemma4 and `MuseGlimmer` render over the
/// pack's own template, so a template-less pack of theirs gets no render
/// either. A pack this cannot read gets no render, so its message lists
/// stay refused.
///
/// `rust_differs`: Python falls back to the bundled `serve/chat_template.jinja`
/// for a pack without its own template (`serve/server.py::dialect_for`); this
/// port has no copy of it, so such a pack's message lists stay refused until
/// the plan row that vendors the template lands.
#[must_use]
pub fn render_of(pack: &Path, tok: &'static Bpe) -> Option<RenderModel> {
    let (selected, info) = selected_pack(pack)?;
    selected.family.render_model(tok, &info.tokenizer)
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
