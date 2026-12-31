use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::literals::control_literals;
use serde_json::{Map, Value};

use crate::kit::{stop_ids_of, tokenizer_of};
use crate::mistral5::dialect;
use crate::mistral5::parser::Mistral5Parser;

pub use super::super::MISTRAL5_STOP_TEXTS;

/// The `Mistral5` family's prompt renderer: `Mistral5Template`
/// (`serve/models/mistral5.py::Mistral5.template`), which ignores the pack's
/// Jinja source and carries no state.
#[derive(Debug)]
pub struct Mistral5Renderer;

impl Renderer for Mistral5Renderer {
    fn media(&self) -> MediaDialect {
        media()
    }

    fn source(&self) -> &'static str {
        "mistral5 encoder (serve/models/mistral5.py)"
    }

    /// `Mistral5Template.render_spans`
    /// (`serve/models/mistral5.py::Mistral5Template.render_spans`), with the
    /// schema [`dialect::format_kwargs`] states for the request's response
    /// format (`serve/models/mistral5.py::Mistral5.format_kwargs`).
    fn render(&self, _model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        let kwargs =
            dialect::format_kwargs(input.response_format).map_err(flowtilla_engine::basalt::render::request_error)?;
        let json_schema = kwargs.as_ref().and_then(|out| out.get("json_schema"));
        crate::mistral5::render::render_spans(
            input.messages,
            input.tools,
            if input.thinking { None } else { Some(false) },
            input.effort,
            input.preserve,
            json_schema,
        )
        .map_err(flowtilla_engine::basalt::render::request_error)
    }
}

/// Build the `Mistral5` chat render of one model: `Mistral5Template`
/// (`serve/models/mistral5.py::Mistral5.template`) over the model's own
/// leaked tokenizer, ignoring the pack's Jinja source, with the dialect's
/// values - `no_think_lead` `""` (the base dialect's), `forced_opening`,
/// `effort_level`, `minimal_off` true (the base `minimal_effort = False`,
/// not overridden) and the literal tags over the tokenizer's control
/// literals.
#[must_use]
pub fn render_model(tok: &'static Bpe) -> RenderModel {
    // serve/service.py: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    RenderModel {
        renderer: Arc::new(Mistral5Renderer),
        tok,
        no_think_lead: String::new(),
        forced_opening: dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level: dialect::effort_level,
        minimal_off: true,
        literal_tags: dialect::literal_tags(&refs),
        caps: caps_json(),
    }
}

/// The `Mistral5` shaping dialect over the spec and the stop ids, with
/// `none_effort` true (`serve/models/mistral5.py::Mistral5`): thinking off
/// renders as the lowest level, and the model still opens its block.
/// `ShapeDialect::of` defaults it to false, so `shape_model` sets it here.
///
/// So a thinking-off reply (effort `none` or `enable_thinking: false`)
/// carries a short reasoning block: it renders exactly as effort `low`.
/// This is Python's behaviour, kept on purpose. A test-router A/B
/// (2026-12-31, `docs/cutover/nemo-think-off.md`) banned `[THINK]` on
/// thinking off through the guard's `"think": false` grammar: the model
/// then spelled `[THINK]` as plain text and wrote its reasoning into the
/// answer (16 of 20 plain replies), and answer-only tool turns broke (an
/// unwanted call, a reply that ran to the length cap). That is the harm
/// Python's #980 records for banning the block on Inkling 2.
#[must_use]
pub fn shape_dialect(stop_ids: Vec<u32>) -> ShapeDialect {
    ShapeDialect {
        none_effort: true,
        ..ShapeDialect::of(&super::super::SPEC, stop_ids)
    }
}

/// Build the Mistral 5 shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, Mistral5Parser>` the `Mistral5`
/// dialect shapes with (`serve/models/mistral5.py::Mistral5.parser`: the
/// `Mistral5Parser`; its `stop_texts`, and NO `marked_controls` of its own -
/// the base class's empty tuple - so `Service.marks` is empty for every
/// `Mistral5` model).
///
/// The one leak is the same as the other kits': ONE per configured model at
/// start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of the other kits' `tokenizer_of` / `stop_ids_of`.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Mistral5Parser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &MISTRAL5_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The Mistral5 dialect's values from its spec, with these stop ids.
        dialect: shape_dialect(stop_ids),
        // The Mistral5 dialect marks nothing: `marked_controls` is the
        // base class's empty tuple, so `Service.marks` is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Mistral5.parser`
        // (`serve/models/mistral5.py::Mistral5.parser`): the `Mistral5Parser`.
        parser: Mistral5Parser::new,
        forced_opening: dialect::forced_opening,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon`; the per-request
            // grammar flag is overwritten by the sink mapping.
            soft_stops: true,
            // The Mistral5 dialect's `reasoning_ban` is `THINK`, so the
            // ban path may ask the engine for a bias; the engine takes one.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in, as in the other kits.
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: false,
        minimal_off: true,
    })
}

/// The `Mistral5` family's media values, from its spec. `image_ids` is the
/// base's (`[pad] * rows`), so no image wrap; `video_text` answers `""` -
/// the model reads no video.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(&super::super::SPEC, video_text, None)
}

/// The `Mistral5` family, as a [`Family`].
pub struct Mistral5;

/// The `Mistral5` family entry in the registry.
pub static MISTRAL5: Mistral5 = Mistral5;

impl Family for Mistral5 {
    type Parser = Mistral5Parser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("mistral5") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        Mistral5Parser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, _sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        // `uses_template_source = False` (`serve/models/mistral5.py::Mistral5`):
        // the template section is ignored and the render always answers.
        Some(render_model(tok))
    }

    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String> {
        mistral5_vision_check(vision, meta)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        dialect::effort_level(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::mistral5::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        dialect::literal_tags(controls)
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        video_text(times, rows)
    }
}

/// Python's truth of a decoded JSON value, for
/// `(meta.get("gguf_kv") or {}).get(key)` - the same rule the pack reader's
/// own helper applies: null, false, 0, `""`, `[]` and `{}` are all falsy.
fn python_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// The Mistral 5 in-engine vision check (`serve/engine/modelfile.py`): the
/// dialect encodes images in the engine (`in_engine_vision`), so a model
/// that asks for vision must ask for `dynamic`, and the pack must carry the
/// encoder's block count under `VISION_LAYERS_KEY` in its `gguf_kv`.
///
/// `mode` is the raw `--vision` word; `None` or `"off"` is Python's falsy
/// `vision` after the config maps `--vision off` to no vision, and skips the
/// check. `meta` is the pack's whole `meta` section, read the way Python
/// reads it: `(meta.get("gguf_kv") or {}).get(key)` - a missing key, null,
/// 0, false and `""` are all "no encoder".
///
/// # Errors
///
/// Python's `ValueError` text verbatim and bare - the caller names the model.
pub fn mistral5_vision_check(mode: Option<&str>, meta: &Value) -> Result<(), String> {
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
    // `if dialect.vision_layers_key:` - the Mistral 5 dialect's key, and
    // `if not (meta.get("gguf_kv") or {}).get(key)`.
    if !python_truthy(meta.get("gguf_kv").and_then(|kv| kv.get(dialect::VISION_LAYERS_KEY))) {
        return Err("this model file has no image encoder; drop --vision".to_string());
    }
    Ok(())
}

/// The `Mistral5` `caps` (`serve/models/mistral5.py::Mistral5`) as the JSON
/// object `/props` answers under `chat_template_caps` (`dict(dialect.caps)`),
/// in Python's key order - the shared
/// [`caps_json`](flowtilla_engine::basalt::render::caps_json) build over
/// [`dialect::CAPS`].
#[must_use]
pub fn caps_json() -> Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

/// Python `Mistral5.video_text` via the base `Dialect.video_text`
/// (`serve/models/__init__.py::Dialect`): the model reads no video, so the
/// prompt text for a video is `""`.
#[must_use]
pub fn video_text(_times: &[f64], _rows: usize) -> String {
    String::new()
}
