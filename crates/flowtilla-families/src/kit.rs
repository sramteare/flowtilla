use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use flowtilla_engine::basalt::render::{engine_error, request_error, RenderModel, Rendered, Renderer};
use flowtilla_engine::family::{KitError, KitSettings};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{PState, ShapeCaps, ShapeDialect, ShapeModel, ShapeParser};
use flowtilla_models::bpe::{Bpe, BpeError};
use flowtilla_models::effort::EffortInput;
use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use flowtilla_models::literals::{control_literals, unmark_think_literals};
use flowtilla_models::parse::ParserState;
use serde_json::{json, Map, Value};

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

/// Shared Jinja render tail for the Inkling 2 Basalt engine.
///
/// # Errors
/// Maps template request failures to 400 and other template failures to 500.
pub fn jinja_render(
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    kwargs: &Map<String, Value>,
    changed: bool,
    literal_tags: &[(String, char)],
) -> Result<Rendered, EngineError> {
    let text = template.render(messages, tools, true, kwargs).map_err(|e| match e {
        TemplateError::Request(message) => request_error(message),
        TemplateError::Template(message) => engine_error(message),
    })?;
    if changed {
        let (body, plain) = unmark_think_literals(&text, literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}

/// The digit rule shared by GLM-5.3-Flash (`glm5next`) and Hy4-flash (`hy4flash`).
#[must_use]
pub fn effort_input(level: &str) -> EffortInput {
    if !level.is_empty() && level.bytes().all(|b| b.is_ascii_digit()) {
        level
            .parse::<i64>()
            .map_or_else(|_| EffortInput::Str(level.to_string()), EffortInput::Int)
    } else {
        EffortInput::Str(level.to_string())
    }
}

/// The template kwargs built by GLM-5.3-Flash (`glm5next`) and Hy4-flash (`hy4flash`).
#[must_use]
pub fn template_kwargs_of(
    thinking: bool,
    effort: Option<&str>,
    preserve: Option<bool>,
) -> serde_json::Map<String, Value> {
    let mut kwargs = serde_json::Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), json!(false));
    }
    if let Some(eff) = effort {
        kwargs.insert("reasoning_effort".to_string(), json!(eff));
    }
    if let Some(preserve) = preserve {
        kwargs.insert("preserve_reasoning".to_string(), json!(preserve));
    }
    kwargs
}

/// The render path shared by GLM-5.3-Flash (`glm5next`) and Hy4-flash (`hy4flash`).
///
/// # Errors
///
/// Maps template request failures to 400 and other template failures to 500.
pub fn render_with(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    kwargs: &serde_json::Map<String, Value>,
) -> Result<Rendered, EngineError> {
    let (render_messages, render_tools, changed) =
        flowtilla_engine::basalt::render::marked_messages(messages, tools, &model.literal_tags);
    let text = template
        .render(&render_messages, render_tools.as_ref(), true, kwargs)
        .map_err(|e| match e {
            flowtilla_models::jinja::TemplateError::Request(message) => {
                flowtilla_engine::basalt::render::request_error(message)
            }
            flowtilla_models::jinja::TemplateError::Template(message) => {
                flowtilla_engine::basalt::render::engine_error(message)
            }
        })?;
    if changed {
        let (body, plain) = flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags);
        Ok((body, plain, Vec::new()))
    } else {
        Ok((text, Vec::new(), Vec::new()))
    }
}

/// Shared render-model construction for the Inkling 2 Basalt engine.
#[must_use]
pub fn jinja_render_model(
    tok: &'static Bpe,
    renderer: Arc<dyn Renderer>,
    forced_opening: fn(Option<&str>) -> String,
    effort_level: fn(&str) -> Result<String, String>,
    minimal_effort: bool,
    literal_tags: fn(&[&str]) -> Vec<(String, char)>,
    caps: Map<String, Value>,
) -> RenderModel {
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    RenderModel {
        renderer,
        tok,
        no_think_lead: String::new(),
        forced_opening,
        fit_max_tokens: false,
        effort_level,
        minimal_off: !minimal_effort,
        literal_tags: literal_tags(&refs),
        caps,
    }
}

/// Shared soft-stop shaping-kit construction for the Inkling 2 Basalt engine.
///
/// # Errors
/// Returns the tokenizer or stop-id refusal from `crate::kit`.
pub fn soft_stop_shape_model<P: ShapeParser + Send + 'static>(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
    stop_texts: &[&str],
    dialect: fn(Vec<u32>) -> ShapeDialect,
    parser: fn(bool, Option<&Value>, bool) -> P,
    forced_opening: fn(Option<&str>) -> String,
    minimal_effort: bool,
) -> Result<ShapeModel<Bpe, P>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, stop_texts)?;
    Ok(ShapeModel {
        tok,
        dialect: dialect(stop_ids),
        marks: HashMap::new(),
        parser,
        forced_opening,
        caps: ShapeCaps {
            soft_stops: true,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: false,
        minimal_off: !minimal_effort,
    })
}

/// The plain shaping caps used by GLM-5.3-Flash (`glm5next`) and Hy4-flash (`hy4flash`).
#[must_use]
pub fn plain_shape_caps() -> ShapeCaps {
    ShapeCaps {
        soft_stops: true,
        ban_allowed: true,
        has_grammar: false,
    }
}

/// The parser-state mapping shared by GLM-5.3-Flash (`glm5next`) and Hy4-flash (`hy4flash`).
#[must_use]
pub fn pstate(state: ParserState) -> PState {
    match state {
        ParserState::Reasoning => PState::Reasoning,
        ParserState::Content => PState::Content,
        ParserState::Call => PState::Call,
    }
}

/// The call-id counter shared by GLM-5.3-Flash (`glm5next`) and Hy4-flash (`hy4flash`).
#[must_use]
pub fn next_call_id(counter: &mut u64) -> String {
    *counter += 1;
    format!("call_{:024x}", *counter)
}
