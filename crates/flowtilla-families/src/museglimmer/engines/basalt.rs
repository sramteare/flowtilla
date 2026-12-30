use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::museglimmer::dialect::{self, GlimmerParser};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::basalt::vision::prompt::MediaDialect;
use flowtilla_engine::family::{Claim, DialectSpec, Family, KitError, KitSettings, RenderInput, Rendered, Renderer};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::{DialectTexts, ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::literals::control_literals;
use serde_json::Value;

use crate::kit::{stop_ids_of, template_of, tokenizer_of};

pub use super::super::MUSEGLIMMER_STOP_TEXTS;

/// The Muse Glimmer family's prompt renderer: the pack's compiled Jinja
/// template behind the dialect's `_Renderer`.
#[derive(Debug)]
pub struct MuseGlimmerRenderer {
    template: ChatTemplate,
}

impl MuseGlimmerRenderer {
    /// A renderer over the pack's compiled Jinja template.
    #[must_use]
    pub fn new(template: ChatTemplate) -> Self {
        Self { template }
    }
}

impl Renderer for MuseGlimmerRenderer {
    fn media(&self) -> MediaDialect {
        media()
    }

    fn source(&self) -> &str {
        self.template.source()
    }

    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError> {
        crate::museglimmer::engines::basalt::render(
            model,
            &self.template,
            input.messages,
            input.tools,
            input.thinking,
            input.effort,
            &crate::museglimmer::engines::basalt::utc_today(),
        )
    }
}

/// Build the Muse Glimmer chat render of one model: the pack's Jinja chat
/// template (basalt @ v0.10.0, serve/models/museglimmer.py 274-275: `template`
/// hands back the pack's template behind `_Renderer`) over the model's own
/// leaked tokenizer, with the dialect's values - `no_think_lead` "" (the base
/// dialect's, serve/models/__init__.py 26; the dialect does not override it),
/// `forced_opening` (291-295), the `effort_hook`, `minimal_off` true (the
/// base `minimal_effort = False`, serve/models/__init__.py 38, not overridden)
/// and the literal tags (286-289) over the tokenizer's control literals.
///
/// `None` when the template does not compile: Python's `ChatTemplate(source)`
/// raises at `MuseGlimmer.template`, and the server refuses the pack there;
/// the engine carries that as no render model at all.
#[must_use]
pub fn render_model(tok: &'static Bpe, source: &str) -> Option<RenderModel> {
    let template = ChatTemplate::new(source).ok()?;
    // serve/service.py 181: `self._literals = dialect.literal_tags(
    // control_literals(tok))`.
    let controls = control_literals(tok);
    let refs: Vec<&str> = controls.iter().map(String::as_str).collect();
    Some(RenderModel {
        renderer: Arc::new(MuseGlimmerRenderer { template }),
        tok,
        no_think_lead: String::new(),
        forced_opening: dialect::forced_opening,
        // Python's default; the config cannot set it yet.
        fit_max_tokens: false,
        effort_level: effort_hook,
        minimal_off: true,
        literal_tags: dialect::literal_tags(&refs),
        caps: caps_json(),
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
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `MuseGlimmer` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`, `PK3a`: the arch
/// `museglimmer` decides), not this kit's - every pre the tokenizer builds is
/// a `MuseGlimmer` pre here, exactly as every pre is a Qwen pre there.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, GlimmerParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &MUSEGLIMMER_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The MuseGlimmer dialect's values from its spec, with these stop ids.
        // Deliberate rust_differs: a forced call opens its own message, while
        // Python (`serve/service_think.py::ServiceThink._continuation` and the
        // `opens` check in `serve/service.py::Service.run`) writes it inside a
        // reply message. Glimmer replies are a series of messages, so the
        // opening cannot go inside one; see docs/followups.md's Glimmer entry.
        dialect: ShapeDialect {
            texts: DialectTexts {
                call_closes_message: true,
                ..DialectTexts::of(&super::super::SPEC)
            },
            ..ShapeDialect::of(&super::super::SPEC, stop_ids)
        },
        // The MuseGlimmer dialect marks nothing: `marked_controls` is the
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `MuseGlimmer.parser`
        // (serve/models/museglimmer.py 237-243): the `GlimmerParser`.
        parser: GlimmerParser::new,
        forced_opening: dialect::forced_opening,
        grammar_engine: settings.grammar_engine,
        grammar_bans_thinking: false,
        minimal_off: true,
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
        // [`crate::qwen4::engines::basalt::shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}

/// The `MuseGlimmer` family's media values, from its spec.
#[must_use]
pub fn media() -> MediaDialect {
    MediaDialect::of(
        &super::super::SPEC,
        MuseGlimmer::video_text,
        Some((dialect::IMAGE_START, dialect::IMAGE_END)),
    )
}

/// The Muse Glimmer family, as a [`Family`].
pub struct MuseGlimmer;

/// The Muse Glimmer family entry in the registry.
pub static MUSEGLIMMER: MuseGlimmer = MuseGlimmer;

impl Family for MuseGlimmer {
    type Parser = GlimmerParser;

    fn spec(&self) -> &'static DialectSpec {
        &super::super::SPEC
    }

    fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
        if arch == Some("museglimmer") {
            Claim::Named
        } else {
            Claim::No
        }
    }

    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
        GlimmerParser::new(thinking, tools, stream_tools)
    }

    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
        let template = template_of(sections)?;
        render_model(tok, template)
    }

    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String> {
        museglimmer_vision_check(vision, meta)
    }

    fn effort_level(level: &str) -> Result<String, String> {
        crate::museglimmer::engines::basalt::effort_hook(level)
    }

    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
        crate::museglimmer::engines::basalt::shape_model(sections, settings)
    }

    fn forced_opening(name: Option<&str>) -> String {
        crate::museglimmer::dialect::forced_opening(name)
    }

    fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
        crate::museglimmer::dialect::literal_tags(controls)
    }

    fn video_text(times: &[f64], rows: usize) -> String {
        crate::museglimmer::dialect::video_text(times, rows)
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
/// Called ONLY for Muse Glimmer: Python's `DeepSeek41` is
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
            .and_then(|kv| kv.get(crate::museglimmer::dialect::VISION_LAYERS_KEY)),
    ) {
        return Err("this model file has no image encoder; drop --vision".to_string());
    }
    Ok(())
}

/// The Muse Glimmer dialect's `effort_level` (basalt @ v0.10.0,
/// serve/models/museglimmer.py 255-264): the frontend's level as the template
/// takes it - low, medium and high are its own, max is its xhigh; a number is
/// the level of the nearest reasoning strength (8, 32, 256, 512).
///
/// The engine's seam carries the level as text (the API's `effort_kind`
/// admits a digit 1..=100 through, and the engine's `ReasoningSpec::effort`
/// holds it as text), so a run of digits rides the same [`flowtilla_models::effort::EffortInput::Int`]
/// route [`qwen4_effort_hook`](crate::qwen4::engines::basalt::qwen4_effort_hook) spells for Qwen4.
///
/// # Errors
///
/// Never: the dialect maps every level (its `none` and `minimal` are its
/// `low`), so the `Err` is [`RenderModel::effort_level`]'s refusal shape,
/// which the seam carries.
pub fn effort_hook(level: &str) -> Result<String, String> {
    let typed = if level.bytes().all(|b| b.is_ascii_digit()) && !level.is_empty() {
        match level.parse::<i64>() {
            Ok(number) => flowtilla_models::effort::EffortInput::Int(number),
            Err(_) => flowtilla_models::effort::EffortInput::Str(level.to_string()),
        }
    } else {
        flowtilla_models::effort::EffortInput::Str(level.to_string())
    };
    Ok(dialect::effort_level(&typed))
}

/// The Muse Glimmer `caps` (basalt @ v0.10.0, serve/models/museglimmer.py
/// 252-253) as the JSON object `/props` answers under `chat_template_caps`
/// (`dict(dialect.caps)`), in Python's key order - the shared
/// [`caps_json`](flowtilla_engine::basalt::render::caps_json) build over [`dialect::CAPS`],
/// the same build `deepseek41::caps_json`
/// does for V4.1.
#[must_use]
pub fn caps_json() -> serde_json::Map<String, Value> {
    flowtilla_engine::basalt::render::caps_json(&dialect::CAPS)
}

/// The Muse Glimmer arm of the render's template match (the parent's
/// [`render_text`](flowtilla_engine::basalt::render::render_text)): the literal marking exactly as the
/// Jinja arm does (basalt @ 0db0a4faa, serve/service.py 1373-1381), then the
/// `_Renderer` pass over the marked messages (basalt @ v0.10.0,
/// serve/models/museglimmer.py 210-233), then the kwargs the inner template
/// reads: `enable_thinking` false when thinking is off and `reasoning_effort`
/// when the request names one, both through the dialect's `template_kwargs`
/// (266-272: off is the template's lowest strength - `reasoning_effort` low -
/// and `preserve_reasoning` is dropped, the template keeps every message's
/// `reasoning_content`), then `bos_token` the dialect's own (233) and
/// `current_date` the render's today (unless the kwargs already hold one).
///
/// `rust_differs`: Python's `_Renderer` answers `strftime_now` with
/// `datetime.now()` - the LOCAL date - when the template names no
/// `current_date` (museglimmer.py 232). This crate has no time-zone code and
/// forbids unsafe, so the parent's arm passes [`utc_today`]'s UTC date and the
/// template reads `current_date` directly; a server whose local date is not
/// UTC answers the other day around midnight UTC.
///
/// # Errors
///
/// The parent's 400 `invalid_request_error` for the template's request errors
/// (`TemplateError::Request`, Python's `raise_exception` texts) and 500
/// `server_error` for its other failures, as the Jinja arm maps them.
pub fn render(
    model: &RenderModel,
    template: &ChatTemplate,
    messages: &Value,
    tools: Option<&Value>,
    thinking: bool,
    effort: Option<&str>,
    today: &str,
) -> Result<Rendered, EngineError> {
    // The Jinja arm's marking (serve/service.py 1373-1381): the literal tags
    // in the messages and the tools become the dialect's marks, and the marks
    // come back out of the rendered text as plain spans.
    let (render_messages, render_tools, changed) = match messages {
        Value::Array(msgs) => {
            let (marked, marked_tools, changed) =
                flowtilla_models::literals::mark_think_literals(msgs, tools, &model.literal_tags);
            (Value::Array(marked), marked_tools, changed)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
            (messages.clone(), tools.cloned(), false)
        }
    };
    // The `_Renderer` pass over the marked messages.
    let out = renderer_pass(&render_messages);
    // The kwargs (museglimmer.py 266-272 over the request's): the switch off
    // is the effort low, `preserve_reasoning` never reaches the template.
    let mut kwargs = serde_json::Map::new();
    if !thinking {
        kwargs.insert("enable_thinking".to_string(), serde_json::json!(false));
    }
    if let Some(eff) = effort {
        kwargs.insert("reasoning_effort".to_string(), serde_json::json!(eff));
    }
    let mut kwargs = dialect::template_kwargs(&kwargs);
    kwargs.insert("bos_token".to_string(), serde_json::json!(dialect::BOS));
    if !kwargs.contains_key("current_date") {
        kwargs.insert("current_date".to_string(), serde_json::json!(today));
    }
    let text = template
        .render(&out, render_tools.as_ref(), true, &kwargs)
        .map_err(|e| match e {
            flowtilla_models::jinja::TemplateError::Request(message) => {
                flowtilla_engine::basalt::render::request_error(message)
            }
            flowtilla_models::jinja::TemplateError::Template(message) => {
                flowtilla_engine::basalt::render::engine_error(message)
            }
        })?;
    let (body, plain) = if changed {
        flowtilla_models::literals::unmark_think_literals(&text, &model.literal_tags)
    } else {
        (text, Vec::new())
    };
    Ok((body, plain, Vec::new()))
}

/// `_Renderer.render`'s pass over the messages (basalt @ v0.10.0,
/// serve/models/museglimmer.py 210-231): the server orders a turn's tool
/// results by their calls and drops the ids, so the n-th result of a run
/// answers the turn's n-th call - an unnamed result takes the n-th call's
/// function name - and each call's arguments string becomes the object (the
/// template has no JSON parser; a string that is not JSON stays the string,
/// Python's `ValueError` pass). A message that is not an object rides
/// untouched: Python's `m.get` would raise on it, and the route's messages are
/// always dicts.
fn renderer_pass(messages: &Value) -> Value {
    let Value::Array(msgs) = messages else {
        return messages.clone();
    };
    let mut out: Vec<Value> = Vec::with_capacity(msgs.len());
    let mut calls: Vec<Value> = Vec::new();
    let mut n = 0usize;
    for m in msgs {
        let Value::Object(map) = m else {
            calls.clear();
            n = 0;
            out.push(m.clone());
            continue;
        };
        let role = map.get("role").and_then(Value::as_str).unwrap_or_default();
        if role == "tool" {
            let mut m = m.clone();
            let unnamed = match map.get("name") {
                None | Some(Value::Null) => true,
                Some(Value::String(s)) => s.is_empty(),
                Some(_) => false,
            };
            if unnamed && n < calls.len() {
                let name = calls[n]
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty());
                if let (Some(name), Some(m)) = (name, m.as_object_mut()) {
                    m.insert("name".to_string(), serde_json::json!(name));
                }
            }
            n += 1;
            out.push(m);
        } else if role == "assistant" {
            // The turn's calls, rebuilt: the non-empty list the template reads
            // (Python's `m.get("tool_calls")` truthy check); an absent, null or
            // empty one takes the else's reset below.
            let tool_calls = map
                .get("tool_calls")
                .and_then(Value::as_array)
                .filter(|tc| !tc.is_empty());
            if let Some(tool_calls) = tool_calls {
                calls.clear();
                n = 0;
                let mut rebuilt: Vec<Value> = Vec::new();
                for c in tool_calls {
                    let mut call = c.clone();
                    let function = match call.get("function") {
                        Some(Value::Object(f)) => f.clone(),
                        _ => serde_json::Map::new(),
                    };
                    let mut function = function;
                    if let Some(Value::String(args)) = function.get("arguments") {
                        // Python's `json.loads(fn["arguments"] or "{}")`: the empty
                        // string is `{}`; a string that is not JSON stays as it is.
                        let text = if args.is_empty() { "{}" } else { args.as_str() };
                        if let Ok(parsed) = serde_json::from_str::<Value>(text) {
                            function.insert("arguments".to_string(), parsed);
                        }
                    }
                    if let Some(call_map) = call.as_object_mut() {
                        call_map.insert("function".to_string(), Value::Object(function));
                    }
                    rebuilt.push(call);
                }
                calls = rebuilt;
                let mut m = m.clone();
                if let Some(m_map) = m.as_object_mut() {
                    m_map.insert("tool_calls".to_string(), Value::Array(calls.clone()));
                }
                out.push(m);
            } else {
                calls.clear();
                n = 0;
                out.push(m.clone());
            }
        } else {
            calls.clear();
            n = 0;
            out.push(m.clone());
        }
    }
    Value::Array(out)
}

/// Today's UTC date as `YYYY-MM-DD` (the `_Renderer`'s `strftime_now` word,
/// `rust_differs`: Python's is the LOCAL date - see [`render`]).
#[must_use]
pub fn utc_today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = i64::try_from(secs).unwrap_or(i64::MAX).div_euclid(86_400);
    civil_from_days(days)
}

/// Days since 1970-01-01 as `YYYY-MM-DD` (Howard Hinnant's `civil_from_days`;
/// no new dependency, no unsafe).
fn civil_from_days(days: i64) -> String {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(test)]
mod tests {
    use super::museglimmer_vision_check;

    /// The meta of one Muse Glimmer pack with the encoder's block count under
    /// `museglimmer_dialect::VISION_LAYERS_KEY` (`museglimmer.vision.block_count`).
    fn glimmer_meta(blocks: &serde_json::Value) -> serde_json::Value {
        serde_json::json!({"gguf_kv": {crate::museglimmer::dialect::VISION_LAYERS_KEY: blocks}})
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
