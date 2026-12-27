//! The `GenRequest` -> [`ShapeConfig`] mapping of one request (LE1 step 1),
//! the way the LA7 test mapping builds it from a Python session's inputs
//! (`tests/data/shaping_la7/mapping.rs` 16-109) - here from the request
//! fields and the [`ShapeModel`] instead of the corpus record.

use std::collections::HashMap;

use serde_json::{json, Map, Value};

use flowtilla_models::parse::forced_call;

use crate::basalt::backend::session_task::SinkFacts;
use crate::generate::{GenRequest, ToolChoice};
use crate::shaping::budget::{reasoning_budget, request_budget, AnswerRoom, RequestBudget};
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::ShapeTok;
use crate::shaping::gprompt0::{first_pass_grammar_at, forced_under_grammar};
use crate::shaping::parse_seam::ShapeParser;
use crate::shaping::shaper::{ShapeCaps, ShapeConfig, ShapeDialect, ShapePrompt};
use crate::shaping::{think_off_grammar, ThinkGuard};

/// One model's shaping kit, built ONCE per configured model at start-up
/// (`LC5b`) from flowtilla-models. `sink.rs` re-exports it (the module graph
/// stays a tree: the mapping reads the kit, the kit knows nothing of the sink).
pub struct ShapeModel<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static> {
    /// The tokenizer for the life of the process: the Shaper borrows it
    /// (`Shaper<'a, T, P>`), so the wiring leaks ONE per configured model at
    /// start-up (`Box::leak`); a model reload must reuse that same reference,
    /// never leak again.
    pub tok: &'static T,
    /// The dialect, cloned into every request's Shaper.
    pub dialect: ShapeDialect,
    /// `Service.marks`: the special token ids as their own text.
    pub marks: HashMap<u32, String>,
    /// `OutputParser::new` / `Qwen4Parser::new`: (thinking, tools, `stream_tools`).
    pub parser: fn(bool, Option<&serde_json::Value>, bool) -> P,
    /// The dialect's `forced_opening` (`serve/models/__init__.py::Dialect.forced_opening`):
    /// the opening a forced call's text starts with; `request_shape` hands it
    /// to `forced_call` as Python's routes hand `self.svc.dialect.forced_opening`.
    pub forced_opening: fn(Option<&str>) -> String,
    /// The engine capabilities every request's [`ShapeConfig`] carries.
    pub caps: ShapeCaps,
    /// `thinking_loop_tokens` (S277, default 256; 0 = off).
    pub thinking_loop_tokens: i64,
    /// The service's default thinking budget: Python's `svc.reasoning_budget_tokens`
    /// (`basalt @ 0db0a4faa, serve/service.py 274`; 0/None = none; `LC5b` fills
    /// it from config). It is `reasoning_budget`'s default (S345-373).
    pub reasoning_budget_tokens: Option<i64>,
    /// The service's `answer_room` setting (Python's `svc.answer_room`, "auto"
    /// by default, `basalt @ 0db0a4faa, serve/service.py 275`).
    pub answer_room: AnswerRoom,
    /// Python `Service.grammar_engine` (`serve/service_core.py::ServiceCore.__init__`): the
    /// engine understands the request's grammar key. The kit copies
    /// [`KitSettings::grammar_engine`](crate::family::KitSettings).
    pub grammar_engine: bool,
    /// Python `Dialect.grammar_bans_thinking` (`serve/models/__init__.py::Dialect`):
    /// with thinking off a request's own grammar is told, so its think tag
    /// never opens. Qwen, Qwen4 and Gemma4 set it.
    pub grammar_bans_thinking: bool,
    /// `serve/service_prompt.py::ServicePrompt.minimal_off`: `minimal` effort is
    /// thinking off for a template without a minimal level - the dialect's
    /// `minimal_effort` false. The same value as the family's
    /// `RenderModel::minimal_off`, so the sink's thinking matches the render's.
    pub minimal_off: bool,
}

/// The shaped request's config and the tools value the parser is built with.
pub(crate) struct RequestShape {
    pub(crate) cfg: ShapeConfig,
    /// The `tools` for `(model.parser)(thinking, tools, true)`: the tools
    /// `forced_call` hands with the choice - `basalt @ 0db0a4faa,
    /// serve/frontend.py 1013-1035` passes them to the parser, and a `none`
    /// choice means the parser sees no tools at all.
    pub(crate) tools: Option<Value>,
    /// The request's grammar after the thinking-off grammar guard
    /// (`serve/service.py::Service.run` 57-64): the request's own when the
    /// guard does not fire.
    pub(crate) grammar: Option<String>,
    /// `serve/service.py::Service.run`'s `forced_now and has_grammar`, over
    /// the guarded grammar: the session resolves a rendered prompt that ends
    /// with the forced opening to ids before the first GEN.
    pub(crate) forced_grammar: bool,
}

/// The request's `thinking`: Python's `ServicePrompt.thinking_on`
/// (`serve/service_prompt.py::ServicePrompt.thinking_on`), with the
/// dialect's `none_effort` and the forced call's opening (`force`) as
/// arguments. A raw (completions) request is thinking-off always. Thinking
/// on (`ReasoningSpec.thinking`: Python's
/// `kwargs.get("enable_thinking", True) is not False`) opens a block. With
/// thinking off, a forced call prefilled onto the prompt bans the block;
/// without one, `none_effort` decides: a template with its own `none`
/// level still opens a short block. `minimal_off`
/// (`serve/service_prompt.py::ServicePrompt.minimal_off`) runs first: `minimal` effort is
/// thinking off for a template without that level.
#[must_use]
pub(crate) fn thinking_of(req: &GenRequest, none_effort: bool, minimal_off: bool, force: Option<&str>) -> bool {
    if req.reasoning.raw {
        return false;
    }
    // `ServicePrompt.minimal_off`: `minimal` is thinking off for a template without that level.
    let minimal = minimal_off && req.reasoning.effort.as_deref() == Some("minimal");
    if req.reasoning.thinking && !minimal {
        return true;
    }
    if force.is_some_and(|s| !s.is_empty()) {
        return false;
    }
    none_effort
}

/// The request's [`ShapeConfig`] and parser tools, as `Service.run`'s
/// arguments of S1718-1747 read from the request.
pub(crate) fn request_shape<T: ShapeTok + ShapeEncode + Send + Sync + 'static, P: ShapeParser + Send + 'static>(
    model: &ShapeModel<T, P>,
    req: &GenRequest,
    facts: &SinkFacts,
) -> RequestShape {
    let stops: Vec<String> = req.stop.iter().filter(|s| !s.is_empty()).cloned().collect();
    let tools_value = tools_json(req);
    // The forced opening and the tools to offer: `forced_call`
    // (`flowtilla_models::parse::forced_call`, Python's
    // `serve/frontend.py::forced_call`), with the model's own
    // `forced_opening` (`serve/models/__init__.py::Dialect.forced_opening`),
    // exactly as `render_text` hands it. None for auto/none. A choice naming
    // a tool the request lacks is a Python 400 at the API layer; this seam
    // has no error door, so it falls back to the plain tools with no force.
    let opening = |name: &str| (model.forced_opening)(if name.is_empty() { None } else { Some(name) });
    let (tools, force) = match forced_call(
        &choice_json(&req.tool_choice),
        tools_value.as_ref().unwrap_or(&Value::Null),
        Some(&opening),
    ) {
        Ok(pair) => pair,
        Err(_) => (tools_value, None),
    };
    // `thinking_on` needs the force, so it runs after `forced_call`; the
    // budget below reads it, with the same results as before.
    let thinking = thinking_of(req, model.dialect.none_effort, model.minimal_off, force.as_deref());
    // S57-64: the thinking-off grammar guard, over `thinking_on` and the
    // forced call's tools (Python's `bool(tools)`: an empty list is none).
    let guard = ThinkGuard {
        grammar_engine: model.grammar_engine,
        thinks_in_blocks: model.dialect.texts.thinks_in_blocks,
        grammar_bans_thinking: model.grammar_bans_thinking,
    };
    let has_tools = tools
        .as_ref()
        .is_some_and(|value| value.as_array().is_none_or(|list| !list.is_empty()));
    let grammar = think_off_grammar(req.grammar.as_deref(), thinking, has_tools, guard);
    // `serve/service.py::Service.run`: `forced_now and has_grammar`, over the guarded grammar.
    let forced_grammar = forced_under_grammar(force.as_deref(), thinking, grammar.as_deref());
    // The ids branch of the same block: the prompt ends with Python's `opening_text`
    // (`nothink_lead + force`), whose token count is `tail_n`. A text prompt has no ids
    // here; the session resolves one that ends with the opening to ids first.
    let grammar_at0 = match (facts.prompt_ids.as_deref(), force.as_deref()) {
        (Some(ids), Some(force)) if forced_grammar => {
            let opening_text = format!("{}{force}", model.dialect.no_think_lead);
            first_pass_grammar_at(ids.len(), ShapeEncode::encode(model.tok, &opening_text, true).len())
        }
        _ => 0,
    };
    // The small sampling map `request_budget`/`reasoning_budget` read, from
    // the request's own budget field (S345-373; mapping.rs 34-42 does the
    // same from the session's sampling dict). Their error is unreachable for
    // a number this fn inserted; the spec-mapped fallback keeps it total.
    let mut sampling = Map::new();
    if let Some(tokens) = req.reasoning.budget_tokens {
        sampling.insert("reasoning_budget_tokens".to_string(), json!(tokens));
    }
    let req_budget =
        request_budget(&sampling).unwrap_or_else(|_| RequestBudget::from_spec(req.reasoning.budget_tokens).0);
    let budget = if thinking {
        // S358-359: a request that names no budget field takes the service's
        // default (`svc.reasoning_budget_tokens`, S274); a named field - also a
        // 0 - keeps its own value.
        reasoning_budget(&sampling, model.reasoning_budget_tokens).unwrap_or_default()
    } else {
        None
    };
    RequestShape {
        cfg: ShapeConfig {
            thinking,
            max_new: i64::from(req.max_new),
            answer_room: model.answer_room,
            req_budget,
            budget,
            thinking_loop_tokens: model.thinking_loop_tokens,
            stops,
            force,
            // S113: `has_grammar` is whether THIS request carries a grammar after the guard;
            // the model's caps keep the rest.
            caps: ShapeCaps {
                has_grammar: grammar.is_some(),
                ..model.caps
            },
            prompt: ShapePrompt {
                // A text prompt has prompt_len 0 (SinkFacts, IR-8): the
                // answer room then comes from the cap alone - the gap test
                // `le1_gap_text_prompt_has_no_prompt_length` pins it. No
                // settle runs here (single pass), so the counted prompt of
                // S1940-1967 never enters.
                prompt_len: i64::from(facts.prompt_len),
                max_context: i64::from(facts.max_context),
                clip_text_prompt: false,
                grammar_at0,
            },
        },
        tools,
        grammar,
        forced_grammar,
    }
}

/// The request's `tool_choice` as the JSON `forced_call` reads it
/// (`tool_choice_of`, parse.rs 490-536).
fn choice_json(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(name) => json!({"type": "function", "function": {"name": name}}),
    }
}

/// The request's tools as the JSON array the parser reads: `{"name",
/// "description", "parameters"}` objects (`ToolSpec`, generate.rs 189-196;
/// the LA8 tests' `tools()`), `parameters_json` parsed - an unparsable one
/// is `{}`. Empty means no tools (`None`, mapping.rs 107).
fn tools_json(req: &GenRequest) -> Option<Value> {
    if req.tools.is_empty() {
        return None;
    }
    let list: Vec<Value> = req
        .tools
        .iter()
        .map(|tool| {
            let parameters = serde_json::from_str::<Value>(&tool.parameters_json).unwrap_or_else(|_| json!({}));
            json!({
                "name": tool.name,
                "description": tool.description.as_deref().map_or(Value::Null, Value::from),
                "parameters": parameters,
            })
        })
        .collect();
    Some(Value::Array(list))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::basalt::backend::session_task::TokenSink;
    use crate::generate::{Prompt, ToolSpec};
    use crate::shaping::close::DialectTexts;
    use flowtilla_models::byte_tok::ByteTokenizer;
    use flowtilla_models::parse::{OutputParser, CALL_START};

    /// The Qwen opening, exactly what `forced_call`'s `None` branch returns
    /// (`flowtilla_models::parse::forced_call`).
    fn qwen_forced_opening(name: Option<&str>) -> String {
        match name {
            Some(n) if !n.is_empty() => format!("{CALL_START}\n<function={n}>\n"),
            _ => format!("{CALL_START}\n"),
        }
    }

    /// The kit of the unit: the sink kit's model shape with no marks and the
    /// unit caps (`has_grammar` false on the model).
    fn kit() -> ShapeModel<ByteTokenizer, OutputParser> {
        ShapeModel {
            tok: Box::leak(Box::new(ByteTokenizer::new())),
            dialect: ShapeDialect {
                texts: DialectTexts {
                    reasoning_close: "\n</think>\n\n".to_string(),
                    reasoning_wrap_up:
                        "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n".to_string(),
                    answer_lead: String::new(),
                    call_newlines: 2,
                    thinks_in_blocks: false,
                    call_closes_message: false,
                },
                stop_ids: Vec::new(),
                reasoning_ban: String::new(),
                forced_call_ends_reply: false,
                no_think_lead: String::new(),
                none_effort: false,
            },
            marks: HashMap::new(),
            parser: OutputParser::new,
            forced_opening: qwen_forced_opening,
            caps: ShapeCaps {
                soft_stops: false,
                ban_allowed: true,
                has_grammar: false,
            },
            thinking_loop_tokens: 256,
            reasoning_budget_tokens: None,
            answer_room: AnswerRoom::Fixed(0),
            grammar_engine: false,
            grammar_bans_thinking: false,
            minimal_off: false,
        }
    }

    /// C2 (S1767): the request's config carries the model's caps with
    /// `has_grammar` set from THIS request's grammar and nothing else.
    #[test]
    fn caps_has_grammar_follows_the_requests_grammar() {
        let m = kit();
        let facts = SinkFacts {
            max_context: 0,
            prompt_len: 4,
            prompt_ids: None,
            prompt_ids_later: None,
            prompt_clips: false,
            batched: false,
        };
        let plain = request_shape(&m, &GenRequest::text("hi".to_string(), 64), &facts);
        let mut req = GenRequest::text("hi".to_string(), 64);
        req.grammar = Some(r#"{"type":"object"}"#.to_string());
        let shaped = request_shape(&m, &req, &facts);
        assert!(!plain.cfg.caps.has_grammar, "a request without a grammar has none");
        assert!(shaped.cfg.caps.has_grammar, "a request with a grammar has one");
        assert_eq!(shaped.cfg.caps.soft_stops, m.caps.soft_stops, "rest copied");
        assert_eq!(shaped.cfg.caps.ban_allowed, m.caps.ban_allowed, "rest copied");
    }

    fn facts() -> SinkFacts {
        SinkFacts {
            max_context: 0,
            prompt_len: 4,
            prompt_ids: None,
            prompt_ids_later: None,
            prompt_clips: false,
            batched: false,
        }
    }

    /// S57-64 through `request_shape`: a thinks-in-blocks dialect on a grammar
    /// engine gets the text grammar with thinking off, and it counts as the
    /// request's grammar (S113); thinking on or no grammar engine leaves none.
    #[test]
    fn request_shape_runs_the_thinking_off_guard() {
        let mut model = kit();
        model.grammar_engine = true;
        model.dialect.texts.thinks_in_blocks = true;
        let mut req = GenRequest::text("hi".to_string(), 64);
        req.reasoning.thinking = false;
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(
            shaped.grammar,
            Some(r#"{"kind":"text","calls":false,"think":false}"#.to_string())
        );
        assert!(shaped.cfg.caps.has_grammar);

        req.reasoning.thinking = true;
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(shaped.grammar, None);
        assert!(!shaped.cfg.caps.has_grammar);

        req.reasoning.thinking = false;
        model.grammar_engine = false;
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(shaped.grammar, None);
    }

    /// S57-64: a `grammar_bans_thinking` dialect tells the request's own
    /// object grammar `think: false`, and adds none when there is none.
    #[test]
    fn request_shape_tells_a_request_grammar_on_a_bans_thinking_dialect() {
        let mut model = kit();
        model.grammar_engine = true;
        model.grammar_bans_thinking = true;
        let mut req = GenRequest::text("hi".to_string(), 64);
        req.reasoning.thinking = false;
        req.grammar = Some(r#"{"kind":"json_object"}"#.to_string());
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(
            shaped.grammar,
            Some(r#"{"kind":"json_object","think":false}"#.to_string())
        );

        req.grammar = None;
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(shaped.grammar, None);
    }

    /// The sink hands the session the guarded grammar only when the guard
    /// changed the request's.
    #[test]
    fn shaper_sink_reports_only_a_changed_grammar() {
        let mut model = kit();
        model.grammar_engine = true;
        model.dialect.texts.thinks_in_blocks = true;
        let mut req = GenRequest::text("hi".to_string(), 64);
        req.reasoning.thinking = false;
        let sink = crate::shaping::ShaperSink::for_request(&model, &req, &facts());
        assert_eq!(
            sink.guarded_grammar(),
            Some(r#"{"kind":"text","calls":false,"think":false}"#.to_string())
        );

        req.reasoning.thinking = true;
        let sink = crate::shaping::ShaperSink::for_request(&model, &req, &facts());
        assert_eq!(sink.guarded_grammar(), None);

        // A request grammar the guard leaves alone is not handed back either.
        req.grammar = Some(r#"{"kind":"json_object"}"#.to_string());
        let sink = crate::shaping::ShaperSink::for_request(&model, &req, &facts());
        assert_eq!(sink.guarded_grammar(), None);
    }

    /// S57-64's `bool(tools)` is the forced call's tools: offered tools give `calls: true`, a `none` choice offers none.
    #[test]
    fn request_shape_guard_calls_follow_the_offered_tools() {
        let mut model = kit();
        model.grammar_engine = true;
        model.dialect.texts.thinks_in_blocks = true;
        let mut req = GenRequest::text("hi".to_string(), 64);
        req.reasoning.thinking = false;
        req.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];

        req.tool_choice = ToolChoice::Auto;
        assert_eq!(
            request_shape(&model, &req, &facts()).grammar,
            Some(r#"{"kind":"text","calls":true,"think":false}"#.to_string())
        );

        req.tool_choice = ToolChoice::None;
        assert_eq!(
            request_shape(&model, &req, &facts()).grammar,
            Some(r#"{"kind":"text","calls":false,"think":false}"#.to_string())
        );
    }

    #[test]
    fn request_shape_guards_a_forced_call_with_thinking_off() {
        let mut model = kit();
        model.grammar_engine = true;
        model.dialect.texts.thinks_in_blocks = true;
        let mut req = GenRequest::text("hi".to_string(), 64);
        req.reasoning.thinking = false;
        req.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];

        req.tool_choice = ToolChoice::Named("f".to_string());
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(
            shaped.grammar,
            Some(r#"{"kind":"text","calls":true,"think":false}"#.to_string())
        );
        assert!(shaped.cfg.caps.has_grammar);
        assert!(shaped.forced_grammar);

        req.tool_choice = ToolChoice::Required;
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(
            shaped.grammar,
            Some(r#"{"kind":"text","calls":true,"think":false}"#.to_string())
        );
        assert!(shaped.cfg.caps.has_grammar);
        assert!(shaped.forced_grammar);

        req.tool_choice = ToolChoice::Named("f".to_string());
        req.grammar = Some(r#"{"kind":"json_object"}"#.to_string());
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(
            shaped.grammar,
            Some(r#"{"kind":"json_object","think":false}"#.to_string())
        );
        assert!(shaped.forced_grammar);

        req.reasoning.thinking = true;
        req.grammar = None;
        let shaped = request_shape(&model, &req, &facts());
        assert_eq!(shaped.grammar, None);
        assert!(!shaped.forced_grammar);
    }

    #[test]
    fn request_shape_sends_the_first_pass_offset_for_an_ids_prompt() {
        let mut model = kit();
        model.grammar_engine = true;
        model.dialect.texts.thinks_in_blocks = true;
        let hello = ShapeEncode::encode(model.tok, "hello world", true).len();
        let Ok(hello_i64) = i64::try_from(hello) else {
            panic!("the offset fits an i64");
        };
        let ids = ShapeEncode::encode(model.tok, "hello world<tool_call>\n<function=f>\n", true);
        let mut req = GenRequest::new(Prompt::Tokens(ids.clone()), 64);
        req.reasoning.thinking = false;
        req.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];
        req.tool_choice = ToolChoice::Named("f".to_string());
        let ids_facts = SinkFacts {
            prompt_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            prompt_ids: Some(Arc::from(ids.as_slice())),
            ..facts()
        };

        let shaped = request_shape(&model, &req, &ids_facts);
        assert_eq!(shaped.cfg.prompt.grammar_at0, hello_i64);

        model.grammar_engine = false;
        let shaped = request_shape(&model, &req, &ids_facts);
        assert_eq!(shaped.cfg.prompt.grammar_at0, 0);

        model.grammar_engine = true;
        req.tool_choice = ToolChoice::Auto;
        let shaped = request_shape(&model, &req, &ids_facts);
        assert_eq!(shaped.cfg.prompt.grammar_at0, 0);

        let mut text = GenRequest::text("hi".to_string(), 64);
        text.reasoning.thinking = false;
        text.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];
        text.tool_choice = ToolChoice::Named("f".to_string());
        let shaped = request_shape(&model, &text, &facts());
        assert_eq!(shaped.cfg.prompt.grammar_at0, 0);
    }

    #[test]
    fn request_shape_applies_minimal_off() {
        let facts = facts();
        let mut model = kit();
        model.minimal_off = true;

        let mut req = GenRequest::text("hi".to_string(), 64);
        req.reasoning.thinking = true;
        req.reasoning.effort = Some("minimal".to_string());
        assert!(!request_shape(&model, &req, &facts).cfg.thinking);

        model.minimal_off = false;
        assert!(request_shape(&model, &req, &facts).cfg.thinking);

        model.minimal_off = true;
        req.reasoning.effort = Some("low".to_string());
        assert!(request_shape(&model, &req, &facts).cfg.thinking);
    }

    #[test]
    fn minimal_off_lets_a_forced_call_take_the_offset() {
        let mut model = kit();
        model.minimal_off = true;
        model.grammar_engine = true;
        model.grammar_bans_thinking = true;
        model.dialect.texts.thinks_in_blocks = true;
        let hello = ShapeEncode::encode(model.tok, "hello world", true).len();
        let Ok(hello_i64) = i64::try_from(hello) else {
            panic!("the offset fits an i64");
        };
        let ids = ShapeEncode::encode(model.tok, "hello world<tool_call>\n<function=f>\n", true);
        let mut req = GenRequest::new(Prompt::Tokens(ids.clone()), 64);
        req.reasoning.thinking = true;
        req.reasoning.effort = Some("minimal".to_string());
        req.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];
        req.tool_choice = ToolChoice::Named("f".to_string());
        req.grammar = Some(r#"{"kind":"json_object"}"#.to_string());
        let ids_facts = SinkFacts {
            prompt_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            prompt_ids: Some(Arc::from(ids.as_slice())),
            ..facts()
        };

        let shaped = request_shape(&model, &req, &ids_facts);
        assert_eq!(
            shaped.grammar,
            Some(r#"{"kind":"json_object","think":false}"#.to_string())
        );
        assert!(shaped.forced_grammar);
        assert_eq!(shaped.cfg.prompt.grammar_at0, hello_i64);

        model.minimal_off = false;
        let shaped = request_shape(&model, &req, &ids_facts);
        assert!(!shaped.forced_grammar);
        assert_eq!(shaped.cfg.prompt.grammar_at0, 0);
    }

    #[test]
    fn shaper_sink_hands_the_forced_offset_to_the_first_pass() {
        let mut model = kit();
        model.grammar_engine = true;
        model.dialect.texts.thinks_in_blocks = true;
        let hello = ShapeEncode::encode(model.tok, "hello world", true).len();
        let Ok(hello_u32) = u32::try_from(hello) else {
            panic!("the offset fits a u32");
        };
        let ids = ShapeEncode::encode(model.tok, "hello world<tool_call>\n<function=f>\n", true);
        let mut req = GenRequest::new(Prompt::Tokens(ids.clone()), 64);
        req.reasoning.thinking = false;
        req.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];
        req.tool_choice = ToolChoice::Named("f".to_string());
        let ids_facts = SinkFacts {
            prompt_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            prompt_ids: Some(Arc::from(ids.as_slice())),
            ..facts()
        };

        let mut sink = crate::shaping::ShaperSink::for_request(&model, &req, &ids_facts);
        assert!(sink.forced_call_under_grammar());
        let Some(words) = sink.first_pass() else {
            panic!("the fresh sink has first-pass words");
        };
        assert_eq!(words.grammar_at, Some(hello_u32));
        assert_eq!(
            sink.guarded_grammar(),
            Some(r#"{"kind":"text","calls":true,"think":false}"#.to_string())
        );
    }

    /// `thinking_on` over the Python golden: every row's `thinking_on`
    /// is the expected value. `enable_thinking` absent, `true`, `None`
    /// and `0` all map to `reasoning.thinking = true` (Python's test is
    /// `is not False`); only `false` maps to off.
    #[test]
    fn thinking_of_matches_the_python_thinking_on_golden() {
        let Ok(doc) = serde_json::from_str::<Value>(include_str!("../../../tests/data/none_effort/thinking_on.json"))
        else {
            panic!("the none_effort golden parses");
        };
        let Some(rows) = doc.get("rows").and_then(Value::as_array) else {
            panic!("the none_effort golden has a rows array");
        };
        assert!(!rows.is_empty(), "the golden has rows");
        for row in rows {
            let Some(none_effort) = row.get("none_effort").and_then(Value::as_bool) else {
                panic!("row has a boolean none_effort: {row}");
            };
            let Some(kwargs) = row.get("kwargs") else {
                panic!("row has kwargs: {row}");
            };
            let Some(expected) = row.get("thinking_on").and_then(Value::as_bool) else {
                panic!("row has a boolean thinking_on: {row}");
            };
            let force = match row.get("force") {
                Some(Value::Null) | None => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(other) => panic!("row force is null or a string: {other}"),
            };
            let mut req = GenRequest::text("hi".to_string(), 64);
            req.reasoning.thinking = !matches!(kwargs.get("enable_thinking"), Some(Value::Bool(false)));
            assert_eq!(
                thinking_of(&req, none_effort, false, force.as_deref()),
                expected,
                "row {row} maps to thinking_of(none_effort={none_effort}, force={force:?})"
            );
        }
    }

    /// Through `request_shape`: a `none_effort` kit keeps thinking on
    /// with thinking off and `ToolChoice::Auto` (no force), a named
    /// forced tool bans it, and a raw request is off whatever
    /// `none_effort` says.
    #[test]
    fn request_shape_applies_none_effort_and_force() {
        let facts = facts();
        let mut model = kit();
        model.dialect.none_effort = true;

        let mut auto = GenRequest::text("hi".to_string(), 64);
        auto.reasoning.thinking = false;
        assert!(
            request_shape(&model, &auto, &facts).cfg.thinking,
            "none_effort with no force opens a block"
        );

        let mut forced = GenRequest::text("hi".to_string(), 64);
        forced.reasoning.thinking = false;
        forced.tools = vec![ToolSpec::new("f".to_string(), "{}".to_string())];
        forced.tool_choice = ToolChoice::Named("f".to_string());
        assert!(
            !request_shape(&model, &forced, &facts).cfg.thinking,
            "a forced call with thinking off bans the block"
        );

        for none_effort in [false, true] {
            let mut model = kit();
            model.dialect.none_effort = none_effort;
            let mut raw = GenRequest::text("hi".to_string(), 64);
            raw.reasoning.raw = true;
            assert!(
                !request_shape(&model, &raw, &facts).cfg.thinking,
                "a raw request is thinking-off with none_effort={none_effort}"
            );
        }
    }

    fn open_marker(name: Option<&str>) -> String {
        format!("[OPEN]{}", name.unwrap_or(""))
    }

    /// `request_shape` hands the model's `forced_opening` to `forced_call`,
    /// not the Qwen default: a named choice names the tool, `required` with
    /// two tools names none, and `auto` forces nothing.
    #[test]
    fn request_shape_uses_the_models_forced_opening() {
        let facts = facts();
        let mut model = kit();
        model.forced_opening = open_marker;
        let tools = vec![
            ToolSpec::new("get_weather".to_string(), "{}".to_string()),
            ToolSpec::new("get_time".to_string(), "{}".to_string()),
        ];

        let mut named = GenRequest::text("hi".to_string(), 64);
        named.tools = tools.clone();
        named.tool_choice = ToolChoice::Named("get_weather".to_string());
        assert_eq!(
            request_shape(&model, &named, &facts).cfg.force,
            Some("[OPEN]get_weather".to_string()),
            "a named choice opens with the model's forced_opening"
        );

        let mut required = GenRequest::text("hi".to_string(), 64);
        required.tools = tools.clone();
        required.tool_choice = ToolChoice::Required;
        assert_eq!(
            request_shape(&model, &required, &facts).cfg.force,
            Some("[OPEN]".to_string()),
            "required with two tools opens unnamed, through the model's forced_opening"
        );

        let mut auto = GenRequest::text("hi".to_string(), 64);
        auto.tools = tools;
        auto.tool_choice = ToolChoice::Auto;
        assert_eq!(
            request_shape(&model, &auto, &facts).cfg.force,
            None,
            "auto forces nothing"
        );
    }
}
