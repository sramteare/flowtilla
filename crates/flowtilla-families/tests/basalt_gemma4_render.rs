#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code)] // the shared render_models.rs helpers this file does not use
//! The Gemma 4 chat render (P4): the `Gemma4` arm of the Basalt render
//! (`flowtilla_families::gemma4::engines::basalt`) against the Python reference
//! (`serve/models/gemma4.py`, basalt @ 0db0a4faa) - the dialect's kwargs over
//! `template_args` (407-414), the `_Renderer`'s tool-result tying and tool
//! wrap (370-383), the image-pad expansion (385), the identity `effort_level`
//! (401-404) and the `caps` (398-399).
//!
//! The packs are the byte-per-char stand-in tokenizer of
//! `data/basalt_le4/render_models.rs` (the ids are not the pack's; only the
//! rendered text is asserted here).

use flowtilla_engine::basalt::render::{render, RenderModel};
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolCall, ToolSpec,
};
use flowtilla_families::gemma4::engines::basalt as gemma4;
use flowtilla_families::gemma4::engines::basalt as gemma4_basalt;
use flowtilla_models::bpe::Bpe;
use serde_json::json;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

fn tok() -> &'static Bpe {
    Box::leak(Box::new(fake_bpe()))
}

/// The Gemma 4 render over the stand-in tokenizer and a template of `source`.
fn gemma4_model(source: &str) -> RenderModel {
    gemma4_basalt::render_model(tok(), source).expect("the template compiles")
}

fn text(role: Role, body: &str) -> ChatMessage {
    ChatMessage::new(role, vec![ContentPart::Text(body.to_string())])
}

fn call(id: &str, name: &str, arguments: &str) -> ToolCall {
    ToolCall {
        id: id.to_string(),
        name: name.to_string(),
        arguments: arguments.to_string(),
    }
}

fn result(id: &str, body: &str) -> ChatMessage {
    let mut message = text(Role::Tool, body);
    message.tool_call_id = Some(id.to_string());
    message
}

/// user, an assistant turn making `calls`, then `results`.
fn chat(calls: Vec<ToolCall>, results: Vec<ChatMessage>) -> GenRequest {
    let mut assistant = ChatMessage::new(Role::Assistant, vec![]);
    assistant.tool_calls = calls;
    let mut messages = vec![text(Role::User, "go"), assistant];
    messages.extend(results);
    GenRequest::new(Prompt::Messages(messages), 64)
}

/// The dialect's kwargs reach the template as `template_args` leaves them
/// (serve/models/gemma4.py 407-414): the thinking switch always named - on
/// unless the request turned it off, the template's own default being off -
/// the `bos_token` that opens the prompt, `preserve_thinking` when the request
/// names the ask, and NO `reasoning_effort` (the dialect drops it: the
/// template has no levels).
#[test]
fn the_dialect_kwargs_reach_the_template() {
    let model = gemma4_model(
        "bos={{ bos_token }}|think={{ enable_thinking }}|effort={{ reasoning_effort }}|preserve={{ preserve_thinking }}",
    );
    let req = GenRequest::new(Prompt::Messages(vec![text(Role::User, "go")]), 64);
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.body, "bos=<bos>|think=True|effort=|preserve=",
        "thinking on: the switch on, the bos, no effort, no preserve"
    );

    let mut off = req.clone();
    off.reasoning = ReasoningSpec {
        thinking: false,
        ..ReasoningSpec::default()
    };
    let (prompt, _) = render(&model, &off, 4096).expect("render");
    assert_eq!(
        prompt.body, "bos=<bos>|think=False|effort=|preserve=",
        "thinking off: the switch off"
    );

    let mut kept = req.clone();
    kept.reasoning = ReasoningSpec {
        thinking: true,
        preserve: Some(true),
        ..ReasoningSpec::default()
    };
    let (prompt, _) = render(&model, &kept, 4096).expect("render");
    assert_eq!(
        prompt.body, "bos=<bos>|think=True|effort=|preserve=True",
        "the request's preserve ask reaches the template"
    );

    // An effort the request names is dropped by the dialect (the template has
    // no levels); a numeric one is the dialect's ValueError before the render.
    let mut effort = req.clone();
    effort.reasoning = ReasoningSpec {
        effort: Some("high".to_string()),
        ..ReasoningSpec::default()
    };
    let (prompt, _) = render(&model, &effort, 4096).expect("render");
    assert_eq!(
        prompt.body, "bos=<bos>|think=True|effort=|preserve=",
        "the effort never reaches the template (gemma4.py 411)"
    );
    let mut numeric = req.clone();
    numeric.reasoning = ReasoningSpec {
        effort: Some("5".to_string()),
        ..ReasoningSpec::default()
    };
    let err = render(&model, &numeric, 4096).expect_err("a numeric effort is refused");
    assert!(
        format!("{err}").contains("unknown reasoning effort 5"),
        "the dialect's ValueError: {err}"
    );
}

/// The `_Renderer`'s tying (serve/models/gemma4.py 358-364, 371-382): the
/// server orders a turn's results by their calls and drops the ids, so the
/// n-th result of a run gets the id of the turn's n-th call - a call with no
/// id gets `call_{k}` made up. The route's message dicts carry neither id
/// (`render/messages.rs` pops them), so both the calls' ids and the results'
/// ids are the renderer's making.
#[test]
fn tool_results_are_tied_to_their_calls() {
    let model = gemma4_model(
        "{% for m in messages %}\
         {% if m.tool_calls %}{% for c in m.tool_calls %}{{ c.id }},{% endfor %}{% endif %}\
         {% if m.tool_call_id is defined %}[{{ m.tool_call_id }}]{% endif %}\
         {% endfor %}",
    );
    let req = chat(
        vec![call("c1", "get_weather", "{}"), call("c2", "get_time", "{}")],
        vec![result("c1", "sunny"), result("c2", "noon")],
    );
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.body, "call_0,call_1,[call_0][call_1]",
        "the made-up call ids and the results tied to them (gemma4.py 374-378)"
    );
}

/// A result whose turn made no calls keeps no id (gemma4.py 374: `n < len(calls)`
/// guards the tie), and an assistant turn without calls clears the count.
#[test]
fn a_result_without_its_turns_calls_is_left_alone() {
    let model = gemma4_model(
        "{% for m in messages %}{% if m.tool_call_id is defined %}[{{ m.tool_call_id }}]{% endif %}{% endfor %}",
    );
    let req = GenRequest::new(
        Prompt::Messages(vec![text(Role::User, "go"), result("c9", "orphan")]),
        64,
    );
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(prompt.body, "", "no calls to tie to: the result keeps no id");
}

/// The `_Renderer`'s tool wrap (serve/models/gemma4.py 360-362, 383): the
/// server hands the template each tool as its bare function object; this
/// template reads the `OpenAI` wrapper around it.
#[test]
fn tools_reach_the_template_wrapped() {
    let model = gemma4_model("{% for t in tools %}{{ t.type }}:{{ t.function.name }};{% endfor %}");
    let mut req = GenRequest::new(Prompt::Messages(vec![text(Role::User, "go")]), 64);
    req.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object"}"#.to_string(),
    )];
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.body, "function:get_weather;",
        "the OpenAI wrapper (gemma4.py 383)"
    );
}

/// The image-pad expansion (serve/models/gemma4.py 362-364, 385): every image
/// the template writes as `<|image|>` becomes the block the model reads,
/// `<|image><|image|><image|>` - while a message's own `<|image|>` text stays
/// the message's text (the literal marking).
#[test]
fn the_image_pad_is_expanded_to_its_block() {
    let model = gemma4_model("{{ messages[0].content }}<|image|>");
    let req = GenRequest::new(Prompt::Messages(vec![text(Role::User, "see <|image|> here")]), 64);
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.body, "see <|image|> here<|image><|image|><image|>",
        "the template's pad becomes the block, the message's text stays (gemma4.py 385)"
    );
}

/// The dialect's `effort_level` (serve/models/gemma4.py 401-404): the identity
/// for a string - every level thinks, `none` is the thinking switch's - and
/// the `ValueError` for a number.
#[test]
fn the_effort_hook_is_the_identity_and_refuses_a_number() {
    assert_eq!(gemma4::effort_level("high"), Ok("high".to_string()));
    assert_eq!(gemma4::effort_level("none"), Ok("none".to_string()));
    assert_eq!(gemma4::effort_level("xhigh"), Ok("xhigh".to_string()));
    assert_eq!(
        gemma4::effort_level("5"),
        Err("unknown reasoning effort 5: use none, low, medium, high or max".to_string())
    );
}

/// The render carries the dialect's values: the Gemma 4 renderer's template
/// source, the
/// own-token-aware literal tags, the caps as `/props`' `chat_template_caps`
/// (serve/models/gemma4.py 393-399, 422-425).
#[test]
fn the_render_carries_the_dialects_values() {
    let model = gemma4_model("{{ messages[0].content }}");
    assert_eq!(
        model.renderer.source(),
        "{{ messages[0].content }}",
        "the renderer carries the Gemma 4 pack's template source"
    );
    assert!(
        model
            .literal_tags
            .contains(&("<|channel>".to_string(), char::from_u32(0xF2500 + 6).unwrap())),
        "the dialect's own tokens carry the MARK0 marks (gemma4.py 34-36)"
    );
    assert_eq!(model.caps, gemma4::caps_json());
    assert_eq!(model.caps["supports_tool_calls"], json!(true));
    assert_eq!(model.caps["supports_parallel_tool_calls"], json!(true));
    assert_eq!(model.caps["supports_reasoning_effort"], json!(false));
    assert_eq!(model.caps["supports_system_role"], json!(true));
    assert_eq!(model.caps["supports_preserve_reasoning"], json!(true));
    assert_eq!(
        (model.forced_opening)(Some("f")),
        "<|tool_call>call:f{".to_string(),
        "the forced opening (gemma4.py 427-428)"
    );
}
