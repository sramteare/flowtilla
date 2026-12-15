#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Qwen3.8 step 1c: the Jinja render marks and unmarks the literal tags, as
//! Python's text path does (basalt @ 0db0a4faa, serve/service.py 1368-1381
//! `render_text`). The Qwen4 arm is untouched (branch A); the Jinja arm marks
//! the messages and tools before `template.render` and restores them after
//! when anything was marked (branch C), else returns the plain render (branch
//! B).

use flowtilla_engine::basalt::render::{render, RenderModel, RenderTemplate};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, Role, ToolCall};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;

#[path = "data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::{base_effort, fake_bpe, qwen4_effort, qwen_forced_opening};

fn tok() -> &'static Bpe {
    Box::leak(Box::new(fake_bpe()))
}

/// The tiny template: each message's content between fixed markers, and a
/// message's tool calls as `tojson` (so the tool-argument case sees the
/// argument text; `tojson` keeps non-ASCII raw, Python's
/// `json.dumps(ensure_ascii=False)`, frontend.py 58-60).
const SRC: &str = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}{% endfor %}";

/// A Jinja model on the default literal tags (`literal_tags(&[])`: the
/// `LITERAL_TAGS` list, frontend.py 258-266), otherwise as the route file's
/// `jinja_model` builds it.
fn model() -> RenderModel {
    RenderModel {
        caps: serde_json::Map::new(),
        template: RenderTemplate::Jinja(ChatTemplate::new(SRC).expect("the template compiles")),
        tok: tok(),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: base_effort,
        minimal_off: false,
        literal_tags: flowtilla_models::qwen_dialect::literal_tags(&[]),
    }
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

fn req(messages: Vec<ChatMessage>) -> GenRequest {
    GenRequest::new(Prompt::Messages(messages), 64)
}

/// The private-use marks of the default tags: `<think>` is U+F0E01 and
/// `</think>` is U+F0E02 (frontend.py 258-266); the body must hold neither.
fn no_marks(body: &str) {
    // The shared helper file is compiled into every test binary that includes
    // it; this one does not build a Qwen4 model, so it keeps the Qwen4 effort
    // hook referenced (the repo's keep-alive pattern) instead of dead code.
    let _ = qwen4_effort;
    assert!(
        !body.contains('\u{F0E01}') && !body.contains('\u{F0E02}'),
        "the body holds no private-use mark: {body:?}"
    );
}

/// Branch (B): a user message with no tag - nothing is marked, the prompt is
/// the render as it is, plain is the empty list (service.py 1376-1377).
#[test]
fn a_prompt_with_no_literal_renders_plain() {
    let (prompt, _) = render(&model(), &req(vec![text(Role::User, "hello")]), 4096).expect("render");
    assert_eq!(prompt.body, "[user]hello");
    assert!(prompt.plain.is_empty(), "nothing marked: plain is empty");
    assert_eq!(prompt.cuts, Vec::<usize>::new(), "a Jinja render has no cuts");
    no_marks(&prompt.body);
}

/// Branch (C): a user message `a <think>b</think> c` - the template sees the
/// marks, the render restores the literal text, and plain is exactly the two
/// BYTE spans of the tags in the body (service.py 1378-1381).
#[test]
fn a_marked_prompt_renders_the_tags_and_their_spans() {
    let (prompt, _) = render(&model(), &req(vec![text(Role::User, "a <think>b</think> c")]), 4096).expect("render");
    let body = prompt.body;
    assert_eq!(body, "[user]a <think>b</think> c", "the tags come back as text");
    no_marks(&body);
    let open = body.find("<think>").expect("<think> is in the body");
    let close = body.find("</think>").expect("</think> is in the body");
    assert_eq!(
        prompt.plain,
        vec![(open, open + "<think>".len()), (close, close + "</think>".len())],
        "plain is the two byte spans of the tags"
    );
    assert!(prompt.cuts.is_empty(), "the Jinja path never cuts");
}

/// Branch (C) on a tool argument: a `</think>` inside a call's arguments is
/// marked like any other text, so its span joins plain (service.py 1373-1381;
/// the marking walks every field, frontend.py 493-532).
#[test]
fn a_tool_argument_literal_gets_its_span() {
    let mut assistant = ChatMessage::new(Role::Assistant, vec![]);
    assistant.tool_calls = vec![call("c1", "get_weather", r#"{"q": "</think>"}"#)];
    let (prompt, _) = render(&model(), &req(vec![text(Role::User, "go"), assistant]), 4096).expect("render");
    let body = prompt.body;
    assert_eq!(
        body, "[user]go[assistant][{\"function\": {\"name\": \"get_weather\", \"arguments\": {\"q\": \"</think>\"}}}]",
        "the argument's tag comes back as text"
    );
    no_marks(&body);
    let start = body.find("</think>").expect("</think> is in the body");
    assert_eq!(
        prompt.plain,
        vec![(start, start + "</think>".len())],
        "plain is the one byte span of the tag"
    );
    assert_eq!(prompt.cuts, Vec::<usize>::new(), "a Jinja render has no cuts");
}
