#![allow(clippy::unwrap_used, clippy::expect_used)]
//! `LE4b3`: the route half of the Basalt render (`src/basalt/render/messages.rs`)
//! against Python's `openai_to_messages` (basalt @ 0db0a4faa, serve/frontend.py
//! 676-720), `_checked_tool_call` (662-673) and `_order_chat_tool_results`
//! (640-661). The encoding corpus feeds the encoder's own words and cannot see
//! this conversion, so each rule is pinned here: an expected body is the render
//! of the same request already carrying the form Python's rule produces, never
//! a value copied from a run.

use std::sync::Arc;

use flowtilla_engine::basalt::render::{render, RenderModel};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolCall};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use serde_json::Value;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

#[path = "support/renderers.rs"]
mod renderers;

#[path = "support/dialects.rs"]
mod dialects;

use render_models::{base_effort, fake_bpe, qwen_forced_opening};

fn tok() -> &'static Bpe {
    Box::leak(Box::new(fake_bpe()))
}

/// The Qwen4 encoder on the byte-per-char stand-in tokenizer.
fn qwen4_model() -> RenderModel {
    RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::Qwen4Renderer::new()),
        tok: tok(),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: dialects::qwen4_effort_hook,
        minimal_off: false,
        literal_tags: Vec::new(),
    }
}

/// A Jinja model whose template is `source`.
fn jinja_model(source: &str) -> RenderModel {
    RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::JinjaRenderer::new(
            ChatTemplate::new(source).expect("the template compiles"),
        )),
        tok: tok(),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: base_effort,
        minimal_off: false,
        literal_tags: Vec::new(),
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

/// One call with `arguments` and its result.
fn one_call(arguments: &str) -> GenRequest {
    chat(vec![call("c1", "get_weather", arguments)], vec![result("c1", "sunny")])
}

/// H1: the template always gets the arguments as a mapping. A cut-off text does
/// not parse, so it stays as written and `_checked_tool_call` wraps it as
/// `{"arguments": <text>}` (frontend.py 700-706, 671-672); a list parses and is
/// wrapped the same way; whitespace-only is `{}` (frontend.py 703); `null` is
/// `{}` (frontend.py 669-670). Each renders as the request that already carries
/// that mapping.
#[test]
fn tool_call_arguments_reach_the_encoder_as_a_mapping() {
    let model = qwen4_model();
    let cases = [
        (r#"{"city": "Par"#, r#"{"arguments": "{\"city\": \"Par"}"#),
        ("[1,2]", r#"{"arguments": [1, 2]}"#),
        ("  ", "{}"),
        ("null", "{}"),
    ];
    for (sent, mapping) in cases {
        let (got, _) = render(&model, &one_call(sent), 4096).unwrap_or_else(|e| panic!("{sent:?} renders: {e:?}"));
        let (want, _) = render(&model, &one_call(mapping), 4096).expect("the mapping renders");
        assert_eq!(got.body, want.body, "{sent:?} renders as {mapping}");
    }
}

/// H1 on the Jinja path: a template reads the arguments as a mapping
/// (`arguments.city`), never as the request's JSON text.
#[test]
fn a_jinja_template_reads_the_arguments_as_a_mapping() {
    let model = jinja_model("{{ messages[1].tool_calls[0].function.arguments.city }}");
    let (prompt, _) = render(&model, &one_call(r#"{"city": "Paris"}"#), 4096).expect("render");
    assert_eq!(prompt.body, "Paris", "the parsed object's key reaches the template");
}

/// `_checked_tool_call` refuses a call without a name (frontend.py 665-667):
/// a 400, not a render.
#[test]
fn a_nameless_tool_call_is_refused() {
    let err = render(&qwen4_model(), &chat(vec![call("c1", "", "{}")], vec![]), 4096).expect_err("refused");
    assert!(
        matches!(err, EngineError::Failed { status: Some(400), .. }),
        "a nameless call is the request's error: {err:?}"
    );
}

/// The reorder rule's positive half (frontend.py 650-656): a COMPLETE run - two
/// calls, two results, the same ids - that arrives out of order goes to the
/// template in the assistant's call order, so `result_c1` renders before
/// `result_c2` though the client sent c2's first.
#[test]
fn a_complete_tool_result_run_is_put_in_call_order() {
    let req = chat(
        vec![call("c1", "get_weather", "{}"), call("c2", "get_time", "{}")],
        vec![result("c2", "result_c2"), result("c1", "result_c1")],
    );
    let (prompt, _) = render(&qwen4_model(), &req, 4096).expect("render");
    let at_c1 = prompt.body.find("result_c1").expect("result_c1 is in the body");
    let at_c2 = prompt.body.find("result_c2").expect("result_c2 is in the body");
    assert!(at_c1 < at_c2, "the run is in call order: {}", prompt.body);
}

/// What the template never sees (frontend.py 657-661, 684-711): a result's
/// `tool_call_id`, a call's `id` (both popped after the reorder) and a
/// message's `name` (never copied). The template prints a letter for each one
/// it finds, so the empty run of letters is Python's dicts.
#[test]
fn no_call_id_and_no_name_reach_the_template() {
    let model = jinja_model(
        "{% for m in messages %}{% if m.tool_call_id is defined %}T{% endif %}\
         {% if m.name is defined %}N{% endif %}{% if m.tool_calls %}{% for c in m.tool_calls %}\
         {% if c.id is defined %}I{% endif %}{% endfor %}{% endif %}{% endfor %}|",
    );
    let mut named = result("c1", "sunny");
    named.name = Some("get_weather".to_string());
    let req = chat(vec![call("c1", "get_weather", "{}")], vec![named]);
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.body, "|",
        "no tool_call_id, call id or name in the template's messages"
    );
}

/// A video part reaches the template as `_video_item` builds it (serve/frontend.py
/// 205-215): `type` video, its `source`, and each of `VIDEO_OPTIONS` (107) the
/// client set - here `fps` 2 and no `max_frames`, so the item has no such key.
#[test]
fn a_video_part_is_the_route_video_item() {
    let model = jinja_model(
        "{% set v = messages[0].content[1] %}{{ v.type }}|{{ v.source }}|{{ v.fps }}|\
         {% if v.max_frames is defined %}MF{% else %}-{% endif %}",
    );
    let message = ChatMessage::new(
        Role::User,
        vec![
            ContentPart::Text("look".to_string()),
            ContentPart::Video {
                url: "clip.mp4".to_string(),
                fps: Some(serde_json::json!(2)),
                max_frames: None,
            },
        ],
    );
    let (prompt, _) = render(&model, &GenRequest::new(Prompt::Messages(vec![message]), 64), 4096).expect("render");
    assert_eq!(
        prompt.body, "video|clip.mp4|2|-",
        "the video item as the route builds it"
    );
}

/// The render corpus (`tools/le4_fixtures.py` writes it: Python's own words for
/// every request shape pinned here), relative to this crate's directory - the
/// tests run with the package root as the working directory, as
/// `data/basalt_le4/render_helpers.rs` says.
const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../flowtilla-engine/tests/data/basalt_le4/render_corpus.json"
);

/// A corpus case's assistant turn as `(content, reasoning_content, text)`: the two
/// words Python's `openai_to_messages` keeps on the message dict
/// (serve/frontend.py 690-695) and the prompt Python rendered from them. Read at
/// run time, never typed into a test.
fn corpus_assistant_turn(name: &str) -> (String, String, String) {
    let read = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let file: Value = serde_json::from_str(&read).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    let case = file
        .get("cases")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{CORPUS} carries a cases array"))
        .iter()
        .find(|candidate| candidate.get("name").and_then(Value::as_str) == Some(name))
        .unwrap_or_else(|| panic!("{CORPUS} carries {name}"));
    let messages = case
        .get("request")
        .and_then(|request| request.get("messages"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{name}: the case carries its request's messages"));
    let turn = messages
        .iter()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
        .unwrap_or_else(|| panic!("{name}: the case carries an assistant turn"));
    let word = |key: &str| {
        turn.get(key)
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{name}: its assistant turn carries {key}"))
            .to_string()
    };
    let text = case
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{name}: the case carries its text"))
        .to_string();
    (word("content"), word("reasoning_content"), text)
}

/// One corpus case in full, read at run time by name: the golden a test holds the
/// render to, never typed into a test.
fn corpus_case(name: &str) -> Value {
    let read = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let file: Value = serde_json::from_str(&read).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    file.get("cases")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{CORPUS} carries a cases array"))
        .iter()
        .find(|candidate| candidate.get("name").and_then(Value::as_str) == Some(name))
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS} carries {name}"))
}

/// A prior turn's echoed thinking reaches the template, and `Some("")` is the key
/// absent: both words are the corpus cases' own, read at run time
/// (serve/frontend.py 690-695).
#[test]
fn an_echoed_reasoning_content_reaches_the_template_and_an_empty_one_does_not() {
    let (content, thought, golden) = corpus_assistant_turn("openai-assistant_reasoning_content");
    let (_, empty, _) = corpus_assistant_turn("openai-assistant_reasoning_content_empty");
    let model = qwen4_model();
    let request = |message: ChatMessage| GenRequest::new(Prompt::Messages(vec![message]), 64);
    let mut echoed = text(Role::Assistant, &content);
    echoed.reasoning_content = Some(thought.clone());
    let mut blank = text(Role::Assistant, &content);
    blank.reasoning_content = Some(empty);
    let bare = text(Role::Assistant, &content);
    let (echoed_prompt, _) = render(&model, &request(echoed), 4096).expect("the echoed turn renders");
    let (blank_prompt, _) = render(&model, &request(blank), 4096).expect("the empty turn renders");
    let (bare_prompt, _) = render(&model, &request(bare), 4096).expect("the bare turn renders");
    assert_eq!(
        blank_prompt.body, bare_prompt.body,
        "a `Some(\"\")` reasoning_content renders exactly like a `None` one"
    );
    let think = format!("<think>{thought}</think>");
    assert!(
        echoed_prompt.body.contains(&think),
        "the echoed reasoning reaches the template, got {}",
        echoed_prompt.body
    );
    assert!(
        golden.contains(&think),
        "Python's own prompt carries the same span, got {golden}"
    );
    assert!(
        !bare_prompt.body.contains(&think),
        "with no reasoning there is no such span, got {}",
        bare_prompt.body
    );
}

/// TR4: the Anthropic route keeps the `developer` word as sent
/// (basalt @ 0db0a4faa serve/frontend.py 781-783), so the IR carries
/// [`Role::Developer`]. The Qwen4 encoder renders it as a system turn at any
/// position (`serve/models/qwen4_encoding.py` 156-158, the corpus case
/// `g03_developer`), so the prompt is the prompt of the same message sent as
/// `system` - not the joined text, not a user turn.
#[test]
fn a_developer_message_renders_as_a_system_turn_on_qwen4() {
    let model = qwen4_model();
    let request = |role: Role| GenRequest::new(Prompt::Messages(vec![text(role, "You are terse.")]), 64);
    let (developer, _) = render(&model, &request(Role::Developer), 4096).expect("the developer turn renders");
    let (system, _) = render(&model, &request(Role::System), 4096).expect("the system turn renders");
    assert_eq!(
        developer.body, system.body,
        "the developer turn IS the system turn the Qwen4 encoder builds"
    );
    assert!(
        developer.body.contains("You are terse."),
        "the turn's text is in the prompt, got {}",
        developer.body
    );
}

/// The Jinja kind reads the message dicts as `openai_to_messages` writes them
/// (serve/frontend.py 687): the role word the IR carries, so the template sees
/// `developer` - the word the Anthropic route kept (781-783).
#[test]
fn the_developer_word_reaches_the_jinja_template() {
    let model = jinja_model("{{ messages[0].role }}");
    let request = GenRequest::new(Prompt::Messages(vec![text(Role::Developer, "hi")]), 64);
    let (prompt, _) = render(&model, &request, 4096).expect("render");
    assert_eq!(prompt.body, "developer", "the role word reaches the template as sent");
}

/// The `DeepSeek41` encoder knows no `developer` role and refuses it the way
/// Python refuses it - `Unknown role: developer`
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 712-713) - a 400,
/// not a render. The corpus the models crate replays carries the same refusal
/// for the same word.
#[test]
fn a_developer_message_is_refused_on_deepseek41() {
    let model = renderers::deepseek41_model(tok());
    let request = GenRequest::new(Prompt::Messages(vec![text(Role::Developer, "hi")]), 64);
    let error = render(&model, &request, 4096).expect_err("the unknown role is refused");
    let EngineError::Failed { status, message, .. } = error else {
        panic!("the refusal is the request's 400, got: {error:?}");
    };
    assert_eq!(status, Some(400), "the refusal is the request's 400");
    assert!(
        message.contains("Unknown role: developer"),
        "Python's own words, got: {message}"
    );
}

/// A corpus case's `plain` spans as `(start, end)` byte-offset pairs.
fn golden_plain(case: &Value, name: &str) -> Vec<(usize, usize)> {
    case.get("plain")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{name}: the case carries its plain"))
        .iter()
        .map(|pair| {
            let pair = pair
                .as_array()
                .unwrap_or_else(|| panic!("{name}: a plain span is a pair"));
            let start = usize::try_from(pair[0].as_u64().unwrap()).expect("a plain start fits usize");
            let end = usize::try_from(pair[1].as_u64().unwrap()).expect("a plain end fits usize");
            (start, end)
        })
        .collect()
}

/// A corpus case's `cuts` as byte offsets.
fn golden_cuts(case: &Value, name: &str) -> Vec<usize> {
    case.get("cuts")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{name}: the case carries its cuts"))
        .iter()
        .map(|cut| usize::try_from(cut.as_u64().unwrap()).expect("a cut fits usize"))
        .collect()
}

/// A golden case's request messages as [`ChatMessage`]s, read the way the `OpenAI`
/// translator reads them: the role word and the content parts, a text part a
/// [`ContentPart::Text`]. This is the test's own reading of the golden's request so
/// the render is held to the golden's own prompt; the translator that really answers
/// the request is pinned in flowtilla-api (`openai/request.rs` `parts_of`, the
/// Responses `responses_content`, the Anthropic block loop).
fn case_messages(case: &Value, name: &str) -> Vec<ChatMessage> {
    let messages = case
        .get("request")
        .and_then(|request| request.get("messages"))
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{name}: the case carries its request's messages"));
    messages
        .iter()
        .map(|message| {
            let role = match message.get("role").and_then(Value::as_str) {
                Some("system") => Role::System,
                Some("user") => Role::User,
                Some("assistant") => Role::Assistant,
                other => panic!("{name}: the case carries an unexpected role {other:?}"),
            };
            let content = match message.get("content") {
                Some(Value::String(text)) => vec![ContentPart::Text(text.clone())],
                Some(Value::Array(parts)) => parts
                    .iter()
                    .map(|part| {
                        ContentPart::Text(part.get("text").and_then(Value::as_str).unwrap_or_default().to_string())
                    })
                    .collect(),
                other => panic!("{name}: the case carries an unexpected content {other:?}"),
            };
            ChatMessage::new(role, content)
        })
        .collect()
}

/// TR3: several text parts stay separate parts all the way into the Qwen4 encoder,
/// and the encoder tokenizes each part on its own (basalt @ 0db0a4faa
/// `serve/models/qwen4.py` 41-42). Every route's translator answers the part list
/// these cases carry - the `OpenAI` `parts_of` (`openai/request.rs`), the Responses
/// `responses_content` (`responses/request.rs`) and the Anthropic block loop
/// (`anthropic/request.rs`) each keep one [`ContentPart::Text`] per text part - and
/// the render keeps the list for the Qwen4 kind (`render/messages.rs`
/// `content_json` with `join_text` false), so each part is its own segment with its
/// own plain span and cut.
///
/// The three golden cases pin exactly that, on a user, a system and an assistant
/// turn: each case's `plain` carries the two text parts as TWO spans and its `cuts`
/// mark the boundary between them, because each part is encoded on its own. Had a
/// translator or the render joined the parts into the one string `TextParts` is, the
/// two texts would be a single plain span with no cut between them and these
/// `plain`/`cuts` would not match. The Jinja kind is the exception - it receives the
/// one joined string (`jinja_receives_several_text_parts_as_one_joined_string` in
/// `basalt_le4_render.rs` pins that) - because a Jinja template reads content as
/// text, not as parts.
#[test]
fn several_text_parts_stay_separate_parts_into_the_qwen4_encoder() {
    for name in [
        "openai-content_text_parts",
        "openai-system_text_parts",
        "openai-assistant_text_parts",
    ] {
        let case = corpus_case(name);
        let messages = case_messages(&case, name);
        let mut req = GenRequest::new(Prompt::Messages(messages), 64);
        // The golden cases render with the server's default effort (high) and
        // thinking on, the words that put the "Reasoning effort is set to high."
        // turn at the front of the prompt (the API fills the default effort in
        // before the engine).
        req.reasoning = ReasoningSpec {
            effort: Some("high".to_string()),
            ..ReasoningSpec::default()
        };
        let (prompt, _) = render(&qwen4_model(), &req, 4096).unwrap_or_else(|e| panic!("{name}: render refused: {e}"));
        let want_text = case
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{name}: the case carries its text"));
        assert_eq!(
            prompt.body, want_text,
            "{name}: the body is the golden's rendered prompt"
        );
        assert_eq!(
            prompt.plain,
            golden_plain(&case, name),
            "{name}: the two text parts are two plain spans - each part tokenized on its own"
        );
        assert_eq!(
            prompt.cuts,
            golden_cuts(&case, name),
            "{name}: the cuts mark each part's own segment, the boundary between them included"
        );
    }
}
