#![allow(clippy::unwrap_used, clippy::expect_used)]
//! `LE4b`: the Basalt adapter's chat render (`src/basalt/render.rs`) against the
//! LA5 Qwen4 encoding corpus and Python's `Service.prepare` text path
//! (basalt @ 0db0a4faa, serve/service.py 1487-1504: `render_text`, the tail of
//! S1491, the `max_new`/`clip` of S1499-1502, over `PromptText`,
//! serve/prompt.py 33-53).
//!
//! The corpus test replays every message-list case of
//! `crates/flowtilla-models/tests/data/qwen4/encoding_corpus.jsonl` that a
//! `GenRequest` can carry whole through `render`, and pins `body`/`plain`/
//! `cuts` to the corpus' `prompt`/`plain_bytes`/`cuts_bytes` (UTF-8 byte
//! offsets, as `encoding::render_spans` returns them). A case is skipped
//! (with the count printed) when it carries a field no `ChatMessage` has, a
//! non-default `add_generation_prompt` or `preserve_thinking`, a video content
//! part, or a tool shape the conversion cannot rebuild.
//!
//! `render` computes `ids` for every request, so the ids test is pack-gated
//! (`FLOWTILLA_QWEN4_PACK`, skipping with a printed note when it is unset);
//! the other tests encode with a byte-per-char stand-in tokenizer
//! (`render_models::fake_bpe`) and never assert its ids.

use std::sync::Arc;

use flowtilla_engine::basalt::render::{render, RenderModel};
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolCall, ToolChoice, ToolSpec,
};
use flowtilla_engine::shaping::CTX_SLACK;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use flowtilla_models::parse::CALL_START;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_helpers.rs"]
mod render_helpers;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

#[path = "support/renderers.rs"]
mod renderers;

#[path = "support/dialects.rs"]
mod dialects;

use render_helpers::{corpus_cases, junction_bpe, pack_bpe_or_skip, request_from_case};
use render_models::{base_effort, fake_bpe, qwen_forced_opening};

/// The no-think lead of the test models: a sentinel, so a tail built as
/// `no_think_lead + force` is told apart from one built as `force` alone. The
/// Qwen4 dialect's own lead is "" (basalt @ 0db0a4faa, serve/models/__init__.py
/// 26).
const NO_THINK_LEAD: &str = "NO_THINK_LEAD";

/// A model on the Qwen4 template with the given tokenizer and words.
fn render_model(tok: &'static Bpe, no_think_lead: &str, fit_max_tokens: bool) -> RenderModel {
    RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::Qwen4Renderer::new()),
        tok,
        no_think_lead: no_think_lead.to_string(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens,
        effort_level: dialects::qwen4_effort_hook,
        minimal_off: false,
        literal_tags: Vec::new(),
    }
}

/// The stand-in model every non-pack test renders with: the Qwen4 template,
/// the byte-per-char tokenizer, the sentinel lead, `fit_max_tokens` false.
fn stand_in_model() -> RenderModel {
    render_model(Box::leak(Box::new(fake_bpe())), NO_THINK_LEAD, false)
}

/// A one-user-turn messages request with the given cap.
fn messages_req(text: &str, max_new: u32) -> GenRequest {
    let message = ChatMessage::new(Role::User, vec![ContentPart::Text(text.to_string())]);
    GenRequest::new(Prompt::Messages(vec![message]), max_new)
}

/// A forced-call request: one named tool, thinking as given.
fn forced_req(thinking: bool) -> GenRequest {
    let mut req = messages_req("What is the weather in Paris?", 64);
    req.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object", "properties": {"city": {"type": "string"}}}"#.to_string(),
    )];
    req.tool_choice = ToolChoice::Named("get_weather".to_string());
    req.reasoning = ReasoningSpec {
        thinking,
        ..ReasoningSpec::default()
    };
    req
}

/// `LE4b` item 1: every convertible corpus case renders to the corpus' text.
#[test]
fn render_matches_the_encoding_corpus() {
    let cases = corpus_cases();
    let model = stand_in_model();
    let mut checked = 0usize;
    let mut skipped = 0usize;
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let Some(req) = request_from_case(case) else {
            skipped += 1;
            continue;
        };
        let (prompt, _) = render(&model, &req, 4096).unwrap_or_else(|e| panic!("{name}: render refused: {e}"));
        assert_eq!(
            prompt.body,
            case["prompt"].as_str().unwrap_or_default(),
            "{name}: body differs from the corpus' rendered text"
        );
        let want_plain: Vec<(usize, usize)> = case["plain_bytes"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no plain_bytes"))
            .iter()
            .map(|pair| {
                let p = pair.as_array().unwrap();
                (
                    usize::try_from(p[0].as_u64().unwrap()).unwrap(),
                    usize::try_from(p[1].as_u64().unwrap()).unwrap(),
                )
            })
            .collect();
        assert_eq!(prompt.plain, want_plain, "{name}: plain spans differ from plain_bytes");
        let want_cuts: Vec<usize> = case["cuts_bytes"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no cuts_bytes"))
            .iter()
            .map(|c| usize::try_from(c.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(prompt.cuts, want_cuts, "{name}: cuts differ from cuts_bytes");
        checked += 1;
    }
    assert_eq!(
        checked, 54,
        "the convertible corpus cases are pinned at 54 of the 64; a filter that drops one is a regression"
    );
    println!("render_matches_the_encoding_corpus: checked {checked}, skipped {skipped}");
}

/// `LE4b` item 2: thinking off with a forced call ends the prompt with
/// `no_think_lead + force` (S1491); thinking on leaves no tail.
#[test]
fn tail_is_the_no_think_lead_plus_the_forced_opening_when_thinking_is_off() {
    let model = stand_in_model();
    let (prompt, _) = render(&model, &forced_req(false), 4096).expect("render");
    assert_eq!(
        prompt.tail,
        format!("{NO_THINK_LEAD}{CALL_START}\n<function=get_weather>\n"),
        "thinking off: the tail is the no-think lead plus the named forced opening"
    );
    let (prompt, _) = render(&model, &forced_req(true), 4096).expect("render");
    assert_eq!(
        prompt.tail, "",
        "thinking on: no tail (the run writes the opening after the thinking)"
    );

    // A forced choice that names no single tool opens the call without a name.
    let mut req = forced_req(false);
    req.tools.push(ToolSpec::new("get_time".to_string(), "{}".to_string()));
    req.tool_choice = ToolChoice::Required;
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.tail,
        format!("{NO_THINK_LEAD}{CALL_START}\n"),
        "required over several tools: the opening without a name, behind the lead"
    );

    // No forced choice: no force, so no tail even with thinking off.
    let mut req = forced_req(false);
    req.tool_choice = ToolChoice::Auto;
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(prompt.tail, "", "auto choice: no force, no tail");
}

/// `LE4b` item 3a: `max_new` 0 takes the rest of the context and clips
/// (S1499-1502: `unset` -> `ctx - CTX_SLACK`, `clip = unset or fit_max_tokens`).
#[test]
fn max_new_zero_takes_the_context_room_and_clips() {
    let model = stand_in_model();
    let (prompt, max_new) = render(&model, &messages_req("hi", 0), 4096).expect("render");
    assert_eq!(
        max_new,
        u32::try_from(i64::from(4096) - CTX_SLACK).expect("the context fits"),
        "max_new 0 settles to ctx - CTX_SLACK"
    );
    assert!(prompt.clip, "max_new 0 is unset: clip is true");
}

/// `LE4b` item 3b: a set `max_new` passes through; `fit_max_tokens` is the only
/// other thing that turns clip on (S1502).
#[test]
fn a_set_max_new_clips_only_with_fit_max_tokens() {
    let req = messages_req("hi", 64);
    let (prompt, max_new) = render(&stand_in_model(), &req, 4096).expect("render");
    assert_eq!(max_new, 64, "a set max_new passes through");
    assert!(!prompt.clip, "fit_max_tokens false and a set max_new: no clip");

    let fitted = render_model(Box::leak(Box::new(fake_bpe())), NO_THINK_LEAD, true);
    let (prompt, max_new) = render(&fitted, &req, 4096).expect("render");
    assert_eq!(max_new, 64, "a set max_new passes through with fit_max_tokens too");
    assert!(prompt.clip, "fit_max_tokens true: clip");
}

/// A forced opening that completes a word: with the boundary model's body "a"
/// the junction "ab" is one pre-tokenizer piece, so an encoding that joins the
/// two texts yields one token where the two encodings of prompt.py 49-50 yield
/// two.
fn b_opening(_name: Option<&str>) -> String {
    "b".to_string()
}

/// `LE4b` item 4 (pack-gated): `ids` are the body encoded with its plain spans
/// and cuts, followed by the tail encoded on its own (prompt.py 45-53).
#[test]
fn ids_are_the_body_encoding_followed_by_the_tail_encoding() {
    let Some(bpe) = pack_bpe_or_skip().unwrap_or_else(|e| panic!("the pack is unreadable: {e}")) else {
        return;
    };
    let tok: &'static Bpe = Box::leak(Box::new(bpe));
    let model = render_model(tok, "", false);

    let req = forced_req(false);
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert!(
        !prompt.tail.is_empty(),
        "the forced request with thinking off carries a tail"
    );
    let mut want = tok
        .encode(&prompt.body, true, &prompt.plain, &prompt.cuts)
        .expect("the body encodes");
    want.extend(tok.encode(&prompt.tail, true, &[], &[]).expect("the tail encodes"));
    assert_eq!(
        &*prompt.ids,
        want.as_slice(),
        "ids are the body's ids then the tail's, on their own"
    );

    let (prompt, _) = render(&model, &forced_req(true), 4096).expect("render");
    assert!(prompt.tail.is_empty(), "thinking on: no tail");
    let want = tok
        .encode(&prompt.body, true, &prompt.plain, &prompt.cuts)
        .expect("the body encodes");
    assert_eq!(
        &*prompt.ids,
        want.as_slice(),
        "with no tail the ids are the body's alone"
    );

    // The boundary case: a Jinja body ending mid-word and an opening that
    // completes it. The Qwen4 body always ends on a special literal, so only
    // here does the junction tell the two encodings apart.
    let boundary = RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::JinjaRenderer::new(
            ChatTemplate::new("a").expect("a constant template compiles"),
        )),
        tok,
        no_think_lead: String::new(),
        forced_opening: b_opening,
        fit_max_tokens: false,
        effort_level: dialects::qwen4_effort_hook,
        minimal_off: false,
        literal_tags: Vec::new(),
    };
    let (prompt, _) = render(&boundary, &forced_req(false), 4096).expect("render");
    assert_eq!(prompt.body, "a");
    assert_eq!(prompt.tail, "b");
    let mut want = vec![];
    want.extend(tok.encode("a", true, &[], &[]).expect("'a' encodes"));
    want.extend(tok.encode("b", true, &[], &[]).expect("'b' encodes"));
    assert_eq!(
        &*prompt.ids,
        want.as_slice(),
        "the tail is encoded on its own: the 'ab' junction must not become one token"
    );
}

/// `LE4b2` M5: the body/tail encode rule (ids = encode(body) ++ encode(tail),
/// basalt @ 0db0a4faa, serve/prompt.py 45-53) pinned WITHOUT the pack. The
/// pack-gated test above returns early in CI, so this drives the same rule
/// through a tiny in-test `Bpe` whose junction is observable: "a", "b" and the
/// merged "ab" are all tokens, so the body "a" plus the tail "b" encode to two ids
/// on their own, while the joined "ab" would be one. (`byte_tok::ByteTokenizer`
/// cannot stand in - `render`'s tokenizer is a `Bpe`, and a byte-per-byte one
/// never merges the junction.)
#[test]
fn ids_encode_body_and_tail_separately_without_the_pack() {
    let tok: &'static Bpe = Box::leak(Box::new(junction_bpe()));
    let model = RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::JinjaRenderer::new(
            ChatTemplate::new("a").expect("a constant template compiles"),
        )),
        tok,
        no_think_lead: String::new(),
        forced_opening: b_opening,
        fit_max_tokens: false,
        effort_level: dialects::qwen4_effort_hook,
        minimal_off: false,
        literal_tags: Vec::new(),
    };
    let (prompt, _) = render(&model, &forced_req(false), 4096).expect("render");
    assert_eq!(prompt.body, "a");
    assert_eq!(prompt.tail, "b");
    let mut want = vec![];
    want.extend(tok.encode("a", true, &[], &[]).expect("'a' encodes"));
    want.extend(tok.encode("b", true, &[], &[]).expect("'b' encodes"));
    assert_eq!(
        &*prompt.ids,
        want.as_slice(),
        "the tail is encoded on its own: the 'ab' junction stays two ids without the pack"
    );
}

/// `LE4b` item 5: the adapter renders message prompts only - a text or token
/// prompt is refused, never rendered.
#[test]
fn a_text_or_tokens_prompt_is_refused() {
    let model = stand_in_model();
    let text = render(&model, &GenRequest::text("hello".to_string(), 64), 4096)
        .expect_err("a text prompt is not a message prompt");
    assert!(
        text.to_string().contains("message"),
        "the refusal names what the render takes: {text}"
    );
    let tokens = render(&model, &GenRequest::new(Prompt::Tokens(vec![1, 2, 3]), 64), 4096)
        .expect_err("a token prompt is not a message prompt");
    assert!(
        tokens.to_string().contains("message"),
        "the refusal names what the render takes: {tokens}"
    );
}

/// `LE4b2` M4: `max_context` 0 means the engine has not said READY, so there is
/// no context to plan with; Python raises `EngineStarting` for it,
/// unconditionally (basalt @ 0db0a4faa, serve/service.py 1492-1498). The API
/// maps `EngineError::Failed { status: 503 }` to that same 503
/// (crates/flowtilla-api/src/errors.rs 363-378), so `render` refuses instead of
/// settling `max_new` to 0.
#[test]
fn a_zero_context_is_refused_as_starting() {
    let model = stand_in_model();
    // Unconditional: a set cap does not excuse the missing context.
    let err = render(&model, &messages_req("hi", 64), 0).expect_err("a starting engine has no context to plan with");
    assert!(
        err.to_string().contains("starting"),
        "the refusal names an engine that is starting: {err}"
    );
    let err = render(&model, &messages_req("hi", 0), 0).expect_err("an unset cap does not excuse the missing context");
    assert!(
        err.to_string().contains("starting"),
        "the refusal names an engine that is starting: {err}"
    );
}

/// `LE4b2` M2: the route reorders a run of tool results only when the run is
/// complete and unambiguous - the call-id set equals the result-id set, both
/// duplicate-free (basalt @ 0db0a4faa, serve/frontend.py 640-661) - and then pops
/// every `_call_id`, so the encoder never sees a call id. Here three calls have
/// two results, returned out of order (c2's then c1's): `len(calls) !=
/// len(results)` (3 != 2), so by that rule the run is NOT reordered and the given
/// order [c2, c1] stands - derived by hand from frontend.py 650-654, whose first
/// condition fails. The body therefore renders `result_c2` before `result_c1`.
#[test]
fn an_incomplete_tool_result_run_keeps_its_order() {
    let mut assistant = ChatMessage::new(Role::Assistant, vec![]);
    assistant.tool_calls = vec![
        ToolCall {
            id: "c1".to_string(),
            name: "get_weather".to_string(),
            arguments: "{}".to_string(),
        },
        ToolCall {
            id: "c2".to_string(),
            name: "get_time".to_string(),
            arguments: "{}".to_string(),
        },
        ToolCall {
            id: "c3".to_string(),
            name: "get_weather".to_string(),
            arguments: "{}".to_string(),
        },
    ];
    let mut second = ChatMessage::new(Role::Tool, vec![ContentPart::Text("result_c2".to_string())]);
    second.tool_call_id = Some("c2".to_string());
    let mut first = ChatMessage::new(Role::Tool, vec![ContentPart::Text("result_c1".to_string())]);
    first.tool_call_id = Some("c1".to_string());
    let req = GenRequest::new(
        Prompt::Messages(vec![
            ChatMessage::new(Role::User, vec![ContentPart::Text("go".to_string())]),
            assistant,
            second,
            first,
        ]),
        64,
    );
    let (prompt, _) = render(&stand_in_model(), &req, 4096).expect("render");
    let at_c2 = prompt.body.find("result_c2").expect("result_c2 is in the body");
    let at_c1 = prompt.body.find("result_c1").expect("result_c1 is in the body");
    assert!(
        at_c2 < at_c1,
        "the incomplete run keeps its order, result_c2 before result_c1: {}",
        prompt.body
    );
}

/// `LE4b2` M3: several text parts go to a Jinja template as ONE joined string -
/// Python's `TextParts` is a `str` subclass (basalt @ 0db0a4faa,
/// serve/frontend.py 75-102) and a template reads it as text. The Qwen4 encoder
/// is the exception - it turns a `TextParts` content back into a list and
/// tokenizes each part on its own (serve/models/qwen4.py 41-42, pinned by the
/// corpus `g08`/`g42`) - so the join is for the Jinja kind only. Two text parts
/// "Hello " and "world" must render as the joined "Hello world".
#[test]
fn jinja_receives_several_text_parts_as_one_joined_string() {
    let model = RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::JinjaRenderer::new(
            ChatTemplate::new("{{ messages[0].content }}").expect("the template compiles"),
        )),
        tok: Box::leak(Box::new(fake_bpe())),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: dialects::qwen4_effort_hook,
        literal_tags: Vec::new(),
        minimal_off: false,
    };
    let message = ChatMessage::new(
        Role::User,
        vec![
            ContentPart::Text("Hello ".to_string()),
            ContentPart::Text("world".to_string()),
        ],
    );
    let req = GenRequest::new(Prompt::Messages(vec![message]), 64);
    let (prompt, _) = render(&model, &req, 4096).expect("render");
    assert_eq!(
        prompt.body, "Hello world",
        "the Jinja path sends the joined text, as TextParts (a str) does"
    );
}

/// `LE4b3` H2 and `minimal_off`: the template receives the request's effort
/// through the dialect's `effort_level`, after `minimal_off` (basalt @
/// 0db0a4faa, serve/service.py 1344-1349 `template_args`, 1391-1395
/// `minimal_off`). The Jinja path shows the kwargs: `--|<effort>` is "thinking
/// on, that effort", `TH|` is "`enable_thinking` set, no effort". Expected
/// levels from the Python maps: the base dialect's high -> xhigh and low stays
/// low (serve/models/__init__.py 53-57).
#[test]
fn the_effort_reaches_the_template_through_the_dialect_level() {
    let model = |minimal_off: bool| RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::JinjaRenderer::new(
            ChatTemplate::new("{% if enable_thinking is defined %}TH{% else %}--{% endif %}|{{ reasoning_effort }}")
                .expect("the template compiles"),
        )),
        tok: Box::leak(Box::new(fake_bpe())),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: base_effort,
        literal_tags: Vec::new(),
        minimal_off,
    };
    let req = |effort: Option<&str>, thinking: bool| {
        let mut req = messages_req("hi", 64);
        req.reasoning = ReasoningSpec {
            effort: effort.map(str::to_string),
            thinking,
            ..ReasoningSpec::default()
        };
        req
    };
    let (prompt, _) = render(&model(false), &req(Some("high"), true), 4096).expect("render");
    assert_eq!(prompt.body, "--|xhigh", "the base dialect's high is xhigh");
    let (prompt, _) = render(&model(false), &req(Some("low"), true), 4096).expect("render");
    assert_eq!(prompt.body, "--|low", "the base dialect keeps low");
    let (prompt, _) = render(&model(false), &req(None, false), 4096).expect("render");
    assert_eq!(
        prompt.body, "TH|",
        "thinking off sets enable_thinking and names no effort"
    );
    let (prompt, _) = render(&model(true), &req(Some("minimal"), true), 4096).expect("render");
    assert_eq!(prompt.body, "TH|", "minimal_off turns effort minimal into thinking off");
    let (prompt, _) = render(&model(false), &req(Some("minimal"), true), 4096).expect("render");
    assert_eq!(
        prompt.body, "--|minimal",
        "without minimal_off the minimal effort stays"
    );
}

/// `LE4b3` H2 on the Qwen4 encoder: the frontend's medium and max are the
/// encoder's high and xhigh (basalt @ 0db0a4faa, serve/models/qwen4.py 129-133),
/// so they render instead of the encoder's "unsupported `reasoning_effort`" 400.
/// Expected bodies: the same request carrying the encoder's own word.
#[test]
fn qwen4_takes_the_frontend_levels_through_its_effort_level() {
    let model = stand_in_model();
    let req = |effort: &str| {
        let mut req = messages_req("hi", 64);
        req.reasoning = ReasoningSpec {
            effort: Some(effort.to_string()),
            thinking: true,
            ..ReasoningSpec::default()
        };
        req
    };
    for (frontend, encoder) in [("medium", "high"), ("max", "xhigh")] {
        let (got, _) = render(&model, &req(frontend), 4096).unwrap_or_else(|e| panic!("{frontend} renders: {e:?}"));
        let (want, _) = render(&model, &req(encoder), 4096).expect("the encoder's own word renders");
        assert_eq!(got.body, want.body, "{frontend} renders as {encoder}");
    }
}

/// The Jinja render's `preserve_thinking`: a request that names
/// `preserve_reasoning` - true OR false - reaches the template with the same
/// bool, and only None keeps the kwarg absent (basalt @ 0db0a4faa,
/// serve/frontend.py 156-163 `preserve_kwargs` and 743, serve/models/__init__.py
/// 44-50 `template_kwargs`: the PRESENT key is renamed, the value kept). The
/// template below tells the three apart, so a dropped `Some(true)` renders the
/// undefined path instead of true; the Qwen3.8 pack's `is undefined or is true`
/// masks that drop, this template does not.
#[test]
fn the_jinja_render_passes_an_explicit_preserve_reasoning_as_preserve_thinking() {
    let model = RenderModel {
        caps: serde_json::Map::new(),
        renderer: Arc::new(renderers::JinjaRenderer::new(ChatTemplate::new(
            "{% if preserve_thinking is undefined %}UNDEF{% elif preserve_thinking %}TRUE{% else %}FALSE{% endif %}",
        )
        .expect("the template compiles"))),
        tok: Box::leak(Box::new(fake_bpe())),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: base_effort,
        literal_tags: Vec::new(),
        minimal_off: false,
    };
    let req = |preserve: Option<bool>| {
        let mut req = messages_req("hi", 64);
        req.reasoning = ReasoningSpec {
            preserve,
            ..ReasoningSpec::default()
        };
        req
    };
    let (prompt, _) = render(&model, &req(None), 4096).expect("render");
    assert_eq!(prompt.body, "UNDEF", "preserve None keeps the kwarg absent");
    let (prompt, _) = render(&model, &req(Some(true)), 4096).expect("render");
    assert_eq!(prompt.body, "TRUE", "an explicit true reaches the template as true");
    let (prompt, _) = render(&model, &req(Some(false)), 4096).expect("render");
    assert_eq!(prompt.body, "FALSE", "an explicit false reaches the template as false");
}
