//! Each family's thinking-off guard flags (`thinks_in_blocks` and
//! `grammar_bans_thinking`) match Basalt v0.10.0's dialect classes,
//! as `tools/think_off_guard_fixtures.py` records them
//! (`serve/service.py::Service.run` 57-64 reads them).

use flowtilla_engine::basalt::backend::session_task::{SinkFacts, TokenSink};
use flowtilla_engine::family::KitSettings;
use flowtilla_engine::generate::{GenRequest, ToolSpec};
use flowtilla_engine::shaping::{AnswerRoom, ShapeModel, ShapeParser, ShaperSink};
use flowtilla_models::bpe::Bpe;
use serde_json::Value;

#[path = "support/glimmer_tok.rs"]
mod glimmer_tok;

fn python_flags(class: &str) -> (bool, bool) {
    let golden: Value = serde_json::from_str(include_str!(
        "../../flowtilla-engine/tests/data/think_off_guard/guard.json"
    ))
    .unwrap_or_else(|err| panic!("parsing think_off_guard golden: {err}"));
    let Some(dialects) = golden.get("dialects").and_then(Value::as_array) else {
        panic!("missing dialects array");
    };
    let Some(row) = dialects
        .iter()
        .find(|row| row.get("class").and_then(Value::as_str) == Some(class))
    else {
        panic!("missing golden row for {class}");
    };
    let Some(thinks_in_blocks) = row.get("thinks_in_blocks").and_then(Value::as_bool) else {
        panic!("missing thinks_in_blocks for {class}");
    };
    let Some(grammar_bans_thinking) = row.get("grammar_bans_thinking").and_then(Value::as_bool) else {
        panic!("missing grammar_bans_thinking for {class}");
    };
    (thinks_in_blocks, grammar_bans_thinking)
}

fn settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

fn assert_kit<P: ShapeParser + Send + 'static>(class: &str, kit: &ShapeModel<Bpe, P>) {
    let (thinks_in_blocks, grammar_bans_thinking) = python_flags(class);
    assert_eq!(kit.grammar_bans_thinking, grammar_bans_thinking, "{class}");
    assert_eq!(kit.dialect.texts.thinks_in_blocks, thinks_in_blocks, "{class}");
}

#[test]
fn every_family_spec_thinks_in_blocks_as_python() {
    let specs = [
        ("DeepSeek41", &flowtilla_families::deepseek41::SPEC),
        ("Ernie55", &flowtilla_families::ernie55::SPEC),
        ("Gemma4", &flowtilla_families::gemma4::SPEC),
        ("Glm5Next", &flowtilla_families::glm5next::SPEC),
        ("Hy4Flash", &flowtilla_families::hy4flash::SPEC),
        ("Inkling2", &flowtilla_families::inkling2::SPEC),
        ("Mistral5", &flowtilla_families::mistral5::SPEC),
        ("MuseGlimmer", &flowtilla_families::museglimmer::SPEC),
        ("Qwen", &flowtilla_families::qwen::SPEC),
        ("Qwen4", &flowtilla_families::qwen4::SPEC),
    ];
    for (class, spec) in specs {
        assert_eq!(spec.thinks_in_blocks, python_flags(class).0, "{class}");
    }
}

#[test]
fn every_built_kit_carries_pythons_guard_flags() {
    let sections = glimmer_tok::files(&glimmer_tok::dir("lc5b_tok"));

    let kit = flowtilla_families::deepseek41::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("DeepSeek41 shape_model failed: {err}"));
    assert_kit("DeepSeek41", &kit);

    let kit = flowtilla_families::ernie55::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("Ernie55 shape_model failed: {err}"));
    assert_kit("Ernie55", &kit);

    let kit = flowtilla_families::gemma4::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("Gemma4 shape_model failed: {err}"));
    assert_kit("Gemma4", &kit);

    let kit = flowtilla_families::mistral5::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("Mistral5 shape_model failed: {err}"));
    assert_kit("Mistral5", &kit);

    let kit =
        flowtilla_families::museglimmer::engines::basalt::shape_model(&glimmer_tok::glimmer_sections(), settings())
            .unwrap_or_else(|err| panic!("MuseGlimmer shape_model failed: {err}"));
    assert_kit("MuseGlimmer", &kit);

    let kit = flowtilla_families::qwen::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("Qwen shape_model failed: {err}"));
    assert_kit("Qwen", &kit);

    let kit = flowtilla_families::qwen4::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("Qwen4 shape_model failed: {err}"));
    assert_kit("Qwen4", &kit);
}

#[test]
fn the_kit_copies_grammar_engine_from_its_settings() {
    let sections = glimmer_tok::files(&glimmer_tok::dir("lc5b_tok"));
    let mut with_grammar = settings();
    with_grammar.grammar_engine = true;
    let kit = flowtilla_families::qwen::engines::basalt::shape_model(&sections, with_grammar)
        .unwrap_or_else(|err| panic!("Qwen shape_model with grammar engine failed: {err}"));
    assert!(kit.grammar_engine);

    let mut without_grammar = settings();
    without_grammar.grammar_engine = false;
    let kit = flowtilla_families::qwen::engines::basalt::shape_model(&sections, without_grammar)
        .unwrap_or_else(|err| panic!("Qwen shape_model without grammar engine failed: {err}"));
    assert!(!kit.grammar_engine);
}

/// Mistral 5 keeps Python's thinking off on purpose (see
/// `mistral5::engines::basalt::shape_dialect`): `none_effort` keeps the
/// reply's `[THINK]` block open, so the thinking-off guard sends no
/// grammar, with or without tools.
#[test]
fn mistral5_thinking_off_keeps_pythons_open_block() {
    let sections = glimmer_tok::files(&glimmer_tok::dir("lc5b_tok"));
    let kit = flowtilla_families::mistral5::engines::basalt::shape_model(&sections, settings())
        .unwrap_or_else(|err| panic!("Mistral5 shape_model failed: {err}"));
    assert!(kit.dialect.none_effort, "Mistral 5 keeps Python's none_effort");
    let facts = SinkFacts {
        max_context: 0,
        prompt_len: 4,
        prompt_ids: None,
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    };
    let mut req = GenRequest::text("hi".to_string(), 64);
    req.reasoning.thinking = false;
    req.reasoning.effort = Some("none".to_string());
    assert_eq!(ShaperSink::for_request(&kit, &req, &facts).guarded_grammar(), None);

    req.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type":"object"}"#.to_string(),
    )];
    assert_eq!(ShaperSink::for_request(&kit, &req, &facts).guarded_grammar(), None);
}
