#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Python branch coverage for the Hy4-flash renderer:
//! - `hf_cases_match_python` covers direct template success and request-error returns for both suffixes.
//! - `service_cases_match_python` covers service messages/tools, golden text and spans, errors without
//!   `kw` (skipped and counted as `openai_to_messages` failures), numeric effort-hook refusals, other
//!   render refusals, and the continued-reply thinking-on/thinking-off distinction.
//! - `media_matches_python_class` covers the base image wrap and suffix-specific image/video values.
//! - `spec_follows_the_suffix` covers the official static spec and the leaked, cached pack spec.
//! - `activate_refuses_a_second_suffix` covers first/repeated activation, a different-suffix refusal,
//!   the active tags, and the invalid-template suffix error.
//! - `check_pack_refuses_a_vision_word_other_than_dynamic` covers falsy vision words, `dynamic`, and
//!   the first non-dynamic refusal; the later pack-section `vision/mmproj` check is intentionally absent.

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::family::Family;
use flowtilla_engine::outcome::EngineError;
use flowtilla_families::hy4flash::dialect::{self, Tags};
use flowtilla_families::hy4flash::engines::basalt as hy4flash;
use flowtilla_families::hy4flash::{activate, active, spec_for, SPEC};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use serde_json::Value;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

const _: fn(&str) -> Result<String, String> = render_models::base_effort;
const _: fn(Option<&str>) -> String = render_models::qwen_forced_opening;

const RENDER_CORPUS: &str = include_str!("data/hy4flash/render_corpus.json");
const PARSER_CORPUS: &str = include_str!("data/hy4flash/parser_corpus.json");
const HF_GOLDEN: &str = include_str!("data/hy4flash/hf_golden.json");
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

const CONTINUED_REPLY: [(&str, bool); 2] = [
    ("final_assistant_continued_reply_thinking_on", false),
    ("final_assistant_continued_reply_thinking_off", true),
];

fn corpus() -> Value {
    serde_json::from_str(RENDER_CORPUS).expect("the render corpus is valid JSON")
}

fn parser_corpus() -> Value {
    serde_json::from_str(PARSER_CORPUS).expect("the parser corpus is valid JSON")
}

fn hf_golden() -> Value {
    serde_json::from_str(HF_GOLDEN).expect("the HF golden is valid JSON")
}

fn suffix_for<'a>(parser: &'a Value, label: &str) -> &'a str {
    parser[label]["suffix"]
        .as_str()
        .expect("the parser corpus carries the suffix")
}

fn model_for(section: &Value, suffix: &str) -> RenderModel {
    let source = section["template"].as_str().expect("the corpus carries the template");
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let mut model = hy4flash::render_model(tok, source).expect("the corpus template compiles");
    let tags = Tags::new(suffix);
    let controls = tags.all();
    model.literal_tags = dialect::literal_tags(&tags, &controls);
    model
}

fn corpus_template(model: &RenderModel) -> ChatTemplate {
    ChatTemplate::new(model.renderer.source()).expect("the model renderer template compiles")
}

fn case_tools(case: &Value) -> Option<Value> {
    case.get("tools").filter(|v| !v.is_null()).cloned()
}

fn case_inputs(model: &RenderModel, case: &Value) -> (bool, Option<String>, Option<bool>) {
    let kwargs_after = &case["kwargs_after"];
    let mut thinking = kwargs_after.get("enable_thinking").and_then(Value::as_bool) != Some(false);
    let mut effort = kwargs_after
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::to_string);
    if model.minimal_off && effort.as_deref() == Some("minimal") {
        thinking = false;
        effort = None;
    }
    let effort = effort.map(|e| (model.effort_level)(&e).expect("the Hy4 effort hook accepts the corpus effort"));
    let preserve = kwargs_after.get("preserve_reasoning").and_then(Value::as_bool);
    (thinking, effort, preserve)
}

fn case_result(model: &RenderModel, template: &ChatTemplate, case: &Value) -> Result<Rendered, EngineError> {
    let (thinking, effort, preserve) = case_inputs(model, case);
    let tools = case_tools(case);
    hy4flash::render(
        model,
        template,
        &case["messages"],
        tools.as_ref(),
        thinking,
        effort.as_deref(),
        preserve,
    )
}

fn offset(value: &Value) -> usize {
    value.as_u64().and_then(|n| usize::try_from(n).ok()).unwrap_or_default()
}

fn spans(value: &Value) -> Vec<(usize, usize)> {
    value
        .as_array()
        .map(|list| list.iter().map(|pair| (offset(&pair[0]), offset(&pair[1]))).collect())
        .unwrap_or_default()
}

fn numbers(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .map(|list| list.iter().map(offset).collect())
        .unwrap_or_default()
}

fn first_difference(golden: &str, got: &str) -> String {
    match golden.bytes().zip(got.bytes()).position(|(a, b)| a != b) {
        Some(at) => format!("first differing byte at {at}"),
        None if golden.len() == got.len() => "identical".to_string(),
        None => format!("one is a prefix of the other ({} vs {} bytes)", golden.len(), got.len()),
    }
}

fn check_golden(name: &str, case: &Value, result: &Result<Rendered, EngineError>, mismatches: &mut Vec<String>) {
    match result {
        Ok((body, plain, cuts)) => {
            let golden_text = case["text"].as_str().unwrap_or_default();
            if body != golden_text {
                mismatches.push(format!(
                    "{name}: the body differs from the corpus ({}), {} vs {} bytes",
                    first_difference(golden_text, body),
                    body.len(),
                    golden_text.len()
                ));
            }
            let golden_plain = spans(&case["plain_bytes"]);
            if *plain != golden_plain {
                mismatches.push(format!("{name}: the plain spans differ: {plain:?} vs {golden_plain:?}"));
            }
            let golden_cuts = numbers(&case["cuts"]);
            if *cuts != golden_cuts {
                mismatches.push(format!("{name}: the cuts differ: {cuts:?} vs {golden_cuts:?}"));
            }
        }
        Err(err) => mismatches.push(format!("{name}: the render refused: {err}")),
    }
}

#[test]
fn hf_cases_match_python() {
    let corpus = corpus();
    let golden = hf_golden();
    let golden_cases = golden["cases"].as_array().expect("HF golden cases is an array");
    let mut mismatches = Vec::new();
    for label in ["official", "pack"] {
        let section = &corpus[label];
        let template = ChatTemplate::new(section["template"].as_str().expect("the template is a string"))
            .expect("the corpus template compiles");
        let cases = section["hf_cases"].as_array().expect("hf_cases is an array");
        let mut checked = 0usize;
        for case in cases {
            let name = case["name"].as_str().unwrap_or("<unnamed>");
            let original = golden_cases
                .iter()
                .find(|golden_case| golden_case["name"].as_str() == Some(name))
                .expect("every render case has its original HF input");
            let tools = case_tools(original);
            let kwargs = original["kwargs"].as_object().expect("HF kwargs is an object");
            let result = template.render(&original["messages"], tools.as_ref(), true, kwargs);
            match (case.get("error"), result) {
                (Some(_), Err(_)) => {}
                (Some(_), Ok(_)) => {
                    mismatches.push(format!("{label}/{name}: the reference raised, the render answered Ok"));
                }
                (None, Ok(got)) => {
                    let want = case["text"].as_str().expect("a successful HF case has text");
                    if got != want {
                        mismatches.push(format!("{label}/{name}: got {got:?}, want {want:?}"));
                    }
                }
                (None, Err(err)) => mismatches.push(format!("{label}/{name}: unexpected render error: {err:?}")),
            }
            checked += 1;
        }
        assert!(checked > 0, "{label}: no HF cases checked");
        assert_eq!(checked, cases.len(), "{label}: not every HF case was checked");
    }
    assert!(
        mismatches.is_empty(),
        "HF corpus mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn service_cases_match_python() {
    let corpus = corpus();
    let parser = parser_corpus();
    let mut mismatches = Vec::new();
    for label in ["official", "pack"] {
        let suffix = suffix_for(&parser, label);
        let section = &corpus[label];
        let model = model_for(section, suffix);
        let template = corpus_template(&model);
        let cases = section["cases"].as_array().expect("service cases is an array");
        let mut checked = 0usize;
        let mut expected_differences = 0usize;
        let mut api_skipped = 0usize;
        for case in cases {
            let name = case["name"].as_str().unwrap_or("<unnamed>");
            if case.get("error").is_some() {
                if case.get("kw").is_none() {
                    api_skipped += 1;
                    continue;
                }
                if let Some(Value::Number(number)) = case["kwargs_after"].get("reasoning_effort") {
                    let result = (model.effort_level)(&number.to_string());
                    if result.is_err() {
                        checked += 1;
                    } else {
                        mismatches.push(format!("{label}/{name}: numeric effort was accepted"));
                        checked += 1;
                    }
                    continue;
                }
                let result = case_result(&model, &template, case);
                if result.is_err() {
                    checked += 1;
                } else {
                    mismatches.push(format!("{label}/{name}: the reference raised, the render answered Ok"));
                    checked += 1;
                }
                continue;
            }
            let result = case_result(&model, &template, case);
            if let Some((_, expected_difference)) = CONTINUED_REPLY.iter().find(|(listed, _)| *listed == name) {
                if *expected_difference {
                    match &result {
                        Ok((body, _, _)) => {
                            let golden = case["text"].as_str().unwrap_or_default();
                            if body == golden {
                                mismatches.push(format!(
                                    "{label}/{name}: the port matches the golden - continued-reply prefill must differ"
                                ));
                            } else {
                                expected_differences += 1;
                            }
                        }
                        Err(err) => mismatches.push(format!("{label}/{name}: the pinned case refuses ({err})")),
                    }
                } else {
                    check_golden(name, case, &result, &mut mismatches);
                    checked += 1;
                }
                continue;
            }
            check_golden(name, case, &result, &mut mismatches);
            checked += 1;
        }
        assert!(!cases.is_empty(), "{label}: the corpus carries no service cases");
        assert_eq!(
            checked + expected_differences + api_skipped,
            cases.len(),
            "{label}: every service case must be accounted for"
        );
        assert!(checked > 0, "{label}: no service case was checked");
    }
    assert!(
        mismatches.is_empty(),
        "service corpus mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn media_matches_python_class() {
    let corpus = corpus();
    let parser = parser_corpus();
    for label in ["official", "pack"] {
        let suffix = suffix_for(&parser, label);
        let model = model_for(&corpus[label], suffix);
        let media = model.renderer.media();
        let dialect = &parser[label]["dialect"];
        assert!(media.image_wrap.is_none(), "{label}: the base image_ids has no wrap");
        let mut checked = 0usize;
        for (got, want) in [
            (media.image_pad, dialect["image_pad"].as_str().expect("image_pad")),
            (media.image_start, dialect["image_start"].as_str().expect("image_start")),
            (media.video_pad, ""),
            (media.video_marker, ""),
        ] {
            assert_eq!(got, want, "{label}: media value differs");
            checked += 1;
        }
        assert_eq!(checked, 4, "{label}: not every media value was checked");
    }
}

#[test]
fn spec_follows_the_suffix() {
    let parser = parser_corpus();
    for label in ["official", "pack"] {
        let tags = Tags::new(suffix_for(&parser, label));
        let spec = spec_for(&tags);
        let want = &parser[label]["dialect"];
        assert_eq!(
            serde_json::json!(spec.stop_texts),
            want["stop_texts"],
            "{label}: stop_texts"
        );
        assert_eq!(
            spec.reasoning_close,
            want["reasoning_close"].as_str().expect("reasoning_close")
        );
        assert_eq!(spec.image_pad, want["image_pad"].as_str().expect("image_pad"));
        assert_eq!(spec.image_start, want["image_start"].as_str().expect("image_start"));
        if label == "official" {
            assert!(
                std::ptr::eq(spec, &raw const SPEC),
                "the official suffix must use the static SPEC"
            );
        } else {
            assert!(std::ptr::eq(spec, spec_for(&tags)), "the pack spec must be cached");
        }
    }
}

#[test]
fn activate_refuses_a_second_suffix() {
    let corpus = corpus();
    let official = corpus["official"]["template"].as_str().expect("official template");
    let pack = corpus["pack"]["template"].as_str().expect("pack template");
    let mut checked = 0usize;
    assert!(activate(official).is_ok(), "official activation failed");
    checked += 1;
    assert!(activate(official).is_ok(), "repeated official activation failed");
    checked += 1;
    assert!(activate(pack).is_err(), "a second suffix was accepted");
    checked += 1;
    assert_eq!(
        active(),
        Tags::new(dialect::OFFICIAL_SUFFIX),
        "activation changed the official tags"
    );
    checked += 1;
    let want = dialect::suffix_of("{{ messages }}").expect_err("the invalid template has no suffix");
    assert_eq!(
        activate("{{ messages }}").expect_err("the invalid template was activated"),
        want
    );
    checked += 1;
    assert_eq!(checked, 5, "not every activation branch was checked");
}

#[test]
fn shape_model_falls_back_to_the_official_tags() {
    let mut sections = std::collections::BTreeMap::new();
    sections.insert(
        "vocab.json".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/vocab.json").to_vec(),
    );
    sections.insert(
        "merges.txt".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/merges.txt").to_vec(),
    );
    sections.insert(
        "token_type.json".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/token_type.json").to_vec(),
    );
    sections.insert(
        "tokenizer.json".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/tokenizer.json").to_vec(),
    );
    let kit = hy4flash::shape_model(
        &sections,
        flowtilla_engine::family::KitSettings {
            thinking_loop_tokens: 64,
            reasoning_budget_tokens: None,
            answer_room: flowtilla_engine::shaping::AnswerRoom::Auto,
            grammar_engine: true,
        },
    )
    .expect("a missing template must fall back to the official tags");
    assert_eq!(
        kit.dialect.texts.reasoning_close,
        Tags::new(dialect::OFFICIAL_SUFFIX).think_end
    );
}

#[test]
fn check_pack_refuses_a_vision_word_other_than_dynamic() {
    for label in ["official", "pack"] {
        let mut checked = 0usize;
        for mode in [None, Some(""), Some("off"), Some("dynamic")] {
            assert!(
                hy4flash::HY4FLASH.check_pack(mode, &Value::Null).is_ok(),
                "{label}: {mode:?} was refused"
            );
            checked += 1;
        }
        let error = hy4flash::HY4FLASH
            .check_pack(Some("gpu"), &Value::Null)
            .expect_err("gpu must be refused");
        assert_eq!(
            error,
            "this model's images are encoded in the engine: --vision dynamic, not gpu"
        );
        checked += 1;
        assert_eq!(checked, 5, "{label}: not every vision branch was checked");
    }
}
