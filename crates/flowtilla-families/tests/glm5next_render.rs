#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::outcome::EngineError;
use flowtilla_families::glm5next::dialect;
use flowtilla_families::glm5next::engines::basalt as glm5next;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::jinja::ChatTemplate;
use serde_json::Value;

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

const _: fn(&str) -> Result<String, String> = render_models::base_effort;
const _: fn(Option<&str>) -> String = render_models::qwen_forced_opening;

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/glm5next/render_corpus.json");
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

// Direct family rendering does not apply Python's continued_reply prefill.
// The thinking-on case is compared; the thinking-off case must differ.
const CONTINUED_REPLY: [(&str, bool); 2] = [
    ("final_assistant_continued_reply_thinking_on", false),
    ("final_assistant_continued_reply_thinking_off", true),
];

fn corpus() -> Value {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"))
}

fn corpus_model(corpus: &Value) -> RenderModel {
    let source = corpus["template"].as_str().expect("the corpus carries the template");
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let mut model = glm5next::render_model(tok, source).expect("the corpus' template compiles");
    let controls: Vec<&str> = corpus["controls"]
        .as_array()
        .expect("the corpus carries the controls")
        .iter()
        .map(|v| v.as_str().expect("a control is a string"))
        .collect();
    model.literal_tags = dialect::literal_tags(&controls);
    model
}

fn corpus_template(model: &RenderModel) -> ChatTemplate {
    ChatTemplate::new(model.renderer.source()).expect("the model's renderer template compiles")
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
    let effort = effort.map(|e| (model.effort_level)(&e).expect("the GLM effort hook accepts the corpus effort"));
    let preserve = kwargs_after.get("preserve_reasoning").and_then(Value::as_bool);
    (thinking, effort, preserve)
}

fn case_tools(case: &Value) -> Option<Value> {
    case.get("tools").filter(|v| !v.is_null()).cloned()
}

fn case_result(model: &RenderModel, template: &ChatTemplate, case: &Value) -> Result<Rendered, EngineError> {
    let (thinking, effort, preserve) = case_inputs(model, case);
    let tools = case_tools(case);
    glm5next::render(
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
fn media_matches_python_class() {
    let parser: Value = serde_json::from_str(include_str!("data/glm5next/parser_corpus.json"))
        .expect("the parser corpus is valid JSON");
    let dialect = &parser["dialect"];
    let media = glm5next::media();
    assert!(media.image_wrap.is_none(), "the base image_ids has no wrap");
    assert_eq!(media.image_pad, dialect["image_pad"].as_str().expect("image_pad"));
    assert_eq!(media.image_start, dialect["image_start"].as_str().expect("image_start"));
    assert_eq!(media.video_pad, dialect["video_pad"].as_str().expect("video_pad"));
    assert_eq!(
        media.video_marker,
        dialect["video_marker"].as_str().expect("video_marker")
    );

    let table = flowtilla_models::bpe::bytes_to_unicode();
    let mut vocab = serde_json::Map::new();
    for (id, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::json!(id));
    }
    let image_end = "<|end_of_image|>";
    let specials = [media.image_start, media.image_pad, image_end];
    for (i, tag) in specials.iter().enumerate() {
        vocab.insert((*tag).to_string(), serde_json::json!(256 + i));
    }
    let mut types = vec![0i64; 256];
    types.extend(std::iter::repeat_n(3, specials.len()));
    let tok: &'static Bpe = Box::leak(Box::new(
        Bpe::from_parts(
            &Value::Object(vocab).to_string(),
            "a a",
            &Value::Array(types.iter().map(|t| serde_json::json!(t)).collect::<Vec<_>>()).to_string(),
            "qwen4",
        )
        .expect("the media stand-in vocabulary is well-formed"),
    ));
    let start = tok
        .encode(media.image_start, true, &[], &[])
        .expect("the image start encodes");
    let pad = tok
        .encode(media.image_pad, true, &[], &[])
        .expect("the image pad encodes");
    let end = tok.encode(image_end, true, &[], &[]).expect("the image end encodes");
    assert_eq!((start.len(), pad.len(), end.len()), (1, 1, 1));
    let ids = [start[0], pad[0], end[0]];
    let out = flowtilla_engine::basalt::vision::prompt::expand_images(&ids, &[3], tok, &media)
        .expect("one image, three rows");
    assert_eq!(out, vec![start[0], pad[0], pad[0], pad[0], end[0]]);
}

#[test]
fn render_matches_the_glm5next_render_corpus() {
    let corpus = corpus();
    let cases = corpus["cases"].as_array().expect("the corpus has cases");
    let model = corpus_model(&corpus);
    assert_eq!(
        model.renderer.source(),
        corpus["template"].as_str().expect("the corpus carries the template")
    );
    let template = corpus_template(&model);
    let mut checked = 0usize;
    let mut expected_differences = 0usize;
    let mut api_skipped = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        if let Some(error) = case.get("error") {
            match error["stage"].as_str() {
                // These failures belong to openai_to_messages, before the family renderer.
                Some("openai_to_messages") => {
                    api_skipped += 1;
                    continue;
                }
                Some("render_text") => {
                    let result = case_result(&model, &template, case);
                    if result.is_err() {
                        checked += 1;
                    } else {
                        mismatches.push(format!("{name}: the reference raised, the render answered Ok"));
                        checked += 1;
                    }
                    continue;
                }
                other => {
                    mismatches.push(format!("{name}: unknown corpus error stage {other:?}"));
                    checked += 1;
                    continue;
                }
            }
        }
        let result = case_result(&model, &template, case);
        if let Some((_, expected_difference)) = CONTINUED_REPLY.iter().find(|(listed, _)| *listed == name) {
            if *expected_difference {
                match &result {
                    Ok((body, _, _)) => {
                        let golden = case["text"].as_str().unwrap_or_default();
                        if body == golden {
                            mismatches.push(format!(
                                "{name}: the port matches the golden - the continued-reply entry must be removed"
                            ));
                        } else {
                            expected_differences += 1;
                        }
                    }
                    Err(err) => mismatches.push(format!("{name}: the pinned case refuses ({err})")),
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
    assert!(!cases.is_empty(), "the corpus carries no cases");
    assert_eq!(
        checked + expected_differences + api_skipped,
        cases.len(),
        "every corpus case is accounted for"
    );
    assert!(checked > 0, "the replay compared no case at all");
    assert!(
        mismatches.is_empty(),
        "{} corpus case(s) differ from the golden:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn continued_reply_entries_name_corpus_cases() {
    let corpus = corpus();
    let cases = corpus["cases"].as_array().expect("the corpus has cases");
    for (name, _) in CONTINUED_REPLY {
        assert!(
            cases.iter().any(|case| case["name"].as_str() == Some(name)),
            "continued-reply case {name} is not in the corpus"
        );
    }
}

#[test]
fn thinking_off_forwards_enable_thinking() {
    let corpus = corpus();
    let model = corpus_model(&corpus);
    let template =
        ChatTemplate::new("{% if enable_thinking is defined and enable_thinking == false %}off{% else %}on{% endif %}")
            .expect("the probe template compiles");
    let case = corpus["cases"]
        .as_array()
        .expect("the corpus has cases")
        .iter()
        .find(|case| case["name"].as_str() == Some("thinking_off"))
        .expect("the corpus has thinking_off");
    let result = glm5next::render(&model, &template, &case["messages"], None, false, None, None);
    assert_eq!(
        result.unwrap().0,
        "off",
        "thinking_off: enable_thinking false was not forwarded"
    );
}
