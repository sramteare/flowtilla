use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::outcome::EngineError;
use flowtilla_families::inkling2::dialect;
use flowtilla_families::inkling2::engines::basalt as inkling2;
use flowtilla_models::bpe::{bytes_to_unicode, Bpe};
use flowtilla_models::jinja::ChatTemplate;
use serde_json::Value;

fn fake_bpe() -> Bpe {
    let table = bytes_to_unicode();
    let mut vocab = serde_json::Map::new();
    for (id, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::json!(id));
    }
    let tags = ["<tool_call>", "</tool_call>"];
    for (index, tag) in tags.iter().enumerate() {
        vocab.insert((*tag).to_string(), serde_json::json!(256 + index));
    }
    let mut types = vec![0i64; 256];
    types.extend(std::iter::repeat_n(3, tags.len()));
    Bpe::from_parts(
        &Value::Object(vocab).to_string(),
        "a a",
        &Value::Array(types.iter().map(|value| serde_json::json!(value)).collect::<Vec<_>>()).to_string(),
        "qwen4",
    )
    .unwrap_or_else(|error| panic!("the stand-in vocabulary is well-formed: {error}"))
}

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/inkling2/render_corpus.json");
type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);

fn corpus() -> Value {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|error| panic!("read {CORPUS}: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{CORPUS}: {error}"))
}

fn corpus_model(corpus: &Value) -> RenderModel {
    let source = corpus["template"]
        .as_str()
        .unwrap_or_else(|| panic!("the corpus carries the template"));
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let mut model = inkling2::render_model(tok, source).unwrap_or_else(|| panic!("the corpus' template compiles"));
    let controls = corpus["controls"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus carries the controls"))
        .iter()
        .map(|value| {
            value
                .as_str()
                .unwrap_or_else(|| panic!("a control is a string: {value}"))
        })
        .collect::<Vec<_>>();
    model.literal_tags = dialect::literal_tags(&controls);
    model
}

fn corpus_template(model: &RenderModel) -> ChatTemplate {
    ChatTemplate::new(model.renderer.source())
        .unwrap_or_else(|error| panic!("the model's renderer template compiles: {error:?}"))
}

fn case_inputs(model: &RenderModel, case: &Value) -> (bool, Option<String>, Option<bool>) {
    let kwargs_after = &case["kwargs_after"];
    let mut thinking = kwargs_after.get("enable_thinking").and_then(Value::as_bool) != Some(false);
    let mut effort = match kwargs_after.get("reasoning_effort") {
        Some(Value::String(value)) => Some(value.clone()),
        Some(Value::Number(value)) => value
            .as_i64()
            .map(|number| number.to_string())
            .or_else(|| value.as_u64().map(|number| number.to_string())),
        _ => None,
    };
    if model.minimal_off && effort.as_deref() == Some("minimal") {
        thinking = false;
        effort = None;
    }
    let effort = effort.map(|value| {
        (model.effort_level)(&value)
            .unwrap_or_else(|error| panic!("the Inkling2 effort hook accepts the effort: {error}"))
    });
    let preserve = kwargs_after.get("preserve_reasoning").and_then(Value::as_bool);
    (thinking, effort, preserve)
}

fn case_tools(case: &Value) -> Option<Value> {
    case.get("tools").filter(|value| !value.is_null()).cloned()
}

fn case_result(model: &RenderModel, template: &ChatTemplate, case: &Value) -> Result<Rendered, EngineError> {
    let (thinking, effort, preserve) = case_inputs(model, case);
    let tools = case_tools(case);
    inkling2::render(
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
    value
        .as_u64()
        .and_then(|number| usize::try_from(number).ok())
        .unwrap_or_default()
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
            let golden_text = case["text"]
                .as_str()
                .unwrap_or_else(|| panic!("the case carries text: {case}"));
            if body != golden_text {
                mismatches.push(format!(
                    "{name}: the body differs from the corpus ({}); expected {:?}, actual {:?}",
                    first_difference(golden_text, body),
                    golden_text,
                    body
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

fn case_named<'a>(corpus: &'a Value, name: &str) -> &'a Value {
    corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus has cases"))
        .iter()
        .find(|case| case["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("the corpus has {name}"))
}

#[test]
fn render_matches_the_inkling2_render_corpus() {
    let corpus = corpus();
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus has cases"));
    let model = corpus_model(&corpus);
    assert_eq!(
        model.renderer.source(),
        corpus["template"]
            .as_str()
            .unwrap_or_else(|| panic!("the corpus carries the template"))
    );
    let template = corpus_template(&model);
    let mut checked = 0usize;
    let mut api_skipped = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    // continued_reply is not ported for any family, but Inkling 2's none_effort keeps thinking on, so Python's
    // continued_reply leaves both continued-reply cases unchanged and they are compared like the rest.
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        if let Some(error) = case.get("error") {
            match error["stage"].as_str() {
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
        check_golden(name, case, &result, &mut mismatches);
        checked += 1;
    }
    assert!(!cases.is_empty(), "the corpus carries no cases");
    assert!(
        mismatches.is_empty(),
        "{} corpus case(s) differ from the golden:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
    assert_eq!(checked + api_skipped, cases.len(), "every corpus case is accounted for");
    assert!(checked > 0, "the replay compared no case at all");
}

#[test]
fn official_template_corpus_renders_as_python() {
    let corpus = corpus();
    let source = corpus["template"]
        .as_str()
        .unwrap_or_else(|| panic!("the corpus carries the template"));
    let template =
        ChatTemplate::new(source).unwrap_or_else(|error| panic!("the official template compiles: {error:?}"));
    let cases = corpus["official"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus has official cases"));
    assert_eq!(cases.len(), 13);
    let mut mismatches = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let tools = case.get("tools").filter(|value| !value.is_null()).cloned();
        let kwargs = case["kwargs"]
            .as_object()
            .cloned()
            .unwrap_or_else(|| panic!("the official case carries kwargs: {case}"));
        match template.render(&case["messages"], tools.as_ref(), true, &kwargs) {
            Ok(actual) => {
                let expected = case["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("the official case carries text: {case}"));
                if actual != expected {
                    mismatches.push(format!(
                        "{name}: expected {:?}, actual {:?}, {}",
                        expected,
                        actual,
                        first_difference(expected, &actual)
                    ));
                }
            }
            Err(error) => mismatches.push(format!("{name}: the render refused: {error:?}")),
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} official case(s) differ from Python:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn name_results_names_unnamed_results_after_their_calls() {
    let corpus = corpus();
    let case = case_named(&corpus, "two_calls_results_no_ids");
    let named = inkling2::name_results(&case["messages"]);
    let named_messages = named
        .as_array()
        .unwrap_or_else(|| panic!("name_results returns an array"));
    let tool_names = named_messages
        .iter()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("tool"))
        .map(|message| message.get("name").and_then(Value::as_str))
        .collect::<Vec<_>>();
    assert_eq!(tool_names, vec![Some("get_weather"), Some("get_time")]);

    let identified_case = case_named(&corpus, "assistant_tool_call_and_result");
    let identified = inkling2::name_results(&identified_case["request"]["messages"]);
    let identified_messages = identified
        .as_array()
        .unwrap_or_else(|| panic!("name_results returns an array"));
    let identified_tool = identified_messages
        .iter()
        .find(|message| message.get("role").and_then(Value::as_str) == Some("tool"))
        .unwrap_or_else(|| panic!("the identified case has a tool message"));
    assert!(identified_tool.get("name").is_none());
}

#[test]
fn effort_hook_maps_numbers_to_hundredths() {
    for (input, expected) in [("50", "0.5"), ("100", "0.99"), ("1", "0.01"), ("low", "low")] {
        let actual =
            inkling2::effort_hook(input).unwrap_or_else(|error| panic!("the effort hook accepts {input}: {error}"));
        assert_eq!(actual, expected);
    }
}
