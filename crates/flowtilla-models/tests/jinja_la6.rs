#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Golden-corpus test for `flowtilla_models::jinja`: the chat template of
//! `tests/data/jinja_la6/`, rendered exactly as the Python reference
//! `serve/frontend.py:28-72` renders it (`jinja2.ImmutableSandboxedEnvironment`,
//! `trim_blocks`, `lstrip_blocks`, `loopcontrols`, the `json.dumps` `tojson`, the
//! `raise_exception` global).
//!
//! The unit tests paste the output of the reference environment, produced with
//! `BASALT/.venv/bin/python -I -c 'import sys; sys.path.insert(0, "BASALT"); ...'`,
//! where `BASALT` stands for the local checkout of the Python reference.

use std::fs;
use std::path::Path;

use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use serde_json::{json, Map, Value};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/jinja_la6");

fn render_str(source: &str, kwargs: &Map<String, Value>) -> Result<String, TemplateError> {
    ChatTemplate::new(source)
        .unwrap()
        .render(&json!([]), None, false, kwargs)
}

#[test]
fn template_corpus() {
    let dir = Path::new(DATA);
    let source = fs::read_to_string(dir.join("chat_template.jinja")).unwrap();
    let corpus = fs::read_to_string(dir.join("template_corpus.jsonl")).unwrap();
    let template = ChatTemplate::new(&source).unwrap();

    let mut cases = 0usize;
    let mut error_cases = 0usize;
    let mut mismatches: Vec<String> = Vec::new();

    for (lineno, line) in corpus.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let case: Value = serde_json::from_str(line).unwrap();
        if lineno == 0 {
            assert!(case.get("header").is_some(), "the first corpus line is the header");
            continue;
        }
        cases += 1;
        let name = case["name"].as_str().unwrap();
        let messages = case["messages"].clone();
        let tools = if case["tools"].is_null() {
            None
        } else {
            Some(&case["tools"])
        };
        let kwargs = case["kwargs"].as_object().unwrap().clone();
        let add_generation_prompt = case["add_generation_prompt"].as_bool().unwrap();
        let result = template.render(&messages, tools, add_generation_prompt, &kwargs);

        if let Some(want) = case.get("expected") {
            let want = want.as_str().unwrap();
            match result {
                Ok(got) => {
                    if got != want {
                        let off = first_diff(want, &got);
                        mismatches.push(format!(
                            "{name}: wrong output, first differing byte at offset {off}\n  \
                             expected ...{}\n  got      ...{}",
                            window(want, off),
                            window(&got, off)
                        ));
                    }
                }
                Err(err) => mismatches.push(format!("{name}: expected Ok({}), got Err({err:?})", window(want, 0))),
            }
        } else {
            error_cases += 1;
            let want = case["error"].as_str().unwrap();
            match result {
                Err(TemplateError::Request(msg)) => {
                    let got = format!("TemplateRequestError: {msg}");
                    if got != want {
                        mismatches.push(format!("{name}: wrong error\n  expected {want:?}\n  got {got:?}"));
                    }
                }
                Err(other) => mismatches.push(format!("{name}: expected Request error {want:?}, got {other:?}")),
                Ok(got) => mismatches.push(format!("{name}: expected error {want:?}, got Ok({})", window(&got, 0))),
            }
        }
    }

    for mismatch in &mismatches {
        println!("{mismatch}");
    }
    assert!(
        mismatches.is_empty(),
        "{} corpus cases out of {cases} mismatch the Python reference",
        mismatches.len()
    );
    assert_eq!(cases, 56, "the corpus has 56 cases");
    assert_eq!(error_cases, 13, "13 of them are refused by the template");
}

fn first_diff(expected: &str, got: &str) -> usize {
    expected
        .as_bytes()
        .iter()
        .zip(got.as_bytes())
        .position(|(a, b)| a != b)
        .unwrap_or_else(|| expected.len().min(got.len()))
}

fn window(s: &str, off: usize) -> String {
    let bytes = s.as_bytes();
    let lo = off.saturating_sub(40);
    let hi = bytes.len().min(off + 40);
    format!("{:?}", String::from_utf8_lossy(&bytes[lo..hi]))
}

#[test]
fn str_prints_like_python() {
    // Python (reference environment, same template):
    //   None|True|1e-05|[1, 'a', None, [1.5]]|{'k': 'v', 'q': "it's"}
    let mut kwargs = Map::new();
    kwargs.insert("f".to_string(), json!(1e-05));
    kwargs.insert("l".to_string(), json!([1, "a", null, [1.5]]));
    kwargs.insert("d".to_string(), json!({"k": "v", "q": "it's"}));
    let got = render_str("{{ none }}|{{ true }}|{{ f }}|{{ l }}|{{ d }}", &kwargs).unwrap();
    assert_eq!(got, "None|True|1e-05|[1, 'a', None, [1.5]]|{'k': 'v', 'q': \"it's\"}");
}

#[test]
fn concat_prints_a_list_with_python_str() {
    // Python (reference environment, `{{ "x " ~ v }}` with `v = ["low"]`): `x ['low']` —
    // `~` stringifies with `str()`, not minijinja's own list repr (`["low"]`).
    let mut kwargs = Map::new();
    kwargs.insert("v".to_string(), json!(["low"]));
    let got = render_str(r#"{{ "x " ~ v }}"#, &kwargs).unwrap();
    assert_eq!(got, "x ['low']");
}

#[test]
fn concat_prints_a_map_with_python_str() {
    // Python (reference environment, `{{ "x " ~ v }}` with `v = {"a": 1, "b": [True, None,
    // 1.5, "q'"]}`): `x {'a': 1, 'b': [True, None, 1.5, "q'"]}` — the key order kept.
    let mut kwargs = Map::new();
    kwargs.insert("v".to_string(), json!({"a": 1, "b": [true, null, 1.5, "q'"]}));
    let got = render_str(r#"{{ "x " ~ v }}"#, &kwargs).unwrap();
    assert_eq!(got, "x {'a': 1, 'b': [True, None, 1.5, \"q'\"]}");
}

#[test]
fn join_prints_containers_with_python_str() {
    // Python (reference environment, `{{ v|join(",") }}` with `v = [["a"], {"k": "v"}]`):
    // `['a'],{'k': 'v'}`.
    let mut kwargs = Map::new();
    kwargs.insert("v".to_string(), json!([["a"], {"k": "v"}]));
    let got = render_str(r#"{{ v|join(",") }}"#, &kwargs).unwrap();
    assert_eq!(got, "['a'],{'k': 'v'}");
}

#[test]
fn chat_template_refuses_a_list_reasoning_effort_like_python() {
    // Python (the real `serve/chat_template.jinja`, `reasoning_effort = ["low"]`):
    // `TemplateRequestError: Unexpected reasoning effort ['low']. Supported types are
    // xhigh (default), medium, and low.`
    let source = fs::read_to_string(Path::new(DATA).join("chat_template.jinja")).unwrap();
    let mut kwargs = Map::new();
    kwargs.insert("reasoning_effort".to_string(), json!(["low"]));
    let result =
        ChatTemplate::new(&source)
            .unwrap()
            .render(&json!([{"role": "user", "content": "hi"}]), None, true, &kwargs);
    match result {
        Err(TemplateError::Request(msg)) => assert_eq!(
            msg,
            "Unexpected reasoning effort ['low']. Supported types are xhigh (default), medium, and low."
        ),
        Err(TemplateError::Template(msg)) => panic!("expected a Request error, got Template({msg:?})"),
        Ok(got) => panic!("expected an error, got Ok({:?})", window(&got, 0)),
    }
}

#[test]
fn tojson_refuses_undefined_like_python() {
    // Python: both raise `TypeError: Object of type Undefined is not JSON serializable` —
    // a plain template error, from the value itself or from anything nested in it.
    for source in ["{{ x|tojson }}", "{{ [x]|tojson }}"] {
        match render_str(source, &Map::new()) {
            Err(TemplateError::Template(msg)) => {
                assert!(msg.contains("not JSON serializable"), "{source} -> {msg:?}");
            }
            Err(TemplateError::Request(msg)) => {
                panic!("expected a Template error for {source:?}, got Request({msg:?})");
            }
            Ok(got) => panic!("expected an error for {source:?}, got Ok({got:?})"),
        }
    }
}

#[test]
fn tojson_is_python_json_dumps() {
    // Python (reference environment, `{{ d | tojson }}|{{ s | tojson }}`):
    //   {"n": 1e-05, "deep": {"s": "café", "b": true, "z": null}, "l": ["<b>", "&", "'"]}|"<b>&'</b>"
    let mut kwargs = Map::new();
    kwargs.insert(
        "d".to_string(),
        json!({"n": 1e-05, "deep": {"s": "café", "b": true, "z": null}, "l": ["<b>", "&", "'"]}),
    );
    kwargs.insert("s".to_string(), json!("<b>&'</b>"));
    let got = render_str("{{ d | tojson }}|{{ s | tojson }}", &kwargs).unwrap();
    assert_eq!(
        got,
        r#"{"n": 1e-05, "deep": {"s": "café", "b": true, "z": null}, "l": ["<b>", "&", "'"]}|"<b>&'</b>""#
    );
}

#[test]
fn tojson_keeps_the_request_key_order() {
    // Python `json.dumps` keeps insertion order (dicts are ordered):
    //   {"z": 1, "a": {"y": 2, "b": 3}}
    let mut kwargs = Map::new();
    kwargs.insert("d".to_string(), json!({"z": 1, "a": {"y": 2, "b": 3}}));
    let got = render_str("{{ d | tojson }}", &kwargs).unwrap();
    assert_eq!(got, r#"{"z": 1, "a": {"y": 2, "b": 3}}"#);
}

#[test]
fn undefined_prints_empty_and_is_falsy() {
    // Python (reference environment): `||True|F|a` — the undefined prints empty, its
    // `|string` is empty, and `~` concatenation uses its empty str().
    let got = render_str(
        "{{ x }}|{{ x|string }}|{{ x is undefined }}|{% if x %}T{% else %}F{% endif %}|{{ x ~ 'a' }}",
        &Map::new(),
    )
    .unwrap();
    assert_eq!(got, "||True|F|a");
}

#[test]
fn attribute_access_on_undefined_is_an_error() {
    // Python: `{{ x.y }}` → `UndefinedError: 'x' is undefined` — a render error, not a
    // `TemplateRequestError`.
    let err = render_str("{{ x.y }}", &Map::new());
    match err {
        Err(TemplateError::Template(msg)) => println!("undefined attribute: {msg}"),
        Err(TemplateError::Request(msg)) => panic!("expected a Template error, got Request({msg:?})"),
        Ok(got) => panic!("expected an error, got Ok({got:?})"),
    }
}

#[test]
fn python_string_methods() {
    // Python (reference environment): `True|True`. (Python's `startswith` also takes
    // optional start/end indexes; `minijinja_contrib::pycompat` does not support them,
    // and the template never passes them.)
    let mut kwargs = Map::new();
    kwargs.insert("s".to_string(), json!("abcdef"));
    let got = render_str("{{ s.startswith('ab') }}|{{ s.endswith('ef') }}", &kwargs).unwrap();
    assert_eq!(got, "True|True");
}

#[test]
fn raise_exception_is_a_request_error() {
    // Python: `TemplateRequestError: Tool call is missing a function name.`
    let err = render_str(
        "{{ raise_exception('Tool call is missing a function name.') }}",
        &Map::new(),
    );
    match err {
        Err(TemplateError::Request(msg)) => {
            assert_eq!(msg, "Tool call is missing a function name.");
        }
        Err(TemplateError::Template(msg)) => panic!("expected a Request error, got Template({msg:?})"),
        Ok(got) => panic!("expected an error, got Ok({got:?})"),
    }
}

#[test]
fn other_invalid_operations_are_template_errors() {
    // Python: `1 + "a"` raises `TypeError: unsupported operand type(s)` and
    // `tojson(indent=1.5)` raises `TypeError: sequence item 0: indent must be int or
    // string` — plain template errors, never `TemplateRequestError`.
    for source in [r#"{{ 1 + "a" }}"#, "{{ 1|tojson(indent=1.5) }}"] {
        match render_str(source, &Map::new()) {
            Err(TemplateError::Template(msg)) => println!("{source} -> Template({msg:?})"),
            Err(TemplateError::Request(msg)) => {
                panic!("expected a Template error for {source:?}, got Request({msg:?})");
            }
            Ok(got) => panic!("expected an error for {source:?}, got Ok({got:?})"),
        }
    }
}

#[test]
fn raise_exception_is_a_request_error_everywhere() {
    // Python: a `TemplateRequestError: no` also from inside a macro and a for loop.
    for source in [
        r#"{{ raise_exception("no") }}"#,
        r#"{% macro m() %}{{ raise_exception("no") }}{% endmacro %}{{ m() }}"#,
        r#"{% for x in [1, 2] %}{{ raise_exception("no") }}{% endfor %}"#,
    ] {
        match render_str(source, &Map::new()) {
            Err(TemplateError::Request(msg)) => assert_eq!(msg, "no", "for {source:?}"),
            Err(TemplateError::Template(msg)) => {
                panic!("expected a Request error for {source:?}, got Template({msg:?})");
            }
            Ok(got) => panic!("expected an error for {source:?}, got Ok({got:?})"),
        }
    }
}

#[test]
fn trim_and_lstrip_blocks_match_jinja2() {
    // jinja2 with trim_blocks and lstrip_blocks: a block tag alone on its line
    // swallows that line, the text keeps its own newlines.
    // Python (reference environment): '[\n0\n1\n]'
    let got = render_str("[\n{% for x in [0, 1] %}\n{{ x }}\n{% endfor %}\n]", &Map::new()).unwrap();
    assert_eq!(got, "[\n0\n1\n]");
}
