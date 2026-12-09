#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Mutation-hardening tests for `flowtilla-models` (task mut-m3): every test
//! pins an observable behaviour of the code changed since `phase1-close` that
//! a surviving mutant of that diff changes — an error message, a rendered
//! value, an order, a refusal. The mutants themselves are listed in
//! `logs/mutants-a/lists/m3-models.txt`; the ones proven equivalent are in
//! `logs/mutants-a/equiv-m3.md`.

use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::jinja::{ChatTemplate, TemplateError};
use flowtilla_models::parse::{EventKind, ParserState};
use flowtilla_models::qwen4_dialect::{
    tag_of, Qwen4Parser, THINK_CLOSE_MARK, THINK_OPEN_MARK, TOOL_CALL_CLOSE_MARK, TOOL_CALL_OPEN_MARK,
};
use flowtilla_models::qwen4_encoding::{self, EncodeOptions};
use serde_json::{json, Map, Value};

// ------------------------------------------------------------- byte_tok.rs

#[test]
fn the_byte_tok_errors_say_what_is_wrong() {
    let tk = ByteTokenizer::new();
    // A cut past the end: the message names the offset (the Python slices by
    // code point and cannot be misused this way, so the port refuses).
    let err = tk.encode("hi", true, &[], &[3]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "offset 3 is past the end of the text or not on a char boundary"
    );
    // An id at or above the special range: the message names the id.
    let err = tk.decode(&[263]).unwrap_err();
    assert_eq!(err.to_string(), "id 263 is outside the special range");
}

// ---------------------------------------------------------------- jinja.rs

fn render_str(source: &str, kwargs: &Map<String, Value>) -> Result<String, TemplateError> {
    ChatTemplate::new(source)
        .unwrap()
        .render(&json!([]), None, false, kwargs)
}

fn kwargs(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

#[test]
fn a_map_knows_its_length() {
    // Python: `len(d)`. minijinja's `length` reads an object's length through
    // its enumerator length, so a map that lies about it lies here.
    let empty = kwargs(&[("d", json!({}))]);
    assert_eq!(render_str("{{ d|length }}", &empty).unwrap(), "0");
    let one = kwargs(&[("d", json!({"a": 1}))]);
    assert_eq!(render_str("{{ d|length }}", &one).unwrap(), "1");
}

#[test]
fn a_seq_indexes_like_python() {
    // Python: `l[1]` is the element at index 1; `None`/undefined would print
    // empty under the Lenient undefined behaviour.
    let kw = kwargs(&[("l", json!(["a", "b"]))]);
    assert_eq!(render_str("{{ l[1] }}", &kw).unwrap(), "b");
}

#[test]
fn tojson_takes_the_separators_argument() {
    // Python: `json.dumps(d, separators=(",", ":"))` -> `{"a":1}`.
    let kw = kwargs(&[("d", json!({"a": 1}))]);
    let got = render_str(r#"{{ d|tojson(separators=[",", ":"]) }}"#, &kw).unwrap();
    assert_eq!(got, r#"{"a":1}"#);
}

#[test]
fn tojson_refuses_undefined_inside_a_map() {
    // Python: `json.dumps({"a": Undefined})` raises
    // `TypeError: Object of type Undefined is not JSON serializable` — the
    // refusal recurses into map values, never a `TemplateRequestError`.
    match render_str(r#"{{ {"a": x}|tojson }}"#, &Map::new()) {
        Err(TemplateError::Template(msg)) => {
            assert!(msg.contains("not JSON serializable"), "{msg:?}");
        }
        Err(TemplateError::Request(msg)) => {
            panic!("expected a Template error, got Request({msg:?})");
        }
        Ok(got) => panic!("expected an error, got Ok({got:?})"),
    }
}

#[test]
fn tojson_indent_is_python_indent() {
    // Python: `json.dumps([[1], {"a": 2}], indent=2)`.
    let kw = kwargs(&[("l", json!([[1], {"a": 2}]))]);
    let got = render_str("{{ l|tojson(indent=2) }}", &kw).unwrap();
    assert_eq!(got, "[\n  [\n    1\n  ],\n  {\n    \"a\": 2\n  }\n]");
    // A map whose value is a container: the value's nesting depth is what
    // the map branch passes down, so its indent proves the level.
    let d = kwargs(&[("d", json!({"a": [1]}))]);
    let got = render_str("{{ d|tojson(indent=2) }}", &d).unwrap();
    assert_eq!(got, "{\n  \"a\": [\n    1\n  ]\n}");
}

#[test]
fn tojson_indent_of_a_small_container() {
    // Python: `json.dumps([], indent=2)` is `[]` (an empty container gets no
    // closing newline) and `json.dumps([1], indent=2)` is `[\n  1\n]`.
    let empty = kwargs(&[("l", json!([]))]);
    assert_eq!(render_str("{{ l|tojson(indent=2) }}", &empty).unwrap(), "[]");
    let one = kwargs(&[("l", json!([1]))]);
    assert_eq!(render_str("{{ l|tojson(indent=2) }}", &one).unwrap(), "[\n  1\n]");
}

#[test]
fn tojson_writes_the_non_finite_floats() {
    // Python: `json.dumps(float("inf"))` is `Infinity`, `-inf` is
    // `-Infinity`; `1e999` overflows to an infinity exactly like Python.
    assert_eq!(render_str("{{ 1e999|tojson }}", &Map::new()).unwrap(), "Infinity");
    assert_eq!(
        render_str("{{ (0 - 1e999)|tojson }}", &Map::new()).unwrap(),
        "-Infinity"
    );
}

#[test]
fn tojson_escapes_control_characters_like_python() {
    // Python: `json.dumps("a\x01b")` -> `"a\u0001b"` (lowercase hex); a raw
    // control character in the output would not be JSON.
    let kw = kwargs(&[("s", json!("a\u{1}b"))]);
    let got = render_str("{{ s|tojson }}", &kw).unwrap();
    assert_eq!(got, "\"a\\u0001b\"");
}

#[test]
fn tojson_ensure_ascii_escapes_above_the_tilde() {
    // Python: `json.dumps("~a\u00e9", ensure_ascii=True)` -> `"~a\u00e9"`:
    // `~` (0x7e) stays raw, everything above it becomes `\uXXXX`.
    let kw = kwargs(&[("s", json!("~a\u{e9}"))]);
    let got = render_str("{{ s|tojson(true) }}", &kw).unwrap();
    assert_eq!(got, "\"~a\\u00e9\"");
}

// --------------------------------------------------------- qwen4_dialect.rs

#[test]
fn tag_of_reads_the_marks_back() {
    // Python `TAG_OF` (qwen4.py:20): a mark's tag, `None` for any other
    // character.
    assert_eq!(tag_of(THINK_OPEN_MARK), Some("<think>"));
    assert_eq!(tag_of(THINK_CLOSE_MARK), Some("</think>"));
    assert_eq!(tag_of(TOOL_CALL_OPEN_MARK), Some("<tool_call>"));
    assert_eq!(tag_of(TOOL_CALL_CLOSE_MARK), Some("</tool_call>"));
    assert_eq!(tag_of('x'), None);
}

#[test]
fn finish_flushes_what_is_held() {
    // Python `finish` (frontend.py:1953-1982): the end of generation flushes
    // what is held — an unterminated call becomes content (its open tag back
    // as text through `_event_text`); held text must not vanish.
    let mut parser = Qwen4Parser::new(false, None, false);
    let open = format!("{TOOL_CALL_OPEN_MARK}\n<function=bash>\n");
    assert!(parser.feed(&open, false).is_empty(), "an open call is held");
    let events = parser.finish();
    assert_eq!(events.len(), 1, "finish flushes the held call");
    assert_eq!(events[0].kind, EventKind::Content);
    assert_eq!(events[0].text, "<tool_call>\n<function=bash>\n");
}

#[test]
fn set_buf_replaces_the_buffer() {
    // Python's `buf` setter (frontend.py:1529-1544): the new text replaces the
    // held text, and `finish` reads what the buffer holds now. A fresh parser
    // holds nothing, so the buffer has to be filled by a `feed` first: with
    // `thinking` on, a `<tool_call>` whose `<function=` name has not arrived
    // is held (frontend.py:1830-1852), and that held text is what the setter
    // has to throw away.
    let mut parser = Qwen4Parser::new(true, None, false);
    assert!(
        parser
            .feed(&format!("{TOOL_CALL_OPEN_MARK}<function"), false)
            .is_empty(),
        "the parser holds the partial name"
    );
    assert_eq!(parser.state(), ParserState::Reasoning);
    assert_ne!(parser.buf(), "", "the feed left text in the buffer");
    parser.set_buf("held".to_string());
    assert_eq!(parser.buf(), "held", "the setter replaces the text the parser held");
    let events = parser.finish();
    assert_eq!(events.len(), 1, "the buffer's text is what finish flushes");
    assert_eq!(events[0].kind, EventKind::Reasoning);
    assert_eq!(events[0].text, "held");

    // Inside a tool call the setter re-derives its scans from the new buffer
    // (frontend.py:1533-1543): the buffer now carries the close tag, so the
    // next feed closes the call from it. An empty delta is the point — nothing
    // in the delta can produce an event here, only the re-scan can.
    let mut parser = Qwen4Parser::new(false, None, false);
    assert!(
        parser
            .feed(&format!("{TOOL_CALL_OPEN_MARK}\n<function=bash>"), false)
            .is_empty(),
        "the open call holds its body"
    );
    assert_eq!(parser.state(), ParserState::Call);
    parser.set_buf(format!("\n<function=bash>{TOOL_CALL_CLOSE_MARK}"));
    let events = parser.feed("", false);
    assert_eq!(events.len(), 1, "the re-scan finds the close tag the setter stored");
    assert_eq!(events[0].kind, EventKind::ToolCall);
    assert_eq!(events[0].call.as_ref().map(|c| c.name.as_str()), Some("bash"));
}

// ------------------------------------------------------- qwen4_encoding.rs

fn opts() -> EncodeOptions {
    EncodeOptions::default()
}

fn prompt(messages: &Value, tools: Option<&Value>, opts: &EncodeOptions) -> String {
    qwen4_encoding::render_spans(messages, tools, opts).unwrap().prompt
}

#[test]
fn a_non_list_messages_refusal_names_the_python_type() {
    // Python: `for m in msgs` on a str raises
    // `TypeError: 'str' object is not iterable`, and `Display` prints the
    // exception's message.
    let err = qwen4_encoding::encode(&json!("x"), None, &opts()).unwrap_err();
    assert_eq!(err.to_string(), "'str' object is not iterable");
}

#[test]
fn a_negative_int_is_an_int_in_the_refusal() {
    // Python: `type(-3).__name__` is `int`; the message of the tool-argument
    // refusal names it.
    let msgs = json!([{"role": "assistant", "content": "a", "tool_calls": [-3]}]);
    let err = qwen4_encoding::encode(&msgs, None, &opts()).unwrap_err();
    assert_eq!(err.to_string(), "argument of type 'int' is not iterable");
}

#[test]
fn falsy_tool_calls_are_no_calls() {
    // Python 304: `tool_calls = m.get("tool_calls") or []` — a falsy value
    // (JSON null included) becomes `[]`, never a refusal: the prompt is the
    // very one the same messages render with no tool calls at all.
    let without = prompt(&json!([{"role": "assistant", "content": "a"}]), None, &opts());
    for falsy in [Value::Null, json!(0), json!(""), json!([]), json!({}), json!(false)] {
        let msgs = json!([{"role": "assistant", "content": "a", "tool_calls": falsy.clone()}]);
        assert_eq!(prompt(&msgs, None, &opts()), without, "tool_calls={falsy:?}");
    }
    // a real call list renders a different prompt, so that equality is not
    // vacuous
    let real = json!([
        {
            "role": "assistant",
            "content": "a",
            "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]
        }
    ]);
    assert_ne!(prompt(&real, None, &opts()), without);
}

#[test]
fn a_truthy_string_tool_calls_is_a_refusal() {
    // Python 304: a truthy str iterates as its characters, and every element
    // fails `tc_fields`: `'str' object has no attribute 'get'`.
    let msgs = json!([{"role": "assistant", "content": "a", "tool_calls": "a"}]);
    let err = qwen4_encoding::encode(&msgs, None, &opts()).unwrap_err();
    assert_eq!(err.to_string(), "'str' object has no attribute 'get'");
}

#[test]
fn falsy_text_parts_are_skipped() {
    // Python 601-606: a text part's falsy non-str (`[]`, `{}`) is skipped by
    // the `"".join` guard — no segment, no error. `_dt`'s `if not text` is
    // what skips it, so the prompt is the one the same messages render with
    // those parts gone.
    let empty = prompt(&json!([{"role": "user", "content": []}]), None, &opts());
    let only_falsy = json!([
        {"role": "user", "content": [{"type": "text", "text": []}, {"type": "text", "text": {}}]}
    ]);
    assert_eq!(prompt(&only_falsy, None, &opts()), empty);
    // a truthy part between two falsy ones still renders, and only it does
    let kept = prompt(
        &json!([{"role": "user", "content": [{"type": "text", "text": "real"}]}]),
        None,
        &opts(),
    );
    let mixed = json!([
        {
            "role": "user",
            "content": [
                {"type": "text", "text": []},
                {"type": "text", "text": "real"},
                {"type": "text", "text": {}}
            ]
        }
    ]);
    assert_eq!(prompt(&mixed, None, &opts()), kept);
}

#[test]
fn the_role_refusal_spells_out_the_value_and_the_roles() {
    // Python 163-165: `{role!r}` of the value and `str(tuple)` of the
    // supported-role list, both in the message.
    let msgs = json!([{"role": "bogus", "content": "x"}]);
    let err = qwen4_encoding::encode(&msgs, None, &opts()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "unsupported message role: 'bogus', expected ('system', 'user', 'assistant', 'tool')"
    );
}

#[test]
fn the_conflict_refusal_spells_out_the_bools() {
    // Python 128-131: `{x=}` of the f-string prints `True`/`False`/`None`, and
    // the message keeps its trailing space.
    let opts = EncodeOptions {
        add_generation_prompt: false,
        enable_thinking: Some(false),
        reasoning_effort: Some("high".to_string()),
        preserve_thinking: Some(true),
    };
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let err = qwen4_encoding::encode(&msgs, None, &opts).unwrap_err();
    assert_eq!(
        err.to_string(),
        "conflict thinking settings: enable_thinking=False reasoning_effort='high' "
    );
}

#[test]
fn the_reasoning_key_is_renamed_to_reasoning_content() {
    // Python 167-170: `reasoning` is renamed to `reasoning_content` when the
    // latter is absent, so the reasoning reaches the think block.
    let msgs = json!([{"role": "assistant", "content": "a", "reasoning": "secret"}]);
    assert!(prompt(&msgs, None, &opts()).contains("secret"));
}

#[test]
fn preserve_thinking_false_clears_only_what_precedes_the_last_user() {
    // Python 173-183: only assistant turns before the last user turn lose
    // their reasoning; an assistant turn after it keeps its own. The turn that
    // is cleared has to be *before* the last user message, or the clearing
    // branch never runs at all.
    let opts_off = EncodeOptions {
        add_generation_prompt: false,
        enable_thinking: None,
        reasoning_effort: None,
        preserve_thinking: Some(false),
    };
    let opts_on = EncodeOptions {
        add_generation_prompt: false,
        enable_thinking: None,
        reasoning_effort: None,
        preserve_thinking: Some(true),
    };
    let msgs = json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a", "reasoning_content": "SECRET_EARLY"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "b", "reasoning_content": "SECRET_LATE"}
    ]);
    let cleared = prompt(&msgs, None, &opts_off);
    // the reasoning of the assistant turn before the last user turn is dropped
    assert!(!cleared.contains("SECRET_EARLY"), "{cleared}");
    // the one after it is not
    assert!(cleared.contains("SECRET_LATE"), "{cleared}");
    // with `preserve_thinking` both are kept
    let kept = prompt(&msgs, None, &opts_on);
    assert!(kept.contains("SECRET_EARLY"), "{kept}");
    assert!(kept.contains("SECRET_LATE"), "{kept}");
    // clearing writes `[]` (Python 183), which renders exactly what that turn
    // renders with the reasoning emptied — not merely "somewhere else"
    let emptied = json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "a", "reasoning_content": []},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "b", "reasoning_content": "SECRET_LATE"}
    ]);
    assert_eq!(cleared, prompt(&emptied, None, &opts_off));
}

#[test]
fn tools_render_with_a_leading_user_turn() {
    // Python 225-233: the tools block hangs off the leading system turn; with
    // a first user turn (or no messages at all) it still renders — the
    // effort-instruction system turn is what the tools attach to.
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    let msgs = json!([{"role": "user", "content": "hi"}]);
    assert!(prompt(&msgs, Some(&tools), &opts()).contains("# Tools"));
    assert!(qwen4_encoding::render_spans(&json!([]), Some(&tools), &opts()).is_ok());
}

#[test]
fn the_list_arm_refusal_of_tc_fields() {
    // Python 465-470: a list tool call without a `"function"` element fails
    // with `'list' object has no attribute 'get'` (the `"function" in` probe
    // only fires for lists that hold that string).
    let msgs = json!([{"role": "assistant", "content": "a", "tool_calls": [[123]]}]);
    let err = qwen4_encoding::encode(&msgs, None, &opts()).unwrap_err();
    assert_eq!(err.to_string(), "'list' object has no attribute 'get'");
}

#[test]
fn a_text_reasoning_part_is_its_text_and_other_parts_are_json() {
    // Python 533-537: a part whose `type` is missing, null or `"text"`
    // contributes its `text`; any other type is stringified as data.
    let msgs = json!([
        {
            "role": "assistant",
            "content": "a",
            "reasoning_content": [{"type": "text", "text": "x"}, {"type": "image"}]
        }
    ]);
    assert!(prompt(&msgs, None, &opts()).contains("x{\"type\": \"image\"}"));
}

#[test]
fn normalize_tools_wraps_and_keeps_the_schemas() {
    // Python 578-585: a `{"type": "function", "function": ...}` schema is kept
    // as it is; anything holding a `"function"` key is wrapped with
    // `type: function`; a bare schema is wrapped whole.
    let tools = json!([
        {"name": "f1"},
        {"type": "function", "function": {"name": "f2"}, "extra": 2},
        {"function": {"name": "f3"}},
        {"type": "user", "function": {"name": "f4"}}
    ]);
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let p = prompt(&msgs, Some(&tools), &opts());
    assert!(p.contains(r#"{"type": "function", "function": {"name": "f1"}}"#));
    assert!(p.contains(r#"{"type": "function", "function": {"name": "f2"}, "extra": 2}"#));
    assert!(p.contains(r#"{"type": "function", "function": {"name": "f3"}}"#));
    assert!(p.contains(r#"{"type": "function", "function": {"name": "f4"}}"#));
}

#[test]
fn falsy_tools_are_no_tools() {
    // Python 575-576: `if not tools: return []` — a falsy tools value (0
    // included) is no tools at all: the prompt is the very one the same
    // messages render with `tools` absent, not merely one that happens to be
    // accepted.
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let without = prompt(&msgs, None, &opts());
    for falsy in [json!(0), json!(""), json!([]), json!({}), json!(false), Value::Null] {
        assert_eq!(prompt(&msgs, Some(&falsy), &opts()), without, "tools={falsy:?}");
    }
    // a truthy tools value renders a different prompt, so that equality is not
    // vacuous
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    assert_ne!(prompt(&msgs, Some(&tools), &opts()), without);
}

#[test]
fn audio_parts_render_the_audio_pad() {
    // Python 607-612: an `audio`/`audio_url` part becomes the audio pad span.
    let msgs = json!([{"role": "user", "content": [{"type": "audio"}]}]);
    assert!(prompt(&msgs, None, &opts()).contains("<|audio_start|><|audio_pad|><|audio_end|>"));
}
