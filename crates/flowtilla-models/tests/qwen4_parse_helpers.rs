#![allow(clippy::unwrap_used, clippy::expect_used)]
// Tests for `flowtilla_models::parse` (BASALT `serve/frontend.py:842-1200`).
//
// Every expected value comes from running the Python under
// `BASALT/.venv/bin/python -I` with `sys.path.insert(0, BASALT)`; the Python
// call is pasted as the comment above each assertion. Python indexes by code
// point, so every offset expectation was converted with
// `len(text[:i].encode())` (printed as `byte` by the Python runs).
//
// Tag literals are assembled from the crate's tag constants and `GT` here
// for the same reason the Python runs build them from `frontend.py`'s own
// constants: one spelling, no drift. The BASALT tests whose direct
// assertions are ported here: `serve/tests/test_tool_param_decode.py`,
// `serve/tests/test_tool_choice.py`, `serve/tests/test_frontend_validation.py`,
// `serve/tests/test_quoted_call_values.py`.

use flowtilla_models::parse::{
    call_end, decode_param, dquote, forced_call, hold_back, param_end, param_end_info, parse_tool_call, quoted_open,
    tail, text_kinds, tool_choice_of, tool_properties, ToolCall, ToolChoice, CALL_END, CALL_START, FUNC_END,
    FUNC_START, PARAM_END, PARAM_START,
};
use serde_json::{json, Value};
use std::fmt::Write;

const GT: &str = "\u{3e}";
const TAGS: [&str; 6] = [CALL_START, CALL_END, PARAM_START, PARAM_END, FUNC_START, FUNC_END];

/// The `>` written as `chr(62)` in the Python runs.
fn id_gen() -> impl FnMut() -> String {
    let mut k: u32 = 0;
    move || {
        k += 1;
        format!("call_{k}")
    }
}

/// Python `call(name, value)` of test_tool_param_decode.py:25-26.
fn call_body(func: &str, params: &[(&str, &str)]) -> String {
    let mut out = format!("{FUNC_START}{func}{GT}");
    for (p, v) in params {
        let _ = write!(out, "\n{PARAM_START}{p}{GT}\n{v}\n{PARAM_END}");
    }
    out.push('\n');
    out.push_str(FUNC_END);
    out
}

/// Python `arg(self, name, value)` of test_tool_param_decode.py:30-31.
fn arg(tool: &Value, name: &str, value: &str) -> Value {
    let mut id = id_gen();
    let body = call_body("write_note", &[(name, value)]);
    parse_tool_call(&body, Some(tool), &mut id).unwrap().arguments[name].clone()
}

/// The `TOOL` fixture of test_tool_param_decode.py:11-22 (plus typed
/// `amt`/`flag`/`obj` parameters for the typed-value cases).
fn tool_fixture() -> Value {
    json!({"name": "write_note", "parameters": {"type": "object", "properties": {
        "path": {"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]},
        "one": {"oneOf": [{"type": "string"}, {"type": "null"}]},
        "only": {"anyOf": [{"type": "string"}]},
        "listed": {"type": ["string", "null"]},
        "plain": {"type": "string"},
        "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "n": {"type": "integer"},
        "free": {},
        "amt": {"type": "number"},
        "flag": {"type": "boolean"},
        "obj": {"type": "object"},
    }}})
}

#[test]
fn param_end_python_parity() {
    // PE structural final=False -> 14 byte 14
    //    t = "<parameter=x>v" + PARAM_END + "\n" + PARAM_START + "b" + ">" + "z"
    let t = format!("{PARAM_START}xv\n{PARAM_END}\n{PARAM_START}b{GT}z");
    assert_eq!(param_end(&t, false, None), 14);
    // PE structural final=True -> 14 byte 14
    assert_eq!(param_end(&t, true, None), 14);

    // PE split-func final=False -> -2 (the </tool_call> may still be arriving)
    //    t = "<parameter=x>vv\n" + PARAM_END + "\n</fun"
    let t = format!("{PARAM_START}x{GT}vv\n{PARAM_END}\n</fun");
    assert_eq!(param_end(&t, false, None), -2);
    // PE split-func final=True -> 16 byte 16
    assert_eq!(param_end(&t, true, None), 16);

    // PE nonascii final=False -> 19 byte 28; final=True -> 19 byte 28
    //    t = "h\u00e9llo \u00fcn\u00efcode \u2014 \u4e2d\u6587\n" + PARAM_END + "\n" + PARAM_START + "b>z"
    let t = format!("h\u{e9}llo \u{fc}n\u{ef}code \u{2014} \u{4e2d}\u{6587}\n{PARAM_END}\n{PARAM_START}b{GT}z");
    assert_eq!(param_end(&t, false, None), 28);
    assert_eq!(param_end(&t, true, None), 28);

    // PE reopen final=False -> -2; final=True -> 48 byte 48
    //    t = "<parameter=a>one\n" + PARAM_END + "\n<parameter=a>\ntwo\n" + PARAM_END, name="a"
    let t = format!("{PARAM_START}a{GT}one\n{PARAM_END}\n{PARAM_START}a{GT}\ntwo\n{PARAM_END}");
    assert_eq!(param_end(&t, false, Some("a")), -2);
    assert_eq!(param_end(&t, true, Some("a")), 48);

    // PE whole-close-inside final=False -> -2; final=True -> 0 byte 0
    let t = format!("{PARAM_END}\n{FUNC_END}\n{CALL_END}\nrest");
    assert_eq!(param_end(&t, false, None), -2);
    assert_eq!(param_end(&t, true, None), 0);

    // PE plain final=False -> -1; final=True -> -1 (no structural close shape after it)
    let t = format!("{PARAM_START}xv{PARAM_END}more");
    assert_eq!(param_end(&t, false, None), -1);
    assert_eq!(param_end(&t, true, None), -1);

    // PE absent final=False -> -1; final=True -> -1: no PARAM_END in it. The
    //    text is 'x' + PARAM_END[:-2] (the run above fed the same bytes as a
    //    literal; assembled here from the crate constant, one spelling).
    let t = format!("x{}", &PARAM_END[..PARAM_END.len() - 2]);
    assert_eq!(param_end(&t, false, None), -1);
    assert_eq!(param_end(&t, true, None), -1);
}

#[test]
fn param_end_info_python_parity() {
    // PEI whole-close-inside final=False -> [-2, true]
    let t = format!("{PARAM_END}\n{FUNC_END}\n{CALL_END}\nrest");
    assert_eq!(param_end_info(&t, false, None, CALL_END, CALL_START), (-2, true));
    // PEI whole-close-inside final=True -> [0, false]
    assert_eq!(param_end_info(&t, true, None, CALL_END, CALL_START), (0, false));
    // PEI plain final=False -> [-1, false]
    let t = format!("{PARAM_START}xv{PARAM_END}more");
    assert_eq!(param_end_info(&t, false, None, CALL_END, CALL_START), (-1, false));
    // PEI split-func final=False -> [-2, false]
    let t = format!("{PARAM_START}vv\n{PARAM_END}\n</fun");
    assert_eq!(param_end_info(&t, false, None, CALL_END, CALL_START), (-2, false));
    // PEI quoted-open final=False -> [13, false] (the quoted-open window ends
    // before the match, exactly like re.findall(text, 0, at))
    let t = format!("{FUNC_START}a{GT}\n{PARAM_END}\n{PARAM_START}x{GT}v{PARAM_END}");
    assert_eq!(param_end_info(&t, false, None, CALL_END, CALL_START), (13, false));
}

#[test]
fn call_end_python_parity() {
    let body = format!("{FUNC_START}w{GT}\n{PARAM_START}x{GT}\n1\n{PARAM_END}\n{FUNC_END}\n{CALL_END}");
    // CE full-then-next final=False -> 54 byte 54; final=True -> 54 byte 54
    let t = format!("{body}x{CALL_START}");
    assert_eq!(call_end(&t, false), 54);
    assert_eq!(call_end(&t, true), 54);
    // CE full-tail final=False -> -1 (cannot tell yet); final=True -> 54
    let t = format!("{body}tail");
    assert_eq!(call_end(&t, false), -1);
    assert_eq!(call_end(&t, true), 54);
    // CE split-close final=False -> -1; final=True -> -1 (the close is split)
    let t = format!("{FUNC_START}w{GT}\n{PARAM_START}x{GT}\n1\n{PARAM_END}\n{FUNC_END}\n</tool_ca");
    assert_eq!(call_end(&t, false), -1);
    assert_eq!(call_end(&t, true), -1);
    // CE nonascii-fixed final=False -> 57 byte 63; final=True -> 57 byte 63
    let t = format!(
        "{FUNC_START}w{GT}\n{PARAM_START}txt{GT}\n\u{e9}\u{4e2d}\u{1f389}\n{PARAM_END}\n{FUNC_END}{CALL_END}{CALL_START}"
    );
    assert_eq!(call_end(&t, false), 63);
    assert_eq!(call_end(&t, true), 63);
    // CE nonascii-plain final=False -> -1; final=True -> 57 byte 63
    let t =
        format!("{FUNC_START}w{GT}\n{PARAM_START}txt{GT}\n\u{e9}\u{4e2d}\u{1f389}\n{PARAM_END}\n{FUNC_END}{CALL_END}");
    assert_eq!(call_end(&t, false), -1);
    assert_eq!(call_end(&t, true), 63);
    // CE plain-body (not the call format): the first CALL_END. 11 byte 11 both finals
    let t = format!("plain words{CALL_END}tail");
    assert_eq!(call_end(&t, false), 11);
    assert_eq!(call_end(&t, true), 11);
    // CE no-gt final=True -> -1
    assert_eq!(call_end(&format!("{FUNC_START}w"), true), -1);
    // CE prefix final=False -> -1; final=True -> -1
    assert_eq!(call_end("<functi\n", false), -1);
    assert_eq!(call_end("<functi\n", true), -1);
}

#[test]
fn parse_tool_call_typed_parameters() {
    let tool = tool_fixture();
    // PATH "notes/x.txt" -> "notes/x.txt"; PATH "123" -> "123" (a string that
    // looks like JSON stays text); PATH "true" -> "true"; PATH '["a"]' -> '["a"]'
    assert_eq!(arg(&tool, "path", "notes/x.txt"), json!("notes/x.txt"));
    assert_eq!(arg(&tool, "path", "123"), json!("123"));
    assert_eq!(arg(&tool, "path", "true"), json!("true"));
    assert_eq!(arg(&tool, "path", "[\"a\"]"), json!("[\"a\"]"));
    // PATH "null" -> null (null where null is a type)
    assert_eq!(arg(&tool, "path", "null"), Value::Null);
    // ONLY "null" -> "null"; PLAIN "null" -> "null" (no null type)
    assert_eq!(arg(&tool, "only", "null"), json!("null"));
    assert_eq!(arg(&tool, "plain", "null"), json!("null"));
    // ONE "null" -> null; LISTED "null" -> null
    assert_eq!(arg(&tool, "one", "null"), Value::Null);
    assert_eq!(arg(&tool, "listed", "null"), Value::Null);
    // MIXED-5 -> "5" (v0.10.0 bare-type union names string: raw text)
    assert_eq!(arg(&tool, "mixed", "5"), json!("5"));
    // COUNT-7 -> 7 (int); COUNT-null -> null; N-5 -> 5
    assert_eq!(arg(&tool, "count", "7"), json!(7));
    assert_eq!(arg(&tool, "count", "null"), Value::Null);
    assert_eq!(arg(&tool, "n", "5"), json!(5));
    // AMT-1.5 -> 1.5 (number)
    assert_eq!(arg(&tool, "amt", "1.5"), json!(1.5));
    // FLAG-true -> true (bool)
    assert_eq!(arg(&tool, "flag", "true"), json!(true));
    // OBJ {"a": [1, 2]} -> the object
    assert_eq!(arg(&tool, "obj", "{\"a\": [1, 2]}"), json!({"a": [1, 2]}));
    // FREE-JSON "[1, 2]" -> [1, 2]; FREE-TEXT "plain text" -> "plain text"
    assert_eq!(arg(&tool, "free", "[1, 2]"), json!([1, 2]));
    assert_eq!(arg(&tool, "free", "plain text"), json!("plain text"));
    // ZZZ-unknown -> 9; ZZZ-unknown-text -> "abc" (no schema: JSON-decode when it parses)
    assert_eq!(arg(&tool, "zzz", "9"), json!(9));
    assert_eq!(arg(&tool, "zzz", "abc"), json!("abc"));
}

#[test]
fn parse_tool_call_two_parameters() {
    // test_tool_param_decode.py:55-58 (test_two_parameters):
    //   parse_tool_call(body, TOOL).arguments == {"path": "notes/x.txt", "one": "42"}
    let tool = tool_fixture();
    let body = call_body("write_note", &[("path", "notes/x.txt"), ("one", "42")]);
    let mut id = id_gen();
    let call = parse_tool_call(&body, Some(&tool), &mut id).unwrap();
    assert_eq!(call.name, "write_note");
    assert_eq!(call.arguments, json!({"path": "notes/x.txt", "one": "42"}));
    assert!(call.id.starts_with("call_"));
}

#[test]
fn parse_tool_call_without_schema() {
    // NOSCHEMA-7 -> {"n": 7}; NOSCHEMA-7x -> {"n": "7x"};
    // NOSCHEMA-obj -> {"n": {"a": [1, 2]}}
    let body = call_body("write_note", &[("n", "7")]);
    let mut id = id_gen();
    assert_eq!(
        parse_tool_call(&body, None, &mut id).unwrap().arguments,
        json!({"n": 7})
    );
    let body = call_body("write_note", &[("n", "7x")]);
    let mut id = id_gen();
    assert_eq!(
        parse_tool_call(&body, None, &mut id).unwrap().arguments,
        json!({"n": "7x"})
    );
    let body = call_body("write_note", &[("n", "{\"a\": [1, 2]}")]);
    let mut id = id_gen();
    assert_eq!(
        parse_tool_call(&body, None, &mut id).unwrap().arguments,
        json!({"n": {"a": [1, 2]}})
    );
}

/// The `UNION` fixture of test_tool_param_decode.py:95-103 (properties sent
/// as a oneOf union, with a `$ref`).
fn union_fixture() -> Value {
    json!({"name": "automation", "parameters": {"type": "object", "properties": {},
    "oneOf": [{"$ref": "#/$defs/view"}, {"$ref": "#/$defs/write"}],
    "$defs": {
        "id": {"type": "string"},
        "view": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["view"]},
                                                 "id": {"$ref": "#/$defs/id"}}},
        "write": {"oneOf": [{"$ref": "#/$defs/create"}]},
        "create": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["create"]},
                                                   "name": {"type": "string"}, "every": {"type": "integer"}}},
    }}})
}

#[test]
fn parse_tool_call_union_and_ref() {
    // test_tool_param_decode.py:107-110 (test_each_variant_types_its_parameters):
    //   parse_tool_call(body, UNION).arguments == {"mode": "create", "name": "123", "every": 8}
    let union = union_fixture();
    let body = call_body("automation", &[("mode", "create"), ("name", "123"), ("every", "8")]);
    let mut id = id_gen();
    assert_eq!(
        parse_tool_call(&body, Some(&union), &mut id).unwrap().arguments,
        json!({"mode": "create", "name": "123", "every": 8})
    );
    // test_tool_param_decode.py:111-113: the $ref-typed `id` stays text.
    //   parse_tool_call(body, UNION).arguments == {"mode": "view", "id": "42"}
    let body = call_body("automation", &[("mode", "view"), ("id", "42")]);
    let mut id = id_gen();
    assert_eq!(
        parse_tool_call(&body, Some(&union), &mut id).unwrap().arguments,
        json!({"mode": "view", "id": "42"})
    );
    // UNION-create / UNION-view confirmed by the Python run; the merged
    // properties give `every` the integer type of the variant that declares
    // it (UNION-create decodes every as the number 8 above).
    assert_eq!(
        tool_properties(&union).get("every").cloned().unwrap_or(Value::Null),
        json!({"type": "integer"})
    );
}

#[test]
fn parse_tool_call_repeated_nonstring_and_reopen() {
    // test_tool_param_decode.py:128-145 (test_repeated_boolean_and_integer),
    //   the Edit SCHEMA of 131-134; assert of 143-145:
    let edit = json!({"name": "Edit", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string"}, "old_string": {"type": "string"},
        "new_string": {"type": "string"}, "replace_all": {"type": "boolean"},
        "count": {"type": "integer"}}}});
    let body = call_body(
        "Edit",
        &[
            ("file_path", "/tmp/a.v"),
            ("old_string", "x"),
            ("new_string", "y"),
            ("replace_all", "false"),
            ("replace_all", "false"),
            ("count", "3"),
            ("count", "3"),
        ],
    );
    let mut id = id_gen();
    let args = parse_tool_call(&body, Some(&edit), &mut id).unwrap().arguments;
    assert_eq!(
        args,
        json!({"file_path": "/tmp/a.v", "old_string": "x", "new_string": "y",
               "replace_all": false, "count": 3})
    );
    // test_tool_param_decode.py:163-167 (test_string_param_still_keeps_reopened_tag):
    //   args["new_string"] == "a\n</parameter
    let body = call_body("Edit", &[("new_string", "a"), ("new_string", "b")]);
    let mut id = id_gen();
    let args = parse_tool_call(&body, Some(&edit), &mut id).unwrap().arguments;
    assert_eq!(
        args["new_string"],
        json!(format!("a\n{PARAM_END}\n{PARAM_START}new_string{GT}\nb"))
    );
    // EDIT-repeated / EDIT-reopen confirmed by the Python run.
}

#[test]
fn parse_tool_call_all_string_enum() {
    // test_frontend_validation.py:48-55 (test_parse_and_stream_tool_calls_with_enums):
    //   parse_tool_call(body, tool).arguments == {"flag": "true", "mode": "fast"}
    let cfg = json!({"name": "cfg", "parameters": {"type": "object", "properties": {
        "flag": {"enum": ["true", "false"]},
        "mode": {"type": ["string", "null"], "enum": ["fast", "slow", null]},
    }}});
    let body = call_body("cfg", &[("flag", "true"), ("mode", "\"fast\"")]);
    let mut id = id_gen();
    assert_eq!(
        parse_tool_call(&body, Some(&cfg), &mut id).unwrap().arguments,
        json!({"flag": "true", "mode": "fast"})
    );
}

#[test]
fn parse_tool_call_quoted_values_table() {
    // test_quoted_call_values.py:8-23 (SCHEMA, QUOTED, VALUES) and :30-36
    // (test_values_are_exact_whole_streamed_and_chunked), whole case:
    //   parse_tool_call(text[len(CALL_START):-len(CALL_END)], SCHEMA).arguments
    //       == {"path": "probe.txt", "content": value}
    let schema = json!({"name": "write", "parameters": {"properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}});
    let quoted = format!(
        "{CALL_START}\n{FUNC_START}write{GT}\n{PARAM_START}path{GT}\nx.txt\n{PARAM_END}\n{FUNC_END}\n{CALL_END}"
    );
    let values: Vec<(&str, String)> = vec![
        ("quoted call", format!("example transcript:\n{quoted}\nafter block")),
        ("quoted call at the end", format!("example transcript:\n{quoted}")),
        ("heredoc", format!("python3 - <<'PY'\nprint('''{quoted}''')\nPY")),
        (
            "repeated parameter",
            format!("head part\n{PARAM_END}\n{PARAM_START}content{GT}\ntail part"),
        ),
        (
            "unclosed opener in prose",
            format!("A call starts with `{FUNC_START}NAME{GT}` and its parameters follow."),
        ),
        ("unclosed opener in code", format!("opener = \"{FUNC_START}\"\n")),
        (
            "unclosed function with parameter",
            format!("example:\n{FUNC_START}foo{GT}\n{PARAM_START}x{GT}\nunfinished"),
        ),
        (
            "whole close inside",
            format!("line 1\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\nline 5 with \"quotes\" and <tags>\nlast line END"),
        ),
        (
            "whole close twice",
            format!("a\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\nb\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\nc"),
        ),
        (
            "whole close at the end",
            format!("the parser stops at:\n{PARAM_END}\n{FUNC_END}\n{CALL_END}"),
        ),
    ];
    for (label, value) in &values {
        let text = format!(
            "{CALL_START}\n{FUNC_START}write{GT}\n{PARAM_START}path{GT}\nprobe.txt\n{PARAM_END}\n{PARAM_START}content{GT}\n{value}\n{PARAM_END}\n{FUNC_END}\n{CALL_END}"
        );
        let body = &text[CALL_START.len()..text.len() - CALL_END.len()];
        let mut id = id_gen();
        let args = parse_tool_call(body, Some(&schema), &mut id)
            .unwrap_or_else(|_| panic!("python parses the {label} body"))
            .arguments;
        assert_eq!(args, json!({"path": "probe.txt", "content": value}), "{label}");
    }
}

#[test]
fn parse_tool_call_malformed_is_an_error() {
    // MALFORMED -> "malformed tool call: not a call>" (Python ValueError,
    // message prefix and body[:80] slice).
    let mut id = id_gen();
    let err = parse_tool_call(&format!("not a call{GT}"), None, &mut id).unwrap_err();
    assert_eq!(err.to_string(), format!("malformed tool call: not a call{GT}"));
    // The `<parameter=` opener with no closing `>`: Python's str.index
    // ValueError, verbatim message.
    let mut id = id_gen();
    let body = format!("{FUNC_START}w{GT}\n{PARAM_START}x");
    let err = parse_tool_call(&body, None, &mut id).unwrap_err();
    assert_eq!(err.to_string(), "substring not found");
}

#[test]
fn hold_back_holds_each_tag_prefix() {
    // The Python run asserted hold_back(tag[:n], TAGS) == n for every proper
    // prefix of the six tags (byte == char for these ASCII tags), e.g.
    // HB '</tool_cal' chars 10 bytes 10, HB '<parameter' chars 10 bytes 10,
    // HB '</function' chars 10 bytes 10.
    for tag in TAGS {
        for n in 1..tag.chars().count() {
            let p: String = tag.chars().take(n).collect();
            assert_eq!(hold_back(&p, &TAGS), p.len(), "prefix {p:?}");
        }
    }
    // HB '' chars 0 bytes 0; HB 'hi' 0; HB 'h\u00e9llo' 0
    assert_eq!(hold_back("", &TAGS), 0);
    assert_eq!(hold_back("hi", &TAGS), 0);
    assert_eq!(hold_back("h\u{e9}llo", &TAGS), 0);
    // HB 'abc</tool_call>' chars 0 bytes 0 (a whole tag is no proper prefix)
    assert_eq!(hold_back(&format!("abc{CALL_END}"), &TAGS), 0);
    // HB '\U0001f389</param' chars 7 bytes 7 (the hold-back counts bytes here)
    assert_eq!(hold_back("\u{1f389}</param", &TAGS), 7);
    // HB 'x<parameter' chars 10 bytes 10
    assert_eq!(hold_back("x<parameter", &TAGS), 10);
}

#[test]
fn hold_back_matches_python_edge_table() {
    // test_quoted_call_values.py:134-160
    // (test_hold_back_matches_reference_across_edge_cases): the tag_sets and
    // texts of 142-155 with the Python hold_back values of the run above
    // (chars == bytes: all ASCII).
    let textset: [&str; 16] = [
        "",
        "hello world",
        "<",
        "</",
        "</t",
        "</think",
        "</think>",
        "abc\n",
        "abc\n\n",
        "abc\n\n<tool_cal",
        "abc\n\n\u{3c}tool_call\u{3e}",
        "zzabab",
        "zzaba",
        "zzb",
        "zz</param",
        "zz</func",
    ];
    let table: Vec<(Vec<&str>, [usize; 16])> = vec![
        (vec![], [0; 16]),
        (vec!["", "x"], [0; 16]),
        (vec!["</think>"], [0, 0, 1, 2, 3, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        (vec![CALL_START], [0, 0, 1, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0]),
        (
            vec!["</think>", "\n\n<tool_call>", CALL_START],
            [0, 0, 1, 2, 3, 7, 0, 1, 2, 11, 0, 0, 0, 0, 0, 0],
        ),
        (
            vec!["ababa", "baba", "abc"],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 3, 1, 0, 0],
        ),
        (
            vec![PARAM_END, FUNC_END],
            [0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 6],
        ),
    ];
    for (tags, wants) in &table {
        for (text, want) in textset.iter().zip(wants) {
            assert_eq!(hold_back(text, tags), *want, "tags {tags:?} text {text:?}");
        }
    }
}

#[test]
fn tool_choice_of_python_parity() {
    // The `cases` list of test_tool_choice.py:66-75 (test_shapes_of_every_api),
    // results from the TCO lines of the run above:
    assert_eq!(tool_choice_of(&Value::Null).unwrap(), ToolChoice::Auto);
    assert_eq!(tool_choice_of(&json!("auto")).unwrap(), ToolChoice::Auto);
    assert_eq!(tool_choice_of(&json!("none")).unwrap(), ToolChoice::Off);
    assert_eq!(tool_choice_of(&json!("required")).unwrap(), ToolChoice::Required);
    assert_eq!(tool_choice_of(&json!({"type": "any"})).unwrap(), ToolChoice::Required);
    assert_eq!(tool_choice_of(&json!({"type": "auto"})).unwrap(), ToolChoice::Auto);
    assert_eq!(tool_choice_of(&json!({"type": "none"})).unwrap(), ToolChoice::Off);
    assert_eq!(
        tool_choice_of(&json!({"type": "function", "function": {"name": "a"}})).unwrap(),
        ToolChoice::Named("a".to_string())
    );
    assert_eq!(
        tool_choice_of(&json!({"type": "function", "name": "a"})).unwrap(),
        ToolChoice::Named("a".to_string())
    );
    assert_eq!(
        tool_choice_of(&json!({"type": "function", "namespace": "ns", "name": "a"})).unwrap(),
        ToolChoice::Named("ns.a".to_string())
    );
    assert_eq!(
        tool_choice_of(&json!({"type": "tool", "name": "a"})).unwrap(),
        ToolChoice::Named("a".to_string())
    );
    // test_tool_choice.py:77-80 (test_bad_shapes_are_errors), every value
    // raises a ValueError naming tool_choice:
    for bad in [
        json!("sometimes"),
        json!(3),
        json!([]),
        json!({"type": "banana"}),
        json!({"type": "function"}),
        json!({"type": "tool", "name": ""}),
    ] {
        let err = tool_choice_of(&bad).unwrap_err();
        assert!(err.to_string().contains("tool_choice"), "{bad} : {err}");
    }
    // TCO-bad {"type": "function"} -> "tool_choice: a named choice needs the tool's name"
    assert_eq!(
        tool_choice_of(&json!({"type": "function"})).unwrap_err().to_string(),
        "tool_choice: a named choice needs the tool's name"
    );
}

#[test]
fn forced_call_python_parity() {
    // test_tool_choice.py:82-92 (test_forcing), tools = [{"name": "a"}, {"name": "b"}]:
    let tools = json!([{"name": "a"}, {"name": "b"}]);
    // :84 forced_call("auto", tools) == (tools, None)
    assert_eq!(
        forced_call(&json!("auto"), &tools, None).unwrap(),
        (Some(tools.clone()), None)
    );
    // :85 forced_call("none", tools) == (None, None)
    assert_eq!(forced_call(&json!("none"), &tools, None).unwrap(), (None, None));
    // :86 forced_call("required", tools) == (tools, "<tool_call>\n")
    assert_eq!(
        forced_call(&json!("required"), &tools, None).unwrap(),
        (Some(tools.clone()), Some(format!("{CALL_START}\n")))
    );
    // :87 forced_call("required", tools[:1]) == (tools[:1], "<tool_call>\n<function=a>\n")
    let one = json!([{"name": "a"}]);
    assert_eq!(
        forced_call(&json!("required"), &one, None).unwrap(),
        (Some(one.clone()), Some(format!("{CALL_START}\n<function=a>\n")))
    );
    // :88 forced_call({"type": "tool", "name": "b"}, tools) == (tools, "<tool_call>\n<function=b>\n")
    assert_eq!(
        forced_call(&json!({"type": "tool", "name": "b"}), &tools, None).unwrap(),
        (Some(tools.clone()), Some(format!("{CALL_START}\n<function=b>\n")))
    );
    // :89-91 (required, None) and ({"type": "tool", "name": "c"}, tools) raise ValueError
    assert!(forced_call(&json!("required"), &Value::Null, None).is_err());
    assert!(forced_call(&json!({"type": "tool", "name": "c"}), &tools, None).is_err());
    // :92 forced_call("none", None) == (None, None)
    assert_eq!(forced_call(&json!("none"), &Value::Null, None).unwrap(), (None, None));
    // The opening callable takes the forced call's text:
    let opening = |name: &str| -> String { format!("{CALL_START}{name}") };
    assert_eq!(
        forced_call(&json!({"type": "tool", "name": "b"}), &tools, Some(&opening)).unwrap(),
        (Some(tools.clone()), Some(format!("{CALL_START}b")))
    );
}

#[test]
fn text_kinds_python_parity() {
    // The TK lines of the Python run; includes the _text_kinds assertions of
    // test_frontend_validation.py:28 (all-string enum -> (True, False)),
    // :34 (nullable enum -> (False, False)), :39 (mixed enum -> (False, False)),
    // :45-46 ({"type": "string", "enum": []} -> (True, False); {"enum": []} -> (False, False)).
    assert_eq!(
        text_kinds(&json!({"enum": ["true", "false", "123", "null"]})),
        (true, false)
    );
    assert_eq!(
        text_kinds(&json!({"type": ["string", "null"], "enum": ["fast", "slow", null]})),
        (false, false)
    );
    assert_eq!(text_kinds(&json!({"enum": ["fast", 1, true]})), (false, false));
    assert_eq!(text_kinds(&json!({"type": "string", "enum": []})), (true, false));
    assert_eq!(text_kinds(&json!({"enum": []})), (false, false));
    // every (text, null) combination: (True, True), (True, False), (False, True), (False, False)
    assert_eq!(
        text_kinds(&json!({"anyOf": [{"type": "string", "minLength": 1, "maxLength": 1000}, {"type": "null"}]})),
        (true, true)
    );
    assert_eq!(
        text_kinds(&json!({"oneOf": [{"type": "string"}, {"type": "null"}]})),
        (true, true)
    );
    assert_eq!(text_kinds(&json!({"type": ["string", "null"]})), (true, true));
    assert_eq!(text_kinds(&json!({"anyOf": [{"type": "string"}]})), (true, false));
    assert_eq!(text_kinds(&json!({"type": "string"})), (true, false));
    assert_eq!(text_kinds(&json!({"allOf": [{"type": "string"}]})), (true, false));
    assert_eq!(text_kinds(&json!({"type": "null"})), (false, true));
    // v0.10.0 bare-type union naming string is raw text.
    assert_eq!(
        text_kinds(&json!({"anyOf": [{"type": "string"}, {"type": "integer"}]})),
        (true, false)
    );
    assert_eq!(
        text_kinds(&json!({"anyOf": [{"type": "integer"}, {"type": "null"}]})),
        (false, false)
    );
    assert_eq!(text_kinds(&json!({"type": "integer"})), (false, false));
    assert_eq!(
        text_kinds(&json!({"allOf": [{"type": "string"}, {"type": "null"}]})),
        (false, false)
    );
    assert_eq!(text_kinds(&json!({})), (false, false));
    assert_eq!(text_kinds(&json!({"type": "boolean"})), (false, false));
    assert_eq!(text_kinds(&json!("string")), (false, false));
}

#[test]
fn decode_param_covers_every_text_kinds_combination() {
    // The DP lines of the Python run; includes test_frontend_validation.py:30-31
    // (all-string enum keeps raw text), :35-36 ('"fast"' -> "fast",
    // "null" -> null), :40-42 (mixed enum: '"fast"' -> "fast", "1" -> 1,
    // "true" -> true) and test_tool_param_decode.py:35-53 through the same
    // schemas.
    let all_str_enum = json!({"enum": ["true", "false", "123", "null"]});
    assert_eq!(decode_param("null", &all_str_enum), json!("null"));
    assert_eq!(decode_param("123", &all_str_enum), json!("123"));
    let nullable_enum = json!({"type": ["string", "null"], "enum": ["fast", "slow", null]});
    assert_eq!(decode_param("\"fast\"", &nullable_enum), json!("fast"));
    assert_eq!(decode_param("null", &nullable_enum), Value::Null);
    let mixed_enum = json!({"enum": ["fast", 1, true]});
    assert_eq!(decode_param("\"fast\"", &mixed_enum), json!("fast"));
    assert_eq!(decode_param("1", &mixed_enum), json!(1));
    assert_eq!(decode_param("true", &mixed_enum), json!(true));
    // (True, True): null is None, other text stays text.
    let nullable = json!({"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]});
    assert_eq!(decode_param("null", &nullable), Value::Null);
    assert_eq!(decode_param("123", &nullable), json!("123"));
    // (True, False): "null" stays text.
    let plain = json!({"type": "string"});
    assert_eq!(decode_param("null", &plain), json!("null"));
    // (False, False): JSON-decode when it parses, text when it does not.
    let integer = json!({"type": "integer"});
    assert_eq!(decode_param("7", &integer), json!(7));
    assert_eq!(decode_param("abc", &integer), json!("abc"));
    // (False, False) union with null: null decodes through JSON.
    let count = json!({"anyOf": [{"type": "integer"}, {"type": "null"}]});
    assert_eq!(decode_param("null", &count), Value::Null);
    assert_eq!(decode_param("3", &count), json!(3));
    // (False, True): only "null".
    let only_null = json!({"type": "null"});
    assert_eq!(decode_param("null", &only_null), Value::Null);
    // (True, False) through allOf: text stays text.
    assert_eq!(decode_param("5", &json!({"allOf": [{"type": "string"}]})), json!("5"));
    // no schema: JSON-decode when it parses.
    assert_eq!(decode_param("5", &json!({})), json!(5));
}

#[test]
fn tail_python_parity() {
    // TL 'abcdefgh' '</function>' -> 'gh'  (Python's negative slice start:
    //    8 - 11 + 1 = -2 keeps the last 2)
    assert_eq!(tail("abcdefgh", FUNC_END), "gh");
    // TL 'abc' '</tool_call>' -> 'abc'  (the tag is more than twice as long)
    assert_eq!(tail("abc", CALL_END), "abc");
    // TL 'a' + '</parameter' (PARAM_END minus 'r>') -> the same text, whole
    //    (exactly keep: 11 chars vs the 12-char tag)
    let t = format!("a{}", &PARAM_END[..PARAM_END.len() - 2]);
    assert_eq!(tail(&t, PARAM_END), t);
    // TL 'xé中</param' -> 'm'  (10 code points, keep 11: the last 2*10-11)
    assert_eq!(tail("x\u{e9}\u{4e2d}</param", PARAM_END), "m");
    // TL 'prefixé中</param' -> 'ixé中</param'
    assert_eq!(
        tail("prefix\u{e9}\u{4e2d}</param", PARAM_END),
        "ix\u{e9}\u{4e2d}</param"
    );
    // TL 'anything' 'x' -> ''
    assert_eq!(tail("anything", "x"), "");
}

#[test]
fn types_and_regexes_match_python() {
    // ToolCall equality keeps id out (Python dataclass tests compare calls
    // by name and arguments).
    let a = ToolCall {
        name: "n".to_string(),
        arguments: json!({"k": 1}),
        id: "call_x".to_string(),
    };
    let b = ToolCall {
        id: "call_y".to_string(),
        ..a.clone()
    };
    assert_eq!(a, b);
    // QO '<function=a>\n<parameter=x>' findall 1; '<function=a></function>' 1;
    // '<function=a>text' 0; '<function=a>b<parameter=x>' 0
    let qo = quoted_open();
    assert!(qo.is_match(&format!("{FUNC_START}a{GT}\n{PARAM_START}x{GT}")).unwrap());
    assert!(qo.is_match(&format!("{FUNC_START}a{GT}{FUNC_END}")).unwrap());
    assert!(!qo.is_match(&format!("{FUNC_START}a{GT}text")).unwrap());
    assert!(!qo.is_match(&format!("{FUNC_START}a{GT}b{PARAM_START}x{GT}")).unwrap());
    // DQ '"' -> [0, 1]; backslash-quote -> None; two-backslash-quote -> [0, 3];
    // 'a\"b"' -> [4, 5]
    let dq = dquote();
    assert_eq!(dq.find("\"").unwrap().map(|m| (m.start(), m.end())), Some((0, 1)));
    assert!(dq.find("\\\"").unwrap().is_none());
    assert_eq!(dq.find("\\\\\"").unwrap().map(|m| (m.start(), m.end())), Some((0, 3)));
    assert_eq!(dq.find("a\\\"b\"").unwrap().map(|m| (m.start(), m.end())), Some((4, 5)));
}
