// Mutation-hardening tests for `flowtilla_models::parse` (task mut-m2a), the
// pure building blocks of BASALT's output parser (`serve/frontend.py:842`
// onward). Every expected value below is what the Python at `basalt-live-main`
// `0db0a4faa` produces for the same input; the comment above each assertion
// names the Python expression it comes from.
//
// These are separate from `qwen4_parse_helpers.rs` (the Python-parity tables)
// on purpose: each test here pins one observable the mutation run showed no
// existing test telling apart.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::parse::{
    call_end, closes_again, forced_call, full_close_end, param_end_info, text_kinds, tool_choice_of, tool_properties,
    ToolCall, ToolChoice, ValueError, CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END, PARAM_START,
};
use serde_json::{json, Value};

/// The `>` written as `chr(62)` in the Python runs, so tag literals are
/// assembled from one spelling.
const GT: &str = "\u{3e}";

/// `ToolCall` is Python's `@dataclass ToolCall` (frontend.py:841-845) minus the
/// `id` default: Python's `==` on two dataclasses compares every field, and the
/// port keeps the `id` out of `PartialEq` because the id is a fresh
/// `"call_" + uuid4().hex[:24]` per call. So two calls of one name and one
/// arguments object are equal, and either field differing is not.
#[test]
fn tool_call_eq_reads_name_and_arguments_only() {
    let base = ToolCall {
        name: "write_note".to_owned(),
        arguments: json!({"x": 1}),
        id: "call_1".to_owned(),
    };
    let same = ToolCall {
        name: "write_note".to_owned(),
        arguments: json!({"x": 1}),
        id: "call_2".to_owned(),
    };
    let other_name = ToolCall {
        name: "read_note".to_owned(),
        arguments: json!({"x": 1}),
        id: "call_3".to_owned(),
    };
    let other_args = ToolCall {
        name: "write_note".to_owned(),
        arguments: json!({"x": 2}),
        id: "call_4".to_owned(),
    };
    assert_eq!(base, same, "the id is not part of equality");
    assert_ne!(base, other_name, "a different name is a different call");
    assert_ne!(base, other_args, "different arguments are a different call");
}

/// frontend.py:1000: `name = (fn.get("name") if isinstance(fn, dict) else None)
/// or tool_choice.get("name")`. Python's `or` takes the right side for every
/// falsy left side - `None`, `""`, `[]`, `{}`, `0`, `False` - so the flat
/// `"name"` is the choice whenever the nested one is falsy, and the nested one
/// wins whenever it is truthy.
#[test]
fn tool_choice_named_takes_the_falsy_inner_name_to_the_flat_one() {
    for inner in [json!(null), json!(false), json!(0), json!(""), json!([]), json!({})] {
        let choice = json!({"type": "function", "function": {"name": inner}, "name": "flat"});
        assert_eq!(
            tool_choice_of(&choice),
            Ok(ToolChoice::Named("flat".to_owned())),
            "a falsy inner name {inner} must fall back to the flat one"
        );
    }
    let deep = json!({"type": "function", "function": {"name": "deep"}, "name": "flat"});
    assert_eq!(
        tool_choice_of(&deep),
        Ok(ToolChoice::Named("deep".to_owned())),
        "a truthy inner name wins over the flat one"
    );
}

/// frontend.py:876-883 `_full_close_end`: for the `</parameter}` at `at`, the
/// offset just past the `</function>` and the `close` that follow it (whitespace
/// between), or -1 when the three are not all there. The -1 arm is the one a
/// streaming parser leans on: it means "the close may still be arriving".
#[test]
fn full_close_end_reports_the_offset_past_the_close_or_minus_one() {
    // Python: s = text[at+11:].lstrip(); not s.startswith("</function>") -> -1
    let t = format!("x{PARAM_END}y");
    assert_eq!(full_close_end(&t, 1, CALL_END), -1);
    // Python: s = text[at+11:].lstrip(); s = s[10:].lstrip();
    //         not s.startswith(close) -> -1
    let t = format!("{PARAM_END}{FUNC_END}not the close");
    assert_eq!(full_close_end(&t, 0, CALL_END), -1);
    // Python: len(text) - len(s) + len(close) with s = "</tool_call>tail"
    let t = format!("{PARAM_END}{FUNC_END}{CALL_END}tail");
    assert_eq!(full_close_end(&t, 0, CALL_END), 35);
    // the same with whitespace between the three tags, and a `close` of the
    // caller's own spelling
    let t = format!("{PARAM_END}   {FUNC_END}\n{CALL_END}xy");
    assert_eq!(full_close_end(&t, 0, CALL_END), 39);
    let t = format!("{PARAM_END}{FUNC_END}<done/>xy");
    assert_eq!(full_close_end(&t, 0, "<done/>"), 30);
}

/// frontend.py:885-900 `_closes_again`: the output after a whole
/// `</parameter}</function></tool_call>`. `Some(true)` means the first close was
/// text inside a value (another whole close arrives before any `<tool_call>`
/// opens); `Some(false)` a real end; `None` undecidable so far.
#[test]
fn closes_again_tells_a_repeated_close_from_a_real_end() {
    // Python: the first `<tool_call>` is at 0, so the scan never looks at the
    // `</parameter}` after it - the next call opened first, a real end.
    let rest = format!("{CALL_START}x{PARAM_END}{FUNC_END}{CALL_END}");
    assert_eq!(closes_again(&rest, false, CALL_END, CALL_START), Some(false));
    // Python: no opener at all, and a whole close follows -> the value held tags
    let rest = format!("junk{PARAM_END}{FUNC_END}{CALL_END}");
    assert_eq!(closes_again(&rest, false, CALL_END, CALL_START), Some(true));
    // Python: prose that never closes and no opener -> undecidable
    assert_eq!(closes_again("prose", false, CALL_END, CALL_START), None);
    // Python: `final` turns the undecidable into a real end
    assert_eq!(closes_again("prose", true, CALL_END, CALL_START), Some(false));
    // Python: an opener with no close after it -> a real end
    let rest = format!("x{CALL_START}y");
    assert_eq!(closes_again(&rest, false, CALL_END, CALL_START), Some(false));
}

/// frontend.py:930-937: a candidate `</parameter}` is only a structural close
/// when `len(_QUOTED_OPEN.findall(text, 0, at)) <= text.count("</function>", 0,
/// at)`; otherwise it is remembered as a `fallback` and the scan goes on, and at
/// `final` the fallback is what the call ends at. The right-hand count is the
/// number of `</function>` before `at`, so a body holding two quoted openings
/// and three `</function>` closes is the shape that tells a correct count from
/// one that stops after the first match.
#[test]
fn param_end_info_counts_every_function_close_before_the_candidate() {
    // "<function=a></function>" is one quoted opening and one close; "aaa" plus
    // a bare "</function>" is a second close with no opening; "<function=b>x"
    // plus "</function>" is the third close and the second quoted opening. So
    // at the `</parameter}` below: quoted == 2 and closed == 3, and 2 <= 3 makes
    // this `</parameter}` the structural close at offset 61.
    let quoted = format!("{FUNC_START}a{GT}{FUNC_END}aaa{FUNC_END}{FUNC_START}b{GT}x{FUNC_END}");
    assert_eq!(quoted.len(), 61);
    let t = format!("{quoted}{PARAM_END}\n{PARAM_START}y{GT}v{PARAM_END}");
    assert_eq!(
        param_end_info(&t, false, None, CALL_END, CALL_START),
        (61, false),
        "the candidate is structural: two quoted openings, three closes"
    );
    // the same body with `final`: the scan stops at the same offset and the
    // -2's "waits for a tag" flag stays false
    assert_eq!(param_end_info(&t, true, None, CALL_END, CALL_START), (61, false));
}

/// frontend.py:949-951: `s = text.lstrip(); pos = len(text) - len(s)`, then a
/// body that is not the call format and is a proper prefix of `<function=` is
/// incomplete (-1) rather than "ends at the first `</tool_call>`". A blank body
/// has `len(s) == 0`: the offset is `0 - 0` and the body is the empty prefix.
#[test]
fn call_end_of_a_blank_body_is_incomplete() {
    assert_eq!(call_end("", false), -1);
    assert_eq!(call_end("", true), -1);
    // Python's `str.isspace()` set: the file separators count as whitespace too
    assert_eq!(call_end("  \n\t\u{1c}", false), -1);
    assert_eq!(call_end("  \n\t\u{1c}", true), -1);
}

/// frontend.py:952: `return text.find(CALL_END) if not "<function=".startswith(s)
/// else -1` - a half-written `<function=` tag is still arriving, so the answer is
/// -1 even at `final`, never the offset of a `</tool_call>` further on.
#[test]
fn call_end_of_a_half_written_function_tag_is_incomplete() {
    assert_eq!(call_end("<functi", false), -1);
    assert_eq!(call_end("<functi", true), -1);
    assert_eq!(call_end("<function=", false), -1);
    let indent = "  ";
    let t = format!("{indent}<function=");
    assert_eq!(call_end(&t, true), -1);
}

/// frontend.py:957-959:
/// `rest = text[pos:]; s = rest.lstrip(); pos += len(rest) - len(s)`: the scan skips the indentation before it looks for the close, so
/// a body that is not in the call format ends at the first `</tool_call>` after
/// the indentation, not before it.
#[test]
fn call_end_skips_the_indentation_before_the_body() {
    let indent = " ".repeat(20);
    let t = format!("{FUNC_START}w{GT}{indent}plain{CALL_END}tail");
    assert_eq!(call_end(&t, false), 37);
    assert_eq!(call_end(&t, true), 37);
}

/// frontend.py:961-964: `name=text[pos:gt].split("=", 1)[1].strip()` - the
/// parameter's own name, read after the indentation before its tag, decides
/// whether a `</parameter>` followed by `<parameter=a>` reopens the same
/// parameter (value text) or closes it. Here the first `</parameter>` is
/// value text: only then does the second one see the bare `</function>` in
/// the value and so balance the quoted `<function=g><parameter=` (frontend.py:
/// 934), which makes it the structural close, and the call ends at the
/// `</tool_call>` before the next call opens. Read as a close of a parameter
/// of another name, the first `</parameter>` would leave the quoted opening
/// unbalanced in the second parameter, and the call would still be waiting.
#[test]
fn call_end_reads_the_parameter_name_after_its_indentation() {
    let head = format!(
        "{FUNC_START}f>   {PARAM_START}a>{FUNC_END}{PARAM_END}\n{PARAM_START}a>{FUNC_START}g>{PARAM_START}{PARAM_END}\n{FUNC_END}\n"
    );
    let t = format!("{head}{CALL_END}\n{CALL_START}");
    assert_eq!(call_end(&t, false), i64::try_from(head.len()).unwrap());
}

/// frontend.py:960-965: a `<parameter=` with no `>` yet is incomplete (-1),
/// at `final` too, and a parameter with an empty value (`param_end` == 0) is
/// a whole parameter the scan goes past.
#[test]
fn call_end_of_parameter_tags_whole_empty_and_unfinished() {
    // gt < 0 on the first parameter tag
    assert_eq!(call_end(&format!("{FUNC_START}f>{PARAM_START}a"), false), -1);
    assert_eq!(call_end(&format!("{FUNC_START}f>{PARAM_START}a"), true), -1);
    // gt < 0 on a second parameter tag after a whole first parameter
    let t = format!("{FUNC_START}f>{PARAM_START}a>v{PARAM_END}{PARAM_START}b");
    assert_eq!(call_end(&t, false), -1);
    assert_eq!(call_end(&t, true), -1);
    // an empty value: end == 0 is a found close, not "incomplete"
    let head = format!("{FUNC_START}f>{PARAM_START}a>{PARAM_END}{FUNC_END}");
    // (not final, the close is only decided once a next call opens: frontend.py:897-900)
    let t = format!("{head}{CALL_END}\n{CALL_START}");
    assert_eq!(call_end(&t, false), i64::try_from(head.len()).unwrap());
    let t = format!("{head}{CALL_END}");
    assert_eq!(call_end(&t, true), i64::try_from(head.len()).unwrap());
}

/// frontend.py:962-965: `param_end(text[gt + 1:], ...)` reads the value from
/// just past the tag's `>` and `pos = gt + 1 + end + len(PARAM_END)` resumes
/// right after the close; with no whitespace between `</parameter>` and the
/// next tag, an offset one off would land inside `<parameter=b>` and end the
/// body at the `</tool_call>` written inside the second value.
#[test]
fn call_end_resumes_right_after_each_parameter_close() {
    let head = format!("{FUNC_START}f>{PARAM_START}a>1{PARAM_END}{PARAM_START}b>x{CALL_END}y{PARAM_END}{FUNC_END}");
    let t = format!("{head}{CALL_END}");
    assert_eq!(call_end(&t, true), i64::try_from(head.len()).unwrap());
}

/// frontend.py:972-973: after `<function=f>` nothing but whitespace, or the
/// start of a tag still arriving, is incomplete: -1, never a positive offset.
#[test]
fn call_end_of_a_function_tag_with_nothing_after_is_incomplete() {
    assert_eq!(call_end(&format!("{FUNC_START}f>"), false), -1);
    assert_eq!(call_end(&format!("{FUNC_START}f>  \n"), true), -1);
    assert_eq!(call_end(&format!("{FUNC_START}f>\n<param"), false), -1);
    assert_eq!(call_end(&format!("{FUNC_START}f>\n</func"), false), -1);
}

/// frontend.py:1010-1011: an unknown value's error quotes
/// `json.dumps(tool_choice)[:120]` - the value itself, cut to 120 characters.
#[test]
fn tool_choice_error_quotes_the_value_cut_to_120_chars() {
    let msg = |v: &Value| match tool_choice_of(v) {
        Err(ValueError(m)) => m,
        Ok(c) => panic!("{v} must be an error, got {c:?}"),
    };
    let tail = "; use auto, none, required (Anthropic: any) or a named tool";
    assert_eq!(
        msg(&json!("bogus")),
        format!("tool_choice: unsupported value \"bogus\"{tail}")
    );
    let long = "x".repeat(200);
    let cut = format!("\"{}", "x".repeat(119));
    assert_eq!(msg(&json!(long)), format!("tool_choice: unsupported value {cut}{tail}"));
}

/// frontend.py:1004: `f"{space}.{name}" if isinstance(space, str) and space
/// else name` - an empty namespace is no namespace.
#[test]
fn tool_choice_namespace_is_kept_only_when_non_empty() {
    let c = json!({"type": "function", "name": "w", "namespace": ""});
    assert_eq!(tool_choice_of(&c), Ok(ToolChoice::Named("w".to_owned())));
    let c = json!({"type": "function", "name": "w", "namespace": "ns"});
    assert_eq!(tool_choice_of(&c), Ok(ToolChoice::Named("ns.w".to_owned())));
}

/// frontend.py:1031-1035: "required" with one tool names that tool, and the
/// opening is `CALL_START + (f"\n<function={name}>\n" if name else "\n")` - a
/// tool whose name is `""` is falsy, so the opening names no function.
#[test]
fn forced_call_opening_names_no_function_for_an_empty_name() {
    let tools = json!([{"name": ""}]);
    let (offered, open) = forced_call(&json!("required"), &tools, None).unwrap();
    assert_eq!(offered, Some(tools));
    assert_eq!(open.as_deref(), Some("<tool_call>\n"));
    let tools = json!([{"name": "w"}]);
    let (_, open) = forced_call(&json!("required"), &tools, None).unwrap();
    assert_eq!(open.as_deref(), Some("<tool_call>\n<function=w>\n"));
}

/// frontend.py:1048-1055: `if t is not None or any(k in schema for k in
/// ("enum", "const", "properties", "items"))` ends the check as no text and
/// no null before any union is read; a `"type": null` is Python's `None` and
/// lets the union decide; and exactly one of anyOf/oneOf/allOf may be present.
#[test]
fn text_kinds_reads_a_union_only_without_type_or_value_keys() {
    let s = json!({"anyOf": [{"type": "string"}]});
    assert_eq!(text_kinds(&s), (true, false));
    // `t is None` for an explicit null: the union decides
    let s = json!({"type": null, "anyOf": [{"type": "string"}]});
    assert_eq!(text_kinds(&s), (true, false));
    // a type that is neither str nor list nor None
    for t in [json!(5), json!(true), json!({})] {
        let s = json!({"type": t, "anyOf": [{"type": "string"}]});
        assert_eq!(text_kinds(&s), (false, false), "type {t}");
    }
    // each value key alone stops it
    for k in ["const", "properties", "items"] {
        let mut s = json!({"anyOf": [{"type": "string"}]});
        s[k] = json!({});
        assert_eq!(text_kinds(&s), (false, false), "key {k}");
    }
    // an empty enum is skipped at frontend.py:1043 but still counts as a key here
    let s = json!({"enum": [], "anyOf": [{"type": "string"}]});
    assert_eq!(text_kinds(&s), (false, false));
    // two unions: `len(union) != 1`
    let s = json!({"anyOf": [{"type": "string"}], "oneOf": [{"type": "string"}]});
    assert_eq!(text_kinds(&s), (false, false));
}

/// `params` with `properties: {}` and a `oneOf` of variants, the union-sent
/// shape `_tool_properties` (frontend.py:1112-1134) merges.
fn union_tool(variants: &Value) -> Value {
    json!({"name": "t", "parameters": {"type": "object", "properties": {}, "oneOf": variants}})
}

/// frontend.py:1086-1090 `_deref`: a list step needs `part.isdigit()`, so
/// `#/defs/0` resolves into a list and `#/defs/+0` (which Rust's integer
/// parse would accept) does not; an unresolved ref is `{}` (frontend.py:1124).
#[test]
fn tool_properties_derefs_list_indices_of_digits_only() {
    let mut tool = union_tool(&json!([{"properties": {"a": {"$ref": "#/defs/0"}, "b": {"$ref": "#/defs/+0"}}}]));
    tool["parameters"]["defs"] = json!([{"type": "string"}]);
    let props = tool_properties(&tool);
    assert_eq!(props.get("a"), Some(&json!({"type": "string"})));
    assert_eq!(props.get("b"), Some(&json!({})));
}

/// frontend.py:1102-1103: `_union_variants` stops at `depth > 8`; the
/// top-level alternatives are depth 0 and each nested union adds one, so a
/// variant under eight nested unions is kept and one under nine is not.
#[test]
fn tool_properties_flattens_nested_unions_up_to_depth_eight() {
    fn nest(levels: usize, leaf: Value) -> Value {
        (0..levels).fold(leaf, |inner, _| json!({"oneOf": [inner]}))
    }
    let v8 = nest(8, json!({"properties": {"deep8": {"type": "string"}}}));
    let v9 = nest(9, json!({"properties": {"deep9": {"type": "string"}}}));
    let props = tool_properties(&union_tool(&json!([v8, v9])));
    assert_eq!(props.get("deep8"), Some(&json!({"type": "string"})));
    assert_eq!(props.get("deep9"), None);
    assert_eq!(props.len(), 1);
}

/// frontend.py:1108-1110: a schema that has a union contributes its
/// alternatives only, never its own `properties`.
#[test]
fn tool_properties_skips_the_own_properties_of_a_union() {
    let v = json!({"properties": {"own": {"type": "string"}}, "anyOf": [{"properties": {"a": {"type": "integer"}}}]});
    let props = tool_properties(&union_tool(&json!([v])));
    assert_eq!(props.get("a"), Some(&json!({"type": "integer"})));
    assert_eq!(props.get("own"), None);
}

/// frontend.py:1126-1140: the same parameter in several variants - equal
/// schemas stay one; two all-string enums are united in order without
/// repeats; non-string enums and other schemas become an `anyOf`, and a
/// third schema is appended to that `anyOf` (not nested in another).
#[test]
fn tool_properties_merges_a_parameter_across_variants() {
    let props = tool_properties(&union_tool(&json!([
        {"properties": {"same": {"type": "string"}, "e": {"enum": ["x", "y"]}, "n": {"enum": [1]},
                        "k": {"type": "string"}}},
        {"properties": {"same": {"type": "string"}, "e": {"enum": ["y", "z"]}, "n": {"enum": [2]},
                        "k": {"type": "integer"}}},
        {"properties": {"k": {"type": "boolean"}}},
    ])));
    assert_eq!(props.get("same"), Some(&json!({"type": "string"})));
    assert_eq!(props.get("e"), Some(&json!({"enum": ["x", "y", "z"]})));
    assert_eq!(props.get("n"), Some(&json!({"anyOf": [{"enum": [1]}, {"enum": [2]}]})));
    assert_eq!(
        props.get("k"),
        Some(&json!({"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "boolean"}]}))
    );
}
