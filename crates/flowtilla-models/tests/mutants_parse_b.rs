// Mutation-hardening tests for `crates/flowtilla-models/src/parse.rs`
// (task mut-m2b). Each test asserts the observable behaviour that one or
// more surviving mutants break; the mutants shown equivalent are argued in
// `logs/mutants-a/equiv-m2b.md`. Expectations follow the Python originals
// in BASALT `serve/frontend.py` @ 0db0a4faa, cited per test.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::parse::{tool_properties, CodeTracker, EventKind, JsonPrefix, JsonState, OutputParser};
use serde_json::{json, Value};

// ------------------------------------------------------------------ tool_properties

/// Python `_tool_properties` (frontend.py:1112-1134): a parameter sent by
/// three `oneOf` variants merges into `{"anyOf": [A, B, C]}` - the third
/// variant's value is not in the accumulated `anyOf` yet, so it is pushed
/// (`value not in cur["anyOf"]`, frontend.py:1131). The surviving mutant
/// (parse.rs:840 `if !arr.contains` -> `if arr.contains`) skips the push,
/// and the merge stays two variants long.
#[test]
fn tool_properties_union_of_three_variants_accumulates_all() {
    let tool = json!({
        "parameters": {
            "oneOf": [
                {"properties": {"x": {"type": "string"}}},
                {"properties": {"x": {"type": "number"}}},
                {"properties": {"x": {"type": "boolean"}}},
            ]
        }
    });
    let merged = tool_properties(&tool);
    let x = merged.get("x").expect("x is merged from the variants");
    let arr = x.get("anyOf").and_then(Value::as_array).expect("x is an anyOf object");
    assert_eq!(arr.len(), 3, "all three variant schemas accumulate: {x}");
    assert_eq!(arr[0], json!({"type": "string"}));
    assert_eq!(arr[1], json!({"type": "number"}));
    assert_eq!(arr[2], json!({"type": "boolean"}));
}
// ------------------------------------------------------------------- JsonPrefix::read_string

/// Python `JsonPrefix.feed`'s `"string"` branch (frontend.py:1235-1246):
/// closing a value string marks the cut just past the closing quote
/// (`_after_value`, frontend.py:1226-1228), so `safe` is the whole text's
/// length and `state` is `"end"`. The three surviving mutants on
/// `let at = base + i + cw` (parse.rs:1152) each misplace that cut:
/// `base * i + cw`, `base + i * cw` and `base + i - cw` all differ from
/// `base + i + cw` here (base 0, i 4, cw 1 -> 1, 4, 3 vs 5).
#[test]
fn json_prefix_closing_quote_marks_past_the_quote() {
    let mut jp = JsonPrefix::new();
    jp.feed("\"abc\"");
    assert_eq!(jp.pos, 5);
    assert_eq!(jp.state, JsonState::End);
    assert_eq!(jp.safe, 5, "safe is the byte offset just past the closing quote");
    assert_eq!(jp.closer, "");
}

// -------------------------------------------------------------------- JsonPrefix::read_escape

/// Python `JsonPrefix.feed`'s `"escape"` branch (frontend.py:1247-1258): a
/// valid single-letter escape of a value string marks the cut just past the
/// escape letter (`_mark`, frontend.py:1221-1224); key strings mark
/// nothing. The surviving mutants on `let at = base + i + cw`
/// (parse.rs:1166) misplace that mark (`base*i+cw`, `base+i*cw`,
/// `base+i-cw` give 1, 3, 2 instead of 4 here), and the `!self.key`
/// mutant (parse.rs:1175) stops marking value strings and marks key ones.
#[test]
fn json_prefix_single_letter_escape_marks_past_the_escape() {
    let mut jp = JsonPrefix::new();
    jp.feed("\"a\\n"); // " a \ n
    assert_eq!(jp.pos, 4);
    assert_eq!(jp.state, JsonState::String);
    assert_eq!(jp.safe, 4, "safe is the byte offset just past the escape letter");
    assert_eq!(jp.closer, "\"");
    // a key string's escape marks nothing: the '{' cut is the last mark
    let mut jp = JsonPrefix::new();
    jp.feed("{\"k\\n"); // { " k \ n
    assert_eq!(jp.pos, 5);
    assert_eq!(jp.state, JsonState::String);
    assert_eq!(jp.safe, 1, "key strings do not mark: only the opening-brace cut stands");
    assert_eq!(jp.closer, "}");
}

// -------------------------------------------------------------------- JsonPrefix::read_unicode

/// Python `JsonPrefix.feed`'s `"unicode"` branch (frontend.py:1259-1270):
/// after the fourth hex digit of a `\u` escape, a value string marks the
/// cut just past it; key strings mark nothing. The surviving mutants
/// (parse.rs:1191 drops the `!self.key`, parse.rs:1192 `base + at` ->
/// `base * at`) lose the value-string mark (safe 1 / 0 instead of 7 here)
/// or add one to the key string (safe 9 instead of 1 there).
#[test]
fn json_prefix_unicode_escape_marks_after_the_fourth_hex_digit() {
    let mut jp = JsonPrefix::new();
    jp.feed("\"\\u0041"); // " \ u 0 0 4 1
    assert_eq!(jp.pos, 7);
    assert_eq!(jp.state, JsonState::String);
    assert_eq!(jp.safe, 7, "safe is the byte offset just past the 4th hex digit");
    assert_eq!(jp.closer, "\"");
    // a key string's escape marks nothing: the '{' cut is the last mark
    let mut jp = JsonPrefix::new();
    jp.feed("{\"k\\u0041"); // { " k \ u 0 0 4 1
    assert_eq!(jp.pos, 9);
    assert_eq!(jp.state, JsonState::String);
    assert_eq!(jp.safe, 1, "key strings do not mark: only the opening-brace cut stands");
    assert_eq!(jp.closer, "}");
}

// ---------------------------------------------------------------------- JsonPrefix::read_word

/// Python `JsonPrefix.feed`'s `"word"` branch (frontend.py:1271-1285): an
/// ended word that parses as JSON is a whole value, marked at the word's
/// end (`_after_value`, frontend.py:1226-1228). The surviving mutant
/// (parse.rs:1212 `base + j` -> `base * j`) marks offset 0 instead of 3
/// here, losing the cut while the state still ends.
#[test]
fn json_prefix_ended_word_marks_where_the_word_ends() {
    let mut jp = JsonPrefix::new();
    jp.feed("123 ");
    assert_eq!(jp.pos, 4);
    assert_eq!(jp.state, JsonState::End);
    assert_eq!(jp.safe, 3, "safe is the byte offset where the word ended");
    assert_eq!(jp.closer, "");
}

// ------------------------------------------------------------------ JsonPrefix::read_structure

/// Python `JsonPrefix.feed`'s `"value"`/`"first_value"` branch
/// (frontend.py:1288-1301): `]` closes an empty array (`_after_value`),
/// and in the plain `"value"` state a `]` is not JSON. The surviving
/// mutants (parse.rs:1224 `==` -> `!=`, and the `base + i + cw` offsets
/// of the close at parse.rs:1226) make `[]` go bad or misplace its cut,
/// and make `[1,]` close instead of going bad.
#[test]
fn json_prefix_array_closing_and_stray_bracket() {
    // "[]" closes the empty array: state "end", the cut just past "]"
    let mut jp = JsonPrefix::new();
    jp.feed("[]");
    assert_eq!(jp.pos, 2);
    assert_eq!(jp.state, JsonState::End);
    assert_eq!(jp.safe, 2, "the cut is just past the closing bracket");
    assert_eq!(jp.closer, "");
    // "[1,]" is not JSON: after the comma the value state sees "]" and goes bad
    let mut jp = JsonPrefix::new();
    jp.feed("[1,]");
    assert_eq!(jp.state, JsonState::Bad);
}

/// Python `JsonPrefix.feed`'s `"value"`/`"first_value"` branch
/// (frontend.py:1288-1301): a value string opens with a cut just past the
/// opening quote, re-opening it (`_mark`, frontend.py:1221-1224). The
/// surviving mutants on `self.mark(base + i + cw, true)` (parse.rs:1238)
/// misplace that cut (1, 3, 2 instead of 4 here).
#[test]
fn json_prefix_value_string_opens_a_marked_cut() {
    let mut jp = JsonPrefix::new();
    jp.feed("[1,\""); // [ 1 , "
    assert_eq!(jp.pos, 4);
    assert_eq!(jp.state, JsonState::String);
    assert_eq!(jp.safe, 4, "safe is the byte offset just past the opening quote");
    assert_eq!(jp.closer, "\"]");
}

/// Python `JsonPrefix.feed`'s `"first_key"`/`"key"`, `"colon"` and
/// after-a-value branches (frontend.py:1302-1327): `}` closes an empty
/// object (`_after_value`), and in the `"key"` state a `}` is not JSON.
/// The surviving mutants (parse.rs:1249 `==` -> `!=`, and the
/// `base + i + cw` offsets of the close at parse.rs:1251) make `{}` go
/// bad or misplace its cut, and make `{"a":1,}` close instead of going
/// bad.
#[test]
fn json_prefix_object_closing_and_stray_brace() {
    // "{}" closes the empty object: state "end", the cut just past "}"
    let mut jp = JsonPrefix::new();
    jp.feed("{}");
    assert_eq!(jp.pos, 2);
    assert_eq!(jp.state, JsonState::End);
    assert_eq!(jp.safe, 2, "the cut is just past the closing brace");
    assert_eq!(jp.closer, "");
    // "{\"a\":1,}" is not JSON: after the comma the key state sees "}" and goes bad
    let mut jp = JsonPrefix::new();
    jp.feed("{\"a\":1,}");
    assert_eq!(jp.state, JsonState::Bad);
}

// ---------------------------------------------------------------------- json_word_ok

/// Python `json.loads(self.word)` (frontend.py:1279-1283): `1e+5` is a JSON
/// number, so the ended word ends the value (`_after_value`). The surviving
/// mutants on the exponent sign's `k += 1` (parse.rs:1321) skip or undo the
/// sign, find no digits after it and reject the word, leaving the state
/// `"bad"` instead of `"end"`.
#[test]
fn json_prefix_exponent_with_a_sign_is_a_value() {
    let mut jp = JsonPrefix::new();
    jp.feed("1e+5 ");
    assert_eq!(jp.pos, 5);
    assert_eq!(jp.state, JsonState::End);
    assert_eq!(jp.safe, 4, "safe is where the word ended");
    assert_eq!(jp.closer, "");
}

// ------------------------------------------------------------------------ CodeTracker

/// Python `CodeTracker._track` (frontend.py:1357-1415): "a line without
/// backticks does not move the last run" (`if runs:`), so the span a line's
/// trailing backtick opened stays open over the plain line that follows, and
/// `_in_code` (frontend.py:1433-1442) keeps reporting it. The surviving
/// mutant (parse.rs:1499 `runs > 0` -> `runs >= 0`) moves `par_open` on the
/// plain line and closes the span.
#[test]
fn code_tracker_open_span_survives_a_plain_line() {
    let mut ct = CodeTracker::new();
    ct.track("x `\ny\n");
    assert!(
        ct.in_code(false),
        "the backtick span opened on the first line still holds the next character"
    );
}

/// Python `CodeTracker._track` (frontend.py:1401-1410): the indented-block
/// state resets on a line that was fenced or opens a fence (`if was_fenced
/// or self.fence:`). An indented fence opener after a blank line is that
/// line: the block does not carry into it. The surviving mutant
/// (parse.rs:1511 `||` -> `&&`) keeps the indented-block state, and
/// `_in_code` reports an indented block that is not there.
#[test]
fn code_tracker_fence_line_resets_the_indent_state() {
    let mut ct = CodeTracker::new();
    ct.track("\n    ```\n    x");
    assert!(
        !ct.in_code(false),
        "the fence-opening line is a fence line, not an indented block"
    );
}

/// Python `CodeTracker._track` (frontend.py:1375-1383): a marker line whose
/// text after the run holds the same run again (`(s[0] * 3) not in
/// s[opener:]`) is not an opener. The surviving mutants (parse.rs:1584
/// `==` -> `!=`, and the returned run replaced by `"xyzzy"`) test the wrong
/// run and open a fence on such a line.
#[test]
fn code_tracker_double_marker_line_is_not_an_opener() {
    let mut ct = CodeTracker::new();
    ct.track("``` ```\n");
    assert!(
        !ct.in_code(true),
        "a line with two runs of the marker is not a fence opener"
    );
}

// ---------------------------------------------------------------- OutputParser::set_buf

/// Python's `buf` setter (frontend.py:1529-1544) keeps `sp` a code-point
/// index; the port maps the byte `sp` through the character count, and a
/// `sp` left past the end stays that many bytes past. The surviving mutants
/// on that mapping (parse.rs:1940 `count + x` -> `count * x`, parse.rs:1946
/// `len + (char_index - new)` -> `len * (...)` / `len + (char_index + new)`)
/// misplace `sp` when the buffer of an open call is replaced twice, and the
/// streamed value gains or loses its first character.
#[test]
fn set_buf_twice_maps_sp_past_the_end() {
    let mut parser = OutputParser::new(false, None, true);
    let events = parser.feed("<tool_call>\n<function=w>\n<parameter=p>\nabc", false);
    let got: Vec<(EventKind, String)> = events.iter().map(|e| (e.kind, e.text.clone())).collect();
    assert_eq!(
        got,
        vec![
            (EventKind::ToolStart, String::new()),
            (EventKind::ToolArgs, "{".to_string()),
            (EventKind::ToolArgs, "\"p\":".to_string()),
        ],
        "the streamed pieces before the buf sets"
    );
    // sp (27) is left past the end of "x", then mapped through the character
    // count into the 39-byte buffer: the value window lands on the last 12 y's
    parser.set_buf("x".to_string());
    parser.set_buf("y".repeat(39));
    let events = parser.feed("z</parameter\">\n</function>\n</tool_call>", false);
    let args: Vec<String> = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolArgs)
        .map(|e| e.text.clone())
        .collect();
    let first = args
        .first()
        .map(String::as_str)
        .expect("a streamed call's close emits its value window");
    let after_quote = first.strip_prefix('"').expect("the window goes out as a JSON string");
    let head = after_quote.chars().take_while(|&c| c == 'y').count();
    assert_eq!(
        head, 12,
        "the value window starts at the mapped sp, byte 27 of the 39-y buffer: {first:?}"
    );
}

// ---------------------------------------------------------------- OutputParser::next_call_id

/// Python ids a streamed call `"call_" + uuid4().hex[:24]`
/// (frontend.py:1563, 845); the port's counter keeps that shape and gives
/// each call its own id. The surviving mutants (parse.rs:1976 `+=` ->
/// `*=`, and the body replaced by `"xyzzy".into()` / `String::new()`) break
/// the shape or hand every call the same id.
#[test]
fn streamed_call_ids_keep_the_shape_and_are_distinct() {
    let mut parser = OutputParser::new(false, None, true);
    let first = parser.feed("<tool_call>\n<function=a>\n", false);
    let id1 = first.iter().find_map(|e| e.call.as_ref()).map(|c| c.id.clone());
    assert!(parser.finish().is_empty(), "an announced unfinished call ends silently");
    let second = parser.feed("<tool_call>\n<function=b>\n", false);
    let id2 = second.iter().find_map(|e| e.call.as_ref()).map(|c| c.id.clone());
    for id in [&id1, &id2] {
        let id = id.as_deref().expect("a streamed call carries its id");
        assert!(
            id.starts_with("call_") && id[5..].chars().count() == 24 && id[5..].chars().all(|c| c.is_ascii_hexdigit()),
            "the id keeps Python's shape: {id:?}"
        );
    }
    assert_ne!(id1, id2, "each call gets its own id");
}
