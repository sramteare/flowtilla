// Tests for `flowtilla_models::parse` (BASALT `serve/frontend.py:1202-1465`):
// `JsonPrefix`, `CodeTracker` and `ends_in_a_quote`.
//
// Every expected value comes from running the Python under
// `BASALT/.venv/bin/python -I` with `sys.path.insert(0, BASALT)`; the Python
// state it produced is pasted as the comment above each assertion. Python
// indexes strings by code point; `JsonPrefix.pos`/`safe` here are byte
// offsets, so every expectation was converted with `len(text[:i].encode())`
// (all these texts are ASCII, where the two agree). The CodeTracker feed
// groups split a text exactly as the Python ran it (`ct._track(chunk)`).
//
// `grep -n 'JsonPrefix\|CodeTracker\|ends_in_a_quote' BASALT/serve/tests/*.py`
// finds direct assertions only in `serve/tests/test_marker_in_a_quote.py`:
// `test_what_the_answer_ends_on` (:23-49),
// `test_a_quote_after_a_space_or_bracket_opens_one_past_a_stray_quote`
// (:52-57) and `test_the_answer_counts_only_its_own_quotes` (:60-66), ported
// as `ends_in_a_quote_*` below with their widths loop (:44-48) - feeding the
// CodeTracker with the same split reproduces the OutputParser's `line` and
// `dquotes` exactly (verified against `OutputParser.feed` per case). The two
// cases of :60-66 run through the OutputParser's think/call handling, so
// their `line`/`dquotes` are taken from the Python parser, not recomputed;
// the `<tool_call>` in one of them is assembled from the crate's
// `CALL_START` constant, one spelling, no drift.

use flowtilla_models::parse::{
    ends_in_a_quote, CodeTracker, CodeTrackerSnap, IndentState, JsonPrefix, JsonState, CALL_START,
};

/// The Python feed loop of the runs: `step = width or (len(text) or 1)`,
/// `jp.feed(text[i:i + step])` - split by characters, width 0 meaning whole.
fn fed(text: &str, width: usize) -> JsonPrefix {
    let chars: Vec<char> = text.chars().collect();
    let step = if width == 0 { chars.len().max(1) } else { width };
    let mut jp = JsonPrefix::new();
    for chunk in chars.chunks(step) {
        jp.feed(&chunk.iter().collect::<String>());
    }
    jp
}

/// Asserts the whole state the Python printed (`pos safe closer state stack`)
/// after every split of `text`.
fn check_jp(text: &str, pos: usize, safe: usize, closer: &str, state: JsonState, stack: &str) {
    for width in [0usize, 1, 3] {
        let jp = fed(text, width);
        assert_eq!(jp.pos, pos, "pos after split {width}: {text:?}");
        assert_eq!(jp.safe, safe, "safe after split {width}: {text:?}");
        assert_eq!(jp.closer, closer, "closer after split {width}: {text:?}");
        assert_eq!(jp.state, state, "state after split {width}: {text:?}");
        assert_eq!(
            jp.stack.iter().collect::<String>(),
            stack,
            "stack after split {width}: {text:?}"
        );
    }
}

/// `ct._track(chunk)` over the group, asserting `in_code(true)` and
/// `in_code(false)` after every chunk, and optionally the full `_snap()`.
fn tracked(chunks: &[&str], expect: &[(bool, bool)], snaps: Option<&[CodeTrackerSnap]>) {
    let mut ct = CodeTracker::new();
    for (k, chunk) in chunks.iter().enumerate() {
        ct.track(chunk);
        assert_eq!(
            (ct.in_code(true), ct.in_code(false)),
            expect[k],
            "in_code after chunk {k}: {chunk:?}"
        );
        if let Some(snaps) = snaps {
            assert_eq!(ct.snap(), snaps[k], "state after chunk {k}: {chunk:?}");
        }
    }
}

/// The expected `_snap()` (frontend.py:1349-1351) of `fence` and `line`
/// with everything else zero.
fn snap(fence: &str, line: &str) -> CodeTrackerSnap {
    CodeTrackerSnap {
        fence: fence.to_owned(),
        line: line.to_owned(),
        ..CodeTrackerSnap::default()
    }
}

#[test]
fn json_prefix_nested_object() {
    let text = r#"{"a": {"b": [1, 2], "c": {"d": true}}, "e": null}"#;
    // every width: pos=49 safe=49 closer='' state=end stack=[] key=True word='null' hex=0
    check_jp(text, 49, 49, "", JsonState::End, "");
    let jp = fed(text, 1);
    assert!(jp.key);
    assert_eq!(jp.word, "null");
    assert_eq!(jp.hex, 0);
}

#[test]
fn json_prefix_strings_with_escapes() {
    let text = r#"{"msg": "say \"hi\" \\ done \u00e9", "n": 12}"#;
    // every width: pos=45 safe=45 closer='' state=end stack=[] key=True word='12' hex=4
    check_jp(text, 45, 45, "", JsonState::End, "");
    let jp = fed(text, 1);
    assert_eq!(jp.hex, 4);

    // escq, every width: pos=13 safe=13 closer='' state=end stack=[] - the
    // escaped quote does not close the string, the whole {"a": "x\"y"} is a value
    check_jp(r#"{"a": "x\"y"}"#, 13, 13, "", JsonState::End, "");

    // bs (the JSON string holding one backslash), every width:
    // pos=6 safe=6 closer='' state=end stack=[]
    check_jp(r#"["\\"]"#, 6, 6, "", JsonState::End, "");
}

#[test]
fn json_prefix_numbers() {
    let text = "[1, -2.5, 3e7, 0.125, 42]";
    // every width: pos=25 safe=25 closer='' state=end stack=[] key=False word='42'
    check_jp(text, 25, 25, "", JsonState::End, "");
    assert_eq!(fed(text, 1).word, "42");

    // infi, every width: pos=18 safe=18 closer='' state=end stack=[] word='1e999' -
    // Python's json.loads takes -Infinity and the overflowing 1e999 as values
    check_jp("[-Infinity, 1e999]", 18, 18, "", JsonState::End, "");
}

#[test]
fn json_prefix_literals() {
    // literals, every width: pos=19 safe=19 closer='' state=end stack=[] word='null'
    check_jp("[true, false, null]", 19, 19, "", JsonState::End, "");
    // obj_lit, every width: pos=34 safe=34 closer='' state=end stack=[] key=True word='null'
    check_jp(r#"{"a": true, "b": false, "c": null}"#, 34, 34, "", JsonState::End, "");
}

#[test]
fn json_prefix_truncated_prefixes() {
    // trunc_esc, every width: pos=17 safe=16 closer='"]}' state=escape stack=['{', '['] -
    // the cut point is inside the string before the dangling escape
    check_jp(r#"{"x": [1, 2, "ab\"#, 17, 16, "\"]}", JsonState::Escape, "{[");
    // trunc_num, every width: pos=8 safe=1 closer='}' state=word stack=['{'] word='12' -
    // the number has not ended, so it is lost
    check_jp(r#"{"a": 12"#, 8, 1, "}", JsonState::Word, "{");
    // dangling, every width: pos=5 safe=1 closer='}' state=value stack=['{'] - the key is lost
    check_jp(r#"{"a":"#, 5, 1, "}", JsonState::Value, "{");
    // trunc_lit, every width: pos=8 safe=1 closer='}' state=word stack=['{'] word='tr'
    check_jp(r#"{"a": tr"#, 8, 1, "}", JsonState::Word, "{");
    // key_done, every width: pos=4 safe=1 closer='}' state=colon stack=['{'] - a dangling key
    check_jp(r#"{"a""#, 4, 1, "}", JsonState::Colon, "{");
    // deep, every width: pos=19 safe=15 closer='}]]}' state=value stack=['{', '[', '[', '{']
    check_jp(r#"{"a": [1, [2, {"b":"#, 19, 15, "}]]}", JsonState::Value, "{[[{");
    // empty, every width: pos=0 safe=0 closer='' state=value stack=[]
    check_jp("", 0, 0, "", JsonState::Value, "");
}

#[test]
fn json_prefix_ended_and_bad() {
    // junk, every width: pos=8 safe=3 closer='' state=end stack=[] word='1' -
    // the value's own end is the last point: the trailing junk is not read
    check_jp("[1] junk", 8, 3, "", JsonState::End, "");
    // bad, every width: pos=8 safe=1 closer='}' state=bad stack=['{']
    check_jp(r#"{"a": x}"#, 8, 1, "}", JsonState::Bad, "{");
    // nanlow, every width: pos=10 safe=1 closer='}' state=bad stack=['{'] word='nan' -
    // json.loads('nan') fails, so the ended word is not a value
    check_jp(r#"{"x": nan}"#, 10, 1, "}", JsonState::Bad, "{");
    assert_eq!(fed(r#"{"x": nan}"#, 1).word, "nan");
}

#[test]
fn code_tracker_fences() {
    // fences: in_code after each feed - Python [(True, True), (True, True), (False, False)],
    // snaps ('', '```', ...), ('```', '```', ...), ('', 'after', ...)
    tracked(
        &["Here:\n```", "\ncode line\n```", "\nafter"],
        &[(true, true), (true, true), (false, false)],
        Some(&[snap("", "```"), snap("```", "```"), snap("", "after")]),
    );

    // info (the opening marker's info string does not stop the fence):
    // Python [(True, True), (True, True), (False, False)]
    tracked(
        &["```python", "\nprint(1)\n```", "\ndone"],
        &[(true, true), (true, true), (false, false)],
        Some(&[snap("", "```python"), snap("```", "```"), snap("", "done")]),
    );

    // unclosed: after the second feed the fence holds for fences=True only,
    // the current line is empty: Python [(True, True), (True, False)]
    tracked(&["start\n```", "\ninside"], &[(true, true), (true, false)], None);

    // tilde fences: Python [(True, False), (False, False)], snaps ('~~~', ''), ('', 'y')
    tracked(
        &["~~~\nx\n", "~~~\ny"],
        &[(true, false), (false, false)],
        Some(&[snap("~~~", ""), snap("", "y")]),
    );

    // a marker split across feeds still opens and closes one fence:
    // Python [(True, True), (True, True), (False, False)]
    tracked(
        &["``", "`\nx\n``", "`\npost"],
        &[(true, true), (true, true), (false, false)],
        None,
    );

    // a closing line with trailing text does not close: after the third feed
    // fences=True is still True, fences=False is False: Python [(True, True), (True, True), (True, False)]
    tracked(
        &["```", "\ncode\n``` x", "\nafter"],
        &[(true, true), (true, true), (true, false)],
        None,
    );

    // a longer line of the same character does close: Python [(True, True), (False, False), (False, False)]
    tracked(
        &["```", "\n````\n", "x"],
        &[(true, true), (false, false), (false, false)],
        None,
    );
}

#[test]
fn code_tracker_inline_backticks() {
    // inline: the second feed's line ends on an odd backtick run:
    // Python [(False, False), (True, True), (True, True)]
    tracked(
        &["text `inline` more", " and `open", "span `x` closed"],
        &[(false, false), (true, true), (true, true)],
        Some(&[
            snap("", "text `inline` more"),
            snap("", "text `inline` more and `open"),
            snap("", "text `inline` more and `openspan `x` closed"),
        ]),
    );

    // runs ("a `` b" ends on a run that opened the paragraph's first span):
    // Python [(True, True), (False, False)]
    tracked(&["a `` b", " c `` d"], &[(true, true), (false, false)], None);

    // runs2 (the second run closes the first): Python [(True, True), (False, False)]
    tracked(&["``x", "``y"], &[(true, true), (false, false)], None);

    // wrap_open: the run that opened the span did NOT end its line, so the
    // next line is not inline code: Python [(True, True), (False, False)],
    // par_runs 1 after the line finished
    tracked(
        &["wrapped `", "example\nnext"],
        &[(true, true), (false, false)],
        Some(&[
            snap("", "wrapped `"),
            CodeTrackerSnap {
                line: "next".to_owned(),
                par_runs: 1,
                ..CodeTrackerSnap::default()
            },
        ]),
    );
}

#[test]
fn code_tracker_indented_blocks() {
    // indented: the line "    code" after a blank line is inside the block:
    // Python [(False, False), (False, False), (True, True), (False, False), (False, False)]
    tracked(
        &["para\n", "\n", "    code", "\n", "after"],
        &[
            (false, false),
            (false, false),
            (true, true),
            (false, false),
            (false, false),
        ],
        None,
    );

    // indented_cont: a second indented line continues the block:
    // Python [(False, False), (False, False), (True, True), (True, True)]
    tracked(
        &["para\n\n", "    code\n", "    more", " tail"],
        &[(false, false), (false, false), (true, true), (true, true)],
        Some(&[
            CodeTrackerSnap {
                indent: IndentState {
                    prev_blank: true,
                    indented: false,
                },
                ..CodeTrackerSnap::default()
            },
            CodeTrackerSnap {
                indent: IndentState {
                    prev_blank: false,
                    indented: true,
                },
                ..CodeTrackerSnap::default()
            },
            CodeTrackerSnap {
                line: "    more".to_owned(),
                indent: IndentState {
                    prev_blank: false,
                    indented: true,
                },
                ..CodeTrackerSnap::default()
            },
            CodeTrackerSnap {
                line: "    more tail".to_owned(),
                indent: IndentState {
                    prev_blank: false,
                    indented: true,
                },
                ..CodeTrackerSnap::default()
            },
        ]),
    );

    // an indented line right after prose is not a code block: Python [(False, False), (False, False)]
    tracked(&["para\n", "    not_code"], &[(false, false), (false, false)], None);

    // a tab counts as the indent: Python [(False, False), (False, False), (True, True), (False, False), (False, False)]
    tracked(
        &["p\n", "\n", "\tcode", "\n", "x"],
        &[
            (false, false),
            (false, false),
            (true, true),
            (false, false),
            (false, false),
        ],
        None,
    );
}

#[test]
fn code_tracker_inherited_fence() {
    // the fence the thinking left open pairs the answer's fence lines and never counts itself:
    // after '```\n' + reset_track(true): fence='```' fence_inherited=True in_code (False, False)
    let mut ct = CodeTracker::new();
    ct.track("```\n");
    ct.reset_track(true);
    assert_eq!(ct.fence, "```");
    assert!(ct.fence_inherited);
    assert_eq!((ct.in_code(true), ct.in_code(false)), (false, false));

    // track("x\n"): a prose line, block_cont stays False: (False, False)
    ct.track("x\n");
    assert!(!ct.block_cont);
    assert_eq!((ct.in_code(true), ct.in_code(false)), (false, false));

    // track("```\n"): a bare marker after prose OPENS a block of the answer's own:
    // Python kf3: fence='```' fence_inherited=False in_code (True, False)
    ct.track("```\n");
    assert_eq!(ct.fence, "```");
    assert!(!ct.fence_inherited);
    assert_eq!((ct.in_code(true), ct.in_code(false)), (true, false));

    // track("post"): inside that block now: Python kf4 (True, False)
    ct.track("post");
    assert_eq!((ct.in_code(true), ct.in_code(false)), (true, false));

    // reset_track(false) drops the fence: Python kf5: fence='' (False, False)
    ct.reset_track(false);
    assert_eq!(ct.fence, "");
    assert!(!ct.fence_inherited);
    assert_eq!((ct.in_code(true), ct.in_code(false)), (false, false));

    // an indented answer line picks the thinking's block up, and only then a
    // bare marker closes it: Python kfbc: block_cont=True (False, False),
    // kfbc2: fence='' fence_inherited=False (False, False)
    let mut ct = CodeTracker::new();
    ct.track("```\n");
    ct.reset_track(true);
    ct.track("    cont\n");
    assert!(ct.block_cont);
    assert_eq!((ct.in_code(true), ct.in_code(false)), (false, false));
    ct.track("```\n");
    assert_eq!(ct.fence, "");
    assert!(!ct.fence_inherited);
    assert_eq!((ct.in_code(true), ct.in_code(false)), (false, false));

    // the inherited block while its line runs on: Python
    // [(True, False), (True, False), (True, False), (True, True), (False, False)]
    tracked(
        &["```\n", "    continued", "\n", "```", "\n"],
        &[
            (true, false),
            (true, false),
            (true, false),
            (true, true),
            (false, false),
        ],
        None,
    );
}

#[test]
fn code_tracker_snap_restore() {
    // Python: snap on "a `b", track "c\n```\n```" -> in_code (True, True),
    // fence '```'; restore -> _snap() == the snapshot again, fence '',
    // in_code (True, True)
    let mut ct = CodeTracker::new();
    ct.track("a `b");
    let s = ct.snap();
    ct.track("c\n```\n```");
    assert_eq!((ct.in_code(true), ct.in_code(false)), (true, true));
    assert_eq!(ct.fence, "```");
    ct.restore(s.clone());
    assert_eq!(ct.snap(), s);
    assert_eq!(ct.fence, "");
    assert_eq!(ct.line, "a `b");
    assert_eq!((ct.in_code(true), ct.in_code(false)), (true, true));
}

#[test]
fn backtick_runs_cases() {
    // Python CodeTracker._backtick_runs: runs 'a `b` c' 2, '``x``' 2, '``x' 1,
    // '' 0, '`' 1, 'a``b`c' 2, '`a``' 2
    for (line, want) in [
        ("a `b` c", 2usize),
        ("``x``", 2),
        ("``x", 1),
        ("", 0),
        ("`", 1),
        ("a``b`c", 2),
        ("`a``", 2),
    ] {
        assert_eq!(CodeTracker::backtick_runs(line), want, "{line:?}");
    }
}

/// The case of test_marker_in_a_quote.py:26-42: feed the `CodeTracker`
/// exactly like the `OutputParser` of the Python test (widths 1, 3 and the
/// whole text, :44-48) and assert `ends_in_a_quote` on its `line`/`dquotes` - the same
/// state the Python parser ended in (pasted after every case).
fn quote_case(text: &str, want: bool, line: &str, dquotes: usize) {
    for width in [0usize, 1, 3] {
        let chars: Vec<char> = text.chars().collect();
        let step = if width == 0 { chars.len().max(1) } else { width };
        let mut ct = CodeTracker::new();
        for chunk in chars.chunks(step) {
            ct.track(&chunk.iter().collect::<String>());
        }
        assert_eq!(
            ends_in_a_quote(&ct.line, ct.dquotes),
            want,
            "ends_in_a_quote after split {width}: {text:?}"
        );
        assert_eq!(
            (ct.line.as_str(), ct.dquotes),
            (line, dquotes),
            "parser state after split {width}: {text:?}"
        );
    }
}

#[test]
fn ends_in_a_quote_answers() {
    // Ported from serve/tests/test_marker_in_a_quote.py:23-49 (test_what_the_answer_ends_on).
    quote_case("it extracts `", true, "it extracts `", 0);
    quote_case("it extracts `<|im_end|>", false, "it extracts `<|im_end|>", 0);
    quote_case("it extracts `x`", false, "it extracts `x`", 0);
    quote_case("a fence:\n```", false, "```", 0);
    quote_case("he said \"", true, "he said \"", 0);
    quote_case("he said \"yes\"", false, "he said \"yes\"", 0);
    quote_case("it is '", true, "it is '", 0);
    quote_case("it is 'x'", false, "it is 'x'", 0);
    quote_case("", false, "", 0);
    quote_case("plain answer", false, "plain answer", 0);
    // the quote that closes an answer wrapped in quotes, right after a sentence's end
    quote_case("\"one line.\nthe last line.\"", false, "the last line.\"", 1);
    quote_case("'Ready?\nGo!'", false, "Go!'", 0);
    quote_case(
        "\"I bought the 55\" TV.\nIt fits the wall.\"",
        false,
        "It fits the wall.\"",
        2,
    );
    quote_case("'Is it\nreally?'", false, "really?'", 0);
    quote_case("'Roses are red,\nviolets are blue.'", false, "violets are blue.'", 0);
    quote_case("Run it.`", true, "Run it.`", 0);
    // a double quote after a word or alone on its line, pairing the answer's unescaped ones
    quote_case("\"* one\n* two\"", false, "* two\"", 1);
    quote_case("\"* one\n* two\n\"", false, "\"", 1);
    quote_case(
        concat!(r#""Type \" to quote"#, "\n", r#"and the end""#),
        false,
        "and the end\"",
        1,
    );
    quote_case(r#"say "a\"b""#, false, r#"say "a\"b""#, 0);
    quote_case(
        concat!(r#""Use rstrip("\\") here"#, "\n", r#"and the end""#),
        false,
        "and the end\"",
        3,
    );
    quote_case("print(f'", true, "print(f'", 0);
    // a quote that opens one
    quote_case("it said \"yes\".\nthe marker is \"", true, "the marker is \"", 2);
    quote_case("set stop=\"", true, "set stop=\"", 0);
    quote_case("{\"eos_token\":\"", true, "{\"eos_token\":\"", 0);
    quote_case("print(f\"", true, "print(f\"", 0);
    // after a word, a stray quote earlier pairs an opening quote too
    quote_case(concat!(r#"QUOTE = '"'"#, "\n", r#"print(f""#), false, "print(f\"", 1);
}

#[test]
fn ends_in_a_quote_opener_brackets() {
    // Ported from serve/tests/test_marker_in_a_quote.py:52-57
    // (test_a_quote_after_a_space_or_bracket_opens_one_past_a_stray_quote):
    // with a stray quote earlier in the answer, after each opener the line's
    // own count decides -> True, parser state ('x'+before+'"', 1) per the Python.
    for before in [' ', '\t', '(', '[', '{', ':', '=', ','] {
        let text = format!("QUOTE = '\"'\nx{before}\"");
        let mut ct = CodeTracker::new();
        ct.track(&text);
        assert_eq!((ct.line.as_str(), ct.dquotes), (format!("x{before}\"").as_str(), 1));
        assert!(ends_in_a_quote(&ct.line, ct.dquotes), "after {before:?}: {:?}", ct.line);
    }
}

#[test]
fn ends_in_a_quote_counts_own_quotes() {
    // Ported from serve/tests/test_marker_in_a_quote.py:60-66
    // (test_the_answer_counts_only_its_own_quotes): a quote the thinking left
    // unpaired and text a call check looked ahead at are not the answer's
    // quotes. These two run through the OutputParser's think/call handling,
    // so the parser's final (line, dquotes, ends_in_a_quote) is taken from
    // the Python: ('* two"', 1, False) and ('* see the <tool_call> tag"', 1, False).
    assert!(!ends_in_a_quote("* two\"", 1));
    let line = format!("* see the {CALL_START} tag\"");
    assert!(!ends_in_a_quote(&line, 1));
}
