// Mutation-hardening tests for `flowtilla_models::parse::OutputParser`
// (task mut-m2c, the survivors of list m2part02).
//
// Every test here drives the PUBLIC `feed`/`finish` surface and asserts on the
// observable events (kind, text, and — where a mutant perturbs it — the
// call `id`), pinning behaviour the corpus leaves free. Each test is written so
// the specific mutant it targets changes at least one asserted value.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::parse::{Event, EventKind, OutputParser, ParserConfig, CALL_END};
use serde_json::{json, Value};

fn kinds(evts: &[Event]) -> Vec<(EventKind, String)> {
    evts.iter().map(|e| (e.kind, e.text.clone())).collect()
}

/// Feed one delta (not final) then finish, returning every event.
fn run(parser: &mut OutputParser, delta: &str) -> Vec<Event> {
    let mut evts = parser.feed(delta, false);
    evts.extend(parser.finish());
    evts
}

/// The `tool_args` pieces of `evts` concatenated: the streamed JSON.
fn streamed(evts: &[Event]) -> String {
    evts.iter()
        .filter(|e| e.kind == EventKind::ToolArgs)
        .map(|e| e.text.as_str())
        .collect()
}

/// A `write(p: string)` tool schema (so `p` streams as a JSON string).
fn tools_str() -> Value {
    json!([{"name": "w", "parameters": {"properties": {
        "p": {"type": "string"}}}}])
}

/// A well-formed call payload for tool `w` with a single string parameter `p`:
/// the `payload` text is wrapped in the parameter open and close tags plus the
/// call open and close tags, so a value parses as a JSON object with key `p`.
fn call(payload: &str) -> String {
    format!("<tool_call>\n<function=w>\n<parameter=p>\n{payload}\n</parameter>\n</function>\n</tool_call>")
}

// ---- py_json_escape: `> 0x7e` at 2864 -------------------------------------

/// `~` is U+007E; Python's `ensure_ascii` keeps it literal and escapes only
/// beyond it. A streamed string value holding `~` proves the boundary is
/// exclusive: `>=` would escape `~` to `\u007e`.
#[test]
fn tilde_is_not_escaped_by_ensure_ascii() {
    let mut parser = OutputParser::new(false, Some(&tools_str()), true);
    parser.feed("<tool_call>\n<function=w>\n<parameter=p>\n", false);
    let evts = parser.feed("a~b", false);
    let joined = streamed(&evts);
    assert!(joined.contains("a~b"), "`~` must survive unescaped, got {joined:?}");
    assert!(!joined.contains("\\u007e"), "`~` must not be escaped, got {joined:?}");
}

// ---- py_float: `!rest.is_empty()` at 2981 ---------------------------------

/// A one-digit exponential value has no fractional remainder, so `py_float`
/// writes `1e-07` with no `.`. Deleting `!` makes it write the stray `1.e-07`.
#[test]
fn py_float_single_digit_exponent_has_no_dot() {
    let mut parser = OutputParser::new(false, None, true);
    let evts = run(&mut parser, &call("1e-7"));
    assert_eq!(streamed(&evts), "{\"p\":1e-07}", "1e-7 prints as 1e-07");
}

// ---- scan_str: `(-1, false)` -> `(1, false)` at 2108 ----------------------

/// A string value with no close tag and no `</parameter`, finalized, is
/// streamed escaped and left open (no closing quote); the `-1` "no end yet"
/// sentinel is what keeps it open. A `(1, false)` reports a fake close after
/// one byte and drops the rest.
#[test]
fn final_string_value_without_close_stays_open() {
    let mut parser = OutputParser::new(false, Some(&tools_str()), true);
    let evts = parser.feed("<tool_call>\n<function=w>\n<parameter=p>\nAB", true);
    assert_eq!(
        streamed(&evts),
        "{\"p\":\"AB",
        "an open string value is streamed escaped and left unclosed"
    );
}

// ---- feed_reasoning: `i > 0` -> `i < 0` at 2552 ---------------------------

/// A `</think>` a sentence quoted inside the thinking is held until the
/// character behind it arrives; the text before the held tag is emitted as
/// reasoning while the tag waits. `i < 0` would swallow that text.
#[test]
fn quoted_think_end_holds_tag_and_emits_text_before_it() {
    let mut parser = OutputParser::new(true, None, false);
    let evts = parser.feed("He said \"</think>", false);
    assert_eq!(
        kinds(&evts),
        vec![(EventKind::Reasoning, "He said \"".to_string())],
        "the text before a held quoted think-end is reasoning"
    );
}

// ---- complete_call: `next_id += 1` -> `*=` at 2723 ------------------------

/// The id source is a counter: successive calls take `...01`, `...02`. A `*=`
/// pins it at `...00` for every call.
#[test]
fn successive_call_ids_increment() {
    let mut parser = OutputParser::new(false, Some(&tools_str()), false);
    let mut events = Vec::new();
    events.extend(parser.feed(&call("one"), false));
    events.extend(parser.feed(&call("two"), false));
    events.extend(parser.finish());
    let ids: Vec<String> = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .map(|e| e.call.as_ref().unwrap().id.clone())
        .collect();
    assert_eq!(
        ids,
        vec!["call_000000000000000000000001", "call_000000000000000000000002"],
        "each completed call takes the next id"
    );
}

// ---- feed_reasoning: `rest.len() <` -> `<=` FUNC_START.len() at 2509 -------

/// A call opener written at the start of a thinking line whose function name
/// has arrived exactly (`<function=` and nothing more) opens the call: the name
/// guard holds only on a *shorter* run. `<=` would hold forever and, at end of
/// stream, the whole opener is flushed as reasoning instead of being opened
/// and then flushed as content.
#[test]
fn full_function_opener_in_thinking_opens_the_call() {
    let mut parser = OutputParser::new(true, None, false);
    let mut evts = parser.feed("x\n<tool_call><function=", false);
    evts.extend(parser.finish());
    assert_eq!(
        kinds(&evts),
        vec![
            (EventKind::Reasoning, "x\n".to_string()),
            (EventKind::Content, "<tool_call><function=".to_string()),
        ],
        "a complete function opener in the thinking opens the call"
    );
}

// ---- finish: `state == Reasoning` -> `!=` at 2797 -------------------------

/// A `</think>` held at the very end of the output (a sentence quoted it, so
/// the parser waits for the character behind it) is the thinking's end, not
/// leftover text: `finish` emits nothing. A `!=` forgets we are still thinking
/// and flushes the held tag as content.
#[test]
fn finish_held_think_close_is_not_flushed_as_text() {
    let mut parser = OutputParser::new(true, None, false);
    parser.feed("q\"</think>", false);
    assert!(
        parser.finish().is_empty(),
        "a held end-of-output think-close ends the thinking silently"
    );
}

// ---- close_scan: `ss == Raw` -> `!= Raw` at 2254 --------------------------

/// A streamed call that its call close ends while the scan sits between
/// parameters (the body text is not a `<parameter=` opener) closes the streamed
/// JSON with a lone `}`. Turning the `Raw` test into `!= Raw` makes
/// `close_scan` dump the leftover window text as a JSON string instead.
#[test]
fn close_scan_between_state_emits_only_a_closing_brace() {
    let cfg = ParserConfig {
        by_id: true,
        ..ParserConfig::default()
    };
    let mut parser = OutputParser::with_config(cfg, false, None, true);
    let mut events = parser.feed(&format!("<tool_call><function=w>garbage{CALL_END}"), false);
    events.extend(parser.finish());
    assert_eq!(
        streamed(&events),
        "{}",
        "a call closed at the between-state closes its JSON with just a brace"
    );
}

// ---- scan_raw: `end < 0` -> `end <= 0` at 2175 ----------------------------

/// A raw (non-string) parameter with an EMPTY value ends at offset 0, so the
/// `end < 0` "no close yet" test is false and the empty value is decoded and
/// streamed. `end <= 0` mistakes offset 0 for "no close" and never streams it.
#[test]
fn empty_raw_value_is_decoded_and_streamed() {
    let tools = json!([{"name": "f", "parameters": {"properties": {"n": {"type": "integer"}}}}]);
    let mut parser = OutputParser::new(false, Some(&tools), true);
    let mut events = parser.feed(
        "<tool_call>\n<function=f>\n<parameter=n></parameter>\n</function>\n</tool_call>",
        false,
    );
    events.extend(parser.finish());
    assert_eq!(
        streamed(&events),
        "{\"n\":\"\"}",
        "an empty raw value streams as the empty JSON string"
    );
}

// ---- feed_track: delete `!` of `!final_` at 2467 --------------------------

/// A non-stream call whose structural close is only decided at end of stream
/// stays in the call state; a final feed with a trailing delta still completes
/// it. Dropping `!final_` makes the (non-stream, un-checked) guard fire on the
/// final feed and swallow the call.
#[test]
fn final_feed_completes_a_call_held_open_across_feeds() {
    let mut parser = OutputParser::new(false, None, false);
    let first = parser.feed(
        "<tool_call>\n<function=f>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>",
        false,
    );
    assert!(
        first.is_empty(),
        "the call is held while a structural close is undecided"
    );
    let second = parser.feed("\n", true);
    assert_eq!(
        kinds(&second),
        vec![(EventKind::ToolCall, String::new())],
        "the final feed completes the held call"
    );
}

// ---- feed_track: delete `!` of `!call.check` at 2470:61 -------------------

/// A non-stream call whose close is already tracked (`call.check` true) must run
/// the scan on an empty delta and complete the call. With `by_id` the buffer's
/// close tag is a decided close, so an empty delta finalizes it. Dropping `!`
/// inverts the `check` negand so a checked call is silently held instead.
#[test]
fn empty_delta_completes_a_tracked_by_id_call() {
    let cfg = ParserConfig {
        by_id: true,
        ..ParserConfig::default()
    };
    let mut parser = OutputParser::with_config(cfg, false, None, false);
    parser.feed("<tool_call><function=f>", false);
    // Re-enter the buffer already containing the close: check = has_end = true.
    parser.set_buf("<function=f>\n<parameter=a>\nhi\n</parameter\n</function>\n</tool_call>".to_string());
    let events = parser.feed("", false);
    assert_eq!(
        kinds(&events),
        vec![(EventKind::ToolCall, String::new())],
        "an empty delta completes the tracked call whose close is decided"
    );
}

// ---- feed_track: `delete !` (stream_tools) at 2470:23 ---------------------

/// `set_buf` in the `Call` state re-derives the tag scans but streams
/// nothing, and with no call close in the new text it leaves `check` false.
/// A following empty, non-final delta must still reach `feed_call`, whose
/// stream `scan` sends the re-entered argument text. Deleting the `!` before
/// `self.scan.stream_tools` returns early exactly here and streams nothing.
#[test]
fn empty_delta_streams_a_re_entered_buffer() {
    let mut parser = OutputParser::new(false, Some(&tools_str()), true);
    let opened = parser.feed("<tool_call>\n<function=w>\n", false);
    assert_eq!(streamed(&opened), "{", "the call opens its arguments object");
    let old = parser.buf().to_string();
    parser.set_buf(format!("{old}<parameter=p>\nhello"));
    let evts = parser.feed("", false);
    assert_eq!(
        streamed(&evts),
        "\"p\":\"hello",
        "an empty delta streams the text set_buf re-entered"
    );
}

// ---- scan_str: `||` -> `&&` at 2099:58 ----------------------------------

/// `set_buf` in the `Str` state clears `scan.view`, so `feed_track` stops
/// tracking `param.has_end` and a later `</parameter>` reaches `scan_str` only
/// through `rest().contains(PARAM_END)`. With `&&` that check needs the stale
/// `has_end` too, so the close tags leak into the streamed value.
#[test]
fn param_close_after_set_buf_is_held_not_streamed() {
    let mut parser = OutputParser::new(false, Some(&tools_str()), true);
    let first = parser.feed("<tool_call>\n<function=w>\n<parameter=p>\nab", false);
    assert_eq!(streamed(&first), "{\"p\":\"ab");
    let same = parser.buf().to_string();
    parser.set_buf(same);
    let evts = parser.feed("\n</parameter>\n</function>\n</tool_call>", false);
    assert_eq!(
        streamed(&evts),
        "",
        "the close tags are held, not streamed as value text"
    );
}

// ---- feed_track: `||` -> `&&` at 2442:42 ---------------------------------

/// A quoted `<function=...>` opener inside a string value makes the scan wait
/// for more tags (`param.wait_tags`). A delta whose only tracked tag is a
/// `</parameter>` (no call close, no call opener) must clear that wait so the
/// same feed decides the next tag. With `&&` the wait sticks and the feed
/// streams nothing.
#[test]
fn param_close_alone_releases_a_tag_wait() {
    let tools = json!([{"name": "w", "parameters": {"properties": {
        "p": {"type": "string"}, "q": {"type": "string"}}}}]);
    let mut parser = OutputParser::new(false, Some(&tools), true);
    parser.feed(
        "<tool_call>\n<function=w>\n<parameter=p>\n<function=g>\n<parameter=x>\n1\n</parameter>\n",
        false,
    );
    let evts = parser.feed("</function>\n</parameter>\n<parameter=q>\nv", false);
    assert_eq!(
        streamed(&evts),
        "\\n</parameter>\\n</function>\",\"q\":\"v",
        "the lone </parameter> releases the wait and the next tag is decided"
    );
}

// ---- feed_track: `||` -> `&&` at 2442:58 ---------------------------------

/// The same quoted-opener wait as 2442:42, released this time by a delta that
/// brings only a call close: the held value text is streamed in that feed.
/// With `got_call_end && got_call_start` the wait sticks until `finish`.
#[test]
fn call_close_alone_releases_a_tag_wait() {
    let mut parser = OutputParser::new(false, Some(&tools_str()), true);
    parser.feed(
        "<tool_call>\n<function=w>\n<parameter=p>\n<function=g>\n<parameter=x>\n1\n</parameter>\n",
        false,
    );
    let evts = parser.feed("</tool_call>", false);
    assert_eq!(
        streamed(&evts),
        "\\n</parameter>\\n</tool_call>",
        "the lone call close releases the wait and streams the held text"
    );
}

// ---- feed_call: `i < 0` -> `i <= 0` at 2702 -------------------------------

/// A close tag found at offset 0 (an empty call body) is a found close, so
/// `feed_call` must fall through and flush it as content. `i <= 0` treats the
/// offset-0 close as "no close yet" and holds it.
#[test]
fn empty_call_body_closed_at_offset_zero_flushes_as_content() {
    let cfg = ParserConfig {
        by_id: true,
        ..ParserConfig::default()
    };
    let mut parser = OutputParser::with_config(cfg, false, None, false);
    let events = parser.feed("<tool_call></tool_call>", false);
    assert_eq!(
        kinds(&events),
        vec![(EventKind::Content, "<tool_call></tool_call>".to_string())],
        "a body closed at offset 0 is flushed as content, not held"
    );
}

// ---- quoted_think_end: `==` -> `!=` in the trim predicate at 2300:37 ------

/// A `</think>` inside a quoted line whose only whitespace is a TAB: the
/// original trims space AND tab (leaving `"...` non-empty, so the guard fires
/// and the tag is a quoted example the thinking writes). The mutated predicate
/// trims every non-space, so a space-less line empties, the guard is skipped,
/// and the parser wrongly ends the thinking. The tell: text after the tag stays
/// reasoning (original) rather than becoming content (mutant).
#[test]
fn quoted_think_end_with_a_tab_holds_the_thinking() {
    let mut parser = OutputParser::new(true, None, false);
    // `"a` + TAB + `</think>` + a typed `\n` escape + `Z` (all on one line).
    let first = parser.feed("\"a\t</think>\\nZ", false);
    assert!(
        first
            .iter()
            .any(|e| e.kind == EventKind::Reasoning && e.text.contains("</think>")),
        "a tab-only-whitespace quoted think-end is kept as reasoning, got {:?}",
        kinds(&first)
    );
    let second = parser.feed("MORE", false);
    assert_eq!(
        kinds(&second),
        vec![(EventKind::Reasoning, "MORE".to_string())],
        "the thinking is not ended, so more text is still reasoning"
    );
}
