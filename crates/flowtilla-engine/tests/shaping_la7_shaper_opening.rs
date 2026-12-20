//! The forced openings, split out of `shaping_la7_shaper.rs` in run 8g by
//! the concern of its test groups: `opening_events_match_the_corpus` asserts
//! the forced-without-thinking opening equals the corpus's events before the
//! first engine token. The corpus reader, the shape gate and the config
//! mapping are shared through `data/shaping_la7/shaper_read.rs`, the event
//! texts through `data/shaping_la7/shaper_events.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_models::byte_tok::ByteTokenizer;
use serde_json::Value;

#[path = "data/shaping_la7/shaper_read.rs"]
mod shaper_read;
use shaper_read::{as_obj, as_str, corpus, field, mapping, skip_reason, Mapping};
#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
#[path = "data/shaping_la7/shaper_start.rs"]
mod shaper_start;
use shaper_start::start;
#[path = "data/shaping_la7/shaper_events.rs"]
mod shaper_events;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_events::{corpus_event_text, rust_event_text};

/// The opening events of the forced-without-thinking sessions equal the
/// corpus's extras-tagged events that precede its first `{"pass": 0, "k"}`
/// event: the generator tags everything the server writes before the first
/// engine token `extras`, and the opening is written before the engine
/// starts. A short force (`<tool_call>\n`) tags nothing and emits nothing;
/// a force that completes a call header streams `tool_start`/`tool_args`.
/// With no `{"pass": 0, "k"}` event there is no boundary to tell the opening
/// extras from a close extras, so the opening is only pinned empty there.
#[test]
fn opening_events_match_the_corpus() {
    let (_header, sessions) = corpus();
    let tok = ByteTokenizer::new();
    let mut forced = 0;
    for (line, session) in &sessions {
        let name = as_str(field(session, "name", *line, "a session"), *line, "a session name");
        let inputs = as_obj(field(session, "inputs", *line, "the inputs"), *line, "inputs");
        if skip_reason(name, inputs).is_some() {
            continue;
        }
        for ev in field(session, "events", *line, "a session's events")
            .as_array()
            .expect("the events array")
        {
            let ev = as_obj(ev, *line, "an event");
            let tag = as_obj(field(ev, "tag", *line, "an event tag"), *line, "an event tag");
            let kind = field(ev, "kind", *line, "an event kind");
            if kind == "event" {
                let is_engine = tag.contains_key("k") || tag.contains_key("extras") || tag.contains_key("finish");
                let pre_token = tag.get("k").and_then(Value::as_i64).is_some_and(|k| k < 0);
                assert!(is_engine, "line {line} ({name}): an event with no engine tag: {tag:?}");
                assert!(
                    !pre_token,
                    "line {line} ({name}): an event before the first engine token: the opening must carry it: {ev:?}"
                );
            }
        }
        if inputs.get("force").is_some_and(|v| !v.is_null()) && !inputs["thinking"].as_bool().expect("thinking") {
            forced += 1;
            let Mapping { cfg, tools } = mapping(name, *line, session);
            let (_shaper, opening) = start(cfg, &tok, tools.as_ref());
            let mut want: Vec<String> = Vec::new();
            let mut saw_token_tagged = false;
            for ev in field(session, "events", *line, "a session's events")
                .as_array()
                .expect("the events array")
            {
                let ev = as_obj(ev, *line, "an event");
                if field(ev, "kind", *line, "an event kind") != "event" {
                    continue;
                }
                let tag = as_obj(field(ev, "tag", *line, "an event tag"), *line, "an event tag");
                if tag.contains_key("k") {
                    saw_token_tagged = true;
                    break;
                }
                if tag.contains_key("extras") {
                    want.push(corpus_event_text(ev, *line));
                }
            }
            if !saw_token_tagged {
                want.clear();
            }
            assert_eq!(
                opening.iter().map(rust_event_text).collect::<Vec<_>>(),
                want,
                "line {line} ({name}): the forced opening must emit the corpus's pre-token events"
            );
        }
    }
    assert_eq!(forced, 4, "the corpus has four forced-without-thinking sessions");
}
