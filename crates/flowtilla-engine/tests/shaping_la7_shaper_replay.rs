//! The run-8b one-pass replay, split out of `shaping_la7_shaper.rs` in
//! run 8g by the concern of its test groups: `on_token` replays every
//! one-pass corpus session and the opening plus the returned events equal
//! the corpus's opening and pass-0 events. The corpus reader, the shape
//! gate and the config mapping are shared through
//! `data/shaping_la7/shaper_read.rs`, the event texts through
//! `data/shaping_la7/shaper_events.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// ---------------------------------------------------------------- run 8b ----

use flowtilla_engine::shaping::Action;
use flowtilla_models::byte_tok::ByteTokenizer;
use serde_json::Value;

#[path = "data/shaping_la7/shaper_read.rs"]
mod shaper_read;
use shaper_read::{as_i64, as_ids, as_obj, as_str, corpus, field, mapping, skip_reason, Mapping};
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

/// The one-pass sessions the replay feeds through `on_token` (run 8b): the
/// corpus minus its overflow (no pass), multi-pass and zero-pass sessions.
const ONE_PASS_REPLAYED: usize = 26;

/// The corpus events a one-pass `on_token` replay owes: the opening events
/// (the corpus tags them `extras`; they precede every `{"pass": 0}` event),
/// then the events tagged `{"pass": 0}`, in order. Extras events AFTER the
/// first pass-0 event are the close of run 8c and not compared; with NO
/// pass-0 event there is no boundary to tell opening extras from a close
/// extras, so the replay compares none (a held forced opening emits nothing
/// anyway).
fn corpus_opening_and_pass0(events: &[Value], line: usize) -> Vec<String> {
    let has_pass0 = events.iter().any(|v| {
        let ev = as_obj(v, line, "an event");
        field(ev, "kind", line, "an event's kind") == "event"
            && as_obj(field(ev, "tag", line, "an event's tag"), line, "an event tag")
                .get("pass")
                .and_then(Value::as_i64)
                == Some(0)
    });
    let mut out = Vec::new();
    let mut saw_pass0 = false;
    for v in events {
        let ev = as_obj(v, line, "an event");
        if field(ev, "kind", line, "an event's kind") != "event" {
            continue;
        }
        let tag = as_obj(field(ev, "tag", line, "an event's tag"), line, "an event tag");
        if tag.get("pass").and_then(Value::as_i64) == Some(0) {
            saw_pass0 = true;
        } else if !(has_pass0 && tag.contains_key("extras") && !saw_pass0) {
            continue;
        }
        out.push(corpus_event_text(ev, line));
    }
    out
}

/// `on_token` replays every one-pass session: after `new`/`begin_pass` (and
/// `on_settled_cap` where the pass settled), the pass's yielded tokens go
/// through `on_token`, and the opening events plus every Step's events, in
/// order, equal the corpus's opening (extras-tagged, pre-token) and pass-0
/// events. Forced openings stream their `tool_start`/`tool_args` straight
/// out of `new`.
/// When the pass did not drain
/// the Python broke somewhere: `EndPass` comes exactly at the last yielded
/// token, and never on a drained one. A `SoftStop` answers at most once per
/// pass (a session may answer none: the corpus's one-pass sessions never
/// reach the soft branch). The skip list cannot name a one-pass session
/// (the one patched session has nine passes), and the replayed count is
/// pinned.
#[test]
fn one_pass_sessions_replay_through_on_token() {
    let (_header, sessions) = corpus();
    let tok = ByteTokenizer::new();
    let mut skipped = 0;
    let mut replayed = 0;
    for (line, session) in &sessions {
        let name = as_str(field(session, "name", *line, "a session"), *line, "a session name");
        let inputs = as_obj(field(session, "inputs", *line, "the inputs"), *line, "inputs");
        let passes = field(session, "passes", *line, "a session's passes")
            .as_array()
            .expect("the passes array");
        if passes.len() != 1 {
            continue;
        }
        if skip_reason(name, inputs).is_some() {
            skipped += 1;
            continue;
        }
        let p0 = as_obj(&passes[0], *line, "pass 0");
        let Mapping { cfg, tools } = mapping(name, *line, session);
        let (mut shaper, opening) = start(cfg, &tok, tools.as_ref());
        let _plan = shaper.begin_pass();
        if let Some(v) = p0.get("settled").filter(|v| !v.is_null()) {
            let pair = v.as_array().expect("settled is a pair");
            let counted = as_i64(&pair[0], *line, "the settled count");
            let engine_cap = as_i64(&pair[1], *line, "the settled max_new");
            shaper
                .on_settled_cap(counted, engine_cap)
                .unwrap_or_else(|e| panic!("line {line} ({name}): the settle: {e}"));
        }
        let yielded = as_ids(
            field(p0, "yielded", *line, "a pass's yielded"),
            *line,
            "the yielded ids",
        );
        let mut got: Vec<String> = opening.iter().map(rust_event_text).collect();
        let mut end_at: Option<usize> = None;
        let mut soft = 0;
        for (k, t) in yielded.iter().enumerate() {
            let step = shaper
                .on_token(*t)
                .unwrap_or_else(|e| panic!("line {line} ({name}): on_token token {k}: {e}"));
            got.extend(step.events.iter().map(rust_event_text));
            match step.action {
                Action::Continue => {}
                Action::SoftStop => soft += 1,
                Action::EndPass => {
                    assert!(end_at.is_none(), "line {line} ({name}): a second EndPass at token {k}");
                    end_at = Some(k);
                }
            }
        }
        assert!(soft <= 1, "line {line} ({name}): SoftStop is returned once per pass");
        let drained = field(p0, "drained", *line, "a pass's drained")
            .as_bool()
            .expect("drained is a bool");
        if drained {
            assert_eq!(end_at, None, "line {line} ({name}): a drained pass never breaks");
        } else {
            assert_eq!(
                end_at,
                Some(yielded.len() - 1),
                "line {line} ({name}): EndPass at exactly the last yielded token"
            );
        }
        assert_eq!(
            got,
            corpus_opening_and_pass0(
                field(session, "events", *line, "a session's events")
                    .as_array()
                    .expect("the events array"),
                *line,
            ),
            "line {line} ({name}): the opening plus the returned events equal the corpus's opening and pass-0 events"
        );
        replayed += 1;
    }
    assert_eq!(
        skipped, 0,
        "no one-pass session is skipped: the pinned skip has nine passes"
    );
    assert_eq!(replayed, ONE_PASS_REPLAYED, "the replayed one-pass sessions, pinned");
}
