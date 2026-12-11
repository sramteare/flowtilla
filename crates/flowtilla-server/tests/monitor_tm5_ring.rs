//! TM5 (lane F): the monitor ring replayed against the Python goldens of
//! `serve/monitor.py` (basalt @ 0db0a4faa), plus the ring-level properties the
//! task names (record cap, clear keeping in-flight, newest-first snapshot,
//! character-wise truncation, the disabled switch, per-field caps, the flood).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod monitor_tm5_harness;

use flowtilla_server::telemetry::monitor::{
    Api, MonitorConfig, MonitorRing, Truncations, CHARS, RECORDS, TOOLS, TOOL_CALLS, TOOL_PARAMS, TOOL_TEXT,
};
use flowtilla_server::telemetry::monitor::{Stamp, StreamItem};
use serde_json::{json, Value};

use monitor_tm5_harness::{check_case, load_cases, replay, rust_differs};

/// The fewest golden cases the replay must see: a case file that goes missing or
/// is renamed would otherwise shrink the loop and still pass.
const MIN_CASES: usize = 19;

/// Python: `serve/monitor.py` 83-322 - every recorded case replayed through
/// the Rust ring must answer the Python's own results, as values and as the
/// exact `json.dumps(..., ensure_ascii=False)` text.
///
/// A case marked `rust_differs` (its input cannot be carried losslessly on the
/// Rust side) must still differ, and only inside the keys its marker names.
#[test]
fn monitor_tm5_golden_replay_matches_python() {
    let cases = load_cases();
    assert!(
        cases.len() >= MIN_CASES,
        "{} golden cases, expected at least {MIN_CASES}",
        cases.len()
    );
    let mut problems = Vec::new();
    for (name, case) in &cases {
        let got = replay(case);
        let diffs = check_case(name, case, &got);
        match rust_differs(case) {
            None => problems.extend(diffs),
            Some((reason, keys)) => {
                assert!(
                    !diffs.is_empty(),
                    "{name} is marked rust_differs ({reason}) but the replay matches it"
                );
                for diff in &diffs {
                    // The marker's keys name result paths EXACTLY (case 16's is
                    // `detail.input`): a diff at any other field of the case -
                    // `detail.usage`, a sibling result, a length or a missing
                    // result - is outside the marker and fails here, so every
                    // other field stays compared.
                    let path = diff_path(name, diff);
                    assert!(
                        path.is_some_and(|path| keys.iter().any(|key| path == key.as_str()
                            || path.starts_with(&format!("{key}."))
                            || path.starts_with(&format!("{key}[")))),
                        "{name}: {diff} is outside the keys {keys:?} its marker documents ({reason})"
                    );
                }
            }
        }
    }
    assert!(
        problems.is_empty(),
        "{} problem(s):\n{}",
        problems.len(),
        problems.join("\n")
    );
}

/// The result path a diff names: `check_case` writes `{name}/{path}: ...` (the
/// `{name}: N results` count diff names no path), so the marker's keys - exact
/// paths - match against this and nothing else.
fn diff_path<'a>(name: &str, diff: &'a str) -> Option<&'a str> {
    let rest = diff.strip_prefix(name)?.strip_prefix('/')?;
    let (path, _) = rest.split_once(": ")?;
    Some(path)
}

/// Python: `serve/monitor.py` 15, 92-115 - a 105th record pushes out the
/// oldest; the ring holds `RECORDS` and no more.
#[test]
fn monitor_tm5_ring_keeps_exactly_the_last_records() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    for i in 0..105_u32 {
        let id = format!("r{i:011}");
        ring.begin(
            &id,
            "/v1/chat/completions",
            &json!({"model": "m"}),
            Stamp {
                unix: 1000.25 + f64::from(i) * 0.25,
                counter: 10.0 + f64::from(i),
            },
        );
        ring.finish(
            &id,
            Stamp {
                unix: 1000.5 + f64::from(i) * 0.25,
                counter: 10.5 + f64::from(i),
            },
            None,
        );
    }
    assert_eq!(ring.len(), RECORDS);
    let ids: Vec<&str> = ring.records().iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids[0], "r00000000005");
    assert_eq!(ids[99], "r00000000104");
    assert!(ring.records()[0]
        .started_at
        .partial_cmp(&(1000.25 + 5.0 * 0.25))
        .is_some_and(std::cmp::Ordering::is_eq));
}

/// Python: `serve/monitor.py` 117-125 - `clear` forgets the finished records,
/// keeps the in-flight ones until they finish, and counts what remains.
#[test]
fn monitor_tm5_clear_forgets_finished_and_keeps_in_flight() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    ring.begin(
        "a00000000001",
        "/p",
        &json!({"model": "m"}),
        Stamp {
            unix: 1.25,
            counter: 1.0,
        },
    );
    ring.begin(
        "b00000000002",
        "/p",
        &json!({"model": "m"}),
        Stamp {
            unix: 1.5,
            counter: 2.0,
        },
    );
    ring.reply("a00000000001", 200, &json!({"ok": true}));
    ring.finish(
        "a00000000001",
        Stamp {
            unix: 1.75,
            counter: 2.5,
        },
        None,
    );

    assert_eq!(ring.clear(), 1);
    assert_eq!(ring.len(), 1);
    assert_eq!(ring.records()[0].id, "b00000000002");
    assert_eq!(ring.records()[0].state, "queued");

    ring.finish(
        "b00000000002",
        Stamp {
            unix: 2.0,
            counter: 3.0,
        },
        None,
    );
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.clear(), 0);
    assert_eq!(
        ring.snapshot(0, None).expect("snapshot")["requests"]
            .as_array()
            .expect("requests")
            .len(),
        0
    );
}

/// Python: `serve/monitor.py` 298-322 - the snapshot lists this model's
/// records newest first (the begin order reversed, not a `started_at` sort).
#[test]
fn monitor_tm5_snapshot_lists_records_newest_first() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    for (i, id) in ["n00000000001", "n00000000002", "n00000000003"].iter().enumerate() {
        let step = 1000.25 + f64::from(u32::try_from(i).expect("index")) * 0.25;
        ring.begin(
            id,
            "/p",
            &json!({"model": "m"}),
            Stamp {
                unix: step,
                counter: 10.0 + f64::from(u32::try_from(i).expect("index")),
            },
        );
    }
    let snapshot = ring.snapshot(0, None).expect("snapshot");
    let ids: Vec<&str> = snapshot["requests"]
        .as_array()
        .expect("requests")
        .iter()
        .map(|r| r["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, ["n00000000003", "n00000000002", "n00000000001"]);
    let by_id = ring.snapshot(0, Some("n00000000002")).expect("detail");
    assert_eq!(by_id["id"], "n00000000002");
    assert!(ring.snapshot(0, Some("ghost0000000")).is_none());
}

/// Python: `serve/monitor.py` 315-322 - `snapshot` with an id walks the records
/// newest first, so the id `eat`/`reply`/`finish` resolve must take the newest
/// record sharing an id too, not the oldest: the ring does not enforce unique
/// ids, and the two reads have to agree on which record an id names.
#[test]
fn monitor_tm5_an_id_resolves_to_the_newest_record() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    for (path, unix, counter) in [("/first", 1.0, 1.0), ("/second", 2.0, 2.0)] {
        ring.begin("s00000000001", path, &json!({"model": "m"}), Stamp { unix, counter });
    }
    assert_eq!(ring.len(), 2, "the ring keeps both records that share the id");
    ring.reply("s00000000001", 200, &json!({"which": "second"}));
    let detail = ring.snapshot(0, Some("s00000000001")).expect("detail");
    assert_eq!(detail["path"], "/second");
    assert_eq!(detail["response"], "{\"which\": \"second\"}");
    assert_eq!(ring.records()[0].response, "", "the oldest record stays untouched");
    assert_eq!(ring.records()[1].response, "{\"which\": \"second\"}");
}

/// Python: `serve/monitor.py` 245-247 - `first_token_s` is the chunk's own
/// `perf_counter` minus the record's OWN `_clock` (set at its `begin`, 114). A
/// chunk for an earlier request is measured against that request's begin, never
/// against a counter another request's `begin` moved the ring to.
#[test]
fn monitor_tm5_first_token_uses_the_records_own_clock() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    ring.begin(
        "a00000000001",
        "/p",
        &json!({"model": "m"}),
        Stamp {
            unix: 10.0,
            counter: 10.0,
        },
    );
    ring.begin(
        "b00000000002",
        "/p",
        &json!({"model": "m"}),
        Stamp {
            unix: 20.0,
            counter: 20.0,
        },
    );
    // A's first token arrives at counter 25: 25 - 10 = 15.0 for A. B's begin at
    // counter 20 must not leak into A's measurement.
    ring.eat(
        "a00000000001",
        flowtilla_server::telemetry::monitor::Api::Openai,
        &StreamItem::Json(&json!({"choices": [{"delta": {"content": "x"}}]})),
        Stamp {
            unix: 25.0,
            counter: 25.0,
        },
    );
    let detail = ring.snapshot(0, Some("a00000000001")).expect("detail");
    assert_eq!(detail["first_token_s"], 15.0);
}

/// One `responses`-API output part of a finished reply (`serve/monitor.py` 293).
fn function_call(id: &str) -> Value {
    json!({"type": "function_call", "call_id": id, "name": "f", "arguments": "{}"})
}

/// Python: `serve/monitor.py` 288-296 `_replied_calls` - the `content` and
/// `output` loops are independent of each other and of `choices`: a non-empty
/// string or dict walked there yields nothing (its items are not dicts) and the
/// walk carries on to the next key, while a truthy scalar makes `for ... in`
/// raise and ends the generator where it stands.
#[test]
fn monitor_tm5_replied_calls_walk_past_a_content_that_is_not_a_list() {
    let tool_use = json!({"type": "tool_use", "id": "u1", "name": "u", "input": {}});
    let cases: Vec<(Value, Vec<&str>)> = vec![
        // a text `content`: Python walks its characters, none of them a block
        (json!({"content": "hello", "output": [function_call("c1")]}), vec!["c1"]),
        // a dict `content`: Python walks its keys
        (
            json!({"content": {"a": 1}, "output": [function_call("c2")]}),
            vec!["c2"],
        ),
        // an empty `content` is falsy: `or []` gives no loop at all
        (json!({"content": "", "output": [function_call("c3")]}), vec!["c3"]),
        // a list `content` with a `tool_use` block, then the `output` part
        (
            json!({"content": [tool_use.clone()], "output": [function_call("c4")]}),
            vec!["u1", "c4"],
        ),
        // a truthy scalar: `for block in 5` raises, the `output` loop never runs
        (json!({"content": 5, "output": [function_call("c5")]}), vec![]),
        // no `content` key at all
        (json!({"output": [function_call("c6")]}), vec!["c6"]),
        // the same walk on the `output` side: a text there ends the walk
        (json!({"content": [tool_use], "output": "text"}), vec!["u1"]),
    ];
    for (index, (obj, expected)) in cases.into_iter().enumerate() {
        let id = format!("w{index:011}");
        let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
        ring.begin(
            &id,
            "/p",
            &json!({"model": "m"}),
            Stamp {
                unix: 1.0,
                counter: 1.0,
            },
        );
        ring.reply(&id, 200, &obj);
        let detail = ring.snapshot(0, Some(id.as_str())).expect("detail");
        let calls = detail["tool_calls"].as_array().expect("tool_calls");
        let ids: Vec<Option<&str>> = calls.iter().map(|call| call["id"].as_str()).collect();
        assert_eq!(
            ids,
            expected.into_iter().map(Some).collect::<Vec<_>>(),
            "the reply {obj}"
        );
    }
}

/// Python: `serve/monitor.py` 143-147 - `finish` fills `timings` from the
/// service only when the record's own is empty (`if not record["timings"]`), so
/// a non-empty `timings` that is not a dict survives the finish.
#[test]
fn monitor_tm5_finish_keeps_a_timings_that_is_not_empty() {
    let last = json!({"generated": 5, "decode_ms": 50.0});
    for (id, timings, expected) in [
        // a non-dict `timings` on a chunk: truthy, so `finish` leaves it alone
        ("k00000000001", json!("fast"), json!("fast")),
        // an empty one is falsy and never recorded, so `finish` fills it in
        (
            "k00000000002",
            json!(""),
            json!({"generated": 5, "decode_ms": 50.0, "predicted_per_second": 100.0}),
        ),
    ] {
        let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
        ring.begin(
            id,
            "/p",
            &json!({"model": "m"}),
            Stamp {
                unix: 1.0,
                counter: 1.0,
            },
        );
        ring.eat(
            id,
            Api::Openai,
            &StreamItem::Json(&json!({"choices": [{"delta": {"content": "hi"}}], "timings": timings})),
            Stamp {
                unix: 1.5,
                counter: 1.5,
            },
        );
        ring.finish(
            id,
            Stamp {
                unix: 2.0,
                counter: 2.0,
            },
            Some(&last),
        );
        let detail = ring.snapshot(0, Some(id)).expect("detail");
        assert_eq!(detail["timings"], expected, "the chunk's timings {timings}");
    }
}

/// Python: `serve/monitor.py` 27-31 `_line` - `" ".join(str(value or "").split())`
/// splits on Python's whitespace set, the Unicode one plus U+001C-U+001F (the
/// file, group, record and unit separators), which Rust's `is_whitespace` omits.
#[test]
fn monitor_tm5_a_line_splits_on_every_python_whitespace() {
    let description = "one\x1ctwo\x1dthree\x1efour\x1cfive\tsix\nseven\u{a0}eight\u{85}nine";
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    ring.begin(
        "l00000000001",
        "/p",
        &json!({"model": "m", "tools": [{"type": "function", "function": {
            "name": "f", "description": description}}]}),
        Stamp {
            unix: 1.0,
            counter: 1.0,
        },
    );
    let detail = ring.snapshot(0, Some("l00000000001")).expect("detail");
    let tools = detail["tools"].as_array().expect("tools");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["description"], "one two three four five six seven eight nine");
}

/// Python: `serve/monitor.py` 23-24 - `_truncate` cuts at `CHARS` CHARACTERS
/// (`len(value) > CHARS` over code points), never bytes: 131_100 `é` (which
/// are 262_200 UTF-8 bytes) keep 131_072 `é`, not 65_536.
#[test]
fn monitor_tm5_truncate_counts_characters_not_bytes() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    ring.begin(
        "u00000000001",
        "/p",
        &json!({"model": "m", "p": "é".repeat(CHARS + 28)}),
        Stamp {
            unix: 1.25,
            counter: 1.0,
        },
    );
    let detail = ring.snapshot(0, Some("u00000000001")).expect("detail");
    let input = detail["input"].as_str().expect("input");
    assert!(detail["input_truncated"].as_bool().expect("truncated"));
    assert_eq!(input.chars().count(), CHARS);
    let wide = input.chars().filter(|c| *c == 'é').count();
    assert!(input.starts_with("{\n  \"model\": \"m\""));
    assert_eq!(input.len(), CHARS + wide);
    assert!(input.ends_with('é'));
    assert!(wide > CHARS - 64);
}

/// USER (2026-12-10): the monitor is on by default; one switch turns it off.
/// A disabled ring records nothing at all and the snapshot stays as the
/// Python's with no records.
#[test]
fn monitor_tm5_disabled_ring_records_nothing() {
    assert!(MonitorConfig::default().enabled, "on by default");
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig { enabled: false });
    assert!(!ring.is_enabled());
    ring.begin(
        "d00000000001",
        "/p",
        &json!({"model": "m", "stream": true}),
        Stamp {
            unix: 1.25,
            counter: 1.0,
        },
    );
    ring.eat(
        "d00000000001",
        flowtilla_server::telemetry::monitor::Api::Openai,
        &StreamItem::Json(&json!({"choices": [{"delta": {"content": "x"}}]})),
        Stamp {
            unix: 1.5,
            counter: 1.5,
        },
    );
    ring.reply("d00000000001", 200, &json!({"ok": true}));
    ring.finish(
        "d00000000001",
        Stamp {
            unix: 2.25,
            counter: 2.0,
        },
        None,
    );
    assert_eq!(ring.len(), 0);
    assert!(ring.is_empty());
    assert_eq!(ring.clear(), 0);
    assert_eq!(
        ring.snapshot(7, None).expect("snapshot"),
        json!({"requests": [], "in_flight": 7})
    );
    assert!(ring.snapshot(0, Some("d00000000001")).is_none());
}

/// Every record field is bounded on its own: `CHARS` characters per text
/// field, `TOOLS` tools, `TOOL_PARAMS` parameters, `TOOL_TEXT` characters per
/// one-line description, `TOOL_CALLS` calls.
/// Python: `serve/monitor.py` 15-20, 23-80.
#[test]
fn monitor_tm5_every_record_field_stays_under_its_cap() {
    let mut tools = Vec::new();
    for t in 0..(TOOLS + 13) {
        let mut props = serde_json::Map::new();
        for p in 0..(TOOL_PARAMS + 12) {
            props.insert(
                format!("p{p}"),
                json!({"type": "string", "description": "d ".repeat(150)}),
            );
        }
        tools.push(json!({"type": "function", "function": {
            "name": format!("t{t}"),
            "description": "x y\nz ".repeat(120),
            "parameters": {"type": "object", "properties": props, "required": ["p1"]},
        }}));
    }
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    ring.begin(
        "f00000000001",
        "/p",
        &json!({"model": "m", "stream": true, "prompt": "é".repeat(CHARS + 10), "tools": tools}),
        Stamp {
            unix: 1.25,
            counter: 1.0,
        },
    );
    let eat_stamp = Stamp {
        unix: 1.5,
        counter: 1.5,
    };
    for c in 0..(TOOL_CALLS + 17) {
        ring.eat(
            "f00000000001",
            flowtilla_server::telemetry::monitor::Api::Openai,
            &StreamItem::Json(&json!({"choices": [{"delta": {
                "content": if c == 0 { "č".repeat(CHARS + 3) } else { String::new() },
                "reasoning_content": if c == 0 { "r".repeat(CHARS + 3) } else { String::new() },
                "tool_calls": [{"index": c, "id": format!("c{c}"), "function": {"name": "f", "arguments": if c == 0 { "日".repeat(CHARS + 5) } else { format!("a{c}") }}}]
            }}]})),
            eat_stamp,
        );
    }
    ring.reply("f00000000001", 200, &json!({"body": "ü".repeat(CHARS + 40)}));
    ring.finish(
        "f00000000001",
        Stamp {
            unix: 2.25,
            counter: 2.0,
        },
        None,
    );

    let record = &ring.records()[0];
    assert_eq!(record.input.chars().count(), CHARS);
    assert_eq!(record.output.chars().count(), CHARS);
    assert_eq!(record.reasoning.chars().count(), CHARS);
    assert_eq!(record.response.chars().count(), CHARS);
    assert_eq!(record.tools.len(), TOOLS);
    for tool in &record.tools {
        let tool = tool.as_object().expect("tool");
        assert_eq!(tool["description"].as_str().expect("desc").chars().count(), TOOL_TEXT);
        let params = tool["params"].as_array().expect("params");
        assert_eq!(params.len(), TOOL_PARAMS);
        for param in params {
            assert!(param["description"].as_str().expect("pdesc").chars().count() <= TOOL_TEXT);
        }
    }
    assert_eq!(record.tool_calls.len(), TOOL_CALLS);
    assert!(record.truncated.has(Truncations::TOOL_CALLS));
    for call in &record.tool_calls {
        assert!(call.arguments.chars().count() <= CHARS);
    }
}

/// 10 000 begin/finish pairs: the ring keeps exactly 100 (the last 100), the
/// dropped ones finish as no-ops, and the whole stays bounded.
#[test]
fn monitor_tm5_flood_of_10_000_requests_keeps_exactly_100() {
    let mut ring = MonitorRing::new(json!("m"), MonitorConfig::default());
    let body = json!({"model": "m", "p": "abc".repeat(700)});
    for i in 0..10_000_u32 {
        let id = format!("f{i:011}");
        let step = f64::from(i);
        ring.begin(
            &id,
            "/p",
            &body,
            Stamp {
                unix: 1.25 + step * 0.25,
                counter: 10.0 + step,
            },
        );
        ring.reply(&id, 200, &json!({"ok": true}));
        ring.finish(
            &id,
            Stamp {
                unix: 1.5 + step * 0.25,
                counter: 10.5 + step,
            },
            None,
        );
    }
    assert_eq!(ring.len(), RECORDS);
    assert_eq!(ring.records()[0].id, format!("f{:011}", 9900));
    assert_eq!(ring.records()[99].id, format!("f{:011}", 9999));
    for record in ring.records() {
        assert_eq!(record.state, "completed");
        assert_eq!(record.http_status.expect("status"), 200);
        assert!(record.input.chars().count() <= CHARS);
        assert!(record.response.chars().count() <= CHARS);
        assert!(record.finished_at.is_some());
        assert_eq!(record.wallclock_s.expect("wallclock"), 0.5);
    }
}
