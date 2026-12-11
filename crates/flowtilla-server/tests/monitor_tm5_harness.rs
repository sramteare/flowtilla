//! Shared harness for the TM5 monitor tests: loads the goldens recorded by
//! `tests/data/monitor_tm5/gen.py` (from the real Python `serve.monitor.Monitor`
//! at basalt @ 0db0a4faa) and replays every case through the Rust ring.
//!
//! Python: `serve/monitor.py` 23-341 (`serve/monitor.py 15-20` for the caps).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use flowtilla_server::telemetry::monitor::{
    gather, py_dumps, Api, Model, MonitorConfig, MonitorRing, Stamp, StreamItem,
};
use serde_json::Value;

#[must_use]
pub fn cases_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/monitor_tm5/cases")
}

/// Every golden case, in file-name order.
///
/// # Panics
///
/// When the golden dir or a case file is unreadable or not valid JSON.
#[must_use]
pub fn load_cases() -> Vec<(String, Value)> {
    let dir = cases_dir();
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("cases dir")
        .map(|entry| entry.expect("entry").file_name().to_string_lossy().into_owned())
        .filter(|name| {
            Path::new(name.as_str())
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let text = std::fs::read_to_string(dir.join(&name)).expect("case file");
            (name, text.parse::<Value>().expect("case JSON"))
        })
        .collect()
}

fn stamp(op: &Value) -> Stamp {
    Stamp {
        unix: op["unix"].as_f64().expect("unix"),
        counter: op["counter"].as_f64().expect("counter"),
    }
}

fn replay_eat(op: &Value, ring: &mut MonitorRing) {
    let api = match op["api"].as_str().expect("api") {
        "openai" => Api::Openai,
        "anthropic" => Api::Anthropic,
        "responses" => Api::Responses,
        other => panic!("unknown api {other}"),
    };
    let item = &op["item"];
    let raw = op.get("raw").and_then(Value::as_bool).unwrap_or(false);
    let wrapped = match (raw, api, item.as_array()) {
        (false, Api::Anthropic, Some(parts)) if parts.len() == 2 => StreamItem::Anthropic(&parts[0], &parts[1]),
        _ => StreamItem::Json(item),
    };
    // `eat` takes the caller's `Stamp` - the Python reads `time.perf_counter()`
    // live at each chunk (`serve/monitor.py` 245-247); the op's `counter` is that
    // reading. `eat` reads only the stamp's `counter`, never `unix`.
    ring.eat(
        op["id"].as_str().expect("id"),
        api,
        &wrapped,
        Stamp {
            unix: 0.0,
            counter: op["counter"].as_f64().expect("counter"),
        },
    );
}

/// Run one golden case against the Rust ring and return the results the ops
/// captured (`as` key -> value).
///
/// # Panics
///
/// When the case JSON misses a field or names an unknown op or api.
#[must_use]
pub fn replay(case: &Value) -> HashMap<String, Value> {
    let models = case["models"].as_array().expect("models");
    let mut rings: Vec<MonitorRing> = models
        .iter()
        .map(|model| MonitorRing::new(model.clone(), MonitorConfig::default()))
        .collect();
    let mut live = vec![0_usize; rings.len()];
    let mut results = HashMap::new();
    for op in case["ops"].as_array().expect("ops") {
        let one = || usize::try_from(op["m"].as_u64().expect("m")).expect("model index");
        let many: Vec<usize> = op["models"]
            .as_array()
            .map(|ms| {
                ms.iter()
                    .map(|m| usize::try_from(m.as_u64().expect("model index")).expect("model index"))
                    .collect()
            })
            .unwrap_or_default();
        match op["op"].as_str().expect("op") {
            "begin" => rings[one()].begin(
                op["id"].as_str().expect("id"),
                op["path"].as_str().expect("path"),
                &op["req"],
                stamp(op),
            ),
            "eat" => replay_eat(op, &mut rings[one()]),
            "reply" => rings[one()].reply(
                op["id"].as_str().expect("id"),
                op["code"].as_i64().expect("code"),
                &op["obj"],
            ),
            "finish" => rings[one()].finish(
                op["id"].as_str().expect("id"),
                stamp(op),
                op.get("last_timings").filter(|v| !v.is_null()),
            ),
            "live" => live[one()] = usize::try_from(op["count"].as_u64().expect("count")).expect("count"),
            "snapshot" => {
                let value = rings[one()].snapshot(live[one()], op.get("id").and_then(Value::as_str));
                results.insert(op["as"].as_str().expect("as").to_owned(), value.unwrap_or(Value::Null));
            }
            "gather" => {
                let views: Vec<Model<'_>> = many
                    .iter()
                    .map(|&m| Model {
                        ring: &rings[m],
                        in_flight: live[m],
                    })
                    .collect();
                let value = gather(&views, op.get("id").and_then(Value::as_str));
                results.insert(op["as"].as_str().expect("as").to_owned(), value.unwrap_or(Value::Null));
            }
            "clear-one" => {
                let remaining = rings[one()].clear();
                results.insert(
                    op["as"].as_str().expect("as").to_owned(),
                    Value::from(u64::try_from(remaining).expect("count")),
                );
            }
            "clear" => {
                assert_eq!(many.len(), rings.len(), "the clear op must cover every model");
                results.insert(op["as"].as_str().expect("as").to_owned(), clear_all(&mut rings));
            }
            other => panic!("unknown op {other}"),
        }
    }
    results
}

/// `monitor.clear` (325-327) over every ring.
#[must_use]
pub fn clear_all(rings: &mut [MonitorRing]) -> Value {
    flowtilla_server::telemetry::monitor::clear(rings)
}

/// The first leaf where `got` and the golden `want` differ (for readable reds).
fn first_diff(got: &Value, want: &Value, path: &str, out: &mut Vec<String>) {
    if got == want {
        return;
    }
    match (got, want) {
        (Value::Object(a), Value::Object(b)) => {
            for key in a.keys().chain(b.keys()) {
                if out.len() >= 3 {
                    break;
                }
                let sub = format!("{path}.{key}");
                first_diff(
                    a.get(key).unwrap_or(&Value::Null),
                    b.get(key).unwrap_or(&Value::Null),
                    &sub,
                    out,
                );
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                if out.len() >= 3 {
                    break;
                }
                first_diff(x, y, &format!("{path}[{i}]"), out);
            }
            if a.len() != b.len() {
                out.push(format!("{path}: array length {} != {}", a.len(), b.len()));
            }
        }
        _ => out.push(format!("{path}: got {} want {}", short(got), short(want))),
    }
}

fn short(value: &Value) -> String {
    let text = value.to_string();
    let mut cut: Vec<char> = text.chars().take(120).collect();
    if text.chars().count() > 120 {
        cut.push('…');
    }
    cut.into_iter().collect()
}

/// Compare one case's replayed results with the recorded ones, as values and
/// as the exact `json.dumps` text the Python produced.
///
/// # Panics
///
/// When the case JSON misses a `results` or `results_text` object.
#[must_use]
pub fn check_case<S: std::hash::BuildHasher>(name: &str, case: &Value, got: &HashMap<String, Value, S>) -> Vec<String> {
    let mut problems = Vec::new();
    let expect = case["results"].as_object().expect("results");
    let expect_text = case["results_text"].as_object().expect("results_text");
    if got.len() != expect.len() {
        problems.push(format!("{name}: {} results, expected {}", got.len(), expect.len()));
    }
    for (key, want) in expect {
        let Some(have) = got.get(key) else {
            problems.push(format!("{name}/{key}: result missing"));
            continue;
        };
        if have != want {
            let mut diffs = Vec::new();
            first_diff(have, want, key, &mut diffs);
            problems.extend(diffs.into_iter().map(|d| format!("{name}/{d}")));
            // The dumps text of a differing value is implied by the leaf diffs
            // above (`json.dumps` is injective on values), so it is not reported
            // a second time: a `rust_differs` marker names the differing field
            // exactly, and a second diff at the result's own key would sit
            // outside it and fail the marker's own check.
        }
        // Every recorded result has a `results_text` entry (the generator writes
        // one per `_record`): a missing one means the golden cannot be checked
        // byte for byte, which is a problem of its own, not a case to skip.
        let Some(text) = expect_text.get(key).and_then(Value::as_str) else {
            problems.push(format!("{name}/{key}: the golden records no dumps text"));
            continue;
        };
        // With the values equal, a text that differs is `py_dumps`' own
        // unfaithfulness - the one signal this check adds.
        if have == want && py_dumps(have, None) != text {
            problems.push(format!("{name}/{key}: dumps text differs from json.dumps"));
        }
    }
    problems
}

/// A case the Rust side cannot reproduce: its `rust_differs` marker names the
/// reason and the result keys every difference has to sit in. The golden still
/// holds what Python produced; the test asserts the replay differs and differs
/// only there, so a marker never outlives the difference it documents.
///
/// # Panics
///
/// When a case carries a `rust_differs` marker that is not an object with a
/// non-empty `reason` and a non-empty `keys` list of strings.
#[must_use]
pub fn rust_differs(case: &Value) -> Option<(String, Vec<String>)> {
    let marker = case.get("rust_differs")?;
    let reason = marker["reason"].as_str().expect("rust_differs.reason");
    assert!(!reason.is_empty(), "rust_differs.reason is empty");
    let keys: Vec<String> = marker["keys"]
        .as_array()
        .expect("rust_differs.keys")
        .iter()
        .map(|key| key.as_str().expect("rust_differs.keys[]").to_owned())
        .collect();
    assert!(!keys.is_empty(), "rust_differs.keys is empty");
    Some((reason.to_owned(), keys))
}
