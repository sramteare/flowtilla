//! The "combined" console metrics of basalt v0.10.0: when several models
//! are loaded, the shown model's `live` figure is pooled with the other
//! loaded models' rates, and the Requests table lists every loaded
//! model's recent requests together.
//!
//! Ports the combined branch of
//! `serve/router_status.py::RouterStatus.metrics`, built on
//! `serve/router_status.py::RouterStatus._requests_of` and
//! `serve/router_status.py::RouterStatus._run_state`, which in turn call
//! `serve/service_status.py::ServiceStatus.run_state`. There are no pools
//! here: `replicas_for(s)` is `[s]` and `_pool_slots` returns its history
//! unchanged, so `_run_state` collapses to one `run_state` call. The
//! router-queue `waiting` tail of `RouterStatus.metrics` is empty in every
//! golden and is left to the caller (a later step wires this in).

use std::cmp::Ordering;

use serde_json::{Map, Number, Value};

/// How many of each model's recent finished requests are shown:
/// `REQUESTS_SHOWN` in `serve/router_status.py`.
pub const REQUESTS_SHOWN: usize = 12;

/// The inputs `serve/service_status.py::ServiceStatus.run_state` reads:
/// the service's `status` dict, its `live_reqs` values in insertion
/// order (the newest request is the last), and the loading / loaded /
/// asleep / rate facts the Python reads off the service and its engine.
#[derive(Clone, Debug)]
pub struct RunStateIn {
    pub status: Map<String, Value>,
    pub live_reqs: Vec<Map<String, Value>>,
    pub loading: bool,
    pub loaded: bool,
    pub asleep: bool,
    /// The service's rate (`_tok_s()` in the Python).
    pub tok_s: f64,
    /// `engine.prefill_tok_s_mean`, absent in the goldens.
    pub prefill_tok_s_mean: Option<f64>,
}

/// One loaded model for `RouterStatus.metrics`' combined branch:
/// its name, its run-state inputs, and its finished-request history,
/// oldest first, as the Python `history` deque.
#[derive(Clone, Debug)]
pub struct CombinedModel {
    pub model: String,
    pub run: RunStateIn,
    pub history: Vec<Value>,
}

/// Python's `round(x, 1)`: half-to-even on the exact decimal value, as
/// `telemetry::assemble`'s private `py_round1` does it. A non-finite
/// value passes through unchanged.
fn py_round1(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.1}").parse::<f64>().unwrap_or(x)
}

/// A JSON number as `f64`, `None` for any other value (Python's
/// `or 0.0` / truthiness reads treat a missing or `null` figure alike).
fn num_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

/// A JSON value as a number, `Null` when the float has no finite
/// representation.
fn num_value(x: f64) -> Value {
    match Number::from_f64(x) {
        Some(n) => Value::Number(n),
        None => Value::Null,
    }
}

/// Python truthiness of a JSON value: `null` and `false` are falsy, a
/// number is falsy at zero, an empty string, array or object is falsy.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        _ => false,
    }
}

/// Python's `s.get(key) is None`: missing or `null`.
fn is_none(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(_) => false,
    }
}

/// `serve/service_status.py::ServiceStatus.run_state` exactly: the
/// merged status (the newest live request wins), the state chain
/// loading / reading / generating / unloaded / asleep / idle, and the
/// busy-only figures. `now` is `time.time()` in the Python.
#[must_use]
pub fn run_state(svc: &RunStateIn, now: f64) -> Value {
    let mut s = svc.status.clone();
    if let Some(newest) = svc.live_reqs.last() {
        for (k, v) in newest {
            s.insert(k.clone(), v.clone());
        }
    }
    // Parallel: generating while any slot decodes, though the newest
    // request may still wait or read.
    let decoding = svc
        .live_reqs
        .iter()
        .any(|st| matches!(st.get("first_token"), Some(v) if !v.is_null()));
    let busy = truthy(s.get("busy"));
    let state = if svc.loading {
        "loading"
    } else if busy && is_none(s.get("first_token")) && !decoding {
        "reading"
    } else if busy {
        "generating"
    } else if !svc.loaded {
        "unloaded"
    } else if svc.asleep {
        "asleep"
    } else {
        "idle"
    };
    let elapsed_s = if busy {
        match s.get("started") {
            Some(started) if truthy(Some(started)) => num_f64(Some(started)).map(|t| num_value(py_round1(now - t))),
            _ => None,
        }
    } else {
        None
    };
    let mut out = Map::new();
    out.insert("state".to_owned(), Value::String(state.to_owned()));
    out.insert(
        "prompt_tokens".to_owned(),
        if busy {
            s.get("prompt_tokens").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    out.insert(
        "generated".to_owned(),
        if busy {
            s.get("generated").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    out.insert("elapsed_s".to_owned(), elapsed_s.unwrap_or(Value::Null));
    out.insert(
        "tok_s".to_owned(),
        if state == "generating" {
            num_value(py_round1(svc.tok_s))
        } else {
            Value::Null
        },
    );
    out.insert(
        "phase".to_owned(),
        if busy {
            s.get("phase").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    out.insert(
        "prefill_tok_s_mean".to_owned(),
        if busy {
            match svc.prefill_tok_s_mean {
                Some(v) => num_value(v),
                None => Value::Null,
            }
        } else {
            Value::Null
        },
    );
    Value::Object(out)
}

/// The combined branch of `serve/router_status.py::RouterStatus.metrics`,
/// applied to the shown model's already-assembled frame `m`
/// (`{"live": ..., "requests": ..., "slots": [...]}`). `active` is the
/// loaded models in router order; `now` is `time.time()`.
///
/// When `max_loaded > 1`, the other active models' rates are summed:
/// a positive sum is added to `live.tok_s` and promotes an idle, asleep
/// or unloaded `live.state` to `generating`. When more than one model
/// is loaded, `live` gains `models` (each `{"model": ..., ...run_state}`)
/// and `m` gains `loaded_requests`: every loaded model's newest
/// `REQUESTS_SHOWN` history records, each tagged with `model` at the
/// end, sorted newest first by a stable sort and cut to
/// `REQUESTS_SHOWN`.
pub fn apply_combined(m: &mut Map<String, Value>, shown: &str, max_loaded: i64, active: &[CombinedModel], now: f64) {
    if max_loaded <= 1 {
        return;
    }
    let rate: f64 = active.iter().filter(|c| c.model != shown).map(|c| c.run.tok_s).sum();
    if rate > 0.0 {
        if let Some(Value::Object(live)) = m.get("live").cloned() {
            let mut live = live;
            let base = num_f64(live.get("tok_s")).unwrap_or(0.0);
            live.insert("tok_s".to_owned(), num_value(py_round1(base + rate)));
            if matches!(live.get("state"), Some(Value::String(s)) if s == "idle" || s == "asleep" || s == "unloaded") {
                live.insert("state".to_owned(), Value::String("generating".to_owned()));
            }
            m.insert("live".to_owned(), Value::Object(live));
        }
    }
    if active.len() > 1 {
        let mut models = Vec::with_capacity(active.len());
        for c in active {
            let mut entry = Map::new();
            entry.insert("model".to_owned(), Value::String(c.model.clone()));
            if let Value::Object(rs) = run_state(&c.run, now) {
                for (k, v) in rs {
                    entry.insert(k, v);
                }
            }
            models.push(Value::Object(entry));
        }
        if let Some(Value::Object(live)) = m.get_mut("live") {
            live.insert("models".to_owned(), Value::Array(models));
        }
        // `RouterStatus._requests_of` per loaded model, then the
        // branch's stable `sorted(..., key=time, reverse=True)[:REQUESTS_SHOWN]`.
        let mut all: Vec<Value> = Vec::new();
        for c in active {
            for rec in c.history.iter().rev().take(REQUESTS_SHOWN) {
                if let Value::Object(obj) = rec {
                    let mut o = obj.clone();
                    o.insert("model".to_owned(), Value::String(c.model.clone()));
                    all.push(Value::Object(o));
                }
            }
        }
        all.sort_by(|a, b| {
            let ta = num_f64(a.as_object().and_then(|o| o.get("time")));
            let tb = num_f64(b.as_object().and_then(|o| o.get("time")));
            match (ta, tb) {
                (Some(x), Some(y)) => y.partial_cmp(&x).unwrap_or(Ordering::Equal),
                _ => Ordering::Equal,
            }
        });
        all.truncate(REQUESTS_SHOWN);
        m.insert("loaded_requests".to_owned(), Value::Array(all));
    }
}

#[cfg(test)]
mod tests {
    use super::{py_round1, run_state, RunStateIn};
    use serde_json::{json, Map, Value};

    fn input(
        status: Value,
        live_reqs: Vec<Value>,
        loading: bool,
        loaded: bool,
        asleep: bool,
        tok_s: f64,
    ) -> RunStateIn {
        let as_map = |v: Value| match v {
            Value::Object(m) => m,
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => Map::new(),
        };
        RunStateIn {
            status: as_map(status),
            live_reqs: live_reqs.into_iter().map(as_map).collect(),
            loading,
            loaded,
            asleep,
            tok_s,
            prefill_tok_s_mean: None,
        }
    }

    fn state_of(svc: &RunStateIn) -> String {
        let Value::Object(m) = run_state(svc, 1000.0) else {
            return String::new();
        };
        match m.get("state") {
            Some(Value::String(s)) => s.clone(),
            Some(_) | None => String::new(),
        }
    }

    #[test]
    fn py_round1_is_half_even() {
        assert_eq!(py_round1(2.25), 2.2);
        assert_eq!(py_round1(2.75), 2.8);
        assert_eq!(py_round1(1.25), 1.2);
        assert_eq!(py_round1(12.5), 12.5);
    }

    #[test]
    fn loading_beats_busy() {
        let busy = json!({"busy": true, "first_token": 1.0});
        let svc = input(busy, vec![], true, true, false, 5.0);
        assert_eq!(state_of(&svc), "loading");
    }

    #[test]
    fn reading_when_busy_without_first_token_and_nothing_decoding() {
        let svc = input(
            json!({"busy": true, "started": 996.0, "prompt_tokens": 1024, "generated": 0, "first_token": null, "phase": "reading the prompt"}),
            vec![
                json!({"busy": true, "started": 996.0, "prompt_tokens": 1024, "generated": 0, "first_token": null, "phase": "reading the prompt"}),
            ],
            false,
            true,
            false,
            0.0,
        );
        let out = run_state(&svc, 1000.0);
        assert_eq!(out["state"], "reading");
        assert_eq!(out["tok_s"], Value::Null);
        assert_eq!(out["elapsed_s"], json!(4.0));
    }

    #[test]
    fn decoding_slot_makes_the_newest_reading_request_generating() {
        // An earlier slot decodes while the newest request still waits:
        // `decoding` is over every live request, not just the newest.
        let svc = input(
            json!({"busy": true, "first_token": null}),
            vec![
                json!({"busy": true, "first_token": 999.0}),
                json!({"busy": true, "first_token": null}),
            ],
            false,
            true,
            false,
            7.0,
        );
        let out = run_state(&svc, 1000.0);
        assert_eq!(out["state"], "generating");
        assert_eq!(out["tok_s"], json!(7.0));
    }

    #[test]
    fn generating_carries_the_newest_request() {
        let svc = input(
            json!({"busy": false, "prompt_tokens": 1}),
            vec![
                json!({"busy": true, "started": 992.0, "prompt_tokens": 640, "generated": 192, "first_token": 993.0, "phase": "answering"}),
            ],
            false,
            true,
            false,
            20.0,
        );
        let out = run_state(&svc, 1000.0);
        assert_eq!(out["state"], "generating");
        assert_eq!(out["prompt_tokens"], json!(640));
        assert_eq!(out["elapsed_s"], json!(8.0));
        assert_eq!(out["tok_s"], json!(20.0));
    }

    #[test]
    fn unloaded_asleep_and_idle() {
        assert_eq!(
            state_of(&input(json!({}), vec![], false, false, false, 0.0)),
            "unloaded"
        );
        assert_eq!(state_of(&input(json!({}), vec![], false, true, true, 0.0)), "asleep");
        assert_eq!(state_of(&input(json!({}), vec![], false, true, false, 0.0)), "idle");
    }
}
