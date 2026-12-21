//! The "combined" console metrics of basalt v0.10.0: when several models
//! are loaded, the shown model's `live` figure is pooled with the other
//! loaded models' rates, and the Requests table lists every loaded
//! model's recent requests together.
//!
//! Ports the combined branch of
//! `serve/router_status.py::RouterStatus.metrics`, built on
//! `serve/router_status.py::RouterStatus._requests_of` and
//! `serve/router_status.py::RouterStatus._run_state`, which in turn call
//! `serve/service_status.py::ServiceStatus.run_state`. A pool lead's
//! `replicas` (its `router.replicas` members, from
//! `RouterStatus.replicas_for`) join the lead in the others-rate sum and
//! in `_run_state` (the busiest member, with the summed non-`None` rate);
//! a non-pool model has no `replicas`, so both collapse to the lead alone.
//! The router-queue `waiting` tail is assembled by the caller
//! (`assemble::router_metrics`), after this branch.

use std::cmp::Ordering;

use serde_json::{Map, Number, Value};

/// `REQUESTS_SHOWN`: the finished requests `/metrics` lists
/// (basalt @ 0db0a4faa `serve/service.py` 79).
pub(crate) const REQUESTS_SHOWN: usize = 12;

/// Python's `round(x, 1)`: the exact binary value decides, a tie goes to the
/// even neighbour, and a non-finite `x` is itself. Basalt: `builtins.round`
/// as `serve/service.py` 1228-1229 and `serve/router.py` 809, 813 use it.
pub(crate) fn py_round1(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.1}").parse::<f64>().unwrap_or(x)
}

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
/// oldest first, as the Python `history` deque. `replicas` are the pool
/// members' run-state inputs (`router.replicas`, via `replica_of` in
/// `assemble`); empty for a non-pool model.
#[derive(Clone, Debug)]
pub struct CombinedModel {
    pub model: String,
    pub run: RunStateIn,
    pub replicas: Vec<RunStateIn>,
    pub history: Vec<Value>,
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

/// `LIVE_ORDER` in `serve/router_status.py`: the busiest state first
/// (lower index wins `_run_state`'s `min`).
const LIVE_ORDER: [&str; 6] = ["generating", "reading", "loading", "idle", "asleep", "unloaded"];

/// `serve/router_status.py::RouterStatus._run_state`: the busiest of the
/// lead and its replicas (first on a tie), with `tok_s` the
/// `round(x, 1)` of the sum of every member's non-`None` run `tok_s`,
/// or `None` when all are `None`. A non-pool model has one member, so
/// this is `run_state` of its `run`.
fn pool_run_state(c: &CombinedModel, now: f64) -> Value {
    let mut members: Vec<&RunStateIn> = Vec::with_capacity(c.replicas.len() + 1);
    members.push(&c.run);
    members.extend(c.replicas.iter());
    let mut best: Option<Value> = None;
    let mut best_rank = usize::MAX;
    // One running sum in lead-then-replicas order, as Python's
    // `serve/router_status.py::RouterStatus._run_state` sums `rates`.
    let mut rate_sum = 0.0;
    let mut any_rate = false;
    for member in &members {
        let run = run_state(member, now);
        if let Value::Object(obj) = &run {
            if let Some(Value::Number(tok)) = obj.get("tok_s") {
                if let Some(rate) = tok.as_f64() {
                    rate_sum += rate;
                    any_rate = true;
                }
            }
            let rank = obj
                .get("state")
                .and_then(Value::as_str)
                .and_then(|state| LIVE_ORDER.iter().position(|s| *s == state))
                .unwrap_or(usize::MAX);
            if rank < best_rank {
                best_rank = rank;
                best = Some(run);
            }
        }
    }
    let Some(mut best) = best else {
        return Value::Null;
    };
    if let Value::Object(obj) = &mut best {
        obj.insert(
            "tok_s".to_owned(),
            if any_rate {
                num_value(py_round1(rate_sum))
            } else {
                Value::Null
            },
        );
    }
    best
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
/// loaded models in input order (the `input.services` order; Python's
/// `Router.active` is least-recently-used first, but Flowtilla's router
/// keeps residents in load order - design rule T12 - so the input's
/// order stands, a documented deviation); `now` is `time.time()`.
///
/// When `max_loaded > 1`, the other active models' rates are summed
/// over every replica of each other model (the lead and its
/// `replicas`): a positive sum is added to `live.tok_s` and promotes
/// an idle, asleep or unloaded `live.state` to `generating`. When more
/// than one model is loaded, `live` gains `models` (each
/// `{"model": ..., ..._run_state}`) and `m` gains `loaded_requests`:
/// every loaded model's newest `REQUESTS_SHOWN` history records, each
/// tagged with `model` at the end, sorted newest first by a stable
/// sort and cut to `REQUESTS_SHOWN`.
pub fn apply_combined(m: &mut Map<String, Value>, shown: &str, max_loaded: i64, active: &[CombinedModel], now: f64) {
    if max_loaded <= 1 {
        return;
    }
    // One flat running sum, starting from 0.0, over every other active
    // model in order: its lead's `tok_s`, then each replica's - as
    // `serve/router_status.py::RouterStatus.metrics` sums the
    // `telemetry_extra()` rates of `replicas_for` members. Grouping
    // each model's subtotal first would round differently.
    let mut rate = 0.0;
    for c in active.iter().filter(|c| c.model != shown) {
        rate += c.run.tok_s;
        for rep in &c.replicas {
            rate += rep.tok_s;
        }
    }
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
            if let Value::Object(rs) = pool_run_state(c, now) {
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
                (Some(x), Some(y)) => y.total_cmp(&x),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            }
        });
        all.truncate(REQUESTS_SHOWN);
        m.insert("loaded_requests".to_owned(), Value::Array(all));
    }
}

#[cfg(test)]
mod tests {
    use super::{apply_combined, py_round1, run_state, CombinedModel, RunStateIn};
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
    fn loaded_requests_missing_time_sorts_last_stably() {
        let mut m = Map::new();
        m.insert("live".to_owned(), Value::Object(Map::new()));
        let idle = || input(json!({}), vec![], false, true, false, 0.0);
        let active = vec![
            CombinedModel {
                model: "a".to_owned(),
                run: idle(),
                replicas: Vec::new(),
                history: vec![json!({"id": "a_no_time"}), json!({"id": "a_50", "time": 50.0})],
            },
            CombinedModel {
                model: "b".to_owned(),
                run: idle(),
                replicas: Vec::new(),
                history: vec![json!({"id": "b_90", "time": 90.0}), json!({"id": "b_no_time"})],
            },
        ];
        apply_combined(&mut m, "a", 2, &active, 100.0);
        let Value::Array(requests) = &m["loaded_requests"] else {
            panic!("loaded_requests is not an array: {}", m["loaded_requests"]);
        };
        let ids: Vec<&str> = requests
            .iter()
            .filter_map(|r| r.get("id").and_then(Value::as_str))
            .collect();
        assert_eq!(ids, ["b_90", "a_50", "a_no_time", "b_no_time"]);
    }

    #[test]
    fn others_rate_is_one_flat_sum_not_per_model_subtotals() {
        // B (lead 0.1, replicas 0.2 and 0.3) then C (0.25), shown A idle.
        // A flat sum reaches 0.8500000000000001 and rounds to 0.9; adding
        // B's subtotal first gives 0.85 (binary 0.84999...) and rounds to
        // 0.8. (The review's 0.65 for C gives 1.25 either way, so C is
        // 0.25 here to make the order observable; B is as specified.)
        let mut m = Map::new();
        m.insert("live".to_owned(), json!({"state": "idle", "tok_s": 0.0}));
        let idle = |tok_s: f64| input(json!({}), vec![], false, true, false, tok_s);
        let active = vec![
            CombinedModel {
                model: "a".to_owned(),
                run: idle(0.0),
                replicas: Vec::new(),
                history: Vec::new(),
            },
            CombinedModel {
                model: "b".to_owned(),
                run: idle(0.1),
                replicas: vec![idle(0.2), idle(0.3)],
                history: Vec::new(),
            },
            CombinedModel {
                model: "c".to_owned(),
                run: idle(0.25),
                replicas: Vec::new(),
                history: Vec::new(),
            },
        ];
        apply_combined(&mut m, "a", 3, &active, 100.0);
        assert_eq!(m["live"]["tok_s"], json!(0.9), "{m:?}");
        assert_eq!(m["live"]["state"], json!("generating"), "{m:?}");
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
