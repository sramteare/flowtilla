//! Goldens for the "combined" console metrics: each file under
//! `tests/data/metrics_combined/` is a case recorded from the real
//! `serve/router_status.py::RouterStatus.metrics` (combined branch) of
//! basalt v0.10.0 by `tools/metrics_combined_fixtures.py`.
//!
//! The test rebuilds the stub service frame `{"live": base_live,
//! "requests": base_requests, "slots": []}` for the shown service,
//! builds the `CombinedModel` list in `input.active` order, calls
//! `telemetry::combined::apply_combined`, and asserts the whole result
//! equals `expected` byte-for-byte as serialized JSON — so key order
//! counts, as does every figure.

use std::path::{Path, PathBuf};

use flowtilla_server::telemetry::combined::{apply_combined, CombinedModel, RunStateIn};
use serde_json::{Map, Value};

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/metrics_combined")
}

fn as_map(v: &Value, what: &str) -> Map<String, Value> {
    if let Value::Object(m) = v {
        m.clone()
    } else {
        panic!("{what} is not an object: {v}")
    }
}

fn field<'a>(v: &'a Value, key: &str, what: &str) -> &'a Value {
    match v.get(key) {
        Some(x) => x,
        None => panic!("{what} has no {key}: {v}"),
    }
}

fn as_f64(v: &Value, what: &str) -> f64 {
    match v.as_f64() {
        Some(f) => f,
        None => panic!("{what} is not a number: {v}"),
    }
}

fn as_i64(v: &Value, what: &str) -> i64 {
    match v.as_i64() {
        Some(i) => i,
        None => panic!("{what} is not an integer: {v}"),
    }
}

fn as_bool(v: &Value, what: &str) -> bool {
    match v.as_bool() {
        Some(b) => b,
        None => panic!("{what} is not a bool: {v}"),
    }
}

fn as_str(v: &Value, what: &str) -> String {
    match v.as_str() {
        Some(s) => s.to_owned(),
        None => panic!("{what} is not a string: {v}"),
    }
}

fn as_array<'a>(v: &'a Value, what: &str) -> &'a [Value] {
    if let Value::Array(a) = v {
        a
    } else {
        panic!("{what} is not an array: {v}")
    }
}

fn service_to_combined(svc: &Value) -> CombinedModel {
    let live_reqs = as_array(field(svc, "live_reqs", "service"), "live_reqs")
        .iter()
        .map(|r| as_map(r, "live_reqs entry"))
        .collect();
    CombinedModel {
        model: as_str(field(svc, "model", "service"), "model"),
        run: RunStateIn {
            status: as_map(field(svc, "status", "service"), "status"),
            live_reqs,
            loading: as_bool(field(svc, "loading", "service"), "loading"),
            loaded: as_bool(field(svc, "loaded", "service"), "loaded"),
            asleep: as_bool(field(svc, "asleep", "service"), "asleep"),
            tok_s: as_f64(field(svc, "rate", "service"), "rate"),
            // Optional per-service key (case 13 only): absent -> None.
            prefill_tok_s_mean: svc.get("prefill_tok_s_mean").and_then(Value::as_f64),
        },
        replicas: Vec::new(),
        history: as_array(field(svc, "history", "service"), "history").to_vec(),
    }
}

fn check_file(file: &str) {
    let path = data_dir().join(file);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => panic!("{file}: cannot read {}: {e}", path.display()),
    };
    let case: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => panic!("{file}: cannot parse {}: {e}", path.display()),
    };
    let input = field(&case, "input", "case");
    let expected = field(&case, "expected", "case");
    let now = as_f64(field(input, "now", "input"), "now");
    let max_loaded = as_i64(field(input, "max_loaded", "input"), "max_loaded");
    let shown = as_str(field(input, "shown", "input"), "shown");
    let services = as_array(field(input, "services", "input"), "services");
    let Some(shown_svc) = services
        .iter()
        .find(|s| as_str(field(s, "model", "service"), "model") == shown)
    else {
        panic!("{file}: no service named {shown}")
    };
    let mut m = Map::new();
    m.insert(
        "live".to_owned(),
        field(shown_svc, "base_live", "shown service").clone(),
    );
    m.insert(
        "requests".to_owned(),
        field(shown_svc, "base_requests", "shown service").clone(),
    );
    m.insert("slots".to_owned(), Value::Array(Vec::new()));
    let active: Vec<CombinedModel> = as_array(field(input, "active", "input"), "active")
        .iter()
        .map(|name| {
            let name = as_str(name, "active entry");
            match services
                .iter()
                .find(|s| as_str(field(s, "model", "service"), "model") == name)
            {
                Some(s) => service_to_combined(s),
                None => panic!("{file}: active model {name} has no service"),
            }
        })
        .collect();
    apply_combined(&mut m, &shown, max_loaded, &active, now);
    let got_text = match serde_json::to_string(&Value::Object(m)) {
        Ok(t) => t,
        Err(e) => panic!("{file}: cannot serialize result: {e}"),
    };
    let expected_text = match serde_json::to_string(expected) {
        Ok(t) => t,
        Err(e) => panic!("{file}: cannot serialize expected: {e}"),
    };
    assert_eq!(
        got_text, expected_text,
        "{file}: combined result differs (key order included)"
    );
}

macro_rules! golden {
    ($name:ident, $file:literal) => {
        #[test]
        fn $name() {
            check_file($file);
        }
    };
}

golden!(combined_01_max_loaded_1, "01-max-loaded-1.json");
golden!(combined_02_only_shown_loaded, "02-only-shown-loaded.json");
golden!(
    combined_03_other_generating_idle_shown,
    "03-other-generating-idle-shown.json"
);
golden!(combined_04_asleep_other_generating, "04-asleep-other-generating.json");
golden!(combined_05_both_generating, "05-both-generating.json");
golden!(combined_06_reading_other_generating, "06-reading-other-generating.json");
golden!(
    combined_07_loaded_requests_interleaved,
    "07-loaded-requests-interleaved.json"
);
golden!(
    combined_08_unloaded_shown_other_generating,
    "08-unloaded-shown-other-generating.json"
);
golden!(combined_09_other_idle_two_loaded, "09-other-idle-two-loaded.json");
golden!(
    combined_10_generating_base_tok_s_none,
    "10-generating-base-tok-s-none.json"
);
golden!(combined_11_equal_time_ties, "11-equal-time-ties.json");
golden!(
    combined_12_shown_not_first_in_active,
    "12-shown-not-first-in-active.json"
);
golden!(
    combined_13_reading_prefill_tok_s_mean,
    "13-reading-prefill-tok-s-mean.json"
);
