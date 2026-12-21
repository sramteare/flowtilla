//! The TM10 `/metrics` golden corpus harness (lane D): every case of the
//! corpus against the `assemble` API lane E writes in
//! `src/telemetry/assemble.rs`.
//!
//! The corpus is 102 `NN-slug.json` cases plus `accept.json` under
//! `tests/data/metrics_tm10/`, written by `tools/metrics_fixtures.py` from
//! the real Python reference - basalt @ 0db0a4faa - and never edited by
//! hand. What ran for every case: the real `Service.metrics` (basalt @
//! 0db0a4faa `serve/service.py` 1196-1251), `Router.metrics` (basalt @
//! 0db0a4faa `serve/router.py` 793-817), `render_prometheus` (basalt @
//! 0db0a4faa `serve/prometheus.py` 170-358) and `wants_prometheus` (basalt @
//! 0db0a4faa `serve/prometheus.py` 79-104), on stubs built from the case's
//! input.
//!
//! Each case records one service+router input, the three expected JSON
//! families (`metrics`, `metrics_slots`, `metrics_queue`: a model name to
//! its assembled dict) and the expected Prometheus texts (`all` plus one
//! per model). JSON cannot carry `NaN` or an infinity, so the non-finite
//! floats ride in the case's `input_floats` and `floats` lists, one
//! `[RFC 6901 pointer, "NaN"|"Infinity"|"-Infinity"]` entry per value over
//! a `null` hole: `input_floats` goes to `MetricsInput::from_json`, and
//! `floats` pins what `assemble_metrics` must report in `nonfinite` and
//! render in `to_text()` as Python's tokens.
//!
//! The harness is RED by design until TM10's `assemble.rs` lands: it
//! compiles against the planned API and fails on every case.

use flowtilla_server::telemetry::assemble::{
    assemble_metrics, render_metrics_prometheus, MetricsError, MetricsInput, MetricsJson, MetricsQuery,
};
use flowtilla_server::telemetry::prom::wants_prometheus;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

/// The golden corpus root, relative to the crate (the generator writes here).
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/metrics_tm10");

/// The corpus is fixed: exactly this many case files and accept rows, so a
/// moved, shrunk or grown corpus fails instead of checking less.
const CASE_COUNT: usize = 106;
const ACCEPT_ROW_COUNT: usize = 28;

fn read(path: &Path) -> String {
    match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => panic!("cannot read {}: {e}", path.display()),
    }
}

fn parse(text: &str, what: &str) -> Value {
    match serde_json::from_str(text) {
        Ok(value) => value,
        Err(e) => panic!("{what}: invalid JSON: {e}"),
    }
}

/// A case file's name: a run of digits, then `-`, then the slug.
/// `accept.json` is not a case and is excluded by name.
fn is_case_name(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if name == "accept.json" {
        return false;
    }
    match name.split_once('-') {
        None => false,
        Some((prefix, _)) => !prefix.is_empty() && prefix.bytes().all(|byte| byte.is_ascii_digit()),
    }
}

/// Every case file of the corpus, parsed: (file stem, case), sorted by file
/// name. `accept.json` is not a case and stays out.
fn corpus() -> Vec<(String, Value)> {
    let dir = Path::new(DATA);
    let mut files: Vec<PathBuf> = Vec::new();
    let read_dir = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) => panic!("cannot read {}: {e}", dir.display()),
    };
    for entry in read_dir {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => panic!("cannot read {}: {e}", dir.display()),
        };
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "json") && is_case_name(&path) {
            files.push(path);
        }
    }
    files.sort();
    let mut cases = Vec::new();
    for path in &files {
        let stem = match path.file_stem() {
            Some(stem) => stem.to_string_lossy().into_owned(),
            None => path.display().to_string(),
        };
        let case = parse(&read(path), &stem);
        cases.push((stem, case));
    }
    cases
}

/// A case's field by key, or a harness error naming the case: the corpus
/// shape is fixed, so a missing key is a corrupt file, never a null match.
fn case_field<'a>(case: &'a Value, key: &str, stem: &str) -> &'a Value {
    match case.get(key) {
        Some(value) => value,
        None => panic!("{stem}: the case has no {key} field"),
    }
}

/// One side's non-finite list (`input_floats` or `floats`): every entry is
/// an `[RFC 6901 pointer, kind]` pair, the kind one of `NaN`, `Infinity`
/// and `-Infinity`; any other string is a harness error naming the case.
fn floats_of<'a>(case: &'a Value, key: &str, stem: &str) -> Vec<(&'a str, f64)> {
    let Some(entries) = case.get(key).and_then(Value::as_array) else {
        panic!("{stem}: {key} is not an array");
    };
    let mut floats = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        let pair: &[Value] = entry.as_array().map_or(&[], Vec::as_slice);
        let [pointer, kind] = pair else {
            panic!("{stem}: {key} entry {index} must be a [pointer, kind] pair");
        };
        let Some(pointer) = pointer.as_str() else {
            panic!("{stem}: {key} entry {index}: the pointer is not a string");
        };
        let Some(kind) = kind.as_str() else {
            panic!("{stem}: {key} entry {index}: the kind is not a string");
        };
        let value = match kind {
            "NaN" => f64::NAN,
            "Infinity" => f64::INFINITY,
            "-Infinity" => f64::NEG_INFINITY,
            other => panic!("{stem}: {key} entry {index}: unknown float kind {other:?}"),
        };
        floats.push((pointer, value));
    }
    floats
}

/// Two floats of the same kind: both `NaN`, or equal bits - two infinities
/// match only when they are the same infinity. The bits, never `==`, so no
/// comparison leans on a NaN.
fn same_float_kind(got: f64, want: f64) -> bool {
    if got.is_nan() || want.is_nan() {
        got.is_nan() && want.is_nan()
    } else {
        got.to_bits() == want.to_bits()
    }
}

/// The compact JSON text of a value. A parsed `Value` never fails to
/// serialize, so an error here is a harness bug, named.
fn json_text(value: &Value, what: &str) -> String {
    match serde_json::to_string(value) {
        Ok(text) => text,
        Err(e) => panic!("cannot serialize {what}: {e}"),
    }
}

/// The first differing JSON pointer between two parsed values, or `None`
/// when they are equal: objects differ when their key lists differ (the
/// pointer and both key lists are reported) or when a value under a common
/// key differs, arrays when their lengths or an element differ, scalars
/// when their `to_string` differs - key order, `null` and `-0.0` all count.
fn first_difference(expected: &Value, got: &Value) -> Option<String> {
    walk_difference(expected, got, "")
}

fn walk_difference(expected: &Value, got: &Value, pointer: &str) -> Option<String> {
    match (expected, got) {
        (Value::Object(expected), Value::Object(got)) => {
            let expected_keys: Vec<&String> = expected.keys().collect();
            let got_keys: Vec<&String> = got.keys().collect();
            if expected_keys != got_keys {
                return Some(format!(
                    "{pointer}: key lists differ: expected {expected_keys:?}, got {got_keys:?}"
                ));
            }
            for (key, expected_value) in expected {
                let Some(got_value) = got.get(key) else {
                    return Some(format!("{pointer}/{key}: missing from the got value"));
                };
                if let Some(difference) = walk_difference(expected_value, got_value, &format!("{pointer}/{key}")) {
                    return Some(difference);
                }
            }
            None
        }
        (Value::Array(expected), Value::Array(got)) => {
            if expected.len() != got.len() {
                return Some(format!(
                    "{pointer}: array lengths differ: expected {}, got {}",
                    expected.len(),
                    got.len()
                ));
            }
            for (index, (expected_item, got_item)) in expected.iter().zip(got.iter()).enumerate() {
                if let Some(difference) = walk_difference(expected_item, got_item, &format!("{pointer}/{index}")) {
                    return Some(difference);
                }
            }
            None
        }
        (expected, got) => {
            let expected_text = expected.to_string();
            let got_text = got.to_string();
            if expected_text == got_text {
                None
            } else {
                Some(format!("{pointer}: expected {expected_text}, got {got_text}"))
            }
        }
    }
}

/// The first line where the two texts differ, for a useful panic - the
/// `prom_tm3` golden harness's own `first_difference`, over lines.
fn first_line_difference(expected: &str, got: &str) -> String {
    for (index, (expected_line, got_line)) in expected.lines().zip(got.lines()).enumerate() {
        if expected_line != got_line {
            return format!("line {}: expected {expected_line:?}, got {got_line:?}", index + 1);
        }
    }
    format!(
        "same lines but different length: expected {} lines, got {} lines",
        expected.lines().count(),
        got.lines().count()
    )
}

/// Check b: `nonfinite` equals the case's floats entries for this family
/// and model, `/<family>/<model>` stripped: the same pointers in the same
/// order, each value of the same kind (both `NaN`, or equal infinities).
fn check_nonfinite(
    failures: &mut Vec<String>,
    stem: &str,
    family: &str,
    model: &str,
    got: &MetricsJson,
    want: &[(String, f64)],
) {
    if got.nonfinite.len() != want.len() {
        failures.push(format!(
            "{stem}: {family}/{model}: nonfinite has {} entries, the case's floats list has {}: got {:?}, want {want:?}",
            got.nonfinite.len(),
            want.len(),
            got.nonfinite,
        ));
        return;
    }
    for (index, (got_entry, want_entry)) in got.nonfinite.iter().zip(want).enumerate() {
        if got_entry.0 != want_entry.0 {
            failures.push(format!(
                "{stem}: {family}/{model}: nonfinite entry {index}: pointer {:?}, expected {:?}",
                got_entry.0, want_entry.0
            ));
        } else if !same_float_kind(got_entry.1, want_entry.1) {
            failures.push(format!(
                "{stem}: {family}/{model}: nonfinite entry {index} ({}): value {:?}, expected the kind of {:?}",
                got_entry.0, got_entry.1, want_entry.1
            ));
        }
    }
}

/// Check c: `to_text()` is the JSON route's body byte for byte: the case's
/// `expected.metrics_text` for this model, which is Python's own
/// `json.dumps(dict, ensure_ascii=False)` (basalt @ 0db0a4faa
/// `serve/handler.py` 434-439, called at 542) - its `", "` and `": "`
/// separators, its float spelling (`1e-05`, `1e+16`) and the bare `NaN`,
/// `Infinity` and `-Infinity` tokens at their fields. Only the default
/// family has a text: the route serves no other family as JSON.
fn check_text(failures: &mut Vec<String>, stem: &str, model: &str, case: &Value, text: &str) {
    let Some(want) = case["expected"]["metrics_text"][model].as_str() else {
        failures.push(format!("{stem}: expected.metrics_text has no string for {model:?}"));
        return;
    };
    if text != want {
        let at = want
            .char_indices()
            .zip(text.chars())
            .find(|((_, w), g)| w != g)
            .map_or(want.len().min(text.len()), |((i, _), _)| i);
        let around = |s: &str| {
            s.get(at.saturating_sub(40)..(at + 40).min(s.len()))
                .unwrap_or("")
                .to_string()
        };
        failures.push(format!(
            "{stem}: metrics/{model}: to_text() differs from the route's Python body at byte {at}: expected ...{}..., got ...{}...",
            around(want),
            around(text)
        ));
    }
}

/// One model's three checks against its case: the assembled JSON equals
/// the expected dict byte for byte (key order, `null` and `-0.0`
/// included), the `nonfinite` list equals the case's floats for it, and,
/// for the default family the route serves, `to_text()` equals Python's
/// body byte for byte.
fn check_model(
    failures: &mut Vec<String>,
    stem: &str,
    family: &str,
    model: &str,
    case: &Value,
    expected: &Value,
    got: &MetricsJson,
) {
    // EU5 step A: `rollback_signals` is Flowtilla's own top level, which
    // the Python reference has no counterpart for. Corpus inputs carry no
    // Basalt-only engine word (no `engine_bin`, `not_understood` or
    // `flags_checked`), so it must be `[]` here; strip it before the
    // golden comparisons, which pin the Python document exactly.
    if got.value.get("rollback_signals") != Some(&Value::Array(Vec::new())) {
        failures.push(format!(
            "{stem}: {family}/{model}: rollback_signals is not []: {}",
            got.value
                .get("rollback_signals")
                .map_or_else(|| "absent".to_string(), Value::to_string)
        ));
    }
    let mut stripped = got.value.clone();
    if let Some(map) = stripped.as_object_mut() {
        map.remove("rollback_signals");
    }
    let stripped = MetricsJson {
        value: stripped,
        nonfinite: got.nonfinite.clone(),
    };
    let got_json = json_text(&stripped.value, "the assembled value");
    let expected_json = json_text(expected, "the expected value");
    if got_json != expected_json {
        let difference = first_difference(expected, &stripped.value)
            .unwrap_or_else(|| format!("expected {expected_json}, got {got_json}"));
        failures.push(format!("{stem}: {family}/{model}: {difference}"));
    }
    // RFC 6901: a model name's `~` and `/` are escaped as `~0` and `~1`, and
    // the prefix must end at a segment boundary (the next character is `/`).
    let prefix = format!("/{family}/{}", model.replace('~', "~0").replace('/', "~1"));
    let want: Vec<(String, f64)> = floats_of(case, "floats", stem)
        .into_iter()
        .filter_map(|(pointer, value)| {
            pointer
                .strip_prefix(&prefix)
                .filter(|rest| rest.starts_with('/'))
                .map(|rest| (rest.to_string(), value))
        })
        .collect();
    check_nonfinite(failures, stem, family, model, got, &want);
    if family == "metrics" {
        check_text(failures, stem, model, case, &stripped.to_text());
    }
}

/// One family's whole-corpus check: `assemble_metrics` under `query` must
/// reproduce, for every model key of `expected[family]` (in file order),
/// the expected dict exactly, the case's non-finite floats for that model
/// and their Python tokens. Every failure is collected; the panic at the
/// end lists them all with their count, each line starting with the case's
/// file stem.
fn check_family(family: &str, query: MetricsQuery) {
    let mut failures: Vec<String> = Vec::new();
    for (stem, case) in corpus() {
        let input_value = case_field(&case, "input", &stem);
        let input_floats = floats_of(&case, "input_floats", &stem);
        let input = match MetricsInput::from_json(input_value, &input_floats) {
            Ok(input) => input,
            Err(e) => {
                failures.push(format!("{stem}: MetricsInput::from_json: {e}"));
                continue;
            }
        };
        let expected_case = case_field(&case, "expected", &stem);
        let Some(models) = expected_case.get(family).and_then(Value::as_object) else {
            panic!("{stem}: expected.{family} is not an object");
        };
        // Every service the input names has its dict, in the input's order:
        // an empty or partial family would check nothing for the missing ones.
        let named: Vec<&str> = input_value
            .get("services")
            .and_then(Value::as_array)
            .map(|services| {
                services
                    .iter()
                    .filter_map(|service| service.get("model").and_then(Value::as_str))
                    .collect()
            })
            .unwrap_or_default();
        let keys: Vec<&str> = models.keys().map(String::as_str).collect();
        if named.is_empty() || keys != named {
            failures.push(format!(
                "{stem}: expected.{family} has the models {keys:?}, the input's services name {named:?}"
            ));
        }
        // Every non-finite float the case records for this family belongs to
        // one of its models: an entry no model prefix takes would never be
        // required of `nonfinite`.
        let family_prefix = format!("/{family}/");
        for (pointer, _) in floats_of(&case, "floats", &stem) {
            let Some(rest) = pointer.strip_prefix(&family_prefix) else {
                continue;
            };
            let owned = keys.iter().any(|model| {
                rest.strip_prefix(&model.replace('~', "~0").replace('/', "~1"))
                    .is_some_and(|tail| tail.starts_with('/'))
            });
            if !owned {
                failures.push(format!(
                    "{stem}: floats entry {pointer} belongs to no model of expected.{family}"
                ));
            }
        }
        for (model, expected) in models {
            match assemble_metrics(&input, model, query) {
                Ok(got) => {
                    check_model(&mut failures, &stem, family, model, &case, expected, &got);
                }
                Err(e) => failures.push(format!("{stem}: {model}: assemble_metrics: Err({e:?})")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} {family} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The corpus is all there: exactly [`CASE_COUNT`] case files (a digit run,
/// `-`, then the slug; `accept.json` excluded), sorted by file name, every
/// one carrying the five case keys, every `floats` pointer a null hole in a
/// metrics family of `expected` and every `input_floats` pointer a null hole
/// of `input`, and exactly [`ACCEPT_ROW_COUNT`] accept rows.
#[test]
fn the_corpus_is_all_there() {
    let mut failures: Vec<String> = Vec::new();
    let cases = corpus();
    if cases.len() != CASE_COUNT {
        failures.push(format!(
            "the corpus changed: expected exactly {CASE_COUNT} cases in {DATA}, found {}",
            cases.len()
        ));
    }
    for (stem, case) in &cases {
        let mut complete = true;
        for key in ["name", "input", "input_floats", "expected", "floats"] {
            if case.get(key).is_none() {
                failures.push(format!("{stem}: the case has no {key} field"));
                complete = false;
            }
        }
        if !complete {
            continue;
        }
        for (pointer, _) in floats_of(case, "floats", stem) {
            let family_ok = ["/metrics/", "/metrics_slots/", "/metrics_queue/"]
                .iter()
                .any(|prefix| pointer.starts_with(prefix));
            let hole = case.get("expected").and_then(|expected| expected.pointer(pointer));
            if !family_ok || hole != Some(&Value::Null) {
                failures.push(format!(
                    "{stem}: floats entry {pointer} is not a null hole in a metrics family of expected (found {hole:?})"
                ));
            }
        }
        for (pointer, _) in floats_of(case, "input_floats", stem) {
            let hole = case.get("input").and_then(|input| input.pointer(pointer));
            if hole != Some(&Value::Null) {
                failures.push(format!(
                    "{stem}: input_floats entry {pointer} is not a null hole of input (found {hole:?})"
                ));
            }
        }
    }
    let path = Path::new(DATA).join("accept.json");
    let value = parse(&read(&path), "accept.json");
    let rows = value
        .get("rows")
        .and_then(Value::as_array)
        .map_or_else(|| panic!("accept.json: no rows array"), Vec::clone);
    if rows.len() != ACCEPT_ROW_COUNT {
        failures.push(format!(
            "accept.json changed: expected exactly {ACCEPT_ROW_COUNT} rows, found {}",
            rows.len()
        ));
    }
    assert!(
        failures.is_empty(),
        "{} corpus failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The plain `metrics` family: `assemble_metrics` with the default query
/// over every case.
#[test]
fn metrics_json_matches_every_case() {
    check_family(
        "metrics",
        MetricsQuery {
            include_slots: false,
            model_queue: false,
            combined: false,
        },
    );
}

/// The `metrics_slots` family: the query asks for the slot table.
#[test]
fn metrics_slots_json_matches_every_case() {
    check_family(
        "metrics_slots",
        MetricsQuery {
            include_slots: true,
            model_queue: false,
            combined: false,
        },
    );
}

/// The `metrics_queue` family: the query asks for the router queue.
#[test]
fn metrics_queue_json_matches_every_case() {
    check_family(
        "metrics_queue",
        MetricsQuery {
            include_slots: false,
            model_queue: true,
            combined: false,
        },
    );
}

/// The Prometheus texts over every case: `render_metrics_prometheus` with
/// no model must equal the case's `prometheus.all` byte for byte, and with
/// each other key the case's text for that model.
#[test]
fn prometheus_matches_every_case() {
    let mut failures: Vec<String> = Vec::new();
    for (stem, case) in corpus() {
        let input_value = case_field(&case, "input", &stem);
        let input_floats = floats_of(&case, "input_floats", &stem);
        let input = match MetricsInput::from_json(input_value, &input_floats) {
            Ok(input) => input,
            Err(e) => {
                failures.push(format!("{stem}: MetricsInput::from_json: {e}"));
                continue;
            }
        };
        let expected_case = case_field(&case, "expected", &stem);
        let Some(prometheus) = expected_case.get("prometheus").and_then(Value::as_object) else {
            panic!("{stem}: expected.prometheus is not an object");
        };
        let Some(all) = prometheus.get("all").and_then(Value::as_str) else {
            panic!("{stem}: expected.prometheus has no \"all\" text");
        };
        match render_metrics_prometheus(&input, None) {
            Ok(text) if text == all => {}
            Ok(text) => failures.push(format!("{stem}: prometheus.all: {}", first_line_difference(all, &text))),
            Err(e) => failures.push(format!("{stem}: prometheus.all: Err({e:?})")),
        }
        for (model, want) in prometheus {
            if model == "all" {
                continue;
            }
            let Some(want) = want.as_str() else {
                panic!("{stem}: expected.prometheus[{model:?}] is not a string");
            };
            match render_metrics_prometheus(&input, Some(&[model.as_str()])) {
                Ok(text) if text == want => {}
                Ok(text) => failures.push(format!(
                    "{stem}: prometheus[{model:?}]: {}",
                    first_line_difference(want, &text)
                )),
                Err(e) => failures.push(format!("{stem}: prometheus[{model:?}]: Err({e:?})")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} prometheus failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The `wants_prometheus` matrix: every accept.json row's expected value is
/// what the real `wants_prometheus` answered (basalt @ 0db0a4faa
/// `serve/prometheus.py` 79-104), and the Rust port must answer the same.
#[test]
fn accept_rows_match() {
    let path = Path::new(DATA).join("accept.json");
    let value = parse(&read(&path), "accept.json");
    let rows = value
        .get("rows")
        .and_then(Value::as_array)
        .map_or_else(|| panic!("accept.json: no rows array"), Vec::clone);
    let mut failures: Vec<String> = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        let triple: &[Value] = row.as_array().map_or(&[], Vec::as_slice);
        let [accept, format, want] = triple else {
            panic!("accept.json row {index} must be a [accept, format, wants] triple");
        };
        let Some(want) = want.as_bool() else {
            panic!("accept.json row {index}: the wanted value is not a bool");
        };
        let got = wants_prometheus(accept.as_str(), format.as_str());
        if got != want {
            failures.push(format!(
                "accept: row {index}: wants_prometheus({accept:?}, {format:?}) = {got}, want {want}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} accept row failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// An unknown model is an `Err(MetricsError::UnknownModel)`, never a panic
/// and never an empty family: on `01-idle`, a model the input does not
/// carry must answer exactly that.
#[test]
fn an_unknown_model_is_an_error() {
    let stem = "01-idle";
    let path = Path::new(DATA).join(format!("{stem}.json"));
    let case = parse(&read(&path), stem);
    let input_value = case_field(&case, "input", stem);
    let input_floats = floats_of(&case, "input_floats", stem);
    let mut failures: Vec<String> = Vec::new();
    match MetricsInput::from_json(input_value, &input_floats) {
        Ok(input) => {
            for (what, query) in [
                ("default", MetricsQuery::default()),
                (
                    "include_slots",
                    MetricsQuery {
                        include_slots: true,
                        model_queue: false,
                        combined: false,
                    },
                ),
                (
                    "model_queue",
                    MetricsQuery {
                        include_slots: false,
                        model_queue: true,
                        combined: false,
                    },
                ),
            ] {
                match assemble_metrics(&input, "no-such-model", query) {
                    Err(MetricsError::UnknownModel(_)) => {}
                    Err(e) => failures.push(format!(
                        "{stem}: unknown model ({what}): got Err({e:?}), expected Err(UnknownModel)"
                    )),
                    Ok(_) => failures.push(format!(
                        "{stem}: unknown model ({what}): got Ok, expected Err(UnknownModel)"
                    )),
                }
            }
            match render_metrics_prometheus(&input, Some(&["no-such-model"])) {
                Err(MetricsError::UnknownModel(_)) => {}
                Err(e) => failures.push(format!(
                    "{stem}: unknown model (prometheus): got Err({e:?}), expected Err(UnknownModel)"
                )),
                Ok(_) => failures.push(format!(
                    "{stem}: unknown model (prometheus): got Ok, expected Err(UnknownModel)"
                )),
            }
        }
        Err(e) => failures.push(format!("{stem}: MetricsInput::from_json: {e}")),
    }
    assert!(
        failures.is_empty(),
        "{} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
