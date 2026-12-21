//! TM13 (lane F), round 2: layer 1 of the tool gate's telemetry rows.
//!
//! `llm-stats`' own parsing, run on Python's and Flowtilla's `/metrics` JSON
//! for every TM10 corpus case, compared field by field. The corpus is the
//! TM10 golden corpus under `tests/data/metrics_tm10/` (written by
//! `tools/metrics_fixtures.py` from the real Python reference, basalt @
//! 0db0a4faa): each case's `expected.metrics[model]` is Python's `/metrics`
//! block for that model, and `assemble_metrics` (the port of `Service.metrics`,
//! basalt @ 0db0a4faa `serve/service.py` 1196-1251) is Flowtilla's. The
//! non-finite floats ride as the corpus's `null` holes plus the case's
//! `floats` / `MetricsJson.nonfinite` pointer lists, encoded here as the
//! strings "NaN"/"Infinity"/"-Infinity" under a `nonfinite` pointer list per
//! side, so the pairs file stays JSON; the driver restores them.
//!
//! The pairs go to `tests/tool_gate_telemetry/drive_pairs.py`, which loads
//! `llm-stats` (never copied, never edited) through the sibling gate's
//! `load_tool` and runs the tool's OWN functions over both sides:
//! `basalt_counters` (llm-stats ls:128-150), `resident_load` (ls:204-217),
//! `slot_last` over every record (ls:849-889) and `maya_figures` over the
//! normalised block (ls:745-812, called the way ls:1428 calls it). The five
//! families - counters, records, load, live, engine - compare the whole
//! record / engine / live dicts over the union of both sides' keys (a key
//! only one side has is a diff naming it) with a type-aware equality the way
//! the tool sees values (a bool equals only the same bool, 0 == 0.0, two NaNs
//! equal, an infinity only the same-signed one), and print one JSON object of
//! the diffs and errors.
//!
//! The second test plants a field on the Flowtilla side in-test (never in
//! the product) - one per family, plus the three the round-2/3 comparisons
//! added: a NaN field set to null with its `nonfinite` entry removed (the
//! hole then never restores), a record field that is the number 1 on both
//! sides set to `true` (the type-aware eq must reject a bool against a
//! number) and a record field that is null on both sides dropped on the
//! Flowtilla side only (the round-3 eq must reject absent against null) -
//! and asserts each diff shows up: the gate's own proof that a broken field
//! is caught.
//!
//! `$FLOWTILLA_TOOLS_DIR` unset: both tests print the standard skip line and
//! pass, as `tool_gate.rs` does.

use flowtilla_server::telemetry::assemble::{assemble_metrics, MetricsInput, MetricsQuery};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// The golden corpus root, relative to the crate (the generator writes here).
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/metrics_tm10");

/// The standard skip line of a test that needs an operator-provided path
/// (the Q13 rule): printed, never a silent pass - `tool_gate.rs`'s own.
const SKIP_LINE: &str = "skipped: FLOWTILLA_TOOLS_DIR is not set";

/// The corpus case the planted-field self-test drives: one finished request
/// record, int `reused`/`queued`/`active`, float `ttft_s`.
const PLANT_CASE: &str = "27-one-finished-request";

/// The corpus case the non-finite plant drives: Python's NaN rides as a
/// `null` hole plus its `nonfinite` entry, so removing the entry leaves the
/// hole un-restored on the Flowtilla side.
const NAN_CASE: &str = "29-nan-and-inf";

/// One driver run's bound (nextest's slow timeout is 120 s of silence; the
/// panic lands first, so the test fails naming the bound instead of being
/// killed).
const DRIVER_BUDGET: Duration = Duration::from_secs(90);

/// The self-test's whole budget: its seven planted driver runs draw on it.
const SELF_BUDGET: Duration = Duration::from_secs(100);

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

/// A case's field by key, or a harness error naming the case.
fn case_field<'a>(case: &'a Value, key: &str, stem: &str) -> &'a Value {
    match case.get(key) {
        Some(value) => value,
        None => panic!("{stem}: the case has no {key} field"),
    }
}

/// One side's non-finite list (`input_floats` or `floats`): every entry is
/// an `[RFC 6901 pointer, kind]` pair, the kind one of `NaN`, `Infinity`
/// and `-Infinity`; any other shape is a harness error naming the case.
fn floats_of<'a>(case: &'a Value, key: &str, stem: &str) -> Vec<(&'a str, &'a str)> {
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
        match kind {
            "NaN" | "Infinity" | "-Infinity" => {}
            other => panic!("{stem}: {key} entry {index}: unknown float kind {other:?}"),
        }
        floats.push((pointer, kind));
    }
    floats
}

fn kind_to_f64(kind: &str, stem: &str, key: &str) -> f64 {
    match kind {
        "NaN" => f64::NAN,
        "Infinity" => f64::INFINITY,
        "-Infinity" => f64::NEG_INFINITY,
        other => panic!("{stem}: {key}: unknown float kind {other:?}"),
    }
}

/// The pairs file's token for a non-finite float: the same three strings the
/// corpus's `floats` lists carry, so the driver restores both sides the same
/// way. A finite float in a `nonfinite` list is a product bug, named.
fn kind_of(value: f64) -> &'static str {
    if value.is_nan() {
        "NaN"
    } else if value.is_infinite() {
        if value.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        }
    } else {
        panic!("a nonfinite list entry is finite: {value}")
    }
}

/// The tools dir from `FLOWTILLA_TOOLS_DIR`, or [`SKIP_LINE`] when it is
/// unset or blank - `tool_gate.rs`'s own rule.
fn tools_dir(var: Option<String>) -> Result<PathBuf, &'static str> {
    match var {
        Some(dir) if !dir.trim().is_empty() => Ok(PathBuf::from(dir)),
        _ => Err(SKIP_LINE),
    }
}

/// One corpus case's pairs: one entry per model key of `expected.metrics`,
/// each `{case, model, python, flowtilla, nonfinite}`. `python` is the
/// case's expected block with its `floats` holes left as `null` and the
/// family's non-finite list beside it; `flowtilla` is what
/// `assemble_metrics` reports for the default query (the JSON route's
/// `include_slots: false, model_queue: false`), with its `nonfinite` holes
/// encoded the same way.
fn pair_for(stem: &str, case: &Value) -> Vec<Value> {
    let input_value = case_field(case, "input", stem);
    let input_floats: Vec<(&str, f64)> = floats_of(case, "input_floats", stem)
        .into_iter()
        .map(|(pointer, kind)| (pointer, kind_to_f64(kind, stem, "input_floats")))
        .collect();
    let input = match MetricsInput::from_json(input_value, &input_floats) {
        Ok(input) => input,
        Err(e) => panic!("{stem}: MetricsInput::from_json: {e}"),
    };
    let models = case_field(case, "expected", stem)
        .get("metrics")
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{stem}: expected.metrics is not an object"));
    // RFC 6901: a model name's `~` and `/` are escaped as `~0` and `~1`.
    let case_floats = floats_of(case, "floats", stem);
    models
        .iter()
        .map(|(model, python)| {
            let got = match assemble_metrics(
                &input,
                model,
                MetricsQuery {
                    include_slots: false,
                    model_queue: false,
                    combined: false,
                },
            ) {
                Ok(got) => got,
                Err(e) => panic!("{stem}: {model}: assemble_metrics: Err({e:?})"),
            };
            // No trailing slash: `rest` keeps its leading `/`, so the
            // starts_with check below is the segment boundary - a model name
            // that is a prefix of a longer one drops the longer one's
            // pointers (their `rest` would not start with `/`).
            let prefix = format!("/metrics/{}", model.replace('~', "~0").replace('/', "~1"));
            let py_nonfinite: Vec<Value> = case_floats
                .iter()
                .filter_map(|(pointer, kind)| {
                    let rest = pointer.strip_prefix(&prefix).filter(|rest| rest.starts_with('/'))?;
                    Some(json!([rest, kind]))
                })
                .collect();
            let ft_nonfinite: Vec<Value> = got
                .nonfinite
                .iter()
                .map(|(pointer, value)| json!([pointer, kind_of(*value)]))
                .collect();
            json!({
                "case": stem,
                "model": model,
                "python": python,
                "flowtilla": got.value,
                "nonfinite": {"python": py_nonfinite, "flowtilla": ft_nonfinite},
            })
        })
        .collect()
}

/// Run the driver bounded, as `tool_gate.rs` does: its streams go to files
/// (no pipe can fill), the child is polled against `within`, and on the
/// deadline it is killed and reaped and the test fails naming the bound.
fn run_driver(tools_dir: &Path, pairs: &Path, dir: &Path, tag: &str, within: Duration) -> (ExitStatus, String, String) {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let driver = repo_root.join("tests/tool_gate_telemetry/drive_pairs.py");
    let out_path = dir.join(format!("driver-{tag}.out"));
    let err_path = dir.join(format!("driver-{tag}.err"));
    let out = match fs::File::create(&out_path) {
        Ok(file) => file,
        Err(e) => panic!("cannot open the driver's stdout file {}: {e}", out_path.display()),
    };
    let err = match fs::File::create(&err_path) {
        Ok(file) => file,
        Err(e) => panic!("cannot open the driver's stderr file {}: {e}", err_path.display()),
    };
    let mut cmd = Command::new("python3");
    cmd.arg("-I")
        .arg(&driver)
        .arg("--tools-dir")
        .arg(tools_dir)
        .arg("--pairs")
        .arg(pairs)
        .current_dir(&repo_root)
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => panic!("python3 runs the telemetry driver: {e}"),
    };
    let deadline = Instant::now() + within;
    let status = loop {
        let waited = match child.try_wait() {
            Ok(waited) => waited,
            Err(e) => panic!("try_wait the driver: {e}"),
        };
        if let Some(status) = waited {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "drive_pairs.py did not finish within {} s and was killed: stderr:\n{}",
                within.as_secs(),
                fs::read_to_string(&err_path).unwrap_or_default()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    (
        status,
        fs::read_to_string(&out_path).unwrap_or_default(),
        fs::read_to_string(&err_path).unwrap_or_default(),
    )
}

/// The driver's answer: (reported pair count, diffs, errors), each missing
/// list a harness error naming the answer.
fn driver_answer(stdout: &str) -> (u64, Vec<Value>, Vec<Value>) {
    let out: Value = serde_json::from_str(stdout)
        .unwrap_or_else(|e| panic!("drive_pairs.py's answer is not one JSON object ({e}):\n{stdout}"));
    let reported = out
        .get("pairs")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("the driver's answer has no \"pairs\" count:\n{stdout}"));
    let list = |key: &str| {
        out.get(key)
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_else(|| panic!("the driver's answer has no {key:?} list:\n{stdout}"))
    };
    (reported, list("diffs"), list("errors"))
}

/// One diff entry as a line naming case, model, family and field, with both
/// values; a malformed entry is reported whole.
fn diff_line(diff: &Value) -> String {
    let field = |key: &str| diff.get(key).and_then(Value::as_str).map(str::to_string);
    let show = |key: &str| diff.get(key).map_or_else(String::new, Value::to_string);
    match (field("case"), field("model"), field("family"), field("field")) {
        (Some(case), Some(model), Some(family), Some(field)) => format!(
            "{case}: {model}: {family}.{field}: python {p}, flowtilla {f}",
            p = show("python"),
            f = show("flowtilla")
        ),
        _ => format!("a malformed diff entry: {diff:?}"),
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("tool_gate_telemetry")
        .join(name);
    if let Err(e) = fs::create_dir_all(&dir) {
        panic!("the scratch dir creates under CARGO_TARGET_TMPDIR: {e}");
    }
    dir
}

/// Layer 1: every corpus case's every model, Python's `expected.metrics`
/// block against Flowtilla's `assemble_metrics`, parsed by `llm-stats`' own
/// functions on both sides and compared field by field.
#[test]
fn llm_stats_parses_python_and_flowtilla_metrics_alike() {
    let tools_dir = match tools_dir(std::env::var("FLOWTILLA_TOOLS_DIR").ok()) {
        Ok(dir) => dir,
        Err(skip) => {
            println!("{skip}");
            return;
        }
    };
    let mut pairs = Vec::new();
    for (stem, case) in corpus() {
        pairs.extend(pair_for(&stem, &case));
    }
    assert!(!pairs.is_empty(), "the corpus carries no (case, model) pair");
    let py_nonfinite_total: usize = pairs
        .iter()
        .map(|pair| {
            pair.get("nonfinite")
                .and_then(|nonfinite| nonfinite.get("python"))
                .and_then(Value::as_array)
                .map_or(0, Vec::len)
        })
        .sum();
    // The independent recount: for every corpus case and every model of its
    // `expected.metrics`, the case's `floats` pointers under
    // `/metrics/<model>/` (the model escaped the way pair_for escapes it),
    // counted with their own loop, never through pair_for.
    let mut counted: usize = 0;
    for (stem, case) in corpus() {
        let Some(floats) = case.get("floats").and_then(Value::as_array) else {
            panic!("{stem}: the case carries a floats list");
        };
        let models = case_field(&case, "expected", &stem)
            .get("metrics")
            .and_then(Value::as_object)
            .unwrap_or_else(|| panic!("{stem}: expected.metrics is not an object"));
        for (model, _) in models {
            // RFC 6901: a model name's `~` and `/` are escaped as `~0` and
            // `~1`, the way pair_for escapes them; the trailing slash keeps
            // the segment boundary, as pair_for's prefix check does.
            let prefix = format!("/metrics/{}/", model.replace('~', "~0").replace('/', "~1"));
            for entry in floats {
                let pointer = entry
                    .as_array()
                    .and_then(|pair| pair.first())
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{stem}: a floats entry is not a [pointer, kind] pair"));
                if pointer.starts_with(&prefix) {
                    counted += 1;
                }
            }
        }
    }
    println!(
        "the pairs carry {py_nonfinite_total} python non-finite float(s); \
         an independent count of the corpus's floats under /metrics/<model>/ is {counted}"
    );
    assert_eq!(
        counted, py_nonfinite_total,
        "the pairs' python non-finite count differs from an independent count of the corpus's floats"
    );
    assert!(
        py_nonfinite_total > 0,
        "the corpus's non-finite floats never reached the pairs' python side: \
         case 29-nan-and-inf carries some, so the prefix must not filter them out"
    );
    let dir = scratch("corpus");
    let pairs_path = dir.join("pairs.json");
    let bytes = match serde_json::to_vec_pretty(&pairs) {
        Ok(bytes) => bytes,
        Err(e) => panic!("the pairs serialize: {e}"),
    };
    if let Err(e) = fs::write(&pairs_path, bytes) {
        panic!("cannot write {}: {e}", pairs_path.display());
    }
    println!("wrote {} (case, model) pairs to {}", pairs.len(), pairs_path.display());

    let (status, stdout, stderr) = run_driver(&tools_dir, &pairs_path, &dir, "corpus", DRIVER_BUDGET);
    assert!(
        status.success(),
        "drive_pairs.py exited with {status:?}, not 0:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let (reported, diffs, errors) = driver_answer(&stdout);
    println!(
        "the driver compared {reported} (case, model) pairs: {} diff(s), {} error(s)",
        diffs.len(),
        errors.len()
    );
    assert!(reported > 0, "the driver compared no pair");
    assert_eq!(
        reported,
        pairs.len() as u64,
        "the driver's pair count differs from the pairs file's"
    );
    let mut failures: Vec<String> = Vec::new();
    for error in &errors {
        failures.push(match error.as_str() {
            Some(text) => format!("driver error: {text}"),
            None => format!("driver error: {error:?}"),
        });
    }
    for diff in &diffs {
        failures.push(diff_line(diff));
    }
    assert!(
        failures.is_empty(),
        "the tool gate's telemetry rows differ on {} field(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The mutation helpers of the self-test: each plants one field on a clone
/// of the pair, in-test only - never in the product. Every helper takes the
/// whole pair entry, because one plant must also drop a `nonfinite` entry.
fn flowtilla_mut(entry: &mut Value) -> &mut Value {
    match entry.get_mut("flowtilla") {
        Some(side) => side,
        None => panic!("the pair carries the flowtilla side"),
    }
}

fn mutate_totals_reused(entry: &mut Value) {
    let Some(totals) = flowtilla_mut(entry).get_mut("totals").and_then(Value::as_object_mut) else {
        panic!("the flowtilla side has a totals block");
    };
    let Some(reused) = totals.get("reused").and_then(Value::as_i64) else {
        panic!("totals.reused is an int");
    };
    totals.insert("reused".to_string(), Value::from(reused + 1));
}

fn mutate_live_queued(entry: &mut Value) {
    let Some(live) = flowtilla_mut(entry).get_mut("live").and_then(Value::as_object_mut) else {
        panic!("the flowtilla side has a live block");
    };
    let Some(queued) = live.get("queued").and_then(Value::as_i64) else {
        panic!("live.queued is an int");
    };
    live.insert("queued".to_string(), Value::from(queued + 1));
}

fn mutate_ttft_s(entry: &mut Value) {
    let Some(record) = flowtilla_mut(entry)
        .get_mut("requests")
        .and_then(Value::as_array_mut)
        .and_then(|rows| rows.first_mut())
    else {
        panic!("the case carries a request record");
    };
    let Some(ttft) = record.get("ttft_s").and_then(Value::as_f64) else {
        panic!("requests[0].ttft_s is a float");
    };
    let Some(fields) = record.as_object_mut() else {
        panic!("the record is an object");
    };
    fields.insert("ttft_s".to_string(), Value::from(ttft + 0.01));
}

fn mutate_slots_active(entry: &mut Value) {
    let Some(slots) = flowtilla_mut(entry)
        .get_mut("live")
        .and_then(|live| live.get_mut("slots"))
    else {
        panic!("the flowtilla side has live.slots");
    };
    let Some(active) = slots.get("active").and_then(Value::as_i64) else {
        panic!("live.slots.active is an int");
    };
    let Some(fields) = slots.as_object_mut() else {
        panic!("live.slots is an object");
    };
    fields.insert("active".to_string(), Value::from(active + 1));
}

/// M1's proof: the field where Python has NaN (`/live/tok_s` of the corpus
/// case) is set to null on the Flowtilla side, with its `nonfinite` entry
/// removed - the hole is then never restored, so the live family must diff
/// it: python NaN, flowtilla null.
fn mutate_nan_field_null(entry: &mut Value) {
    let Some(live) = flowtilla_mut(entry).get_mut("live").and_then(Value::as_object_mut) else {
        panic!("the flowtilla side has a live block");
    };
    live.insert("tok_s".to_string(), Value::Null);
    let Some(rows) = entry
        .get_mut("nonfinite")
        .and_then(|nonfinite| nonfinite.get_mut("flowtilla"))
        .and_then(Value::as_array_mut)
    else {
        panic!("the pair carries the flowtilla nonfinite list");
    };
    rows.retain(|row| {
        !row.as_array().is_some_and(|pair| {
            pair.first().and_then(Value::as_str) == Some("/live/tok_s")
                && pair.get(1).and_then(Value::as_str) == Some("NaN")
        })
    });
}

/// M2's proof: a record field that is the number 1 on both sides
/// (`requests[1].slot`) becomes `true` on the Flowtilla side - the
/// type-aware eq must reject a bool against a number, so the records family
/// must diff it.
fn mutate_slot_to_bool(entry: &mut Value) {
    fn record_slot(side: &Value) -> Option<&Value> {
        side.get("requests")
            .and_then(Value::as_array)
            .and_then(|rows| rows.get(1))
            .and_then(|record| record.get("slot"))
    }
    for side_name in ["python", "flowtilla"] {
        let Some(side) = entry.get(side_name) else {
            panic!("the pair carries the {side_name} side");
        };
        match record_slot(side) {
            Some(slot) if slot.as_i64() == Some(1) => {}
            other => panic!("requests[1].slot is the number 1 on the {side_name} side, found {other:?}"),
        }
    }
    let Some(record) = flowtilla_mut(entry)
        .get_mut("requests")
        .and_then(Value::as_array_mut)
        .and_then(|rows| rows.get_mut(1))
    else {
        panic!("the case carries a second request record");
    };
    let Some(fields) = record.as_object_mut() else {
        panic!("the record is an object");
    };
    fields.insert("slot".to_string(), Value::Bool(true));
}

/// The round-3 proof: a record field that is JSON null on BOTH sides
/// (`requests[0].draft_len`) is dropped on the Flowtilla side only - an
/// absent key is a diff, never a match with null, so the records family must
/// diff it: python null, flowtilla "<absent>".
fn mutate_null_key_dropped(entry: &mut Value) {
    fn record_draft_len(side: &Value) -> Option<&Value> {
        side.get("requests")
            .and_then(Value::as_array)
            .and_then(|rows| rows.first())
            .and_then(|record| record.get("draft_len"))
    }
    for side_name in ["python", "flowtilla"] {
        let Some(side) = entry.get(side_name) else {
            panic!("the pair carries the {side_name} side");
        };
        match record_draft_len(side) {
            Some(field) if field.is_null() => {}
            other => panic!("requests[0].draft_len is null on the {side_name} side, found {other:?}"),
        }
    }
    let Some(record) = flowtilla_mut(entry)
        .get_mut("requests")
        .and_then(Value::as_array_mut)
        .and_then(|rows| rows.get_mut(0))
    else {
        panic!("the case carries a request record");
    };
    let Some(fields) = record.as_object_mut() else {
        panic!("the record is an object");
    };
    assert!(
        fields.remove("draft_len").is_some(),
        "the flowtilla record carries the draft_len key to drop"
    );
}

/// One planted-field mutation of the self-test: its name, the corpus case it
/// drives, the in-test mutation of the pair, and the (family, field) diffs
/// it must show up as.
type Plant = (
    &'static str,
    &'static str,
    fn(&mut Value),
    &'static [(&'static str, &'static str)],
);

/// One planted pair through the driver: write it, run the driver on it
/// within `within`, and return the diffs - a non-zero exit, a pair count
/// other than one and any driver error fail the run by name.
fn run_planted(tools_dir: &Path, dir: &Path, name: &str, entry: &Value, within: Duration) -> Vec<Value> {
    let pairs_path = dir.join(format!("planted-{name}.json"));
    let bytes = match serde_json::to_vec(std::slice::from_ref(entry)) {
        Ok(bytes) => bytes,
        Err(e) => panic!("the planted pair serializes: {e}"),
    };
    if let Err(e) = fs::write(&pairs_path, bytes) {
        panic!("cannot write {}: {e}", pairs_path.display());
    }
    let (status, stdout, stderr) = run_driver(tools_dir, &pairs_path, dir, name, within);
    assert!(
        status.success(),
        "drive_pairs.py exited with {status:?} on the {name} plant:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let (reported, diffs, errors) = driver_answer(&stdout);
    assert_eq!(
        reported, 1,
        "the {name} plant's driver run compared {reported} pairs, not 1"
    );
    assert!(
        errors.is_empty(),
        "the {name} plant's driver run reported errors: {errors:?}"
    );
    diffs
}

/// The self-test: a planted field breaks the diff. For the corpus case with
/// a request record, the pair is mutated once per family - `totals.reused +
/// 1`, `live.queued + 1`, `requests[0].ttft_s + 0.01`, `live.slots.active +
/// 1` - plus one more, a record field that is null on both sides dropped on
/// the Flowtilla side only (absent must diff, never match null). For the
/// corpus case with non-finite floats, twice more: the NaN field set to null
/// with its `nonfinite` entry removed, and a record field that is the number
/// 1 on both sides set to `true`. The driver runs on each planted pair, and
/// the expected (family, field) must appear in its diffs.
#[test]
fn a_planted_field_breaks_the_diff() {
    let tools_dir = match tools_dir(std::env::var("FLOWTILLA_TOOLS_DIR").ok()) {
        Ok(dir) => dir,
        Err(skip) => {
            println!("{skip}");
            return;
        }
    };
    let mut bases: Vec<(&'static str, Value)> = Vec::new();
    for stem in [PLANT_CASE, NAN_CASE] {
        let path = Path::new(DATA).join(format!("{stem}.json"));
        let case = parse(&read(&path), stem);
        let mut pairs = pair_for(stem, &case);
        assert_eq!(pairs.len(), 1, "the planted case {stem} must carry exactly one model");
        bases.push((stem, pairs.remove(0)));
    }
    let dir = scratch("planted");
    let deadline = Instant::now() + SELF_BUDGET;

    let plants: [Plant; 7] = [
        (
            "totals-reused",
            PLANT_CASE,
            mutate_totals_reused,
            &[
                ("counters", "prompt_tokens_cached_total"),
                ("counters", "prompt_tokens_total"),
            ],
        ),
        (
            "live-queued",
            PLANT_CASE,
            mutate_live_queued,
            &[("counters", "requests_deferred"), ("load", "queued")],
        ),
        ("requests-ttft-s", PLANT_CASE, mutate_ttft_s, &[("records", "0.ttft_s")]),
        (
            "slots-active",
            PLANT_CASE,
            mutate_slots_active,
            &[("counters", "requests_processing"), ("load", "active")],
        ),
        ("nan-field-null", NAN_CASE, mutate_nan_field_null, &[("live", "tok_s")]),
        ("slot-to-bool", NAN_CASE, mutate_slot_to_bool, &[("records", "1.slot")]),
        (
            "null-key-dropped",
            PLANT_CASE,
            mutate_null_key_dropped,
            &[("records", "0.draft_len")],
        ),
    ];
    for (name, case_stem, mutate, expected) in plants {
        let Some((_, base)) = bases.iter().find(|(stem, _)| *stem == case_stem) else {
            panic!("the self-test built no base pair for case {case_stem}");
        };
        let mut entry = base.clone();
        mutate(&mut entry);
        let Some(named_case) = entry.get("case").and_then(Value::as_str) else {
            panic!("the pair names its case");
        };
        let Some(named_model) = entry.get("model").and_then(Value::as_str) else {
            panic!("the pair names its model");
        };
        let case_name = named_case.to_string();
        let model = named_model.to_string();
        let within = deadline.saturating_duration_since(Instant::now());
        assert!(
            !within.is_zero(),
            "the self-test ran out of budget before the {name} plant"
        );
        let diffs = run_planted(&tools_dir, &dir, name, &entry, within);
        for (family, field) in expected {
            let hit = diffs.iter().any(|diff| {
                diff.get("family").and_then(Value::as_str) == Some(family)
                    && diff.get("field").and_then(Value::as_str) == Some(field)
                    && diff.get("case").and_then(Value::as_str) == Some(case_name.as_str())
                    && diff.get("model").and_then(Value::as_str) == Some(model.as_str())
            });
            assert!(
                hit,
                "the {name} plant did not show up as a {family}.{field} diff: {diffs:#?}"
            );
        }
        println!("the {name} plant broke the diff at {expected:?}");
    }
}
