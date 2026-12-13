//! The Prometheus text renderer (lane F, TM3): the goldens.
//!
//! Python: basalt @ 0db0a4faa, `serve/prometheus.py`. Every case under
//! `tests/data/prom_tm3/cases/` is a (metrics dict, prom snapshot) pair list
//! plus the exact text `render_prometheus` returned for it; the snapshots are
//! built by the real `PromStats().record(...)` (plus, for the
//! `snapshot_families*` cases, the keys `Service.prom_snapshot` injects). The
//! corpus is written by
//! `BASALT_REF=<basalt tree> python3 -I crates/flowtilla-server/tests/data/prom_tm3/gen.py`;
//! never edit a case by hand.
//!
//! The three snapshot-side families (expert lookups, draft positions,
//! conversation-cache restores) ride in the snapshot dict the way
//! `Service.prom_snapshot` puts them there (basalt @ 0db0a4faa
//! serve/service.py 1253-1263, shapes from serve/engine/console.py 262-268,
//! summed across pool replicas by serve/router.py 819-840); `PromStatsInput`
//! carries them as its three optional fields and the `snapshot_families*`
//! cases pin their rendering and exact output position.

use flowtilla_server::telemetry::prom::{
    render_prometheus, wants_prometheus, ConversationTotals, HistSnap, PromStatsInput, CONTENT_TYPE,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// The golden corpus root, relative to the crate (the generator writes here).
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/prom_tm3");

/// Every golden-driven loop asserts a minimum count: the corpus must not
/// silently shrink to nothing.
const MIN_CASES: usize = 23;
const MIN_WANTS: usize = 22;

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

/// The first line where the two texts differ, for a useful panic.
fn first_difference(expected: &str, got: &str) -> String {
    for (i, (e, g)) in expected.lines().zip(got.lines()).enumerate() {
        if e != g {
            return format!("line {}: expected {e:?}, got {g:?}", i + 1);
        }
    }
    format!(
        "same lines but different length: expected {} lines, got {} lines",
        expected.lines().count(),
        got.lines().count()
    )
}

/// Every case file: `render_prometheus` on the recorded entries equals the
/// recorded expected text, byte for byte.
#[test]
fn prom_tm3_render_prometheus_matches_every_golden_case() {
    let dir = Path::new(DATA).join("cases");
    let mut files: Vec<PathBuf> = Vec::new();
    let read_dir = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) => panic!("cannot read {}: {e}", dir.display()),
    };
    for entry in read_dir {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => panic!("cannot read {}: {e}", dir.display()),
        };
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "json") {
            files.push(path);
        }
    }
    files.sort();
    assert!(
        files.len() >= MIN_CASES,
        "the golden corpus shrank: expected at least {MIN_CASES} cases in {}, found {}",
        dir.display(),
        files.len()
    );

    for path in &files {
        let name = match path.file_stem() {
            Some(stem) => stem.to_string_lossy().into_owned(),
            None => path.display().to_string(),
        };
        let case = parse(&read(path), &name);
        let entries = case
            .get("entries")
            .and_then(Value::as_array)
            .map_or_else(|| panic!("{name}: no entries array"), Vec::clone);
        let expected = case
            .get("expected")
            .and_then(Value::as_str)
            .map_or_else(|| panic!("{name}: no expected text"), str::to_string);

        let mut pairs: Vec<(Value, PromStatsInput)> = Vec::new();
        for (i, pair) in entries.iter().enumerate() {
            let pair_slice: &[Value] = pair.as_array().map_or(&[], Vec::as_slice);
            let (metrics, snapshot) = match pair_slice {
                [metrics, snapshot] => (metrics.clone(), snapshot),
                _ => panic!("{name}: entry {i} must be a [metrics, snapshot] pair"),
            };
            let stats = match PromStatsInput::from_json(snapshot) {
                Ok(stats) => stats,
                Err(e) => panic!("{name}: entry {i}: {e}"),
            };
            pairs.push((metrics, stats));
        }

        let got = match render_prometheus(&pairs) {
            Ok(text) => text,
            Err(e) => panic!("{name}: render_prometheus returned Err: {e}"),
        };
        assert_eq!(got, expected, "case {name}: {}", first_difference(&expected, &got));
    }
}

/// The port is total: a value Python's `int()` coercion rejects comes back as
/// an `Err`, never a panic (Python raises inside `render_prometheus`; a panic
/// here would take the scrape - and the process - down instead). A non-empty
/// list where `slots.active` is read is truthy, so Python's
/// `int(slots.get("active") or 0)` reaches `int(["x"])` and raises `TypeError`.
#[test]
fn prom_tm3_render_prometheus_returns_err_instead_of_panicking() {
    let metrics = parse(r#"{"live": {"slots": {"active": ["x"]}}}"#, "the metrics fixture");
    let snapshot = parse(
        r#"{"ttft": [[0.01], [0, 0], 0.0, 0], "e2e": [[0.1], [0, 0], 0.0, 0], "tpot": [[0.002], [0, 0], 0.0, 0]}"#,
        "the snapshot fixture",
    );
    let stats = match PromStatsInput::from_json(&snapshot) {
        Ok(stats) => stats,
        Err(e) => panic!("the snapshot fixture does not parse: {e}"),
    };
    let result = render_prometheus(&[(metrics, stats)]);
    assert!(
        result.is_err(),
        "a list where int() reads it must be an Err, got Ok({:?})",
        result.ok()
    );
}

/// The Content-Type const equals the reference's `serve.prometheus.CONTENT_TYPE`
/// (basalt @ 0db0a4faa serve/prometheus.py 10), which the generator records
/// into wants.json: a typo or a version bump in the Rust const fails here.
#[test]
fn prom_tm3_content_type_matches_the_reference() {
    let path = Path::new(DATA).join("wants.json");
    let value = parse(&read(&path), "wants.json");
    let expected = value
        .get("content_type")
        .and_then(Value::as_str)
        .map_or_else(|| panic!("wants.json: no content_type string"), str::to_string);
    assert_eq!(
        CONTENT_TYPE, expected,
        "CONTENT_TYPE differs from serve.prometheus.CONTENT_TYPE"
    );
}

/// The `wants_prometheus` matrix: every row's expected value was produced by
/// the real `wants_prometheus` (the generator calls it), and the Rust port
/// must answer the same for every row - including the tie (Prometheus wins)
/// and the two stock scraper Accept headers.
#[test]
fn prom_tm3_wants_prometheus_matches_the_reference_matrix() {
    let path = Path::new(DATA).join("wants.json");
    let value = parse(&read(&path), "wants.json");
    let cases = value
        .get("cases")
        .and_then(Value::as_array)
        .map_or_else(|| panic!("wants.json: no cases array"), Vec::clone);
    assert!(
        cases.len() >= MIN_WANTS,
        "the wants matrix shrank: expected at least {MIN_WANTS} rows, found {}",
        cases.len()
    );

    for (i, case) in cases.iter().enumerate() {
        let string_field = |field: &str| match case.get(field) {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_str()
                    .map_or_else(|| panic!("wants case {i}: {field} is not a string"), str::to_string),
            ),
        };
        let accept = string_field("accept");
        let format = string_field("format");
        let expected = case
            .get("expected")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| panic!("wants case {i}: no expected value"));
        let got = wants_prometheus(accept.as_deref(), format.as_deref());
        assert_eq!(
            got, expected,
            "wants case {i}: wants_prometheus({accept:?}, {format:?})"
        );
    }
}

/// The three empty histograms over the reference's bucket bounds (basalt @
/// 0db0a4faa serve/prometheus.py 12-14), as the `one_model_idle` golden's
/// snapshot records them: one more count than bucket, sum and count 0.
fn empty_hists() -> (HistSnap, HistSnap, HistSnap) {
    (
        HistSnap {
            buckets: vec![0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
            counts: vec![0; 13],
            sum: 0.0,
            count: 0,
        },
        HistSnap {
            buckets: vec![0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
            counts: vec![0; 12],
            sum: 0.0,
            count: 0,
        },
        HistSnap {
            buckets: vec![0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0],
            counts: vec![0; 10],
            sum: 0.0,
            count: 0,
        },
    )
}

/// A recorded snapshot with the three snapshot-side families filled in, as
/// JSON: the values the reference's own tests inject (basalt @ 0db0a4faa
/// `serve/tests/test_prometheus.py` 343, 367-368).
fn with_families(snapshot: &Value) -> Value {
    let mut out = snapshot.clone();
    out["expert_lookups"] = json!({"vram": 800, "peer": 100, "ram": 80, "ssd": 20});
    out["accept_pos"] = json!([[90, 100], [60, 100]]);
    out["conversation_totals"] = json!({"restores": 2, "restored_tokens": 200_000, "restored_ms": 1250.5});
    out
}

/// The struct literal [`with_families`] describes: the same three families,
/// non-default, over the same empty histograms.
fn family_literal_stats() -> PromStatsInput {
    let (ttft, e2e, tpot) = empty_hists();
    PromStatsInput {
        ttft,
        e2e,
        tpot,
        expert_lookups: Some(vec![
            ("vram".to_string(), 800),
            ("peer".to_string(), 100),
            ("ram".to_string(), 80),
            ("ssd".to_string(), 20),
        ]),
        accept_pos: Some(vec![(90, 100), (60, 100)]),
        conversation_totals: Some(ConversationTotals {
            restores: 2,
            restored_tokens: 200_000,
            restored_ms: 1250.5,
        }),
        ..Default::default()
    }
}

/// The lines the reference renders for those values (basalt @ 0db0a4faa
/// `serve/tests/test_prometheus.py` 356-358 for the three restore counters and
/// 372-379 for the tiers and the draft positions - it asserts positions 1 and
/// 3, the literal uses 1 and 2), in the Builder's family order: every
/// position's offered sample before every position's accepted one.
const FAMILY_LINES: [&str; 11] = [
    "basalt_expert_lookups_total{model_name=\"TestModel\",tier=\"vram\"} 800",
    "basalt_expert_lookups_total{model_name=\"TestModel\",tier=\"peer\"} 100",
    "basalt_expert_lookups_total{model_name=\"TestModel\",tier=\"ram\"} 80",
    "basalt_expert_lookups_total{model_name=\"TestModel\",tier=\"ssd\"} 20",
    "basalt_draft_position_offered_total{model_name=\"TestModel\",position=\"1\"} 100",
    "basalt_draft_position_offered_total{model_name=\"TestModel\",position=\"2\"} 100",
    "basalt_draft_position_accepted_total{model_name=\"TestModel\",position=\"1\"} 90",
    "basalt_draft_position_accepted_total{model_name=\"TestModel\",position=\"2\"} 60",
    "basalt_conversation_cache_restores_total{model_name=\"TestModel\"} 2",
    "basalt_conversation_cache_restored_tokens_total{model_name=\"TestModel\"} 200000",
    "basalt_conversation_cache_restore_seconds_total{model_name=\"TestModel\"} 1.2505",
];

/// The TM10-style API: a `PromStatsInput` built through the struct literal
/// (public fields + `..Default::default()`), never `from_json`, renders the
/// same bytes as the same golden case through `from_json` - and as the golden
/// itself. The literal is the `one_model_idle` case's snapshot hand-written:
/// the three empty histograms over the reference's bucket bounds (basalt @
/// 0db0a4faa serve/prometheus.py 12-14) and nothing recorded, so every other
/// field comes from `Default`. The same literal with the three snapshot-side
/// families filled in - non-default `expert_lookups`, `accept_pos` and
/// `conversation_totals` - must render them exactly as `from_json` renders the
/// same values, and must render the lines the reference renders.
#[test]
fn prom_tm3_struct_literal_renders_the_same_bytes_as_from_json() {
    let path = Path::new(DATA).join("cases").join("one_model_idle.json");
    let case = parse(&read(&path), "one_model_idle");
    let entries = case
        .get("entries")
        .and_then(Value::as_array)
        .and_then(|entries| entries.first())
        .and_then(Value::as_array)
        .map_or_else(|| panic!("one_model_idle: no [metrics, snapshot] pair"), Vec::clone);
    let [metrics, snapshot] = entries.as_slice() else {
        panic!("one_model_idle: the entry must be a [metrics, snapshot] pair");
    };
    let golden = case
        .get("expected")
        .and_then(Value::as_str)
        .map_or_else(|| panic!("one_model_idle: no expected text"), str::to_string);

    let from_json_stats = match PromStatsInput::from_json(snapshot) {
        Ok(stats) => stats,
        Err(e) => panic!("one_model_idle: from_json: {e}"),
    };
    let (ttft, e2e, tpot) = empty_hists();
    let literal_stats = PromStatsInput {
        ttft,
        e2e,
        tpot,
        ..Default::default()
    };

    let from_json_text = match render_prometheus(&[(metrics.clone(), from_json_stats)]) {
        Ok(text) => text,
        Err(e) => panic!("one_model_idle: from_json render: {e}"),
    };
    let literal_text = match render_prometheus(&[(metrics.clone(), literal_stats)]) {
        Ok(text) => text,
        Err(e) => panic!("one_model_idle: literal render: {e}"),
    };
    assert_eq!(
        literal_text, from_json_text,
        "the struct literal and from_json render different bytes"
    );
    assert_eq!(
        from_json_text,
        golden,
        "one_model_idle: {}",
        first_difference(&golden, &from_json_text)
    );

    // The same literal with the three snapshot-side families filled in: the
    // struct-literal path must render them exactly as `from_json` renders the
    // same values, and must render the lines the reference renders.
    let family_from_json = match PromStatsInput::from_json(&with_families(snapshot)) {
        Ok(stats) => stats,
        Err(e) => panic!("one_model_idle: from_json with the snapshot families: {e}"),
    };
    let family_json_text = match render_prometheus(&[(metrics.clone(), family_from_json)]) {
        Ok(text) => text,
        Err(e) => panic!("one_model_idle: from_json render with the families: {e}"),
    };
    let family_literal_text = match render_prometheus(&[(metrics.clone(), family_literal_stats())]) {
        Ok(text) => text,
        Err(e) => panic!("one_model_idle: literal render with the families: {e}"),
    };
    assert_eq!(
        family_literal_text,
        family_json_text,
        "the struct literal and from_json render the snapshot families differently: {}",
        first_difference(&family_json_text, &family_literal_text)
    );
    for line in FAMILY_LINES {
        assert!(
            family_literal_text.contains(line),
            "the struct-literal render lost the family line {line:?}"
        );
    }
}
