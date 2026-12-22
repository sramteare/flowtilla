//! The restart seed of the request counter against Basalt v0.10.0
//! (`tests/data/totals_seed/cases.json`, made by `tools/totals_seed_fixtures.py` from the real
//! `ServiceCore.load_totals` / `_save_totals`): `TotalsStart::seeds` is Python's loaded
//! `requests_done`, and after the two requests a seeded core numbers `seed + 1` and `seed + 2`, the
//! books and the file hold what Python's file holds, with Python's row ids.
//!
//! No `unwrap()`/`expect()`: a `let`-else into a `panic!`. Every wait is bounded.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use flowtilla_router::api::{AccountingHook, RequestSummary};
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::CliPrices;
use serde_json::Value;

const READ_BOUND: Duration = Duration::from_secs(10);
const MODEL: &str = "m";

fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_seed/cases.json");
    read_json(&path)
}

fn read_json(path: &Path) -> Value {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => panic!("cannot read {}: {e}", path.display()),
    };
    match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(e) => panic!("{}: invalid JSON: {e}", path.display()),
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/totals_seed_v010")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    if let Err(e) = fs::create_dir_all(&dir) {
        panic!("the scratch dir {} creates: {e}", dir.display());
    }
    dir
}

fn num_u32(value: &Value, what: &str) -> u32 {
    match value.as_u64().and_then(|n| u32::try_from(n).ok()) {
        Some(n) => n,
        None => panic!("{what} is not a u32: {value}"),
    }
}

fn num_f64(value: &Value, what: &str) -> f64 {
    match value.as_f64() {
        Some(n) => n,
        None => panic!("{what} is not a number: {value}"),
    }
}

/// One finished request carrying the case's five added figures.
fn summary_of(add: &Value) -> RequestSummary {
    RequestSummary {
        path: "/v1/chat/completions".to_string(),
        slot: Some(0),
        started_unix_s: 1_765_411_200.0,
        duration_s: 1.0,
        finish: "stop".to_string(),
        prompt_tokens: num_u32(&add["prompt"], "prompt"),
        reused: Some(num_u32(&add["reused"], "reused")),
        output_tokens: num_u32(&add["written"], "written"),
        prompt_ms: Some(num_f64(&add["prompt_ms"], "prompt_ms")),
        decode_ms: Some(num_f64(&add["decode_ms"], "decode_ms")),
        generated: None,
        ttft_s: None,
        drafts_offered: None,
        drafts_accepted: None,
        hit_rate: None,
        pcie_share: None,
        ssd_share: None,
        draft_len: None,
    }
}

/// Once this answers, every accounted message sent before it has been handled.
async fn settled(registry: &TotalsRegistry) {
    if let Err(e) = tokio::time::timeout(READ_BOUND, registry.best(MODEL, None)).await {
        panic!("the forwarder did not settle within {READ_BOUND:?}: {e}");
    }
}

#[tokio::test]
async fn the_seed_and_the_next_two_requests_match_basalt_v010() {
    let golden = golden();
    let Some(now) = golden["header"]["now"].as_i64() else {
        panic!("the golden's header names no `now`")
    };
    let Some(cases) = golden["cases"].as_array() else {
        panic!("the golden has no cases")
    };
    assert_eq!(cases.len(), 4, "the golden's four cases");
    for case in cases {
        let Some(name) = case["name"].as_str() else {
            panic!("a case has no name: {case}")
        };
        let dir = scratch(name);
        let path = dir.join(format!("{name}.totals.json"));
        if !case["saved"].is_null() {
            if let Err(e) = fs::write(&path, case["saved"].to_string()) {
                panic!("{name}: the saved file writes: {e}");
            }
        }
        let Some(path_text) = path.to_str() else {
            panic!("{name}: the scratch path is not UTF-8")
        };
        let models = vec![MODEL.to_string()];
        let start = TotalsRegistry::spawn(&TotalsSetup {
            given: Some(path_text),
            config: None,
            models: &models,
            multi: false,
            reset: false,
            prices: CliPrices::default(),
            now,
        });
        assert!(start.refusals.is_empty(), "{name}: refused: {:?}", start.refusals);
        let Some(loaded) = case["loaded_requests_done"].as_u64() else {
            panic!("{name}: no loaded_requests_done")
        };
        assert_eq!(
            start.seeds,
            vec![(MODEL.to_string(), loaded)],
            "{name}: the seed is Python's loaded requests_done"
        );
        let registry = start.registry;
        let Some(adds) = case["adds"].as_array() else {
            panic!("{name}: no adds")
        };
        let Some(ids) = case["ids"].as_array() else {
            panic!("{name}: no ids")
        };
        for (at, add) in adds.iter().enumerate() {
            let number = loaded + 1 + u64::try_from(at).unwrap_or(u64::MAX);
            assert_eq!(
                Some(format!("r_{number:04}").as_str()),
                ids[at].as_str(),
                "{name}: request {at} carries Python's row id"
            );
            AccountingHook::accounted(&registry, MODEL, number, None, &summary_of(add));
            settled(&registry).await;
        }
        let file = read_json(&path);
        for key in [
            "since",
            "requests",
            "prompt",
            "reused",
            "written",
            "prompt_ms",
            "decode_ms",
        ] {
            let want = &case["file_after"][key];
            let got = &file[key];
            let same = match (want.as_f64(), got.as_f64()) {
                (Some(a), Some(b)) => a.to_bits() == b.to_bits() && want.is_f64() == got.is_f64(),
                _ => want == got,
            };
            assert!(same, "{name}: the file's {key} is {got}, Python's is {want}");
        }
    }
}
