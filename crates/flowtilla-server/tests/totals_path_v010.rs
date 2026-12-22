//! The totals path of each model against Basalt v0.10.0 (`tests/data/totals_path/cases.json`, made
//! by `tools/totals_path_fixtures.py` from the real `totals_path_of` / `totals_path_for_model`):
//! `TotalsRegistry::spawn` over the case's `--totals-file`, config and models, one accounted
//! request per model, and exactly the files Python names are written - none for `none`/`off` or
//! with neither a file nor a config.
//!
//! The golden's paths are relative; this test roots every PATH input (and every expected path)
//! in its own scratch directory. `""`, `none` and `off` are not paths and go through as written.
//! No `unwrap()`/`expect()`: a `let`-else into a `panic!`. Every wait is bounded.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use flowtilla_router::api::{AccountingHook, RequestSummary};
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::CliPrices;
use serde_json::Value;

const READ_BOUND: Duration = Duration::from_secs(10);
const NOW: i64 = 1_797_900_000;

fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_path/cases.json");
    let text = match fs::read_to_string(&path) {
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
        .join("../../logs/tmp/totals_path_v010")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    if let Err(e) = fs::create_dir_all(&dir) {
        panic!("the scratch dir {} creates: {e}", dir.display());
    }
    dir
}

fn rooted(dir: &Path, relative: &str) -> String {
    dir.join(relative).to_string_lossy().into_owned()
}

fn request() -> RequestSummary {
    RequestSummary {
        path: "/v1/chat/completions".to_string(),
        slot: Some(0),
        started_unix_s: 1_765_411_200.0,
        duration_s: 1.0,
        finish: "stop".to_string(),
        prompt_tokens: 10,
        reused: Some(0),
        output_tokens: 2,
        prompt_ms: Some(1.0),
        decode_ms: Some(2.0),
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

/// Every file under `dir`, recursively.
fn files_under(dir: &Path) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return found;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            found.extend(files_under(&path));
        } else {
            found.insert(path.to_string_lossy().into_owned());
        }
    }
    found
}

#[tokio::test]
async fn each_model_writes_the_file_basalt_v010_names() {
    let golden = golden();
    let Some(cases) = golden["cases"].as_array() else {
        panic!("the golden has no cases")
    };
    assert_eq!(cases.len(), 9, "the golden's nine cases");
    for case in cases {
        let Some(name) = case["name"].as_str() else {
            panic!("a case has no name: {case}")
        };
        let dir = scratch(name);
        let Some(given_word) = case["given"].as_str() else {
            panic!("{name}: no given")
        };
        let given = match given_word.to_lowercase().as_str() {
            "" | "none" | "off" => given_word.to_string(),
            _ => rooted(&dir, given_word),
        };
        let config = case["config"].as_str().map(|config| rooted(&dir, config));
        let Some(model_values) = case["models"].as_array() else {
            panic!("{name}: no models")
        };
        let models: Vec<String> = model_values
            .iter()
            .filter_map(|model| model.as_str().map(str::to_string))
            .collect();
        // The operator makes the directory a named file lives in: neither Python's
        // `totals_write_file` nor Rust's creates it (both write a temp file beside it).
        for model in &models {
            if let Some(path) = case["paths"][model.as_str()].as_str() {
                if let Some(parent) = Path::new(&rooted(&dir, path)).parent() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        panic!("{name}: the directory {} creates: {e}", parent.display());
                    }
                }
            }
        }
        let start = TotalsRegistry::spawn(&TotalsSetup {
            given: Some(given.as_str()).filter(|given| !given.is_empty()),
            config: config.as_deref(),
            models: &models,
            multi: case["multi"].as_bool() == Some(true),
            reset: false,
            prices: CliPrices::default(),
            now: NOW,
        });
        assert!(start.refusals.is_empty(), "{name}: refused: {:?}", start.refusals);
        let registry = start.registry;
        // A model Python gives no file holds none here: its totals reset is the 400 at once,
        // wherever a wrongly taken path would have been written.
        for model in &models {
            if !case["paths"][model.as_str()].is_null() {
                continue;
            }
            let Some((_ticket, answer)) = registry.expect_reset(model) else {
                panic!("{name}: {model} is not held by the registry")
            };
            match tokio::time::timeout(READ_BOUND, answer).await {
                Ok(Ok(Err((status, body)))) => {
                    assert_eq!(status, 400, "{name}: {model} has no totals file, so the reset is 400");
                    assert_eq!(
                        body["error"]["message"].as_str(),
                        Some("no totals file configured"),
                        "{name}: {model}'s reset body"
                    );
                }
                other => panic!("{name}: {model}'s reset is not the 400 of no file: {other:?}"),
            }
        }
        for model in &models {
            AccountingHook::accounted(&registry, model, 1, None, &request());
            if let Err(e) = tokio::time::timeout(READ_BOUND, registry.best(model, None)).await {
                panic!("{name}: {model}'s forwarder did not settle within {READ_BOUND:?}: {e}");
            }
        }
        let want: BTreeSet<String> = models
            .iter()
            .filter_map(|model| case["paths"][model.as_str()].as_str().map(|path| rooted(&dir, path)))
            .collect();
        assert_eq!(
            files_under(&dir),
            want,
            "{name}: the files written are the ones Python names"
        );
    }
}
