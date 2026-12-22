//! The start-up totals reset (`--totals-reset`) against Basalt v0.10.0
//! (`tests/data/totals_reset/cases.json`, made by `tools/totals_reset_fixtures.py` from the real
//! `totals_reset_file` and `load_totals` in serve/server.py's order): `TotalsRegistry::spawn` with
//! `reset` over the case's files gives Python's start-up lines (as notes), Python's loaded counts
//! (as seeds and books) and leaves exactly Python's files behind.
//!
//! Every path in the golden is relative to the case's directory; this test roots them in its own
//! scratch directory. No `unwrap()`/`expect()`: a `let`-else into a `panic!`. Every wait is bounded.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::CliPrices;
use serde_json::Value;

const READ_BOUND: Duration = Duration::from_secs(10);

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
        .join("../../logs/tmp/totals_reset_v010")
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

/// Every file under `dir`, by its path relative to `dir`, parsed.
fn files_under(dir: &Path, base: &Path, found: &mut BTreeMap<String, Value>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files_under(&path, base, found);
        } else {
            let relative = match path.strip_prefix(base) {
                Ok(relative) => relative.to_string_lossy().into_owned(),
                Err(e) => panic!("{} is not under {}: {e}", path.display(), base.display()),
            };
            found.insert(relative, read_json(&path));
        }
    }
}

/// Two JSON numbers as Python compares them (`7 == 7.0`), anything else exactly.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

fn models_of(case: &Value) -> Vec<String> {
    case["models"]
        .as_array()
        .map(|models| models.iter().filter_map(|m| m.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

#[tokio::test]
async fn the_start_up_reset_matches_basalt_v010() {
    let golden = read_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_reset/cases.json"));
    let Some(now) = golden["header"]["now"].as_i64() else {
        panic!("the golden's header names no `now`")
    };
    let Some(cases) = golden["cases"].as_array() else {
        panic!("the golden has no cases")
    };
    assert_eq!(cases.len(), 6, "the golden's six cases");
    for case in cases {
        let Some(name) = case["name"].as_str() else {
            panic!("a case has no name: {case}")
        };
        let dir = scratch(name);
        if let Some(before) = case["files_before"].as_object() {
            for (relative, content) in before {
                let target = dir.join(relative);
                if let Some(parent) = target.parent() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        panic!("{name}: {} creates: {e}", parent.display());
                    }
                }
                if let Err(e) = fs::write(&target, content.to_string()) {
                    panic!("{name}: {} writes: {e}", target.display());
                }
            }
        }
        let Some(given_word) = case["given"].as_str() else {
            panic!("{name}: no given")
        };
        let given = match given_word.to_lowercase().as_str() {
            "" | "none" | "off" => given_word.to_string(),
            _ => rooted(&dir, given_word),
        };
        let config = case["config"].as_str().map(|config| rooted(&dir, config));
        let models = models_of(case);
        let start = TotalsRegistry::spawn(&TotalsSetup {
            given: Some(given.as_str()).filter(|given| !given.is_empty()),
            config: config.as_deref(),
            models: &models,
            multi: case["multi"].as_bool() == Some(true),
            reset: case["reset"].as_bool() == Some(true),
            prices: CliPrices::default(),
            now,
        });
        assert!(start.refusals.is_empty(), "{name}: refused: {:?}", start.refusals);

        let mut want_notes = Vec::new();
        for model in &models {
            let result = &case["results"][model.as_str()];
            if let (Some(text), Some(prev)) = (result["text"].as_str(), result["prev"].as_str()) {
                want_notes.push(text.replace(prev, &rooted(&dir, prev)));
            }
        }
        assert_eq!(start.notes, want_notes, "{name}: the start-up lines");

        let want_seeds: Vec<(String, u64)> = models
            .iter()
            .map(|model| {
                let n = case["results"][model.as_str()]["loaded"]["requests_done"].as_u64();
                (model.clone(), n.unwrap_or(u64::MAX))
            })
            .collect();
        assert_eq!(
            start.seeds, want_seeds,
            "{name}: the seeds are Python's loaded requests_done"
        );

        for model in &models {
            let result = &case["results"][model.as_str()];
            if result["tp"].is_null() {
                continue;
            }
            let Some(handle) = start.registry.handle(model) else {
                panic!("{name}: {model} is not held")
            };
            let books = match tokio::time::timeout(READ_BOUND, handle.snapshot()).await {
                Ok(Ok(books)) => books,
                Ok(Err(_)) => panic!("{name}: {model}'s owner is gone"),
                Err(e) => panic!("{name}: {model}'s owner did not answer: {e}"),
            };
            assert!(
                same_value(&books["requests"], &result["loaded"]["requests_done"]),
                "{name}: {model}'s books requests {} vs Python's {}",
                books["requests"],
                result["loaded"]["requests_done"]
            );
            assert!(
                same_value(&books["since"], &result["loaded"]["since"]),
                "{name}: {model}'s books since {} vs Python's {}",
                books["since"],
                result["loaded"]["since"]
            );
        }

        let mut after = BTreeMap::new();
        files_under(&dir, &dir, &mut after);
        let Some(want_after) = case["files_after"].as_object() else {
            panic!("{name}: no files_after")
        };
        let want: BTreeMap<String, Value> = want_after.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(after, want, "{name}: the files left are Python's");
    }
}
