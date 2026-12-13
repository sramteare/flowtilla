//! TM10b-2a P1a (lane A): the totals registry body - one totals book and one
//! forwarder per configured model, the router core's accounted requests and
//! totals resets reaching them in order, and the best whole requests the
//! `/metrics` page reads.
//!
//! Every expected value here is a golden of `tests/data/totals_registry_tm10b2a/gen.py`
//! (the reference's own `serve/totals.py`, `serve/service.py` and
//! `serve/server.py`, basalt @ 0db0a4faa) or a case of the existing
//! `tests/data/metrics_tm10/` corpus (its best cases 30-53, made from the real
//! `Service._note_best` / `_drop_stale_best` by `tools/metrics_fixtures.py`).
//! Neither is edited by hand.
//!
//! No `unwrap()`/`expect()`: a `let`-else into a `panic!`, as the other golden
//! tests in this crate do. Every wait is bounded: no test hangs.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flowtilla_router::api::{row, AccountingHook, Generation, RequestSummary};
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::{
    totals_write_file, CliPrices, RequestAdds, TotalsHandle, TotalsOwner, TotalsState,
};
use serde_json::{Map, Value};

/// The start time every case uses, seconds since the epoch.
const NOW: i64 = 1_700_000_000;

/// The bound of the best-corpus read: the forwarder answers a `Best` message
/// after every accounted request queued before it, so this is a safety net
/// against a hang, never what makes the read succeed.
const READ_BOUND: Duration = Duration::from_secs(30);

/// The bound of the 503 case, in the paused clock's own seconds: above the registry's outer cap
/// (`TOTALS_RESET_DEADLINE` + `RESET_BOUND` = 155 s, `live_input.rs` `outer_cap`), so the 503 arrives first.
const UNANSWERED_BOUND: Duration = Duration::from_secs(170);

/// The accounting calls of the never-blocks case. Each one is a REAL owner save (a
/// temp file and a rename on the blocking pool), so the count is the disk work the
/// settle waits for: 1,000 keeps it far inside `READ_BOUND` even when the disk is
/// shared with a full workspace run (10,000 timed out at load 25). The never-drops
/// claim under backpressure is pinned separately, with the owner held, by
/// `live_input::tests::l_a_held_owner_never_blocks_the_hook_and_nothing_is_dropped`.
const MANY: u64 = 1_000;

// ------------------------------------------------------------------------------------------------ goldens

fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_registry_tm10b2a/golden.json");
    read_json(&path)
}

fn corpus_case(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/metrics_tm10")
        .join(format!("{name}.json"));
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

/// One scratch directory of this test, removed first: every case writes its own.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    if let Err(e) = fs::remove_dir_all(&dir) {
        assert!(
            e.kind() == std::io::ErrorKind::NotFound,
            "cannot clear {}: {e}",
            dir.display()
        );
    }
    if let Err(e) = fs::create_dir_all(&dir) {
        panic!("cannot create {}: {e}", dir.display());
    }
    dir
}

/// Python's equality with the int/float kinds kept: `3` and `3.0` differ, as
/// they do in the totals file (the same helper `totals_tm4_route.rs` uses).
fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(key, mine)| y.get(key).is_some_and(|theirs| py_eq(mine, theirs)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(mine, theirs)| py_eq(mine, theirs))
        }
        (Value::Number(x), Value::Number(y)) => {
            let int_kind = x.is_i64() || x.is_u64();
            int_kind == (y.is_i64() || y.is_u64())
                && if int_kind {
                    x.to_string() == y.to_string()
                } else {
                    match (x.as_f64(), y.as_f64()) {
                        (Some(mine), Some(theirs)) => mine.to_bits() == theirs.to_bits(),
                        _ => false,
                    }
                }
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Null, Value::Null) => true,
        _ => false,
    }
}

fn as_str<'a>(value: &'a Value, key: &str, what: &str) -> &'a str {
    match value.get(key).and_then(Value::as_str) {
        Some(text) => text,
        None => panic!("{what}: no string at {key:?}"),
    }
}

fn as_array<'a>(value: &'a Value, key: &str, what: &str) -> &'a [Value] {
    match value.get(key).and_then(Value::as_array) {
        Some(list) => list,
        None => panic!("{what}: no array at {key:?}"),
    }
}

fn as_object<'a>(value: &'a Value, key: &str, what: &str) -> &'a Map<String, Value> {
    match value.get(key).and_then(Value::as_object) {
        Some(map) => map,
        None => panic!("{what}: no object at {key:?}"),
    }
}

/// A `Value` that is an object, copied out: the goldens' own dicts.
fn object_of(value: &Value, what: &str) -> Map<String, Value> {
    match value {
        Value::Object(map) => map.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
            panic!("{what}: not an object: {value}")
        }
    }
}

// ------------------------------------------------------------------------------------------------ summaries

/// One finished request's figures: the five the accounting adds, and nothing
/// else the books read.
fn summary(
    prompt: u32,
    reused: Option<u32>,
    out: u32,
    prompt_ms: Option<f64>,
    decode_ms: Option<f64>,
) -> RequestSummary {
    RequestSummary {
        path: "/v1/chat/completions".to_string(),
        slot: Some(0),
        started_unix_s: 1_765_411_200.0,
        duration_s: 41.5,
        finish: "stop".to_string(),
        prompt_tokens: prompt,
        reused,
        output_tokens: out,
        prompt_ms,
        decode_ms,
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

fn uint(value: &Value, key: &str) -> u32 {
    match value.get(key).and_then(Value::as_u64) {
        Some(number) => match u32::try_from(number) {
            Ok(small) => small,
            Err(e) => panic!("the row's {key} does not fit a u32: {number}: {e}"),
        },
        // The summary's two token counts are `u32`: a row whose figure is
        // `null` comes through as 0, which `_note_best` reads the same way
        // (`r["prompt_tokens"] or 0`, serve/service.py 1276, 1280).
        None => 0,
    }
}

fn opt_uint(value: &Value, key: &str) -> Option<u32> {
    match value.get(key).and_then(Value::as_u64) {
        Some(number) => match u32::try_from(number) {
            Ok(small) => Some(small),
            Err(e) => panic!("the row's {key} does not fit a u32: {number}: {e}"),
        },
        None => None,
    }
}

fn opt_float(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

/// A corpus history row as the summary the registry is fed.
///
/// The row's `decode_tok_s` is not stored on the summary - `records::row`
/// derives it as `round(generated / (decode_ms / 1000), 1)` - so the pair is
/// recovered from the rate: a `decode_ms` of 10 000 ms and a `generated` of
/// `rate * 10` give back exactly that rate, and a zero rate needs a slower
/// pair (`round(0.01, 1)` is `0.0`). A row with no rate carries neither.
fn summary_of_row(r: &Value) -> RequestSummary {
    let rate = opt_float(r, "decode_tok_s");
    let (generated, decode_ms) = match rate {
        None => (None, None),
        Some(0.0) => (Some(1), Some(100_000.0)),
        Some(value) => (Some(uint_of(value * 10.0)), Some(10_000.0)),
    };
    RequestSummary {
        path: as_str(r, "path", "a history row").to_string(),
        slot: opt_uint(r, "slot"),
        started_unix_s: opt_float(r, "time").unwrap_or(0.0),
        duration_s: opt_float(r, "duration_s").unwrap_or(0.0),
        finish: r.get("finish").and_then(Value::as_str).unwrap_or_default().to_string(),
        prompt_tokens: uint(r, "prompt_tokens"),
        reused: opt_uint(r, "reused"),
        output_tokens: uint(r, "output_tokens"),
        prompt_ms: opt_float(r, "prompt_ms"),
        decode_ms,
        generated,
        ttft_s: opt_float(r, "ttft_s"),
        drafts_offered: r.get("drafts_offered").and_then(Value::as_u64),
        drafts_accepted: r.get("drafts_accepted").and_then(Value::as_u64),
        hit_rate: opt_float(r, "hit_rate"),
        pcie_share: opt_float(r, "pcie_share"),
        ssd_share: opt_float(r, "ssd_share"),
        draft_len: opt_float(r, "draft_len"),
    }
}

/// A request that is both records of its generation: 480 output tokens over
/// 12 000 ms of decode is 40.0 tok/s, and 8192 read tokens over 160 ms is
/// 51200.0, under the cap.
fn fast_request() -> RequestSummary {
    RequestSummary {
        generated: Some(480),
        ..summary(8_192, Some(0), 480, Some(160.0), Some(12_000.0))
    }
}

/// A request too small to be a record: 200 output tokens (under
/// `BEST_MIN_OUT`) and 448 read tokens (under `BEST_MIN_READ`).
fn small_request() -> RequestSummary {
    summary(576, Some(128), 200, Some(425.5), Some(9_000.0))
}

/// The golden's inputs are relative to the stated root; this test runs in its
/// own scratch directory, so every input the reference treats as a PATH is
/// rooted there. A `--totals-file` of `none`/`off` and a config that names no
/// file are not paths - the reference answers them without touching the
/// filesystem, and a config of `.` spelled as an absolute path would name one -
/// so they go through exactly as the golden spells them.
fn rooted_input(value: &str, dir: &Path) -> String {
    let is_a_path = !matches!(value.to_lowercase().as_str(), "none" | "off") && Path::new(value).file_name().is_some();
    if is_a_path {
        dir.join(value).to_string_lossy().into_owned()
    } else {
        value.to_string()
    }
}

/// The golden's own paths are relative to the stated root; the start-up was
/// given the absolute ones, so its refusal sentences carry them. Root every
/// path the golden names, longest first so one is not a prefix of another.
fn rooted(text: &str, relative_paths: &[String], dir: &Path) -> String {
    let mut out = text.to_string();
    let mut sorted: Vec<&String> = relative_paths.iter().collect();
    sorted.sort_by_key(|path| std::cmp::Reverse(path.len()));
    for relative in sorted {
        out = out.replace(relative.as_str(), path_to_str(&dir.join(relative)).as_str());
    }
    out
}

fn uint_of(value: f64) -> u32 {
    // No cast: the exact decimal text of the rounded float parses, and a
    // figure that is not one is the panic.
    match format!("{:.0}", value.round()).parse::<u32>() {
        Ok(small) => small,
        Err(e) => panic!("a recovered `generated` count does not fit a u32: {value}: {e}"),
    }
}

/// Whether a row the registry built is the corpus row, allowing the three
/// figures the summary cannot carry as `null`: `prompt_tokens` and
/// `output_tokens` (a `u32` pair, so `null` comes through as `0`) and the
/// `decode_tok_s` derived from them.
fn row_is_the_corpus_row(built: &Value, corpus: &Value) -> bool {
    let (Some(b), Some(c)) = (built.as_object(), corpus.as_object()) else {
        return false;
    };
    if b.len() != c.len() {
        return false;
    }
    c.iter().all(|(key, want)| {
        let Some(got) = b.get(key) else { return false };
        if py_eq(got, want) {
            return true;
        }
        let null_count = want.is_null() && got == &Value::from(0);
        let derived_rate = key == "decode_tok_s" && got.is_null() && c["output_tokens"].is_null();
        null_count || derived_rate
    })
}

// ------------------------------------------------------------------------------------------------ registry helpers

/// The registry one model with one totals file: every case that is not about
/// the start-up's own paths.
fn single_model_registry(model: &str, file: Option<&Path>, reset: bool) -> TotalsRegistry {
    let models = vec![model.to_string()];
    let given = file.map(path_to_str);
    let setup = TotalsSetup {
        given: given.as_deref(),
        config: None,
        models: &models,
        multi: false,
        reset,
        prices: CliPrices::default(),
        now: NOW,
    };
    let start = TotalsRegistry::spawn(&setup);
    assert!(
        start.refusals.is_empty(),
        "the case's model was refused: {:?}",
        start.refusals
    );
    start.registry
}

fn path_to_str(path: &Path) -> String {
    match path.to_str() {
        Some(text) => text.to_string(),
        None => panic!("the scratch path is not UTF-8: {}", path.display()),
    }
}

/// The books as the model's owner holds them.
async fn books(registry: &TotalsRegistry, model: &str) -> Map<String, Value> {
    let Some(handle) = registry.handle(model) else {
        panic!("{model} is not held")
    };
    let answer = match tokio::time::timeout(READ_BOUND, handle.snapshot()).await {
        Ok(Ok(answer)) => answer,
        Ok(Err(_)) => panic!("{model}'s totals owner is gone"),
        Err(e) => panic!("{model}'s totals owner did not answer within {READ_BOUND:?}: {e}"),
    };
    match answer {
        Value::Object(map) => map,
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
            panic!("{model}'s snapshot is not an object: {answer}")
        }
    }
}

/// The ordering point: a `Best` message is queued after every `Accounted` and
/// `Reset` message sent before it, so once this answers the forwarder has
/// handled all of them - a read that waits, never a timeout that saves it.
async fn settled(registry: &TotalsRegistry, model: &str) {
    let answer = tokio::time::timeout(READ_BOUND, registry.best(model, None)).await;
    match answer {
        Ok(_) => {}
        Err(e) => panic!("{model}'s forwarder did not settle within {READ_BOUND:?}: {e}"),
    }
}

/// The file's text, parsed.
fn file_at(path: &Path) -> Value {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => panic!("cannot read {}: {e}", path.display()),
    };
    match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(e) => panic!("{}: invalid JSON: {e}", path.display()),
    }
}

// ------------------------------------------------------------------------------------------------ the order

#[tokio::test]
async fn accounted_then_reset_then_accounted_leaves_only_the_last_request() {
    let dir = scratch("order");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);

    AccountingHook::accounted(
        &registry,
        "model-a",
        5,
        None,
        &summary(576, Some(128), 288, Some(425.5), Some(9_000.0)),
    );
    let Some((ticket, answer)) = registry.expect_reset("model-a") else {
        panic!("the held model has no reset ticket")
    };
    AccountingHook::totals_reset(&registry, "model-a", ticket);
    let reply = match tokio::time::timeout(READ_BOUND, answer).await {
        Ok(Ok(Ok(value))) => value,
        Ok(Ok(Err((status, body)))) => panic!("the reset was refused: {status} {body}"),
        Ok(Err(_)) => panic!("the ticket's receiver dropped"),
        Err(e) => panic!("the reset was not answered within {READ_BOUND:?}: {e}"),
    };
    assert_eq!(reply["status"].as_str(), Some("reset"), "the reset's answer");
    assert_eq!(
        reply["previous"].as_str(),
        Some(path_to_str(&dir.join("model-a.totals.prev.json")).as_str()),
        "the reset saved apart the file the first request left"
    );

    settled(&registry, "model-a").await;
    AccountingHook::accounted(
        &registry,
        "model-a",
        1,
        None,
        &summary(640, Some(0), 320, Some(451.0), Some(8_000.0)),
    );
    settled(&registry, "model-a").await;

    let books = books(&registry, "model-a").await;
    assert_eq!(
        books["requests"],
        Value::from(1),
        "the reset zeroed the books and the last request is number 1"
    );
    let want = object_of(
        &serde_json::json!({
            "prompt": 640, "reused": 0, "written": 320, "prompt_ms": 451.0, "decode_ms": 8_000.0,
        }),
        "the last request's counters",
    );
    for (key, value) in &want {
        assert!(
            py_eq(books.get(key).unwrap_or(&Value::Null), value),
            "the {key} of {books:?}"
        );
    }
}

#[tokio::test]
async fn requests_is_set_from_the_number_not_counted() {
    let dir = scratch("set-not-counted");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);

    AccountingHook::accounted(
        &registry,
        "model-a",
        7,
        None,
        &summary(100, Some(10), 20, Some(1.0), Some(2.0)),
    );
    settled(&registry, "model-a").await;
    AccountingHook::accounted(
        &registry,
        "model-a",
        8,
        None,
        &summary(100, Some(10), 20, Some(1.0), Some(2.0)),
    );
    settled(&registry, "model-a").await;

    let books = books(&registry, "model-a").await;
    assert_eq!(
        books["requests"],
        Value::from(8),
        "the books' `requests` is the number, 8 and not 2"
    );
}

// ------------------------------------------------------------------------------------------------ the counters

#[tokio::test]
async fn account_adds_the_five_counters_the_python_golden_records() {
    let goldens = golden();
    let cases = as_array(&goldens, "accounting", "the golden");
    assert_eq!(cases.len(), 3, "the golden's accounting cases");
    for case in cases {
        let name = as_str(case, "name", "an accounting case");
        let dir = scratch(&format!("accounting-{name}"));
        let path = dir.join(format!("{name}.totals.json"));
        let has_file = case.get("file").is_some_and(|value| !value.is_null());
        if has_file {
            let text = as_str(case, "file", name);
            if let Err(e) = fs::write(&path, text) {
                panic!("cannot write {}: {e}", path.display());
            }
        }
        let cli = as_object(case, "cli", name);
        let prices = CliPrices {
            cost_in: cli.get("cost_in").and_then(Value::as_f64),
            cost_out: cli.get("cost_out").and_then(Value::as_f64),
            cost_cache_write: cli.get("cost_cache_write").and_then(Value::as_f64),
            cost_cache_hit: cli.get("cost_cache_hit").and_then(Value::as_f64),
        };
        let loaded = Some(path.clone());
        let Some(now) = case["now"].as_i64() else {
            panic!("{name}: no start time")
        };
        let handle = TotalsOwner::spawn(TotalsState::load(loaded, now, &prices));
        let after = as_object(case, "after", name);
        let Some(number) = after["requests"].as_u64() else {
            panic!("{name}: no `requests` after the request")
        };
        let adds_map = as_object(case, "adds", name);
        let adds = RequestAdds {
            prompt: adds_map["prompt"].clone(),
            reused: adds_map["reused"].clone(),
            written: adds_map["written"].clone(),
            prompt_ms: adds_map["prompt_ms"].clone(),
            decode_ms: adds_map["decode_ms"].clone(),
        };
        match tokio::time::timeout(READ_BOUND, handle.account(number, adds)).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => panic!("{name}: the totals owner is gone"),
            Err(e) => panic!("{name}: the account did not answer within {READ_BOUND:?}: {e}"),
        }
        let books = books_of(&handle).await;
        for key in ["requests", "prompt", "reused", "written", "prompt_ms", "decode_ms"] {
            let want = &after[key];
            let got = books.get(key).unwrap_or(&Value::Null);
            assert!(py_eq(got, want), "{name}: the {key} is {got}, the Python's {want}");
        }
        let want_text = as_str(case, "file_after", name);
        let got_text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) => panic!("{name}: cannot read {}: {e}", path.display()),
        };
        assert_eq!(got_text, want_text, "{name}: the file after the account");
    }
}

async fn books_of(handle: &TotalsHandle) -> Map<String, Value> {
    let answer = match tokio::time::timeout(READ_BOUND, handle.snapshot()).await {
        Ok(Ok(answer)) => answer,
        Ok(Err(_)) => panic!("the totals owner is gone"),
        Err(e) => panic!("the totals owner did not answer within {READ_BOUND:?}: {e}"),
    };
    match answer {
        Value::Object(map) => map,
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
            panic!("the snapshot is not an object: {answer}")
        }
    }
}

#[tokio::test]
async fn the_hook_sends_the_summaries_five_figures_with_the_python_kinds() {
    let dir = scratch("hook-kinds");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);

    AccountingHook::accounted(
        &registry,
        "model-a",
        1,
        None,
        &summary(1234, Some(567), 89, Some(12.5), Some(7.25)),
    );
    AccountingHook::accounted(&registry, "model-a", 2, None, &summary(7, None, 3, None, None));
    settled(&registry, "model-a").await;

    let books = books(&registry, "model-a").await;
    let want = serde_json::json!({
        "requests": 2,
        "prompt": 1241, "reused": 567, "written": 92, "prompt_ms": 12.5, "decode_ms": 7.25,
    });
    for key in ["requests", "prompt", "reused", "written", "prompt_ms", "decode_ms"] {
        let value = &want[key];
        let got = books.get(key).unwrap_or(&Value::Null);
        assert!(py_eq(got, value), "the {key} is {got}, the adds' {value}");
    }
    let written = file_at(&path);
    assert!(
        py_eq(&written["prompt"], &Value::from(1241)),
        "the file's prompt is an int: {written}"
    );
    assert!(
        py_eq(&written["prompt_ms"], &Value::from(12.5)),
        "the file's prompt_ms is a float: {written}"
    );
}

#[tokio::test]
async fn every_account_saves_and_a_reset_leaves_the_next_request_alone() {
    let dir = scratch("saves");
    let path = dir.join("model-a.totals.json");
    let seed = object_of(
        &serde_json::json!({"since": NOW, "requests": 3, "prompt": 1000, "reused": 250,
                            "written": 40, "prompt_ms": 12.5, "decode_ms": 7.25}),
        "the seeded file",
    );
    if let Err(e) = totals_write_file(&path, &seed) {
        panic!("cannot seed {}: {e}", path.display());
    }
    let registry = single_model_registry("model-a", Some(&path), false);
    let loaded = books(&registry, "model-a").await;
    assert_eq!(
        loaded["requests"],
        Value::from(3),
        "the start-up read the file's requests"
    );

    AccountingHook::accounted(
        &registry,
        "model-a",
        4,
        None,
        &summary(640, Some(0), 320, Some(451.0), Some(8_000.0)),
    );
    settled(&registry, "model-a").await;
    let on_disk = file_at(&path);
    assert_eq!(
        on_disk["requests"],
        Value::from(4),
        "the file carries the accounted number"
    );
    assert!(
        py_eq(&on_disk["prompt"], &Value::from(1640)),
        "the file carries the loaded 1000 plus the request's 640"
    );

    let Some((ticket, answer)) = registry.expect_reset("model-a") else {
        panic!("the held model has no reset ticket")
    };
    AccountingHook::totals_reset(&registry, "model-a", ticket);
    match tokio::time::timeout(READ_BOUND, answer).await {
        Ok(Ok(Ok(_))) => {}
        other => panic!("the reset's answer: {other:?}"),
    }
    let on_disk = file_at(&path);
    assert_eq!(on_disk["requests"], Value::from(0), "the reset saved the zeroed books");

    AccountingHook::accounted(
        &registry,
        "model-a",
        5,
        None,
        &summary(640, Some(0), 320, Some(451.0), Some(8_000.0)),
    );
    settled(&registry, "model-a").await;
    let on_disk = file_at(&path);
    assert_eq!(
        on_disk["requests"],
        Value::from(5),
        "after the reset the number is set, not added to"
    );
    let books = books(&registry, "model-a").await;
    assert!(
        py_eq(&books["prompt"], &Value::from(640)),
        "the books carry the last request only: {books:?}"
    );
}

// ------------------------------------------------------------------------------------------------ the reset ticket

#[tokio::test]
async fn a_reset_of_a_model_with_no_totals_file_is_answered_400_at_once() {
    let registry = single_model_registry("model-a", None, false);
    let Some((_ticket, answer)) = registry.expect_reset("model-a") else {
        panic!("a held model without a file still answers")
    };
    let reply = match tokio::time::timeout(Duration::from_secs(5), answer).await {
        Ok(Ok(Err((status, body)))) => (status, body),
        other => panic!("the answer is not the 400: {other:?}"),
    };
    assert_eq!(reply.0, 400, "the status of a model with no totals file");
    assert_eq!(
        reply.1["error"]["message"].as_str(),
        Some("no totals file configured"),
        "the body of a model with no totals file"
    );
}

#[tokio::test]
async fn a_reset_of_a_model_the_registry_does_not_hold_has_no_ticket() {
    let dir = scratch("unknown");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);
    assert!(
        registry.expect_reset("no-such-model").is_none(),
        "an unheld model has no ticket"
    );
    assert!(
        registry.handle("no-such-model").is_none(),
        "an unheld model has no handle"
    );

    // A ticket issued for the held model, then the core's effect arriving under
    // a model the registry does not hold: no forwarder answers it, so the hook
    // itself answers the waiting route Python's 400 instead of leaving it to
    // the bound.
    let Some((ticket, answer)) = registry.expect_reset("model-a") else {
        panic!("the held model has no reset ticket")
    };
    AccountingHook::totals_reset(&registry, "no-such-model", ticket);
    let reply = match tokio::time::timeout(Duration::from_secs(5), answer).await {
        Ok(Ok(Err((status, body)))) => (status, body),
        other => panic!("the answer is not the 400: {other:?}"),
    };
    assert_eq!(reply.0, 400, "the status of a reset with no forwarder");
    assert_eq!(
        reply.1["error"]["message"].as_str(),
        Some("no totals file configured"),
        "its body"
    );
}

#[tokio::test(start_paused = true)]
async fn a_reset_with_no_effect_is_answered_503_within_the_bound() {
    let dir = scratch("bound");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);
    let Some((_ticket, answer)) = registry.expect_reset("model-a") else {
        panic!("the held model has no reset ticket")
    };
    let reply = match tokio::time::timeout(UNANSWERED_BOUND, answer).await {
        Ok(Ok(Err((status, body)))) => (status, body),
        other => panic!("the answer is not the 503: {other:?}"),
    };
    assert_eq!(reply.0, 503, "the status of a reset that was never answered");
    assert_eq!(
        reply.1["error"]["message"].as_str(),
        Some("the totals reset was not answered"),
        "the body of a reset that was never answered"
    );
}

// ------------------------------------------------------------------------------------------------ the best

/// The corpus's best cases: every case of `tests/data/metrics_tm10/` numbered
/// 30 to 53, whose expected `best` block the real `Service._note_best` keeps
/// from the case's history.
fn best_cases() -> Vec<(String, Value)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/metrics_tm10");
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) => panic!("cannot read {}: {e}", dir.display()),
    };
    let mut names: BTreeSet<(u64, String)> = BTreeSet::new();
    for entry in entries {
        let path = entry.map(|e| e.path()).unwrap_or_default();
        let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
            continue;
        };
        let Some((prefix, slug)) = name.strip_suffix(".json").and_then(|s| s.split_once('-')) else {
            continue;
        };
        let Ok(number) = prefix.parse::<u64>() else { continue };
        if !(30..=53).contains(&number) {
            continue;
        }
        names.insert((number, slug.to_string()));
    }
    let mut cases = Vec::new();
    for (number, slug) in names {
        let name = format!("{number:02}-{slug}");
        cases.push((name.clone(), corpus_case(&name)));
    }
    cases
}

fn feed_history(registry: &TotalsRegistry, model: &str, service: &Value) {
    let Some(rows) = service["history"].as_array() else {
        panic!("the case's service has no history")
    };
    let gens = service.get("history_gens").and_then(Value::as_array).cloned();
    let best_gen = service.get("best_gen").and_then(Value::as_u64);
    let engine_gen = service["engine"].get("gen").and_then(Value::as_u64).unwrap_or(1);
    let noted_gen = best_gen.unwrap_or(engine_gen);
    for (index, r) in rows.iter().enumerate() {
        let number = u64::try_from(index + 1).unwrap_or(0);
        let gen = gens
            .as_ref()
            .and_then(|list| list.get(index))
            .and_then(Value::as_u64)
            .unwrap_or(noted_gen);
        let summary = summary_of_row(r);
        let built = row(&summary, &format!("r_{number:04}"));
        assert!(
            row_is_the_corpus_row(&built, r),
            "the row the summary rebuilds is not the corpus row: {built} vs {r}"
        );
        AccountingHook::accounted(registry, model, number, Some(Generation(gen)), &summary);
    }
}

async fn read_at(registry: &TotalsRegistry, model: &str, current: u64) -> Value {
    let answer = tokio::time::timeout(READ_BOUND, registry.best(model, Some(Generation(current)))).await;
    match answer {
        Ok(map) => Value::Object(map),
        Err(e) => panic!("{model}'s best did not arrive within {READ_BOUND:?}: {e}"),
    }
}

#[tokio::test]
async fn the_best_matches_every_corpus_case() {
    let cases = best_cases();
    assert_eq!(cases.len(), 24, "the corpus's best cases, 30 to 53");
    for (name, case) in cases {
        let dir = scratch(&format!("best-{name}"));
        let path = dir.join("model-a.totals.json");
        let registry = single_model_registry("model-a", Some(&path), false);
        let services = as_array(&case["input"], "services", &name);
        let service = services.first().unwrap_or(&Value::Null);
        let model = as_str(service, "model", &name);
        feed_history(&registry, model, service);
        let engine_gen = service["engine"].get("gen").and_then(Value::as_u64).unwrap_or(1);
        let want = &case["expected"]["metrics"][model]["best"];
        let got = read_at(&registry, model, engine_gen).await;
        assert!(py_eq(&got, want), "{name}: the best is {got}, the corpus's {want}");
    }
}

#[tokio::test]
async fn a_generation_change_drops_the_best_at_the_next_request_and_at_a_read() {
    let dir = scratch("best-generation");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);
    let big = fast_request();
    let small = small_request();

    // At the next accounted request: the row runs on another generation, so the
    // best the old one kept is dropped before its own row is noted, and its row
    // is not fast enough to become the new one.
    AccountingHook::accounted(&registry, "model-a", 1, Some(Generation(1)), &big);
    settled(&registry, "model-a").await;
    let kept = read_at(&registry, "model-a", 1).await;
    assert_eq!(
        kept["decode"]["tok_s"].as_f64(),
        Some(40.0),
        "the first generation's best: {kept}"
    );
    AccountingHook::accounted(&registry, "model-a", 2, Some(Generation(2)), &small);
    settled(&registry, "model-a").await;
    let after = read_at(&registry, "model-a", 2).await;
    assert!(
        after.as_object().is_some_and(Map::is_empty),
        "a new generation drops the best: {after}"
    );

    // At a read: the same, with no request in between.
    AccountingHook::accounted(&registry, "model-a", 3, Some(Generation(3)), &big);
    settled(&registry, "model-a").await;
    assert_eq!(
        read_at(&registry, "model-a", 3).await["decode"]["tok_s"].as_f64(),
        Some(40.0),
        "the best stands on its own generation"
    );
    let dropped = read_at(&registry, "model-a", 4).await;
    assert!(
        dropped.as_object().is_some_and(Map::is_empty),
        "a read on another generation drops the best: {dropped}"
    );
}

#[tokio::test]
async fn a_reset_leaves_the_best_alone() {
    let dir = scratch("best-reset");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);
    AccountingHook::accounted(&registry, "model-a", 1, Some(Generation(1)), &fast_request());
    settled(&registry, "model-a").await;
    let Some((ticket, answer)) = registry.expect_reset("model-a") else {
        panic!("the held model has no reset ticket")
    };
    AccountingHook::totals_reset(&registry, "model-a", ticket);
    match tokio::time::timeout(READ_BOUND, answer).await {
        Ok(Ok(Ok(_))) => {}
        other => panic!("the reset's answer: {other:?}"),
    }
    let books = books(&registry, "model-a").await;
    assert_eq!(books["requests"], Value::from(0), "the reset zeroed the books");
    // handler.py 737-743 touches the totals, `requests_done` and `started_at`
    // only, so the best of the engine that ran the request stands.
    let best = read_at(&registry, "model-a", 1).await;
    assert_eq!(
        best["decode"]["tok_s"].as_f64(),
        Some(40.0),
        "the reset left the decode best alone: {best}"
    );
    assert_eq!(
        best["prefill"]["tok_s"].as_f64(),
        Some(51200.0),
        "the reset left the prefill best alone: {best}"
    );
}

// ------------------------------------------------------------------------------------------------ the start-up

/// The golden's models in config order, every path it names seeded with a
/// marker file the start-up must load - the snapshot's counters are how the
/// test sees the path the registry derived for that model - and the relative
/// paths the refusal sentences carry. A `--totals-reset` case with no note had
/// NO file to save apart, so it gets none either.
fn seed_case(name: &str, dir: &Path, outcomes: &[Value], reset: bool) -> (Vec<String>, Vec<String>) {
    let mut models: Vec<String> = Vec::new();
    let mut relative_paths: Vec<String> = Vec::new();
    for outcome in outcomes {
        models.push(as_str(outcome, "model", name).to_string());
        let Some(relative) = outcome.get("path").and_then(Value::as_str) else {
            continue;
        };
        relative_paths.push(relative.to_string());
        if reset && outcome.get("note").is_none_or(Value::is_null) {
            continue;
        }
        let target = dir.join(relative);
        if let Some(parent) = target.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                panic!("cannot create {}: {e}", parent.display());
            }
        }
        let marker = serde_json::json!({"since": 1_500_000_000, "requests": 7, "prompt": 111,
                                        "reused": 22, "written": 33, "prompt_ms": 4.5, "decode_ms": 5.5});
        let map = object_of(&marker, "the marker file");
        if let Err(e) = totals_write_file(&target, &map) {
            panic!("cannot write {}: {e}", target.display());
        }
    }
    (models, relative_paths)
}

#[tokio::test]
async fn spawn_matches_every_path_and_refusal_golden() {
    let goldens = golden();
    let cases = as_array(&goldens, "paths", "the golden");
    assert_eq!(cases.len(), 17, "the golden's path cases");
    for case in cases {
        let name = as_str(case, "name", "a path case");
        let dir = scratch(&format!("spawn-{name}"));
        let multi = case["multi"].as_bool().unwrap_or(false);
        let reset = case["reset"].as_bool().unwrap_or(false);
        let outcomes = as_array(case, "outcomes", name);
        let (models, relative_paths) = seed_case(name, &dir, outcomes, reset);
        let given = case.get("given").and_then(Value::as_str).map(|p| rooted_input(p, &dir));
        let config = case
            .get("config")
            .and_then(Value::as_str)
            .map(|p| rooted_input(p, &dir));
        let setup = TotalsSetup {
            given: given.as_deref(),
            config: config.as_deref(),
            models: &models,
            multi,
            reset,
            prices: CliPrices::default(),
            now: NOW,
        };
        let start = TotalsRegistry::spawn(&setup);

        let mut want_refusals: Vec<(usize, String)> = Vec::new();
        for (index, outcome) in outcomes.iter().enumerate() {
            if outcome["refused"] == Value::Bool(true) {
                want_refusals.push((index, rooted(as_str(outcome, "refusal", name), &relative_paths, &dir)));
            } else if let Some(error) = outcome.get("error") {
                want_refusals.push((index, rooted(as_str(error, "message", name), &relative_paths, &dir)));
            }
        }
        assert_eq!(start.refusals, want_refusals, "{name}: the start-up's refusals");

        let mut want_notes: Vec<String> = Vec::new();
        for outcome in outcomes {
            if let Some(note) = outcome.get("note").and_then(Value::as_str) {
                let model = as_str(outcome, "model", name);
                let prefix = format!("reset {model}, previous saved to ");
                let Some(tail) = note.strip_prefix(&prefix) else {
                    panic!("{name}: the golden's note is not the reference's shape: {note}")
                };
                want_notes.push(format!("{prefix}{}", dir.join(tail).display()));
            }
        }
        assert_eq!(start.notes, want_notes, "{name}: the start-up's notes");

        for outcome in outcomes {
            let model = as_str(outcome, "model", name);
            let held = start.registry.handle(model).is_some();
            let refused = outcome["refused"] == Value::Bool(true) || outcome.get("error").is_some();
            assert_eq!(held, !refused, "{name}: {model} is held");
            if refused {
                continue;
            }
            let books = books(&start.registry, model).await;
            if reset {
                assert_eq!(books["requests"], Value::from(0), "{name}: the reset zeroed {model}");
                continue;
            }
            if outcome.get("path").and_then(Value::as_str).is_some() {
                assert_eq!(books["requests"], Value::from(7), "{name}: {model} loaded its own file");
                assert!(
                    py_eq(&books["prompt"], &Value::from(111)),
                    "{name}: {model} loaded its own counters"
                );
            } else {
                assert_eq!(books["requests"], Value::from(0), "{name}: {model} has no file to load");
                assert!(
                    py_eq(&books["prompt"], &Value::from(0)),
                    "{name}: {model}'s counters start at zero"
                );
                // The way this test sees "no path at all": a reset of it is
                // answered the 400 of handler.py 733-735 at once.
                let Some((_ticket, answer)) = start.registry.expect_reset(model) else {
                    panic!("{name}: {model} is held but has no reset ticket")
                };
                match tokio::time::timeout(Duration::from_secs(5), answer).await {
                    Ok(Ok(Err((400, body)))) => assert_eq!(
                        body["error"]["message"].as_str(),
                        Some("no totals file configured"),
                        "{name}: {model}'s 400"
                    ),
                    other => panic!("{name}: {model}'s reset answer is not the 400: {other:?}"),
                }
            }
        }
    }
}

#[tokio::test]
async fn a_refused_model_has_no_handle_and_drops_its_accounted_calls() {
    let goldens = golden();
    let cases = as_array(&goldens, "paths", "the golden");
    let case = cases
        .iter()
        .find(|c| c["name"].as_str() == Some("collision-space-and-dash"))
        .map_or_else(|| panic!("the golden has no collision case"), Clone::clone);
    let dir = scratch("spawn-refused");
    if let Err(e) = fs::create_dir_all(dir.join("out")) {
        panic!("cannot create the start-up's directory: {e}");
    }
    let models: Vec<String> = vec!["A B".to_string(), "A-B".to_string()];
    let given = dir.join("out/totals.json").to_string_lossy().into_owned();
    let setup = TotalsSetup {
        given: Some(given.as_str()),
        config: None,
        models: &models,
        multi: true,
        reset: false,
        prices: CliPrices::default(),
        now: NOW,
    };
    let start = TotalsRegistry::spawn(&setup);
    assert_eq!(start.refusals.len(), 1, "the second model is refused");
    assert_eq!(
        start.refusals[0],
        (
            1,
            rooted(
                as_str(&case["outcomes"][1], "refusal", "the case"),
                &["out/totals.ab.json".to_string()],
                &dir,
            ),
        ),
        "the refusal"
    );
    assert!(start.registry.handle("A B").is_some(), "the first model is held");
    assert!(
        start.registry.handle("A-B").is_none(),
        "the refused model has no handle"
    );

    // The refused model's accounted call goes nowhere: no book, no best, and no
    // file anywhere under the start-up's directory.
    AccountingHook::accounted(
        &start.registry,
        "A-B",
        1,
        None,
        &summary(640, Some(0), 320, Some(451.0), Some(8_000.0)),
    );
    settled(&start.registry, "A-B").await;
    let best = read_at(&start.registry, "A-B", 1).await;
    assert!(
        best.as_object().is_some_and(Map::is_empty),
        "a refused model keeps no best: {best}"
    );
    assert_eq!(
        json_files(&dir).len(),
        0,
        "a refused model wrote no totals file: {:?}",
        json_files(&dir)
    );

    // The held model's own call does reach its book, so the drop above is the
    // refusal's and not a registry that accounts nothing.
    AccountingHook::accounted(
        &start.registry,
        "A B",
        1,
        None,
        &summary(576, Some(128), 288, Some(425.5), Some(9_000.0)),
    );
    settled(&start.registry, "A B").await;
    let books = books(&start.registry, "A B").await;
    assert_eq!(
        books["requests"],
        Value::from(1),
        "the held model's own book took its request"
    );
    assert_eq!(
        json_files(&dir),
        vec![dir.join("out/totals.ab.json")],
        "only the held model's file exists"
    );
}

/// Every `.json` file under `dir`, in order: what the start-up wrote.
fn json_files(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let Ok(entries) = fs::read_dir(&current) else { continue };
        for entry in entries {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "json") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

// ------------------------------------------------------------------------------------------------ never blocks

#[tokio::test(flavor = "current_thread")]
async fn the_hook_never_blocks_and_never_drops_a_call() {
    let dir = scratch("never-blocks");
    let path = dir.join("model-a.totals.json");
    let registry = single_model_registry("model-a", Some(&path), false);
    let started = Instant::now();
    for number in 1..=MANY {
        AccountingHook::accounted(
            &registry,
            "model-a",
            number,
            None,
            &summary(640, Some(0), 320, Some(451.0), Some(8_000.0)),
        );
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(10),
        "{MANY} accounted calls took {elapsed:?}"
    );
    // A current-thread runtime runs no task until this test awaits, so the
    // forwarder has not run: the file the first account would save is not
    // there, and every call was only a send.
    assert!(
        !path.exists(),
        "the hook blocked on the forwarder: {} exists",
        path.display()
    );

    settled(&registry, "model-a").await;
    let books = books(&registry, "model-a").await;
    assert_eq!(
        books["requests"],
        Value::from(MANY),
        "every one of the {MANY} calls reached the books"
    );
    assert!(path.exists(), "the last account saved the file");
}
