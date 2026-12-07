//! The golden table: every entry of `tests/fixtures/sampling.json`, reproduced by `sampling_words`.
//!
//! The file is generated from the reference by `tools/wire_fixtures.py`; a mismatch here means the port drifted from
//! `ProcessEngine.sampling_keys` (process.py:957-1045).  Every mismatch is printed before the test fails.

use basalt_engine::sampling::{from_request, sampling_words};
use serde_json::Value;

fn fixtures() -> Vec<(String, Value, String)> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sampling.json");
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
    let entries = doc
        .get("entries")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{path}: no entries array"));
    entries
        .iter()
        .map(|e| {
            (
                e.get("name").and_then(Value::as_str).unwrap_or("?").to_string(),
                e.get("sampling").cloned().unwrap_or(Value::Null),
                e.get("keys").and_then(Value::as_str).unwrap_or("").to_string(),
            )
        })
        .collect()
}

#[test]
fn every_fixture_entry_is_reproduced() {
    let entries = fixtures();
    let mut bad = Vec::new();
    for (name, sampling, want) in &entries {
        let obj = match sampling.as_object() {
            Some(o) => o,
            None => {
                bad.push(format!("{name}: sampling is not an object"));
                continue;
            }
        };
        let got = sampling_words(&from_request(obj));
        if &got != want {
            bad.push(format!("{name}\n  sampling: {}\n  want: {want:?}\n  got:  {got:?}", serde_json::to_string(sampling).unwrap_or_default()));
        }
    }
    assert!(entries.len() >= 150, "only {} fixture entries", entries.len());
    assert!(
        bad.is_empty(),
        "{} of {} entries differ from the reference:\n{}",
        bad.len(),
        entries.len(),
        bad.join("\n")
    );
    println!("{} fixture entries reproduced", entries.len());
}

#[test]
fn the_table_covers_both_sides_of_every_predicate() {
    // (the request's key, the engine key it becomes): each of these has an entry that sends it and one that does not
    let pairs = [
        ("temperature", "temperature"), ("top_k", "top_k"), ("seed", "seed"), ("tfs", "tfs"), ("typical", "typ"),
        ("top_a", "top_a"), ("xtc_probability", "xtc_p"), ("xtc_threshold", "xtc_t"), ("dynatemp_min", "dyna_lo"),
        ("dynatemp_max", "dyna_hi"), ("dynatemp_exponent", "dyna_exp"), ("smoothing_factor", "sm_f"),
        ("smoothing_curve", "sm_c"), ("relaxed_drafting", "relax"), ("_grammar", "grammar"), ("_gprompt", "gprompt"),
        ("_reply", "reply"), ("experimental_speed_projection", "cvec"), ("_logit_bias", "logit_bias"),
        ("_logprobs", "logprobs"), ("repetition_penalty", "penalty_repeat"), ("frequency_penalty", "penalty_freq"),
        ("presence_penalty", "penalty_present"), ("penalty_last_n", "penalty_last_n"),
    ];
    let entries = fixtures();
    let mut missing = Vec::new();
    for (request_key, engine_key) in pairs {
        let mut sent = 0;
        let mut skipped = 0;
        for (_, sampling, keys) in &entries {
            if sampling.get(request_key).is_none() {
                continue;
            }
            if keys.split_whitespace().any(|w| w.starts_with(&format!("{engine_key}="))) {
                sent += 1;
            } else {
                skipped += 1;
            }
        }
        if sent == 0 || skipped == 0 {
            missing.push(format!("{request_key} -> {engine_key}: {sent} sent, {skipped} skipped"));
        }
    }
    // and every engine key the reference can send is sent by some entry
    let mut seen = std::collections::BTreeSet::new();
    for (_, _, keys) in &entries {
        for word in keys.split_whitespace() {
            seen.insert(word.split('=').next().unwrap_or(word).to_string());
        }
    }
    for key in [
        "temperature", "top_p", "top_k", "min_p", "penalty_repeat", "penalty_freq", "penalty_present",
        "penalty_last_n", "seed", "tfs", "typ", "top_a", "xtc_p", "xtc_t", "dyna_lo", "dyna_hi", "dyna_exp", "sm_f",
        "sm_c", "relax", "grammar", "gprompt", "reply", "cvec", "logit_bias", "logprobs",
    ] {
        if !seen.contains(key) {
            missing.push(format!("no fixture entry ever sends {key}"));
        }
    }
    assert!(missing.is_empty(), "the fixture table does not cover:\n{}", missing.join("\n"));
}
