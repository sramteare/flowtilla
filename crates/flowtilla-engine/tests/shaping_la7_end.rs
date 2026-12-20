//! Tests for `Shaper::end_pass` (run 8c): the multi-pass replay of
//! `tests/data/shaping_la7/shaper_corpus.jsonl` - every session the corpus
//! can drive goes `new`/`begin_pass`/`on_token`/`end_pass`/`finish`, and all
//! the corpus's events and the done dict must match. The corpus reader, the
//! config mapping and the replay driver are shared (`data/shaping_la7/corpus.rs`,
//! `data/shaping_la7/driver.rs` with its `mapping.rs` and `dialect.rs`): run
//! 8e moved the driver into the shared reader, run 8g split it into
//! `driver.rs`, and this crate drives every session through `shape_session` - the
//! same entry point the named-port crates (`shaping_la7_ports.rs`,
//! `shaping_la7_ports_2.rs`) use.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "data/shaping_la7/corpus.rs"]
mod shaping_corpus;
use shaping_corpus::{as_str, corpus, field};
#[path = "data/shaping_la7/driver.rs"]
mod shaping_driver;

#[path = "support/dialects.rs"]
mod dialects;
use shaping_driver::shape_session;

/// Sessions the replay cannot drive, pinned with the reason. Run 8d records
/// the engine's `soft` and each pass's `exhausted`, so the soft-engine and
/// `answer_now` sessions this list used to hold now replay; only the runs whose
/// driver-side state is not recorded stay here.
const SKIPS: &[(&str, &str)] = &[
    (
        "test_budget_wrap.py:137 test_a_cap_over_the_context_is_a_400_before_any_token [stream=false]",
        "the run raises the 400 before any pass; `first_pass_caps` drives it (no pass to replay)",
    ),
    (
        "test_budget_wrap.py:137 test_a_cap_over_the_context_is_a_400_before_any_token [stream=true]",
        "the run raises the 400 before any pass; `first_pass_caps` drives it (no pass to replay)",
    ),
    (
        "test_marker_in_a_quote.py:136 test_the_continuations_are_capped",
        "the Python ran under unittest.mock.patch; the patched constant is not a ShapeConfig field",
    ),
    (
        "test_thinking_budget_dialects.py:147 test_unset_max_tokens_with_text_prompt_does_not_overflow_on_wrapup [Qwen]",
        "the counted text prompt's room clamp (S1961-S1967, ids.clip) is not recorded (settled stays None)",
    ),
];

/// The pinned count of sessions the replay drives (the corpus's 67 minus the
/// pinned skips).
const REPLAYED: usize = 63;

/// Every corpus session the port can drive, each through the shared `replay`
/// (in `data/shaping_la7/driver.rs`): the planned `prompt_extension`/`cap`/
/// `reply_at`/`grammar_at` equal the corpus's prompt diffs, `cap_asked`,
/// `_reply` and `_gprompt`; every event and done match. Every session not
/// pinned in `SKIPS` replays, and the replayed count is pinned.
#[test]
fn multi_pass_sessions_replay_through_end_pass() {
    let mut replayed = 0;
    let mut skipped: Vec<String> = Vec::new();
    for (line, session) in corpus() {
        let name = as_str(field(&session, "name", line, "a session"), line, "a name");
        if let Some((_, reason)) = SKIPS.iter().find(|(skip, _)| *skip == name) {
            eprintln!("SKIP line {line} ({name}): {reason}");
            skipped.push(name.to_string());
        } else {
            shape_session(name);
            replayed += 1;
        }
    }
    assert_eq!(
        skipped.len(),
        SKIPS.len(),
        "every pinned skip is a session of this corpus"
    );
    assert_eq!(replayed, REPLAYED, "the replayed sessions, pinned");
}
