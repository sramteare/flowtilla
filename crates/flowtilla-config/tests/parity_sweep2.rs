//! The task 15c parity sweep of the `test_startup.py` rows `docs/parity/router.csv`
//! still marked missing that the config crate answers itself: the engine-flag
//! check the start-up runs over a model's words. The Python runs it inside
//! `server.check_model`; the crate's own door to the same rule is
//! `schema::check_engine_flags`, which is what the start-up calls.
//!
//! ## Deferred, with the reason
//!
//! - `tests/test_startup.py::BackgroundChecks::test_a_pack_without_its_tokenizer_fails_at_the_start` -
//!   phase 2 (Basalt adapter): the pack's tokenizer files are read by
//!   `build_model` over the `.basalt` pack format; the pack reader and the
//!   tokenizer build are the adapter's, not the config crate's.
//! - `tests/test_startup.py::BackgroundChecks::test_no_model_plan_without_an_engine_to_ask` -
//!   phase 2 (Basalt adapter): `server.plan_of` asks the engine binary for its
//!   flag plan, and the mock-engine rule hangs off that probe; no engine is
//!   asked in the Rust port yet.
//! - `tests/test_startup.py::Lazily::test_the_tokenizer_and_template_are_built_by_the_first_use_and_once` -
//!   phase 2 (Basalt adapter): the lazy tokenizer and chat template are the
//!   `Lazy` wrapper around the tokenizer build; the tokenizer crate's build
//!   belongs to the adapter's first-use half.
//! - `tests/test_startup.py::ListFlags::test_the_built_engine_lists_the_flags_its_parser_takes` -
//!   phase 2 (C++ engine): the flag list comes from running the built engine's
//!   `--help` parser.
//! - `tests/test_startup.py::ListFlags::test_the_flags_are_what_the_engine_prints` -
//!   phase 2 (C++ engine): the same list, checked against the engine's own
//!   printed flags.
//! - `tests/test_startup.py::ListFlags::test_an_engine_that_cannot_list_its_flags_is_an_error_and_a_missing_one_is_unchecked` -
//!   phase 2 (C++ engine): the unreadable-binary refusal and the "no binary,
//!   no check" rule of the same probe.
//! - `tests/test_startup.py::Probes::test_flag_probes_run_at_once_once_per_distinct_flag_group_and_keep_their_order` -
//!   phase 2 (C++ engine): the probes ask the engine binary whether it takes a
//!   flag group, one pass per distinct group.
//! - `tests/test_startup.py::Probes::test_parallel_map_keeps_order_and_is_bounded` -
//!   phase 2 (C++ engine): `parallel_map` is the probe pool's bound over the
//!   engine probe calls.
//! - `tests/test_startup.py::Probes::test_parallel_map_raises_the_first_error_in_order` -
//!   phase 2 (C++ engine): the same pool's first-error-in-order rule.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeSet;

use flowtilla_config::schema;

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| (*w).to_string()).collect()
}

fn known(flags: &[&str]) -> BTreeSet<String> {
    flags.iter().map(|f| (*f).to_string()).collect()
}

/// Python: adapted: `tests/test_startup.py::BackgroundChecks::test_an_unknown_engine_flag_fails_that_model`
/// (adapted: the Python runs the check inside `server.check_model`, which the
/// start-up binary owns; `schema::check_engine_flags` is the same rule at the
/// crate's door - the word the engine's flag list does not know is named, and
/// a word it does is passed.)
#[test]
fn test_an_unknown_engine_flag_fails_that_model() {
    let error = schema::check_engine_flags(&words(&["--nope"]), Some(&known(&["--kv"])), "model \"X\"")
        .expect_err("a flag the engine does not list is refused");
    assert!(error.contains("--nope is not an engine flag"), "{error}");
    assert!(error.starts_with("model \"X\""), "{error}");
    schema::check_engine_flags(&words(&["--kv", "int8"]), Some(&known(&["--kv"])), "model \"X\"")
        .expect("a flag the engine lists passes, and its value word is no name");
}
