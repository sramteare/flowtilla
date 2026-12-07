//! The task 15b parity sweep of the `test_config.py` and `test_shape_drop.py`
//! rows in `docs/parity/router.csv`: the start-up requirements that the config
//! crate answers itself, and the shape expansion `serve/config.py` marks the
//! placements with - the marker is what tells a start which refusals are the
//! user's own cards and which are a shape's.
//!
//! The Python runs these through the server binary's `main()`; the Flowtilla
//! binary is not built yet, so what the crate owns is tested through the crate:
//! `schema::load_config_file`, `cli::parse_server_cli` and
//! `placements::parse_placements`.
//!
//! ## Deferred, with the reason
//!
//! - `Startup::test_model_file_of_the_command_line`: the model-file existence
//!   check (`file not found`, `is a directory`) runs in the server binary's
//!   start-up, which the config crate does not own (phase 2).
//! - `Startup::test_model_files_are_checked_before_anything_loads`: the same
//!   binary start-up, over several entries: the whole message list is printed
//!   before anything loads (phase 2).

// The Python doc tags below name Python identifiers (doc_markdown), and a test
// that cannot fail loudly is no test at all.
#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::needless_pass_by_value,
    clippy::unwrap_used
)]

use std::fs;
use std::path::PathBuf;

use flowtilla_config::cli;
use flowtilla_config::placements::parse_placements;
use flowtilla_config::schema;
use serde_json::{json, Value};

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("sweep_{tag}.json"))
}

fn err_of(tag: &str, obj: Value) -> String {
    let p = tmp(tag);
    fs::write(&p, obj.to_string()).expect("cannot write the test config");
    match schema::load_config_file(&p) {
        Ok(cfg) => panic!("expected {obj} to be refused, loaded: {cfg:?}"),
        Err(e) => e,
    }
}

fn refused_placements(placements: Value, cards: u32) -> String {
    match parse_placements("models[0]", &placements, cards) {
        Ok(parsed) => panic!("expected {placements} to be refused, parsed: {parsed:?}"),
        Err(e) => e.message,
    }
}

fn parsed(placements: Value, cards: u32) -> Vec<flowtilla_config::placements::Placement> {
    parse_placements("models[0]", &placements, cards)
        .unwrap_or_else(|e| panic!("expected {placements} to parse, refused: {}", e.message))
}

/// Python: adapted: `tests/test_config.py::Startup::test_requirements_apply_to_the_file`
/// (adapted: the file and command-line halves the config crate owns - the gpu
/// refusals of `check_gpu`, the api-key rule, the server-option check and the
/// port parse. The `main()` halves ("Basalt requires v2 config", `--api-key is
/// empty`, "give --api-key or --api-key-file, not both", a missing key file,
/// the exit code of the binary) are the server start-up of phase 2.)
#[test]
fn test_requirements_apply_to_the_file() {
    // The Python's three gpu refusals, through the single source of placement
    // words the start-up shares with the config file.
    let message = refused_placements(json!([{"gpu": "a,b"}, {"gpu": "any"}]), 2);
    assert!(
        message.contains("gpu \"a,b\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md"),
        "{message}"
    );
    let message = refused_placements(json!([{"gpu": "0,1"}, {"gpu": "any"}]), 2);
    assert!(
        message
            .contains("gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md"),
        "{message}"
    );
    let message = refused_placements(json!([{"gpu": "0", "gpu-mode": "peer"}, {"gpu": "any"}]), 2);
    assert!(
        message.contains("gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more"),
        "{message}"
    );
    // The key stays on the command line: neither of its two spellings goes
    // into the file.
    let message = err_of(
        "apikey",
        json!({"models": [{"model": "m.basalt"}], "server": {"api-key": "k"}}),
    );
    assert!(message.contains("api-key can't be set in a config file"), "{message}");
    let message = err_of(
        "apikeyfile",
        json!({"models": [{"model": "m.basalt"}], "server": {"api-key-file": "k.txt"}}),
    );
    assert!(message.contains("api-key can't be set in a config file"), "{message}");
    // An unknown server key is named as one, and a port the parser cannot read
    // is refused with the argparse words.
    let message = err_of(
        "nope",
        json!({"models": [{"model": "m.basalt"}], "server": {"nope": 1}}),
    );
    assert!(message.contains("server.nope: not a server option"), "{message}");
    let refused = cli::parse_server_cli(&["--port".to_string(), "abc".to_string()]);
    let message = refused.expect_err("--port abc must be refused").clone();
    assert!(
        message.contains("argument --port: invalid int value: 'abc'"),
        "{message}"
    );
}

/// Python: adapted: `tests/test_shape_drop.py::ShapeDrop::test_a_shape_card_the_engine_refuses_is_dropped_and_the_model_stays`
/// (adapted: the marker and the expansion the config crate builds - one row per
/// card the shape stands for, every one marked, all of the written placement's
/// group, so a refused card drops its row and the model stays on the rows that
/// passed. The engine probe that refuses the card and the drop loop are the
/// Basalt adapter's, phase 2.)
#[test]
fn test_a_shape_card_the_engine_refuses_is_dropped_and_the_model_stays() {
    let rows = parsed(json!([{"gpu": "any"}]), 2);
    assert_eq!(rows.len(), 2, "one row per card the shape stands for");
    for (card, row) in rows.iter().enumerate() {
        assert_eq!(row.cards, vec![u32::try_from(card).expect("card number")], "{row:?}");
        assert_eq!(
            row.group, 0,
            "every card of a shape keeps its placement's group: {row:?}"
        );
        assert!(row.from_shape, "a card the config did not name is marked: {row:?}");
    }
}

/// Python: adapted: `tests/test_shape_drop.py::ShapeDrop::test_a_shape_whose_every_card_is_refused_puts_the_model_out`
/// (adapted: the expansion side of it - the shape stands for the whole of the
/// entry's placements in one group, so a start that has to drop every one of
/// its rows has no row of the entry left. The refusal pass itself is the
/// adapter's, phase 2.)
#[test]
fn test_a_shape_whose_every_card_is_refused_puts_the_model_out() {
    let rows = parsed(json!([{"gpu": "any"}]), 2);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].group, rows[1].group, "one group: nothing else stands");
    assert!(rows.iter().all(|row| row.from_shape), "the whole entry is a shape's");
}

/// Python: adapted: `tests/test_shape_drop.py::ShapeDrop::test_an_all_shape_the_engine_refuses_is_dropped_and_the_model_stays`
/// (adapted: R9 E's own fact - "all" over the server's cards expands to ONE
/// row, alone in its group, and only the marker says it stands for cards the
/// user did not name; the rows of the "any" written after it keep the model in.
/// The probe that refuses "0,1" is the adapter's, phase 2.)
#[test]
fn test_an_all_shape_the_engine_refuses_is_dropped_and_the_model_stays() {
    let rows = parsed(json!([{"gpu": "all", "gpu-mode": "split"}, {"gpu": "any"}]), 2);
    assert_eq!(rows.len(), 3, "the all-shape is one row, the any-shape two");
    assert_eq!(rows[0].cards, vec![0, 1]);
    assert_eq!(rows[0].group, 0, "the all-shape stands alone in its group");
    assert_eq!(rows[1].group, 1);
    assert_eq!(rows[2].group, 1);
    assert!(
        rows.iter().all(|row| row.from_shape),
        "the marker, not the group size, says it is a shape's: {rows:?}"
    );
}

/// Python: adapted: `tests/test_shape_drop.py::ShapeDrop::test_cards_the_config_named_take_the_model_out_at_the_first_refusal`
/// (adapted: the marking half - a card the config named is not marked, so its
/// refusal takes the whole entry out and no drop warning is said. The pass
/// that stops at the first refusal is the adapter's, phase 2.)
#[test]
fn test_cards_the_config_named_take_the_model_out_at_the_first_refusal() {
    let rows = parsed(json!([{"gpu": "0"}, {"gpu": "1"}]), 2);
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter().all(|row| !row.from_shape),
        "a named card is no shape's: {rows:?}"
    );
    assert_eq!(rows[0].group, 0);
    assert_eq!(rows[1].group, 1);
}
