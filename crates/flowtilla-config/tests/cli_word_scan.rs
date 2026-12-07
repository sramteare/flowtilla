//! The shape of the command-line word scan: which word each option takes as
//! its value, which words fall through to the engine, and what a word that
//! belongs to nobody is answered with. The Python has all of it in `argparse`
//! (`serve/config.py:411` `a_cli, extras = ap.parse_known_args(cli)` and its
//! `split_engine_extras`, `serve/config.py:63-78`, tree basalt-card-choice);
//! the crate re-implements that scan, so every branch of it needs a row.
//!
//! `tests/cli_no_runaway.rs` bounds these scans against a stalled index; this
//! file pins what a correct scan answers.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_config::cli;

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn parse(items: &[&str]) -> cli::Cli {
    match cli::parse_server_cli(&words(items)) {
        Ok(p) => p,
        Err(e) => panic!("expected {items:?} to parse, refused: {e}"),
    }
}

fn refused(items: &[&str]) -> String {
    match cli::parse_server_cli(&words(items)) {
        Ok(p) => panic!("expected {items:?} to be refused, parsed: {p:?}"),
        Err(e) => e,
    }
}

/// Python: a switch takes no value, so the word behind it is never its - it
/// stays a stray word and `split_engine_extras` refuses the start with
/// `unexpected '<word>'` (`serve/config.py:68`, reached from
/// `serve/config.py:411-412`): `--co-resident` (`serve/config.py:821`,
/// `store_true`) and `--mock-engine` (`serve/config.py:734`) are both switches,
/// and the option behind the stray word keeps its own value. A stray word that
/// follows an engine flag is the engine's own, and the switch still stands
/// alone in the server's word list.
#[test]
fn a_switch_never_eats_the_word_behind_it() {
    assert_eq!(refused(&["--co-resident", "stray"]), "unexpected 'stray'");
    assert_eq!(refused(&["--mock-engine", "abc"]), "unexpected 'abc'");
    let parsed = parse(&["--co-resident", "--port", "9000"]);
    assert_eq!(
        parsed.args.port, 9000,
        "a switch in front does not cost --port its value"
    );
    assert!(parsed.args.co_resident);
    assert_eq!(parsed.server_words, words(&["--co-resident", "--port", "9000"]));
    assert_eq!(parsed.engine_words, Vec::<String>::new());
    // The switch's own word list keeps the switch alone: `Cli.server_words` is
    // the record of the server's own `--flag value` words (the words
    // `model_settings` re-parses behind the config file's), and the word a
    // switch does not take as its value belongs to the engine instead - as
    // argparse leaves `fp8` in `extras` here and hands it to the engine.
    let parsed = parse(&["--kv", "fp16", "--co-resident", "fp8"]);
    assert!(parsed.args.co_resident);
    assert_eq!(parsed.server_words, words(&["--co-resident"]));
    assert_eq!(parsed.engine_words, words(&["--kv", "fp16", "fp8"]));
}

/// Python: an unknown flag keeps its own value and passes to the engine as
/// typed, and the server option behind it still parses
/// (`serve/config.py:411-412`: `parse_known_args` leaves `--kv fp16` in `extras`
/// with `--port` consumed, and `split_engine_extras` hands both words on). The
/// engine flags are the fixture of `tests/every_option.rs`, which mocks the
/// engine's own `--help`.
#[test]
fn an_engine_flag_takes_only_its_own_value() {
    let parsed = parse(&["--kv", "fp16", "--port", "9000"]);
    assert_eq!(parsed.args.port, 9000, "the engine's value word is not the scan's end");
    assert_eq!(parsed.engine_words, words(&["--kv", "fp16"]));
    let parsed = parse(&["--spec", "5", "--co-resident", "--port", "9001"]);
    assert_eq!((parsed.args.port, parsed.args.co_resident), (9001, true));
    assert_eq!(parsed.engine_words, words(&["--spec", "5"]));
}

/// Python: `--flag=VALUE` carries its value inside the word, so the word
/// behind it is nobody's value: `parse_known_args(["--port=9000", "stray"])`
/// leaves `stray` in `extras` and the start is refused with
/// `unexpected 'stray'` (`serve/config.py:68`); a `--flag=VALUE` in front of
/// another option costs that option nothing.
#[test]
fn an_equals_form_takes_only_its_own_value() {
    assert_eq!(refused(&["--port=9000", "stray"]), "unexpected 'stray'");
    let parsed = parse(&["--port=9000", "--host", "0.0.0.0"]);
    assert_eq!((parsed.args.port, parsed.args.host.as_str()), (9000, "0.0.0.0"));
}

/// FINDING (rv-mutants run, the `cli.rs:291` `takes && value.is_some()`
/// mutant): a value-taking option whose next word is another option has no
/// value, and `argparse` refuses the whole command line -
/// `parse_known_args(["--api-key", "--api-key", "k"])` exits 2 with
/// `argument --api-key: expected one argument` (`serve/config.py:796` defines
/// `--api-key` with a value). The crate instead drops the value-less first
/// occurrence and lets the second one win, answering `Ok` with `api_key = "k"`.
/// The test states the Python's answer; it fails until the scan refuses an
/// option that is given no value (a production change, out of this task's
/// scope: `crates/flowtilla-config/tests/**` only).
#[test]
#[ignore = "FINDING: the Rust accepts `--api-key --api-key k`, which argparse refuses with \"argument --api-key: expected one argument\" (serve/config.py:796)"]
fn an_option_with_no_value_is_refused() {
    // argparse's own text, as every other refusal here carries it.
    assert!(
        refused(&["--api-key", "--api-key", "k"]).contains("argument --api-key: expected one argument"),
        "the refusal the Python gives"
    );
}

/// Python: `split_engine_extras` (`serve/config.py:63-78`) splits a
/// `--flag=VALUE` word only when the word opens a long option and its name is
/// longer than the bare `--`: `--` ends the options and takes no explicit
/// value, a single-dash word is no long option, and a positional keeps its `=`.
#[test]
fn split_engine_extras_splits_only_a_long_double_dash_flag() {
    assert_eq!(
        cli::split_engine_extras(&words(&["--zz=1", "--=x", "abc=1", "-x=1", "a=1"])).expect("a flag leads"),
        words(&["--zz", "1", "--=x", "abc=1", "-x=1", "a=1"])
    );
    // The shortest name that does split: `--x` is longer than `--`.
    assert_eq!(
        cli::split_engine_extras(&words(&["--x=1"])).expect("a flag leads"),
        words(&["--x", "1"])
    );
    // A word with no `=` at all is handed on as it stands.
    assert_eq!(
        cli::split_engine_extras(&words(&["--grammar", "on"])).expect("a flag leads"),
        words(&["--grammar", "on"])
    );
}
