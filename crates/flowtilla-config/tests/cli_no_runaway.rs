//! Guards the `parse_server_cli` / `keep_known` / `last_wins` word scans: a
//! loop whose index can stop advancing (the mutant `i += 1 -> i *= 1`) must
//! fail a test fast on a small, bounded input instead of allocating until the
//! box is out of memory. The `cli.rs:156` mutant once grew the `config_file`
//! test binary to 221 GB and OOM-killed the live router.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::doc_markdown)]

use flowtilla_config::cli;

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

/// A bare first word reaches the `flag_name(word) -> None` branch of the scan
/// (`cli.rs` the `i += 1` that the `i *= 1` mutant stalls). Correct parsing
/// refuses it with the Python `unexpected` text; a stalled index instead trips
/// the scan's no-progress bound and returns a different message, so this fails
/// in microseconds rather than allocating.
#[test]
fn bare_word_is_refused_with_the_python_message() {
    let err = cli::parse_server_cli(&words(&["abc"])).expect_err("a bare word is refused");
    assert_eq!(err, "unexpected 'abc'");
}

/// The scan is bounded by its input: every `--flag=value` word can split into
/// two, so no returned vector is longer than twice the command line. A scan
/// that grew `all`/`extras` without bound (the runaway loop) blows this bound
/// or, with the bound in place, turns the parse into an error the `expect`
/// below rejects at once.
#[test]
fn parsed_output_length_is_bounded_by_input_length() {
    let input = words(&[
        "--port",
        "8080",
        "--host",
        "127.0.0.1",
        "--co-resident",
        "--max-running",
        "4",
    ]);
    let parsed = cli::parse_server_cli(&input).expect("the command line parses");
    let cap = 2 * input.len();
    assert!(
        parsed.words.len() <= cap,
        "words grew past the input bound: {}",
        parsed.words.len()
    );
    assert!(
        parsed.server_words.len() <= cap,
        "server_words grew past the input bound"
    );
    assert!(
        parsed.engine_words.len() <= cap,
        "engine_words grew past the input bound"
    );
}

/// A switch on its own parses to `Ok`. This is the word the scan's final
/// `i += 1` walks off with; if that increment is stalled the no-progress bound
/// turns the parse into an error, so the `expect` fails fast instead of growing
/// the output.
#[test]
fn a_switch_still_parses_to_ok() {
    let parsed = cli::parse_server_cli(&words(&["--co-resident"])).expect("the flag parses");
    assert!(parsed.args.co_resident);
}
