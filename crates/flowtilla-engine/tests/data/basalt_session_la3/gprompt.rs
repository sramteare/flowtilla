//! The `gen_keys()` rule (P1464-1465): a run that continues after tokens came tells the
//! grammar where the prompt ends - `gprompt=<n>` with the PROMPT reply's `n` (P1428), appended
//! after the whole key string, never before its ` logprobs` half (the design's gprompt trap).

use flowtilla_engine::basalt::session::batch::BatchCore;
use flowtilla_engine::basalt::session::{Core, Output};

use super::replay::{drive, parse_transcript, Replay};
use super::support::{facts, spec, t};

const KEYS: &str = " logprobs=1 grammar=abc";

fn replayed(keys: &str) -> BatchCore {
    let mut parsed = parse_transcript("heldprompt_solo_one");
    let mut board = flowtilla_engine::basalt::session::SlotBoard::new(2);
    let mut now = 1.0;
    let (mut core, start) = BatchCore::start(&spec("hello", 8, keys), &facts(300.0), t(now));
    let mut replay = Replay::default();
    for o in start {
        if let Output::Send(cmd) = o {
            replay.sends.push(cmd.to_line().trim_end_matches('\n').to_string());
        }
    }
    drive(
        &mut core,
        &mut board,
        &mut parsed.engine_lines,
        &mut now,
        None,
        &mut replay,
    );
    assert!(core.finished());
    // the first solo run sends GEN with an empty `out`: the wire carries the plain keys
    assert_eq!(
        replay.sends[2],
        format!("GEN 8{KEYS} #1"),
        "no gprompt before the first tokens"
    );
    core
}

#[test]
fn no_gprompt_on_the_first_run() {
    let (fresh, _start) = BatchCore::start(&spec("hello", 8, KEYS), &facts(300.0), t(1.0));
    assert_eq!(
        fresh.gen_keys(),
        KEYS,
        "out is empty: the grammar gets the keys untouched (P1464)"
    );
    assert_eq!(
        fresh.gen_keys_with(&[1, 2]),
        format!("{KEYS} gprompt=0"),
        "with tokens: n goes in"
    );
}

#[test]
fn gprompt_uses_the_prompt_count_at_the_end_of_the_keys() {
    let core = replayed(KEYS);
    assert_eq!(core.prompt_len(), 5, "the PROMPT 1 5 reply set n (P1428)");
    assert_eq!(
        core.size(),
        5,
        "size() is n plus the extra of the continued request (P1461)"
    );
    assert_eq!(
        core.gen_keys(),
        format!("{KEYS} gprompt=5"),
        "after the WHOLE key string, after ' logprobs' too - never inside it"
    );
    assert!(
        core.gen_keys().ends_with(" grammar=abc gprompt=5"),
        "the appended figure is last"
    );
}

#[test]
fn gprompt_needs_grammar_and_absence() {
    let (plain, _start) = BatchCore::start(&spec("hello", 8, " logprobs=1"), &facts(300.0), t(1.0));
    assert_eq!(
        plain.gen_keys_with(&[1, 2, 3]),
        " logprobs=1",
        "without ' grammar=' nothing is appended"
    );
    let (twice, _start) = BatchCore::start(&spec("hello", 8, " grammar=abc gprompt=9"), &facts(300.0), t(1.0));
    assert_eq!(
        twice.gen_keys_with(&[1, 2, 3]),
        " grammar=abc gprompt=9",
        "an existing gprompt survives"
    );
}
