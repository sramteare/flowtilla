//! The unit tests of `served.rs`, split into this sibling module by the 400-line rule (LE2 r4).

use tokio::sync::mpsc;

use crate::basalt::backend::lines::split_lines;

use super::*;

/// One [`Lines`] of `generation`, built the way `start` builds one (`lines.rs` 119-147): the
/// keeper's selection only reads `generation`, so the queues are empty channels.
fn lines_of(generation: u64) -> Lines {
    let (control_tx, control) = mpsc::unbounded_channel();
    let (lines, _sinks) = split_lines(control, &control_tx, 0, true, generation);
    lines
}

/// [`pick`] answers the generation it was asked for: the older set is a start that is over, the
/// newer one still waits for its own start.
#[test]
fn pick_answers_the_asked_generation() {
    let mut held = vec![lines_of(2), lines_of(3), lines_of(4)];
    assert_eq!(
        pick(&mut held, 3).map(|lines| lines.generation),
        Some(3),
        "the asked generation is the answer"
    );
    assert_eq!(held.len(), 1, "the newer set waits for its own start");
    assert_eq!(held[0].generation, 4, "and is the only one kept");
}

/// [`pick`] drops every held set older than the ask: its start is over and will never ask, so a
/// later ask for it must find nothing.
#[test]
fn pick_drops_older_generations() {
    let mut held = vec![lines_of(1), lines_of(2)];
    assert!(pick(&mut held, 2).is_some(), "generation 2 is answered");
    assert!(held.is_empty(), "generation 1 is dropped for good");
    assert!(pick(&mut held, 1).is_none(), "an ask for the dropped set finds nothing");
}

/// [`pick`] keeps a held set NEWER than the ask: it belongs to a start that has not reached its
/// own take yet.
#[test]
fn pick_keeps_a_newer_generation_for_a_later_ask() {
    let mut held = vec![lines_of(3)];
    assert!(pick(&mut held, 2).is_none(), "generation 2 was never handed over");
    assert_eq!(held.len(), 1, "the newer set is kept");
    assert!(pick(&mut held, 3).is_some(), "generation 3 still gets its own start");
}

/// [`pick`] on an empty hold (the drain of a start whose hand-off has not happened yet) answers
/// `None` and leaves the hold empty.
#[test]
fn pick_on_an_empty_hold_answers_none() {
    let mut held: Vec<Lines> = Vec::new();
    assert!(pick(&mut held, 1).is_none(), "nothing held, nothing to answer");
    assert!(held.is_empty(), "an empty hold stays empty");
}

/// A failed attach stops the running engine only when it is the attaching start's own generation
/// (review finding 1): a newer start's engine, which may already serve requests, is never
/// stopped by an older start's timeout.
#[test]
fn a_failed_attach_stops_only_its_own_generation() {
    let running = |generation: u64| RunState::Running {
        pid: 1,
        pids: vec![1],
        generation: Generation(generation),
    };
    assert!(
        runs_generation(&running(3), Generation(3)),
        "its own running engine is stopped"
    );
    assert!(
        !runs_generation(&running(4), Generation(3)),
        "a newer generation's engine is left alone"
    );
    assert!(
        !runs_generation(
            &RunState::Starting {
                generation: Generation(4)
            },
            Generation(3)
        ),
        "a newer start still starting is left alone"
    );
    assert!(
        !runs_generation(&RunState::Down, Generation(3)),
        "nothing runs: nothing to stop"
    );
}
