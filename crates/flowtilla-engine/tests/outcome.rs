//! Tests of `EngineError`: the Display texts the Python router tests assert on.

use flowtilla_engine::outcome::EngineError;

/// Python: adapted: `serve/engine/errors.py`::`EngineStuck` as raised in
/// `serve/tests/test_router.py` (`assertIn("still releasing", ...)`).
#[test]
fn stuck_text_says_still_releasing() {
    let err = EngineError::Stuck { pid: 4321 };
    let text = err.to_string();
    assert!(text.contains("still releasing"), "{text}");
    assert!(text.contains("4321"), "{text}");
}

/// Python: adapted: `serve/engine/errors.py`::`EngineStartError` carries its
/// message as its text (`test_router.py`: `fail = "boom"`).
#[test]
fn start_text_is_its_message() {
    assert_eq!(EngineError::Start("boom".to_string()).to_string(), "boom");
}

/// Python: adapted: `serve/engine/errors.py`::`EngineDied` carries the death note.
#[test]
fn died_text_is_the_note() {
    let err = EngineError::Died {
        note: "the engine was killed by SIGKILL".to_string(),
    };
    assert_eq!(err.to_string(), "the engine was killed by SIGKILL");
}

/// Python: `Service._wake_vram_check` (`serve/service.py` L814-832): the
/// message lists every short card with its figures and who holds them, and
/// ends that the model stays asleep until that is free.
#[test]
fn wake_blocked_text_names_the_cards_and_figures() {
    let err = EngineError::WakeBlocked {
        short: vec![flowtilla_engine::outcome::ShortCard {
            card: 1,
            need_mib: 8000,
            free_mib: 120,
            holders: vec!["another program".to_string()],
        }],
    };
    let text = err.to_string();
    assert!(text.contains("held by another program"), "{text}");
    assert!(text.contains("8000"), "{text}");
    assert!(text.contains("120"), "{text}");
    assert!(text.contains("the model stays asleep until that is free"), "{text}");
}

/// Python: adapted: the "unsupported" answer of `Service.sleep` in
/// `serve/service.py` when `can_sleep()` is false.
#[test]
fn unsupported_text_names_the_op() {
    let text = EngineError::Unsupported("sleep").to_string();
    assert!(text.contains("sleep"), "{text}");
    assert!(text.contains("unsupported"), "{text}");
}

/// Python: adapted: `serve/engine/errors.py`::`ModelBusy` (a control refused now).
#[test]
fn busy_has_a_text() {
    assert_eq!(EngineError::Busy.to_string(), "the engine is busy");
}

/// Python: adapted: the READY timeout of `serve/engine/process.py`
/// (900 s bound, `docs/design.md` §4: "Bound 900 s, then kill").
#[test]
fn timed_out_names_the_op_and_bound() {
    let text = EngineError::TimedOut {
        op: "start",
        after_s: 900,
    }
    .to_string();
    assert!(text.contains("start"), "{text}");
    assert!(text.contains("900"), "{text}");
}
