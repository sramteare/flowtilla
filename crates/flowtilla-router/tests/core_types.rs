//! The core types: ids that are never reused, the outcome texts the Python
//! tests assert on, and the hold state machine's allowed moves.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{Generation, HoldId, HoldState, ModelId, OpId, Outcome, ReplicaId, TurnId};

/// Python: adapted: `serve/router.py` L129-136 gives every turn a fresh id and
/// `Router._next` never repeats one; the port keeps ids never reused.
#[test]
fn ids_are_never_reused() {
    let mut core = Core::new(Config::default());
    let mut seen: Vec<ModelId> = Vec::new();
    for _ in 0..64 {
        let id = core.next_model();
        assert!(!seen.contains(&id), "{id:?} came twice");
        seen.push(id);
    }
    assert_eq!(seen.len(), 64);
    assert_ne!(core.next_model(), core.next_model());
}

/// Python: adapted: a replica, a turn, an op, a hold and a placement each draw
/// from their own counter, so one kind running out cannot repeat another's id.
#[test]
fn each_id_kind_has_its_own_counter() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = core.next_replica();
    let turn = core.next_turn();
    let op = core.next_op();
    let hold = core.next_hold();
    let placement = core.next_placement();
    let generation = core.next_generation();
    assert_eq!(model, ModelId(1));
    assert_eq!(replica, ReplicaId(1));
    assert_eq!(turn, TurnId(1));
    assert_eq!(op, OpId(1));
    assert_eq!(hold, HoldId(1));
    assert_eq!(placement, flowtilla_router::core::types::PlacementId(1));
    assert_eq!(generation, Generation(1));
}

/// Python: `serve/router.py` L712 raises
/// `GpuBusy("GPU control is held; POST /wake before using the model")`.
#[test]
fn gpu_busy_carries_its_message() {
    let message = "GPU control is held; POST /wake before using the model";
    assert_eq!(
        Outcome::GpuBusy {
            message: message.to_string()
        }
        .to_string(),
        message
    );
}

/// Python: `serve/router.py` L983 raises
/// `ModelBusy("GPU control is held; POST /wake before reserving cards")`.
#[test]
fn model_busy_carries_its_message() {
    let message = "GPU control is held; POST /wake before reserving cards";
    assert_eq!(
        Outcome::ModelBusy {
            message: message.to_string()
        }
        .to_string(),
        message
    );
}

/// Python: `basalt-ram-room` `serve/router.py` raises
/// `RamShort("{m} needs {need} MiB of RAM, {avail} MiB available (floor {floor} MiB): not loaded")`;
/// the model name is added by `load_failure` (rule F2), so the variant carries
/// only the figures.
#[test]
fn ram_short_names_the_figures() {
    let outcome = Outcome::RamShort {
        need_mib: 9000,
        available_mib: 1024,
        floor_mib: 3072,
    };
    assert_eq!(
        outcome.to_string(),
        "needs 9000 MiB of RAM, 1024 MiB available (floor 3072 MiB): not loaded"
    );
}

/// Python: `serve/router.py` L1450 raises
/// `EngineStuck("{old} cannot be ended (no unload)")`.
#[test]
fn engine_stuck_carries_its_message() {
    let message = "qwen cannot be ended (no unload)";
    assert_eq!(
        Outcome::EngineStuck {
            message: message.to_string()
        }
        .to_string(),
        message
    );
}

/// Python: `serve/router.py` L710 fails a turn with
/// `EngineDied("the server is stopping")`.
#[test]
fn engine_died_carries_its_message() {
    let outcome = Outcome::EngineDied {
        message: "the server is stopping".to_string(),
    };
    assert_eq!(outcome.to_string(), "the server is stopping");
}

/// Python: `serve/router.py` L574 raises
/// `ModelUnavailable(f"{slot.name} did not start: {slot.error}")`.
#[test]
fn model_unavailable_carries_its_message() {
    let outcome = Outcome::ModelUnavailable {
        message: "qwen did not start: no card".to_string(),
    };
    assert_eq!(outcome.to_string(), "qwen did not start: no card");
}

/// Python: `_HOLD_ALLOWED` (`serve/router.py` L51-56) is the whole of a hold's
/// state machine; a move out of a terminal state is a no-op (R2.1).
#[test]
fn the_hold_moves_are_the_ones_the_python_allows() {
    use flowtilla_router::core::transitions::hold_move_allowed;
    assert!(hold_move_allowed(&HoldState::Booked, &HoldState::Draining));
    assert!(hold_move_allowed(&HoldState::Booked, &HoldState::Released));
    assert!(hold_move_allowed(&HoldState::Booked, &HoldState::Reaped));
    assert!(hold_move_allowed(
        &HoldState::Booked,
        &HoldState::Failed {
            reason: "x".to_string()
        }
    ));
    assert!(hold_move_allowed(&HoldState::Draining, &HoldState::Resident));
    assert!(hold_move_allowed(&HoldState::Resident, &HoldState::Reaped));
    assert!(!hold_move_allowed(&HoldState::Resident, &HoldState::Draining));
    assert!(!hold_move_allowed(&HoldState::Booked, &HoldState::Resident));
    let terminal = HoldState::Failed {
        reason: "x".to_string(),
    };
    assert!(!hold_move_allowed(&terminal, &HoldState::Draining));
    assert!(!hold_move_allowed(&HoldState::Released, &HoldState::Resident));
}

/// Python: `_HOLD_TERMINAL` (`serve/router.py` L51): the three states a hold
/// never leaves.
#[test]
fn the_terminal_hold_states_are_the_three_the_python_names() {
    use flowtilla_router::core::transitions::{hold_is_terminal, HOLD_TERMINAL};
    assert_eq!(HOLD_TERMINAL.len(), 3);
    assert!(hold_is_terminal(&HoldState::Released));
    assert!(hold_is_terminal(&HoldState::Reaped));
    assert!(hold_is_terminal(&HoldState::Failed {
        reason: "x".to_string()
    }));
    assert!(!hold_is_terminal(&HoldState::Booked));
    assert!(!hold_is_terminal(&HoldState::Draining));
    assert!(!hold_is_terminal(&HoldState::Resident));
}
