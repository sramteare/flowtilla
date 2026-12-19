//! The core types: ids that are never reused, the outcome texts the Python
//! tests assert on, and the hold state machine's allowed moves.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{
    Generation, HoldId, HoldState, IdSource, Load, ModelId, OpId, OpResult, Outcome, Preload, ReplicaId, Reply,
    ReserveAnswer, SleepResult, Swap, SwapHalf, SwapPhase, TurnId, Unload,
};

/// Python: adapted: `serve/router.py` L129-136 gives every turn a fresh id and
/// `Router._next` never repeats one; the port keeps ids never reused.
#[test]
fn ids_are_never_reused() {
    let core = Core::new(Config::default());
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
    let core = Core::new(Config::default());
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
            message: message.to_string(),
            engine_refused: false,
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
/// F2's `load_failure` wraps that text and the variant keeps its type (rule
/// R4.10), so the wrapped text is what prints once it has run.
#[test]
fn ram_short_names_the_figures() {
    let outcome = Outcome::RamShort {
        model: "A".to_string(),
        need_mib: 9000,
        available_mib: 1024,
        floor_mib: 3072,
        wrapped: None,
    };
    assert_eq!(
        outcome.to_string(),
        "A needs 9000 MiB of RAM, 1024 MiB available (floor 3072 MiB): not loaded"
    );
    // Rule R4.10: F2 keeps the type, so the text it built is the one on the wire.
    let wrapped = Outcome::RamShort {
        model: "A".to_string(),
        need_mib: 9000,
        available_mib: 1024,
        floor_mib: 3072,
        wrapped: Some("A did not load: A needs 9000 MiB of RAM".to_string()),
    };
    assert_eq!(
        wrapped.to_string(),
        "A did not load: A needs 9000 MiB of RAM",
        "F2's text is the variant's text once it has run"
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
    use flowtilla_router::core::transitions::hold_is_terminal;
    assert!(hold_is_terminal(&HoldState::Released));
    assert!(hold_is_terminal(&HoldState::Reaped));
    assert!(hold_is_terminal(&HoldState::Failed {
        reason: "x".to_string()
    }));
    assert!(!hold_is_terminal(&HoldState::Booked));
    assert!(!hold_is_terminal(&HoldState::Draining));
    assert!(!hold_is_terminal(&HoldState::Resident));
}

/// Python: adapted: `docs/design.md` §3.2 ("a handler ... allocates a `TurnId`
/// (a never-reused u64 from an atomic counter)"); the actor and the core must
/// draw from one counter, or a handler's id can overwrite a core-made turn.
#[test]
fn the_actor_and_the_core_draw_ids_from_one_source() {
    let ids = IdSource::new();
    let core = Core::with_ids(Config::default(), ids.clone());
    let from_core = core.next_turn();
    let from_actor = ids.next_turn();
    assert_ne!(from_core, from_actor);
    let mut seen = vec![from_core, from_actor];
    for _ in 0..64 {
        let id = ids.next_turn();
        assert!(!seen.contains(&id), "{id:?} came twice");
        seen.push(id);
    }
    assert_ne!(core.ids().next_op(), core.ids().next_op());
    assert_ne!(core.ids().next_op(), core.ids().next_op());
}

/// Python: adapted: a preload and a `/v1/load` take a turn of their own (F8,
/// F9), so both commands carry the id their reply names.
#[test]
fn a_preload_and_a_load_carry_their_turn_id() {
    let preload = Preload {
        turn: TurnId(7),
        model: ModelId(1),
    };
    let load = Load {
        turn: TurnId(8),
        model: ModelId(1),
    };
    assert_eq!(preload.turn, TurnId(7));
    assert_eq!(load.turn, TurnId(8));
}

/// Python: adapted: S1's exception path (`serve/router.py` L1497-1523) and F1:
/// a swap that fails keeps its error while the cleanup runs, and its op goes
/// stale between the steps.
#[test]
fn m7_a_swap_can_fail_and_keep_its_error() {
    let error = Outcome::EngineStuck {
        message: "qwen cannot be ended (no unload)".to_string(),
    };
    let swap = Swap {
        op: None,
        target: ModelId(1),
        from: None,
        olds: vec![ModelId(2)],
        phase: SwapPhase::Failing {
            error: error.clone(),
            answered: false,
            during: SwapHalf::Unloading,
        },
        since: std::time::Instant::now(),
        waiting: 0,
        waking: Vec::new(),
    };
    assert!(matches!(swap.phase, SwapPhase::Failing { .. }));
    assert_eq!(swap.op, None);
    assert_eq!(swap.olds, vec![ModelId(2)]);
    let unloading = SwapPhase::Unloading;
    let loading = SwapPhase::Loading;
    assert_ne!(unloading, loading);
    assert_ne!(
        loading,
        SwapPhase::Failing {
            error,
            answered: false,
            during: SwapHalf::Loading,
        }
    );
}

/// Python: adapted: R3.2's `cache.add(svc, held)` needs the MiB a park held,
/// and R4.3's `_measure` needs the MiB a weights load measured; `Done` carries
/// neither, so the ledger could never fill (M3).
#[test]
fn m3_an_op_result_carries_the_numbers_the_ledger_needs() {
    let park = OpResult::Parked { held_mib: 3000 };
    let load = OpResult::Loaded {
        measured_mib: Some(9000),
    };
    let unmeasured = OpResult::Loaded { measured_mib: None };
    assert_ne!(park, load);
    assert_ne!(load, unmeasured);
    assert_ne!(park, OpResult::Done);
}

/// Python: adapted: F8's `preload` raises `GpuBusy` and F9's `/v1/load` answers
/// 409 `ModelBusy`, and neither command has a turn to hang the error on (M4).
#[test]
fn m4_a_command_without_a_turn_can_be_refused() {
    let reply = Reply::Error {
        error: Outcome::GpuBusy {
            message: "GPU control is held; POST /wake before loading a model".to_string(),
            engine_refused: false,
        },
    };
    assert!(matches!(reply, Reply::Error { .. }));
    assert_eq!(
        reply.to_string(),
        "GPU control is held; POST /wake before loading a model"
    );
}

/// Python: adapted: R2.2 steps 5-7 refuse a reserve before anything is booked:
/// co-resident off and a dead pid are 400s, the sleep gate is a 409
/// `ModelBusy` (M4).
#[test]
fn m4_a_reserve_can_be_refused_before_it_books() {
    let busy = ReserveAnswer::ModelBusy {
        message: "GPU control is held; POST /wake before reserving cards".to_string(),
    };
    let invalid = ReserveAnswer::Invalid {
        message: "reserved cards need the co-resident server option".to_string(),
    };
    assert!(matches!(busy, ReserveAnswer::ModelBusy { .. }));
    assert!(matches!(invalid, ReserveAnswer::Invalid { .. }));
    assert_ne!(busy, invalid);
}

/// Python: adapted: E1's result is "asleep", "awake", "busy", "not loaded" or
/// the first failure (M4).
#[test]
fn m4_a_sleep_control_can_answer_not_loaded() {
    let result = SleepResult::NotLoaded;
    assert_ne!(result, SleepResult::Asleep);
    assert_ne!(result, SleepResult::Busy);
}

/// Python: adapted: P3's idle unload of one replica of a pool names that
/// replica, and F10's idle bound is a duration measured from `started_at`
/// (M4).
#[test]
fn m4_an_unload_names_the_replica_and_its_idle_bound() {
    let started = std::time::Instant::now();
    let unload = Unload {
        model: ModelId(1),
        replica: Some(ReplicaId(2)),
        idle_for: Some(std::time::Duration::from_secs(30)),
        started_at: Some(started),
    };
    assert_eq!(unload.replica, Some(ReplicaId(2)));
    assert_eq!(unload.idle_for, Some(std::time::Duration::from_secs(30)));
    assert_eq!(unload.started_at, Some(started));
}
