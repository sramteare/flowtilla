//! The idle check (task 11b): the bounds the interface sets, the round
//! period, the busy gates and the sleep-or-unload decision, and the op and
//! deadline plumbing they share with the wake (rules F10, M4).

use std::time::{Duration, Instant};

use crate::bounds::{IDLE_PERIOD_DIVISOR, IDLE_PERIOD_MAX_S, IDLE_PERIOD_MIN_S, OP_DEADLINE};
use crate::core::state::Core;
use crate::core::transitions::may_end_model;
use crate::core::types::{Effect, ModelId, Op, OpId, OpKind, ReplicaId, ReplicaState, TurnState};

/// The idle bounds the server interface gives the core (`--idle-sleep`,
/// `--idle-unload`; Python's `svc.idle_sleep_s` and `svc.idle_unload_s`,
/// `serve/server.py` L504-505). `None` is the Python's 0: no check of that
/// kind runs (`serve/service.py` L938, L991).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IdleBounds {
    /// Sleep a model idle this long (rule F10, `start_idle_sleep`).
    pub sleep: Option<Duration>,
    /// Unload a model idle this long (rule F10, `start_idle_unload`).
    pub unload: Option<Duration>,
}

impl IdleBounds {
    /// No bound: no idle check of either kind (the Python's optionless run).
    #[must_use]
    pub const fn off() -> Self {
        Self {
            sleep: None,
            unload: None,
        }
    }

    /// The sleep bound alone.
    #[must_use]
    pub const fn sleep_after(bound: Duration) -> Self {
        Self {
            sleep: Some(bound),
            unload: None,
        }
    }

    /// The unload bound alone.
    #[must_use]
    pub const fn unload_after(bound: Duration) -> Self {
        Self {
            sleep: None,
            unload: Some(bound),
        }
    }

    /// Both bounds (the Python starts both threads, `serve/server.py`
    /// L777-779).
    #[must_use]
    pub const fn both(sleep: Duration, unload: Duration) -> Self {
        Self {
            sleep: Some(sleep),
            unload: Some(unload),
        }
    }

    /// Whether any idle check runs at all.
    #[must_use]
    fn any(&self) -> bool {
        self.sleep.is_some() || self.unload.is_some()
    }

    /// The round period of the set bounds: the shortest one's
    /// [`idle_period`] (Python's two threads beat at their own periods; the
    /// core has one deadline and beats at the shortest).
    #[must_use]
    fn period(&self) -> Option<Duration> {
        [self.sleep, self.unload].into_iter().flatten().map(idle_period).min()
    }
}

/// The idle period an idle check runs at: a quarter of the idle bound,
/// clamped to 1..30 s (rule F10).
///
/// Python: `max(1.0, min(30.0, self.idle_sleep_s / 4))`, `serve/service.py`
/// L978 (and the same expression in `start_idle_unload`, L1031) - the bound
/// and the quarter are Python floats, so the period keeps its fraction
/// (`5 s` bounds beat at `1.25 s`, not at a truncated `1 s`). The quarter is
/// taken in `Duration` arithmetic, which is exact (a `Duration`'s nanoseconds
/// divide without a float's rounding), and clamped with the bound's own
/// figures.
#[must_use]
pub fn idle_period(bound: Duration) -> Duration {
    let divisor = u32::try_from(IDLE_PERIOD_DIVISOR).unwrap_or(u32::MAX);
    let quarter = bound / divisor;
    quarter.clamp(
        Duration::from_secs(IDLE_PERIOD_MIN_S),
        Duration::from_secs(IDLE_PERIOD_MAX_S),
    )
}

/// The idle check (rules F10, S7's "busy" preamble): every model idle past a
/// bound is slept or unloaded, and the core's next deadline is armed a period
/// out so the next round comes.
pub fn idle_check(core: &mut Core, bounds: &IdleBounds, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    if !bounds.any() || core.stopping {
        return effects;
    }
    let models: Vec<ModelId> = core.models.keys().copied().collect();
    for model in models {
        if idle_blocked(core, model) {
            continue;
        }
        let Some(states) = replica_states(core, model) else {
            continue;
        };
        let all_resident = states
            .iter()
            .all(|(_, state)| matches!(state, ReplicaState::Resident { .. }));
        let all_asleep = states
            .iter()
            .all(|(_, state)| matches!(state, ReplicaState::Asleep { external: false, .. }));
        if !all_resident && !all_asleep {
            continue;
        }
        // The idle bound is measured from the last request the grant stamped
        // (rule T7; Python: `time.time() - (self.last_request_at or
        // self.started_at)`, `serve/service.py` L864 - the `started_at`
        // fallback has no core reading yet, so a model that never served
        // stays awake).
        let Some(idle_since) = core.models.get(&model).and_then(|entry| entry.last_request_at) else {
            continue;
        };
        let elapsed = now.saturating_duration_since(idle_since);
        // The two bounds are the Python's TWO independent timers, each
        // measuring `elapsed < idle_for` against its OWN bound: the sleep
        // loop (`serve/service.py` L976-982, `sleep(idle_for=idle_sleep_s)`)
        // and the unload loop (L1028-1035, `unload(idle_for=idle_unload_s)`).
        // So a model idle past the unload bound is unloaded even where the
        // sleep bound is longer, and a refused sleep never holds the unload
        // (the Python's two threads do not consult each other).
        let refused = core
            .models
            .get(&model)
            .is_some_and(|entry| entry.sleep_refused_at.is_some());
        let sleep_due = all_resident && bounds.sleep.is_some_and(|bound| elapsed >= bound) && !refused;
        let unload_due = bounds.unload.is_some_and(|bound| elapsed >= bound);
        if sleep_due {
            // A refused idle sleep is not retried until the next request
            // re-bases it (Python's `Service.sleep_refused_at`,
            // `serve/service.py` L867-874): the grant clears the refusal, so
            // this round leaves the engine awake - and the unload timer, if
            // one runs, still gets its say below.
            //
            // The sleep goes first where both are due in one round: the
            // Python's two threads race there and the core picks one op per
            // round; the unload of the now-asleep engine is asked on a later
            // round (F10: the two idle threads run on their own).
            for (replica, _) in states {
                effects.push(start_op(core, replica, OpKind::Sleep, now).1);
            }
            effects.push(Effect::Log {
                line: format!("model {model:?} idle past the sleep bound: sleeping it"),
            });
            continue;
        }
        if unload_due && core.unloading.is_none() {
            // The idle unload (rule F10): the claim, then the Unload ops -
            // through the one door for an unload ([`crate::schedule::fail::open_unload`],
            // task A5), exactly as the command's and the swap's open. Its
            // completion is `schedule::on_op_done` (tasks 5a/5d).
            core.unloading = Some(model);
            for (replica, _) in states {
                crate::schedule::fail::open_unload(core, replica, now, &mut effects);
            }
            effects.push(Effect::Log {
                line: format!("model {model:?} idle past the unload bound: unloading it"),
            });
        }
    }
    // The next round is armed while any engine stands live - resident or
    // asleep ([`any_live`]): the Python's idle thread runs for the life of a
    // built model whatever the engine's state (`serve/service.py` L976-982 -
    // every period it asks `sleep(idle_for=..)`, and an asleep engine answers
    // "asleep" with no work, `serve/service.py` L875-877), so the chain must
    // not die the moment the last resident engine falls asleep: the round that
    // found it asleep would otherwise leave the actor parked past an expired
    // idle deadline. A model with nothing loaded arms no timer (the Python's
    // thread finds "not loaded" and the core skips the model entirely).
    if any_live(core) {
        if let Some(period) = bounds.period() {
            arm(core, now + period, now);
        }
    }
    effects
}

/// Whether any model's engine stands live - every one of a model's replicas
/// `Resident` or asleep (not external): the state the idle chain arms for.
/// The actor reads it beside its park decision (a deadline owed to the idle
/// check must not park the worker while an engine could still be slept), and
/// [`idle_check`] arms the next round on it.
#[must_use]
pub fn any_live(core: &Core) -> bool {
    core.models.keys().any(|model| {
        replica_states(core, *model).is_some_and(|states| {
            states.iter().all(|(_, state)| {
                matches!(state, ReplicaState::Resident { .. })
                    || matches!(state, ReplicaState::Asleep { external: false, .. })
            })
        })
    })
}

/// Arm the next idle round on an event (CC1 sleep slice B): the Python's idle
/// threads run from a model's build on (`serve/server.py` L804, L803's
/// `start_idle_unload`), independent of any request, so the core's first idle
/// round must not wait for another deadline - every event that could have made
/// a model an idle candidate arms the round a period out, and [`idle_check`]'s
/// own arm keeps the chain while an engine stands live. `arm` keeps the earlier
/// of a deadline already in the future, so this never pushes a nearer one back.
pub(crate) fn ensure_idle(core: &mut Core, now: Instant) {
    if core.stopping {
        return;
    }
    let bounds = IdleBounds {
        sleep: core.config.idle_sleep,
        unload: core.config.idle_unload,
    };
    if let Some(period) = bounds.period() {
        arm(core, now + period, now);
    }
}

/// Whether `model` may not be slept or unloaded now (rule F10's and E1's busy
/// answers, `serve/service.py` L850-866): a swap is under way or an unload or
/// a sleep transition claims the control, the model is externally asleep, a
/// hold stands, or a turn of it runs or waits (rule T7's counters, the
/// Python's `live_reqs or status.busy or status.queued`).
///
/// A pool is not blocked here: the Python installs the idle threads on an
/// unplaced model's replicas (`replicas[:1] if placed else replicas`,
/// `serve/server.py` L777-779), so a pool's engines sleep and unload like any
/// other model's (the review's M4).
///
/// The running total is not the whole fifo: a preload or a `/v1/load` turn
/// holds nothing (T1, F8) so it is counted nowhere, yet it runs on its engine,
/// and the Python's idle `sleep` waits on the model's fifo all the same
/// (`Service._take_turn`, `serve/service.py` L710-716; `Service.sleep` L846).
/// Sleeping or unloading the engine under such a turn takes the replica out of
/// `Resident` and leaves the turn unresident - the invariant
/// `RunningTurnNotResident`. The turn's own end (`RequestEnded` or `Leave`)
/// runs the pass, and the next idle round sleeps the model then. The read is
/// A4's one gate, [`may_end_model`], over the model's replicas - the same gate
/// the swap gate, `/v1/unload` and the hold drain ask (the drain's is
/// `holds::drain::ending`); `core` is reachable from `sleep`, so no inline copy
/// is needed (`tools/router-layers.toml`).
fn idle_blocked(core: &Core, model: ModelId) -> bool {
    if core.stopping
        || core.swap.is_some()
        || core.unloading.is_some()
        || core.sleep.op.is_some()
        || core.sleep.external_sleep.is_some()
        || !core.holds.is_empty()
    {
        return true;
    }
    if core.models.get(&model).is_none_or(|entry| entry.external_sleep) {
        return true;
    }
    if core.running_by.get(&model).copied().unwrap_or_default() > 0 {
        return true;
    }
    if !may_end_model(core, model) {
        return true;
    }
    core.queue.iter().any(|turn| {
        core.turns
            .get(turn)
            .is_some_and(|entry| entry.model == model && matches!(entry.state, TurnState::Queued { .. }))
    })
}

/// The model's replicas and their states, or `None` where it has none.
fn replica_states(core: &Core, model: ModelId) -> Option<Vec<(ReplicaId, ReplicaState)>> {
    let entry = core.models.get(&model)?;
    let mut out = Vec::with_capacity(entry.replicas.len());
    for replica in &entry.replicas {
        out.push((*replica, core.replicas.get(replica)?.state.clone()));
    }
    (!out.is_empty()).then_some(out)
}

/// Start one op on one replica: the state moves to the one that carries it
/// (M9: one live op per replica, matching its state), the op joins the core's
/// table with its deadline (M6), and the core arms the earlier of its
/// deadline and what it had. The op's id travels with the effect so the
/// external control (rule E1) can claim the transition it owns.
pub(crate) fn start_op(core: &mut Core, replica: ReplicaId, kind: OpKind, now: Instant) -> (OpId, Effect) {
    let op = core.next_op();
    let state = core.replicas.get(&replica).map(|entry| entry.state.clone());
    let (placement, generation, pid) = match &state {
        Some(ReplicaState::Resident {
            placement,
            generation,
            pid,
            ..
        }) => (*placement, *generation, *pid),
        Some(ReplicaState::Asleep {
            placement, generation, ..
        }) => (*placement, *generation, None),
        _ => {
            return (
                op,
                Effect::Log {
                    line: format!("replica {replica:?} cannot carry a {kind:?}"),
                },
            )
        }
    };
    let new_state = match kind {
        OpKind::Sleep => Some(ReplicaState::Sleeping {
            op,
            placement,
            generation,
        }),
        OpKind::WakeFromSleep => Some(ReplicaState::Waking {
            op,
            placement,
            generation,
        }),
        OpKind::Unload => Some(ReplicaState::Unloading {
            op,
            placement,
            generation,
            pid,
        }),
        OpKind::Load | OpKind::Park | OpKind::Evict => None,
    };
    let Some(new_state) = new_state else {
        return (
            op,
            Effect::Log {
                line: format!("idle sleep asked a {kind:?} op: not this module's"),
            },
        );
    };
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = new_state;
    }
    let deadline = now + OP_DEADLINE;
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind,
            deadline,
        },
    );
    arm(core, deadline, now);
    (
        op,
        Effect::StartOp {
            op,
            replica,
            kind,
            credit_mib: 0,
        },
    )
}

/// Arm the core's next deadline at `at` or earlier (M9: a deadline that has
/// already passed will never come, so a passed one is replaced).
fn arm(core: &mut Core, at: Instant, now: Instant) {
    core.next_deadline = Some(match core.next_deadline {
        Some(current) if current > now => current.min(at),
        _ => at,
    });
}

/// End an engine that was **alive** and refused the wake that found it (the
/// review's A-M3, the refusal half): the `Unload` joins the core's table through
/// the one door for an unload ([`crate::schedule::fail::open_unload`]) and the
/// `StartOp` goes out with it, so the pass that follows this event ends the
/// engine and the one after that starts it again with weights.
///
/// Python: `Service._wake` catching a failed start, printing "waking the model
/// failed ({e}); loading it again" and **returning**
/// (`serve/service.py` L801-803), and `_ensure_loaded` then finding the engine
/// not loaded and starting it with weights (L462-466).
///
/// The helper lives here and not in the fold that calls it (`sleep::fold`)
/// because the fold has no `schedule::fail` edge and this module does (the idle
/// unload, rule F10, opens through the same door above). The caller puts the
/// replica back to `Asleep` first: `open_unload`'s gate is `opening_state`, and
/// an engine asleep is one an ending runs on without a wake (S1 step 5), so the
/// state that carries the op is the same one a resident's is.
///
/// `true` when the ending opened; `false` where the state could not carry one,
/// which is the caller's "nothing to end" and leaves the engine as it is.
pub(super) fn end_refused_engine(core: &mut Core, replica: ReplicaId, now: Instant, effects: &mut Vec<Effect>) -> bool {
    crate::schedule::fail::open_unload(core, replica, now, effects).is_some()
}
