//! A seeded property fuzz of the router `Core` (`docs/plan.md` §6, tasks 14a-14b).
//!
//! The Python's `CC:fz` (`serve/tests/test_router_fuzz.py`, the `RouterFuzz`
//! class: `test_fuzz` and `test_sticky_choice`, the parity table's two deferred
//! fuzz rows) runs one seed as a
//! burst of threads over one live router and reads its oracles off the wall
//! clock. The Rust shape is the same property over the same books, with no
//! threads and no wall clock: the Core is driven through [`Driver`]
//! (`crate::driver`), which runs the invariant checker after every event, and
//! time is the driver's clock jump (`docs/design-rules-cards-ram.md` §6 "Rust
//! shape: port the fuzz as a property test over events"). What the Python's
//! threads were the test for - interleavings, and the answers a holder is owed
//! - is what a seeded action list over one thread is for here.
//!
//! ## The generator
//!
//! One seed is a machine and a list of actions, both drawn from the
//! `SplitMix64` below (no new dependency, and the seed is the whole input). A
//! machine is 1-4 cards and 1-4 models - an unplaced one pinned to a card, one
//! whose cards are unknown (S6: it conflicts with everything), a placed one over
//! 1-3 placements, or a pool of two replicas - under `co_resident` on/off and
//! the model cache on/off, with the idle checks sometimes armed.
//!
//! The actions are the Core's own vocabulary: `Join`/`Leave`/`Unsubmitted` for a
//! random model, `Preload`, `/v1/load` and `/unload`, `Reserve`/`Release` with
//! holders and pids (including a release naming another holder's card),
//! `HolderExited` and `PidLiveness` for a holder, an `Hw` reading with random
//! free VRAM and outside processes, an `OpDone` for the ops the Core started
//! (ok, an error, busy, or never: left to its deadline), `ProcessExited` for a
//! live engine, `SleepControl`, a `VramReserve` figure, clock jumps (to the
//! next deadline, or a small step), and a worker error (F5: `Event::WorkerError`
//! the actor sends when an effect task dies without reporting its op, with the
//! queue's head model - the core is driven through it like every other event,
//! task A5). Around them the harness plays the actor: it
//! reports a `Spawned`
//! for a load it is asked to start, answers an `Effect::ReadRam` with a fresh
//! reading, and reads the liveness of every pid a reserve named (R2.2 step 6).
//!
//! ## The oracles
//!
//! After every action, and again at the end:
//!
//! - (b) clean state: [`Driver::assert_invariants`] - which the Core also runs
//!   inside every `handle` - plus the public view: `reserved_by` only for a live
//!   hold, and no card both reserved and listing a non-hold resident.
//! - (a) liveness: once the generator stops adding work, every op is answered
//!   well, every granted request is ended by its engine, and the clock walks the
//!   Core's own deadlines until the queue drains. Every `Join` of the run must
//!   have been answered (granted and then released, or failed), a reserve's POST
//!   must answer within its window, no hold may stand for a holder that released
//!   its cards or whose pid exited, and a final `Join` to each model must be
//!   served.
//! - (d) the reservation the holder is owed: the harness keeps its own book of
//!   what every `ok`/`pending` answer promised, and the card view must agree
//!   with it after every settle - a card freed while its holder's pid runs is a
//!   finding (a `card_errors` entry excuses it: a hold that failed on the card
//!   freed it honestly) and a card still reserved after that pid exited is one.
//! - (e) answer consistency: an `ok` answer shows its holder on every card it
//!   asked for, and a release naming another holder's card frees nothing.
//! - (f) sticky choice (R1.9): a pick never stands on a card a live hold holds.
//! - (g) the worker-error guard (F5): once a seed has drawn a worker error, no
//!   turn is answered with a second `Failed` - the guard's batch fail owns each
//!   turn it ends exactly once.
//!
//! ## Replaying a seed
//!
//! A failing seed prints its machine, its last 50 actions and the findings, so
//! `FLOWTILLA_FUZZ_SEED=<n> cargo nextest run -p flowtilla-router --test fuzz`
//! replays exactly it. `FLOWTILLA_FUZZ_SEEDS=<n>` raises the seed count: 300 by
//! default, 10 000 for the slow tier. `FLOWTILLA_FUZZ_MAX_STEPS=<n>` runs the
//! first `n` actions of the replay and `FLOWTILLA_FUZZ_DROP=<i,j,..>` drops
//! actions by index, the two hooks a shortest-trace shrink of a failing seed
//! runs on.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_hw::hardware::{CardReading, GpuProcess, PidIdentity, Snapshot};
use flowtilla_router::core::state::{Config, Core, Placement};
use flowtilla_router::core::transitions::replica_pid;
use flowtilla_router::core::types::{
    Card, CardRow, Effect, Event, Generation, HoldState, Join, Load, ModelId, OpId, OpKind, OpResult, Outcome, Preload,
    Release, ReplicaId, ReplicaState, Reply, Reserve, ReserveAnswer, SleepControl, SwapPhase, TurnId, TurnStart,
    TurnState, Unload, Views,
};
use flowtilla_router::driver::Driver;

mod common;

use common::cold_replica;

/// How many seeds the default run takes.
const DEFAULT_SEEDS: u64 = 300;

/// One clock step of the harness's settle: `HOLD_BEAT_S`, the worker's own beat,
/// so a settle loop walks the queue at the rate the actor wakes at.
const TICK: Duration = Duration::from_millis(50);

/// How many beats one action may take to settle between the actions.
const BURST_TICKS: usize = 3;

/// How long a reserve's POST may take, in beats: `CC:fz`'s `CARDS_S` of 2 s at
/// the 50 ms beat, well past the Core's own `HOLD_ANSWER_S`.
const RESERVE_TICKS: usize = 40;

/// How long the drain phase may take, in beats: 25 s at the 50 ms beat, past
/// `CC:fz`'s 10 s chat bound and past every wait the Core arms
/// (`PARK_BUSY_WAIT_S` 3 s, `MIN_FREE_VRAM_WAIT_S` 15 s).
const DRAIN_TICKS: usize = 500;

/// How long one final request may take, in beats.
const FINAL_TICKS: usize = 80;

/// The MiB a clean reading reports for RAM and for a card's free VRAM.
const CLEAN_RAM_MIB: u64 = 96 * 1024;
const CLEAN_FREE_MIB: u64 = 40 * 1024;

/// The MiB of a card's total, which no rule of this file reads.
const TOTAL_MIB: u64 = 80 * 1024;

/// The holder names and the process each reserves from (the Python's
/// `HOLDERS`/`PIDS`: two jobs sharing one name must share a pid, so each name
/// here has a pid of its own).
const HOLDERS: [(&str, u32); 4] = [("h1", 101), ("h2", 102), ("bench", 111), ("job", 222)];

/// The first pid the harness hands a spawned engine.
const FIRST_ENGINE_PID: u32 = 5000;

/// The pid of a process the router did not start.
const OUTSIDE_PID: u32 = 999_999;

/// How many join slots the actions can address.
const SLOTS: usize = 8;

/// The fixed message the worker-error action reports (the `failed_loads.rs`
/// guard tests use).
const WORKER_ERROR_MESSAGE: &str = "the pass fell over";

/// How often the harness reports a granted request's start (TG1b-2,
/// `Event::TurnStarted`): sometimes, never always, so the core's ignore paths -
/// a turn that ended first, a second report for one turn - are drawn too.
const START_REPORT_PERCENT: u64 = 35;

/// How often a start is reported for a turn that already ended, on top of
/// [`START_REPORT_PERCENT`]: a granted turn's guard only ever sends
/// `request_ended`, so a late start is an edge the core must ignore.
const STALE_START_PERCENT: u64 = 20;

/// How often the harness reports a `/slots` read seeing an engine row (TG1b-2
/// run (ii), `Event::SlotSeen`): sometimes, never always, for a turn the fuzz
/// knows - a running one or one that already ended - so the core's ignore path is
/// drawn too, the way [`START_REPORT_PERCENT`] draws a late start.
const SLOT_SEEN_PERCENT: u64 = 30;

/// How many worker-error actions the run drew, for the summary line that proves
/// the action is actually drawn.
static WORKER_ERROR_DRAWS: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------- the rng ----

/// `SplitMix64`: the whole fuzz input is one `u64`, so a seed replays exactly.
#[derive(Debug, Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(
            seed.wrapping_add(0x9E37_79B9_7F4A_7C15)
                .wrapping_mul(0xD6E8_FEB8_6659_FD93),
        )
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }

    /// A value in `lo..=hi`.
    fn between(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi.saturating_sub(lo) + 1)
    }

    /// An index into `len` items, or 0 for none.
    fn index(&mut self, len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        usize::try_from(self.below(u64::try_from(len).unwrap_or(u64::MAX))).unwrap_or(0)
    }
}

// ------------------------------------------------------------------ the machine ----

/// One model of the machine: its id, the replicas it was registered with and the
/// cards it names (`None` for a model whose cards are unknown, S6).
#[derive(Debug, Clone)]
struct Model {
    name: String,
    id: ModelId,
    replicas: Vec<ReplicaId>,
    cards: Option<BTreeSet<Card>>,
}

/// The machine one seed runs on.
#[derive(Debug)]
struct Machine {
    cards: Vec<Card>,
    models: Vec<Model>,
}

impl Machine {
    fn name_of(&self, model: ModelId) -> String {
        self.models
            .iter()
            .find(|one| one.id == model)
            .map_or_else(|| "?".to_string(), |one| one.name.clone())
    }

    // A one-line machine summary: cards by `to_string` closures, appended with
    // `format!` into one `String`.
    #[allow(clippy::redundant_closure_for_method_calls, clippy::format_push_string)]
    fn describe(&self) -> String {
        let mut out = String::new();
        for one in &self.models {
            let cards = one.cards.as_ref().map_or_else(
                || "?".to_string(),
                |set| set.iter().map(|card| card.to_string()).collect::<Vec<_>>().join("+"),
            );
            out.push_str(&format!("{}[{}x:{}] ", one.name, one.replicas.len(), cards));
        }
        out
    }
}

/// The machine and its driver: `co-resident` and the model cache on or off, the
/// idle checks sometimes armed, and 1-4 models over 1-4 cards.
// The harness's own `expect`s on fixed, unfailable ranges (1..=4 cards/models, a
// model it just registered).
#[allow(clippy::expect_used)]
fn build(rng: &mut Rng, drawn: &mut BTreeSet<&'static str>) -> (Driver, Machine) {
    let card_count = usize::try_from(rng.between(1, 4)).expect("1..=4 cards");
    let cards: Vec<Card> = (0..u32::try_from(card_count).expect("a small card count")).collect();
    let cache_on = rng.chance(45);
    let idle_sleep = rng.chance(30);
    let config = Config {
        co_resident: rng.chance(50),
        cache_mib: if cache_on { 40 * 1024 } else { 0 },
        idle_sleep: if idle_sleep { Some(Duration::from_secs(3)) } else { None },
        idle_unload: if !idle_sleep && rng.chance(20) {
            Some(Duration::from_secs(4))
        } else {
            None
        },
        ..Config::default()
    };
    let mut driver = Driver::new(config);
    let count = usize::try_from(rng.between(1, 4)).expect("1..=4 models");
    let mut models = Vec::new();
    for i in 0..count {
        let name = format!("m{i}");
        let id = driver.core().next_model();
        // The registration is the actor's event, so the invariant checker runs
        // over the model as it joins the books (`registry::on_registered`).
        let registered = Event::Registered {
            model: id,
            name: name.clone(),
        };
        drawn.insert(event_kind(&registered));
        driver.step(registered);
        let placed = rng.chance(45);
        let pool = false;
        let unknown = false;
        let mut placements = Vec::new();
        if placed {
            for _ in 0..rng.between(1, 3) {
                let placement = driver.core().next_placement();
                let standing: BTreeSet<Card> = cards.iter().copied().collect();
                driver.core_mut().placements.insert(
                    placement,
                    Placement {
                        group: 0,
                        cards: Some(standing),
                        gpu_mode: None,
                    },
                );
                placements.push(placement);
            }
        }
        // A placed model is judged on its placements (S6), a pool replica on its
        // own card, and an unplaced one on the cards it names.
        let named = if unknown {
            None
        } else if placed {
            let mut union = BTreeSet::new();
            for placement in &placements {
                if let Some(cards) = driver
                    .core()
                    .placements
                    .get(placement)
                    .and_then(|one| one.cards.as_ref())
                {
                    union.extend(cards.iter().copied());
                }
            }
            (!union.is_empty()).then_some(union)
        } else if pool {
            Some(BTreeSet::from([cards[0]]))
        } else {
            Some(cards.iter().copied().collect())
        };
        let mut replicas = Vec::new();
        for at in 0..if pool { 2 } else { 1 } {
            let own = if unknown {
                None
            } else if pool {
                Some(BTreeSet::from([cards[at % cards.len()]]))
            } else {
                named.clone()
            };
            replicas.push(cold_replica(driver.core_mut(), id, own));
        }
        {
            let entry = driver.core_mut().models.get_mut(&id).expect("the model registered");
            entry.replicas.clone_from(&replicas);
            entry.placements.clone_from(&placements);
            entry.pool = pool;
        }
        models.push(Model {
            name,
            id,
            replicas,
            cards: named,
        });
    }
    (driver, Machine { cards, models })
}

// ------------------------------------------------------------------ the actions ----

/// How the harness answers the ops the Core started for one action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ans {
    /// The engine did it.
    Ok,
    /// The engine failed it (the Python's injected load fault).
    Err,
}

/// One action of a seed.
#[derive(Debug, Clone)]
enum Act {
    /// A request takes a turn (`bool`: it asks for a generation of its own).
    Join(usize, bool),
    /// A client goes away, waiting or granted (T11).
    Leave(usize),
    /// A turn the handler never submitted (task 5a, `docs/plan.md` §6).
    Unsubmitted(usize),
    /// The engine released a granted request (T11's `RequestEnded`).
    Ended(usize),
    /// A preload (F8).
    Preload(usize),
    /// A `/v1/load` (F9).
    Load(usize),
    /// An `/unload` (F10).
    Unload(usize),
    /// A `POST /v1/cards` reserve: card indexes and holder (R2.2).
    Reserve(Vec<usize>, usize),
    /// A `POST /v1/cards` release: card indexes and the named holder, where a
    /// `None` is the operator's release of anything (R2.6).
    Release(Vec<usize>, Option<usize>),
    /// A `POST /v1/vram`: the MiB every engine keeps free (task A10).
    VramReserve(u64),
    /// A holder's process was observed gone (R2.7).
    HolderExit(usize),
    /// A holder's pid liveness reading (R2.2 step 6).
    Probe(usize, bool),
    /// A reading of the machine (R1.3).
    Hw,
    /// The ops the Core started are answered this way.
    Answer,
    /// The clock steps to the Core's next deadline.
    TickNext,
    /// The clock jumps a small amount.
    Step(u64),
    /// The worker pass died (F5): `Event::WorkerError` with the queue's head
    /// model, if any (task A5: the guard is an event, not a side door).
    WorkerError,
    /// An engine was observed gone (design.md §4.1): `Event::ProcessExited` for
    /// a live engine pid and the generation its replica carries (task A5: the
    /// fuzz draws every `Event` variant). A no-op where no engine is live.
    EngineExit,
    /// Something asked for a process to be ended (design §4.1): `Event::
    /// KillRequested`. The Core answers with the one `Effect::Kill` and changes
    /// no book, and the harness's `observe` lets a Kill pass (task A5).
    KillRequested,
    /// The RAM needs ledger could not be written (R4.4): `Event::PersistFailed`,
    /// which the Core only logs (task A5).
    PersistFailed,
    /// An `/wake` (E1): `Event::SleepControl` with `wake: true`. Waking is the
    /// safe direction to draw - a sleep would set `external_sleep` and refuse
    /// every join until the finish wakes it again (task A5).
    SleepControl,
}

/// An action with the op-answer policy that follows it.
#[derive(Debug, Clone)]
struct Step {
    act: Act,
    ans: Ans,
}

impl Step {
    fn describe(&self, machine: &Machine) -> String {
        let head = self.act_tag();
        match &self.act {
            Act::Join(index, own) => format!(
                "{head} join {}{}",
                machine.models.get(*index).map_or("?", |one| one.name.as_str()),
                if *own { " (own generation)" } else { "" }
            ),
            Act::Leave(slot) => format!("{head} leave turn slot {slot}"),
            Act::Unsubmitted(slot) => format!("{head} unsubmitted turn slot {slot}"),
            Act::Ended(slot) => format!("{head} the engine released turn slot {slot}"),
            Act::Preload(index) => format!("{head} preload {}", name_at(machine, *index)),
            Act::Load(index) => format!("{head} /v1/load {}", name_at(machine, *index)),
            Act::Unload(index) => format!("{head} /unload {}", name_at(machine, *index)),
            Act::Reserve(list, holder) => format!("{head} reserve [{}] holder {}", listed(list), holder_name(*holder)),
            Act::Release(list, Some(holder)) => {
                format!("{head} release [{}] holder {}", listed(list), holder_name(*holder))
            }
            Act::Release(list, None) => format!("{head} release [{}] (operator)", listed(list)),
            Act::VramReserve(mib) => format!("{head} every engine keeps {mib} MiB free"),
            Act::HolderExit(holder) => format!(
                "{head} holder {}'s pid {} exits",
                holder_name(*holder),
                holder_pid(*holder)
            ),
            Act::Probe(holder, alive) => format!(
                "{head} pid {} of holder {} is {}",
                holder_pid(*holder),
                holder_name(*holder),
                if *alive { "alive" } else { "gone" }
            ),
            Act::Hw => format!("{head} a reading of the machine"),
            Act::Answer => format!("{head} answer the open ops {:?}", self.ans),
            Act::TickNext => format!("{head} the clock to the next deadline"),
            Act::Step(ms) => format!("{head} the clock {ms} ms"),
            Act::WorkerError => format!("{head} the worker pass dies: {WORKER_ERROR_MESSAGE}"),
            Act::EngineExit => format!("{head} an engine's process exits"),
            Act::KillRequested => format!("{head} a live engine is asked to end"),
            Act::PersistFailed => format!("{head} the needs ledger fails to write"),
            Act::SleepControl => format!("{head} /wake"),
        }
    }

    fn act_tag(&self) -> &'static str {
        match self.act {
            Act::Join(..) => "join",
            Act::Leave(_) => "leave",
            Act::Unsubmitted(_) => "unsubmitted",
            Act::Ended(_) => "ended",
            Act::Preload(_) => "preload",
            Act::Load(_) => "load",
            Act::Unload(_) => "unload",
            Act::Reserve(..) => "reserve",
            Act::Release(..) => "release",
            Act::VramReserve(_) => "vram",
            Act::HolderExit(_) => "holder-exit",
            Act::Probe(..) => "probe",
            Act::Hw => "hw",
            Act::Answer => "answer",
            Act::TickNext => "tick",
            Act::Step(_) => "step",
            Act::WorkerError => "worker-error",
            Act::EngineExit => "engine-exit",
            Act::KillRequested => "kill-requested",
            Act::PersistFailed => "persist-failed",
            Act::SleepControl => "sleep-control",
        }
    }
}

fn name_at(machine: &Machine, index: usize) -> String {
    machine
        .models
        .get(index)
        .map_or_else(|| "?".to_string(), |one| one.name.clone())
}

// Each index is shown by `to_string`, kept as a closure rather than a trait fn
// path so the mapping reads with the surrounding formatting.
#[allow(clippy::redundant_closure_for_method_calls)]
fn listed(list: &[usize]) -> String {
    list.iter().map(|index| index.to_string()).collect::<Vec<_>>().join(",")
}

fn holder_name(index: usize) -> String {
    HOLDERS.get(index).map_or("?", |(name, _)| *name).to_string()
}

fn holder_pid(index: usize) -> u32 {
    HOLDERS.get(index).map_or(0, |(_, pid)| *pid)
}

/// The identity of a holder's process: the pid and the start time it was born
/// with, so a report names the process and not a reused pid (R2.2 step 3, M2).
fn identity(pid: u32) -> PidIdentity {
    PidIdentity {
        pid,
        start_time_ticks: u64::from(pid),
    }
}

/// The seed's action list: two joins and a reserve first so every seed walks the
/// grant and the booking, the rest drawn by weight, each with the op-answer
/// policy that follows it.
// The generator's own fixed ranges (`expect` on 1..=4, a `u64`/`usize` cast of a
// machine-sized count, and the `Hw` roll repeated across weight bands).
#[allow(clippy::expect_used, clippy::cast_possible_truncation, clippy::match_same_arms)]
fn draw(rng: &mut Rng, machine: &Machine) -> Vec<Step> {
    // How often an engine fails a start or an ending: the Python arms its
    // `runtime_fault` for some seeds only, and never for the drain phase.
    let err_rate = match rng.below(3) {
        0 => 0,
        1 => 10,
        _ => 25,
    };
    let model_count = u64::try_from(machine.models.len()).expect("a small model count");
    let count = usize::try_from(rng.between(12, 22)).expect("a small action count");
    let mut steps = Vec::new();
    push(&mut steps, rng, err_rate, Act::Join(0, false));
    let second_model = rng.index(machine.models.len());
    push(&mut steps, rng, err_rate, Act::Join(second_model, true));
    let first_card = rng.index(machine.cards.len());
    push(&mut steps, rng, err_rate, Act::Reserve(vec![first_card], 0));
    for _ in 0..count {
        let roll = rng.below(100);
        let slot = rng.index(SLOTS);
        let model = rng.index(model_count as usize);
        let holder = rng.index(HOLDERS.len());
        let cards = random_cards(rng, machine);
        let named = if rng.chance(55) { Some(holder) } else { None };
        // The worker error and the three task-A5 draws each take their points
        // from the join band: every roll from 22 on draws what it drew before,
        // so the seeds that never roll 14-21 keep the action list they had.
        let act = match roll {
            0..=13 => Act::Join(model, rng.chance(30)),
            14 => Act::EngineExit,
            15 => Act::KillRequested,
            16 => Act::PersistFailed,
            17 => Act::SleepControl,
            18..=21 => Act::WorkerError,
            22..=28 => Act::Leave(slot),
            29..=32 => Act::Unsubmitted(slot),
            33..=38 => Act::Ended(slot),
            39..=45 => Act::Reserve(cards, holder),
            46..=51 => Act::Release(cards, named),
            52..=55 => Act::HolderExit(holder),
            56..=60 => Act::Probe(holder, rng.chance(55)),
            61..=66 => Act::Hw,
            67..=74 => Act::Answer,
            75..=78 => Act::Hw,
            79..=82 => Act::Preload(model),
            83..=85 => Act::Load(model),
            86..=89 => Act::Unload(model),
            90..=92 => Act::Hw,
            93..=96 => Act::TickNext,
            97 => Act::VramReserve(rng.between(0, 8 * 1024)),
            _ => Act::Step(rng.between(1, 400)),
        };
        if matches!(act, Act::WorkerError) {
            WORKER_ERROR_DRAWS.fetch_add(1, Ordering::Relaxed);
        }
        push(&mut steps, rng, err_rate, act);
    }
    steps
}

/// One drawn action, with the answer policy its engine gets.
fn push(steps: &mut Vec<Step>, rng: &mut Rng, err_rate: u64, act: Act) {
    let ans = if rng.chance(err_rate) { Ans::Err } else { Ans::Ok };
    steps.push(Step { act, ans });
}

/// One to all of the machine's card indexes.
fn random_cards(rng: &mut Rng, machine: &Machine) -> Vec<usize> {
    let want = rng.between(1, u64::try_from(machine.cards.len().max(1)).unwrap_or(1));
    let mut list = Vec::new();
    for _ in 0..want {
        list.push(rng.index(machine.cards.len()));
    }
    list
}

// ---------------------------------------------------------- the reference book ----

/// The harness's own book of what the reservations promised (the Python's
/// `ResModel`): a card an `ok`/`pending` answer booked for holder H with pid P is
/// H's until H releases it, its pid exits, or a hold fails on the card
/// (`card_errors`, which excuses a card that went while the pid ran).
///
/// The pid a card stands on is the pid of the HOLD it sits in, not of the reserve
/// that last named it: a reserve that carries a pid sets it on every hold it
/// covers (R2.2 step 10, the Python's `for hold in covering: hold.pid = pid`, and
/// its repeat arm at `serve/router.py` 1022-1026), so the cards it shares a hold
/// with - which it did not name - take the pid too, and the reaping of that pid
/// (R2.7, `_reap_holds` `serve/router.py` 1158-1169: a hold is reaped whole, and
/// "a hold reserved without a pid lasts until it is released" only until a
/// covering reserve gives it one) then takes the whole hold, co-held cards
/// included. `group` mirrors the core's holds so the reference propagates a pid
/// the way the core does and drops the same cards on the same event.
#[derive(Debug, Default)]
struct Reference {
    expected: BTreeMap<Card, (String, Option<u32>)>,
    /// The cards of a reserve whose answer has not come yet: the book cannot be
    /// compared with the core while one stands.
    unknown: BTreeSet<Card>,
    /// The hold each held card stands in (its group id): cards share a group while
    /// they stand in one hold, so a covering reserve's pid reaches all of them.
    group: BTreeMap<Card, u64>,
    /// The next group id to hand a fresh hold.
    next_group: u64,
}

impl Reference {
    /// A holder's pid exited: the holds carrying it go, co-held cards included
    /// (R2.7), so every card of this holder standing on `pid` leaves the book. A
    /// card that never took a pid lasts until it is released (R2.7: "a hold
    /// reserved without a pid lasts until it is released").
    fn drop_dead_pid(&mut self, holder: &str, pid: u32) {
        let gone: Vec<Card> = self
            .expected
            .iter()
            .filter(|(_, (name, at))| name == holder && *at == Some(pid))
            .map(|(card, _)| *card)
            .collect();
        for card in gone {
            self.expected.remove(&card);
            self.group.remove(&card);
        }
    }

    /// The pid a reserve names goes on every card of the holds it covers (R2.2
    /// step 10: "if pid given, every covering hold takes it"), the co-held cards
    /// it never named included: the pid belongs to the hold and so to all of its
    /// cards, and a reap of it takes them with the rest (R2.7).
    fn stamp_covered(&mut self, covered: &BTreeSet<u64>, pid: u32) {
        let co_held: Vec<Card> = self
            .group
            .iter()
            .filter(|(_, group)| covered.contains(*group))
            .map(|(card, _)| *card)
            .collect();
        for card in co_held {
            if let Some((_, at)) = self.expected.get_mut(&card) {
                *at = Some(pid);
            }
        }
    }
}

/// What a reserve asked for, kept until its answer arrives so the answer can be
/// matched with the booking it belongs to.
#[derive(Debug, Clone)]
struct Booking {
    cards: Vec<Card>,
    holder: String,
    pid: Option<u32>,
}

/// A reserve's answer against the booking it answers (the Python's
/// `ResModel.reserve`).
fn reference_reserve(
    reference: &mut Reference,
    booking: &Booking,
    answer: &ReserveAnswer,
    view: &BTreeMap<Card, String>,
) {
    for card in &booking.cards {
        reference.unknown.remove(card);
    }
    match answer {
        ReserveAnswer::Ok | ReserveAnswer::Pending => {
            // The cards this holder already stands for sit in their holds; a card
            // of another holder never answers ok/pending (a refusal books nothing),
            // so a held requested card is this holder's. The reserve's fresh cards
            // join one brand-new hold (the core books a reserve's whole fresh set
            // as a single `CardHold`, R2.2 step 10).
            let mut touched: BTreeSet<u64> = BTreeSet::new();
            let mut fresh: Vec<Card> = Vec::new();
            for card in &booking.cards {
                match reference.group.get(card).copied() {
                    Some(group) => {
                        touched.insert(group);
                    }
                    None => fresh.push(*card),
                }
            }
            let new_group = if fresh.is_empty() {
                None
            } else {
                let group = reference.next_group;
                reference.next_group = reference.next_group.wrapping_add(1);
                for card in &fresh {
                    reference.group.insert(*card, group);
                    // A fresh card's hold carries the reserve's pid; a reserve with
                    // no pid books a hold with none (R2.7: it lasts until released).
                    reference.expected.insert(*card, (booking.holder.clone(), booking.pid));
                }
                Some(group)
            };
            // The reserve covers the holds its requested cards stand in plus the
            // one it just booked, and its pid goes on all of them (R2.2 step 10):
            // that reaches the co-held cards the booking never named, which the
            // core then drops with the rest when the pid is reaped (R2.7).
            if let Some(pid) = booking.pid {
                let covered: BTreeSet<u64> = touched.union(&new_group.into_iter().collect()).copied().collect();
                reference.stamp_covered(&covered, pid);
            }
        }
        ReserveAnswer::Failed(_) | ReserveAnswer::Released(_) => {
            // A booking that booked and then answered 409 took its own hold back
            // (R2.5: `_hold_to(booked, "released")`) and nothing else: the pid its
            // stamp left on the holds it covered stands, because only a refusal
            // takes a stamp back (`unstamp`, `holds/booking.rs`; the Python's
            // `serve/router.py` 1030-1034 releases the booked hold alone). So the
            // co-held cards ride that pid here too, and only the cards that no
            // longer stand for the holder leave the book.
            if let Some(pid) = booking.pid {
                let covered: BTreeSet<u64> = booking
                    .cards
                    .iter()
                    .filter_map(|card| reference.group.get(card).copied())
                    .collect();
                reference.stamp_covered(&covered, pid);
            }
            for card in &booking.cards {
                let stands_for_holder = view.get(card).is_some_and(|shown| *shown == booking.holder);
                let mine = reference
                    .expected
                    .get(card)
                    .is_some_and(|(holder, _)| *holder == booking.holder);
                if mine && !stands_for_holder {
                    reference.expected.remove(card);
                    reference.group.remove(card);
                }
            }
        }
        // A refusal books and frees nothing (R2.2: all or nothing).
        ReserveAnswer::Held(_)
        | ReserveAnswer::HeldPid(_)
        | ReserveAnswer::Stuck(_)
        | ReserveAnswer::Invalid { .. }
        | ReserveAnswer::ModelBusy { .. } => {}
    }
}

// ----------------------------------------------------------------------- the run ----

thread_local! {
    /// The action log of the seed whose `run_seed` is unwinding, for the panic
    /// report below (the `Run` itself cannot be reached after the panic).
    static PANIC_LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static LAST_DEBUG: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// One seed's run: the driver, the harness's books and its findings.
struct Run {
    driver: Driver,
    machine: Machine,
    rng: Rng,
    /// Every action line, for the replay report.
    log: RefCell<Vec<String>>,
    /// The last lines the core logged, for the replay report.
    last_lines: RefCell<Vec<String>>,
    /// The turns this run joined, in order (the liveness oracle reads them).
    joins: Vec<TurnId>,
    /// The turns the core answered (`Granted`, `Failed` or `Turn`).
    answered: BTreeSet<TurnId>,
    /// The join slots the actions address.
    slots: Vec<Option<TurnId>>,
    /// The ops the core started and the harness has not answered yet.
    open: Vec<(OpId, OpKind)>,
    /// The replica each open op was started on.
    op_replica: BTreeMap<OpId, ReplicaId>,
    /// The engine process an op's load started, when its spawn was reported.
    op_pid: BTreeMap<OpId, u32>,
    /// The engine processes the harness says are still alive.
    alive_engine_pids: BTreeSet<u32>,
    /// How many answers the fake engine has given each op.
    op_attempts: BTreeMap<OpId, u32>,
    /// The replies of the event being handled, folded after the pump loop.
    replies: Vec<Reply>,
    /// The events the harness owes the core because of what it just read: a
    /// spawn report, an answer to `Effect::ReadRam`.
    due: Vec<Event>,
    /// The reserve whose answer has not come yet, at most one at a time.
    booking: Option<Booking>,
    /// What the card view said before the release now being answered.
    before_release: Option<Vec<(Card, Option<String>)>>,
    /// The holder named by the release now being answered.
    release_holder: Option<String>,
    /// The holder pids the harness says are running.
    alive: BTreeSet<u32>,
    /// The next pid to hand a spawned engine.
    next_pid: u32,
    /// Whether this seed has drawn a worker error: oracle (g) reads
    /// double-`Failed` turns only after the guard has run once.
    worker_error_seen: bool,
    /// How many `Failed` replies each turn has been answered with (oracle g).
    failed_replies: BTreeMap<TurnId, u32>,
    reference: Reference,
    findings: Vec<String>,
    /// Every `Event` kind the core has received in this run (task A5): the
    /// coverage test reads it to show the fuzz draws every variant.
    drawn: RefCell<BTreeSet<&'static str>>,
}

impl Run {
    fn new(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut drawn = BTreeSet::new();
        let (driver, machine) = build(&mut rng, &mut drawn);
        let config = &driver.core().config;
        let shape = format!(
            "co_resident={} cache_mib={} idle_sleep={:?} idle_unload={:?} cards={:?}",
            config.co_resident, config.cache_mib, config.idle_sleep, config.idle_unload, machine.cards,
        );
        let log = RefCell::new(vec![
            format!("seed {seed}: {shape}"),
            format!("seed {seed}: models {}", machine.describe()),
        ]);
        Self {
            driver,
            machine,
            rng,
            log,
            last_lines: RefCell::new(Vec::new()),
            joins: Vec::new(),
            answered: BTreeSet::new(),
            slots: vec![None; SLOTS],
            open: Vec::new(),
            op_replica: BTreeMap::new(),
            op_pid: BTreeMap::new(),
            alive_engine_pids: BTreeSet::new(),
            op_attempts: BTreeMap::new(),
            replies: Vec::new(),
            due: Vec::new(),
            booking: None,
            before_release: None,
            release_holder: None,
            alive: HOLDERS.iter().map(|(_, pid)| *pid).collect(),
            next_pid: FIRST_ENGINE_PID,
            worker_error_seen: false,
            failed_replies: BTreeMap::new(),
            reference: Reference::default(),
            findings: Vec::new(),
            drawn: RefCell::new(drawn),
        }
    }

    fn found(&mut self, oracle: &str, detail: impl Into<String>) {
        let line = format!("{oracle}: {}", detail.into());
        if !self.findings.contains(&line) {
            self.findings.push(line);
        }
    }

    fn check_state(&mut self) {
        let old = self
            .driver
            .core()
            .swap
            .as_ref()
            .filter(|swap| swap.phase == SwapPhase::Loading)
            .and_then(|swap| {
                swap.olds
                    .iter()
                    .copied()
                    .find(|old| self.driver.core().residents.contains(old))
            });
        if let Some(old) = old {
            self.found(
                "SWAP",
                format!("the swap to the loading phase started while its old {old:?} was still resident"),
            );
        }
        for (replica, pid) in self.corpses() {
            self.found(
                "LIVENESS",
                format!(
                    "replica {replica:?} stands Stuck on pid {pid}, which the harness saw exit: \
                     no state an opening reads, so its model can never load again"
                ),
            );
        }
    }

    /// The corpses the router is holding (the review's A-H1): a replica `Stuck`
    /// on a process the harness has already seen exit. `Event::ProcessExited` is
    /// reported once, so a `Stuck` record naming a dead pid is a state nothing
    /// will ever move - the pass finds no state an op opens on, `start_swap`
    /// returns with no head, and the model's queue wedges to its deadline.
    fn corpses(&self) -> Vec<(ReplicaId, u32)> {
        self.driver
            .core()
            .replicas
            .iter()
            .filter(|(_, entry)| matches!(entry.state, ReplicaState::Stuck { .. }))
            .filter_map(|(replica, entry)| {
                replica_pid(&entry.state)
                    .filter(|pid| !self.alive_engine_pids.contains(pid))
                    .map(|pid| (*replica, pid))
            })
            .collect()
    }

    // `line` is the caller's already-formatted action line, handed over whole.
    #[allow(clippy::needless_pass_by_value)]
    fn note(&mut self, line: String) {
        let at = self.log.borrow().len();
        let line = format!("{at:>3}. {line}");
        self.log.borrow_mut().push(line.clone());
        PANIC_LOG.with(|log| {
            let mut log = log.borrow_mut();
            log.push(line);
            if log.len() > 60 {
                log.remove(0);
            }
        });
    }

    fn note_effects(&mut self, effects: &[Effect]) {
        if std::env::var_os("FLOWTILLA_FUZZ_EFFECT_DEBUG").is_none() {
            return;
        }
        if effects.is_empty() {
            self.note("  (fx) nothing".to_string());
            return;
        }
        for effect in effects {
            self.note(format!("  (fx) {effect:?}"));
        }
    }

    /// Marks an event's kind as drawn (task A5: the coverage test reads `drawn`).
    /// Every path that hands an event to the core records here, so the kind is
    /// marked whether the act, the harness's own play or a beat delivered it.
    fn record(&self, event: &Event) {
        self.record_kind(event_kind(event));
    }

    fn record_kind(&self, kind: &'static str) {
        self.drawn.borrow_mut().insert(kind);
    }

    // ---------- one event through the core, with the harness's reports around it ----------

    fn step(&mut self, line: String, event: Event) {
        self.note(line);
        self.pump(event);
    }

    /// One event, then whatever the effects asked the harness to report back.
    fn pump(&mut self, event: Event) {
        self.record(&event);
        self.book_event(&event);
        let effects = self.driver.step(event);
        self.apply_effects(&effects);
    }

    /// What the core's books should know about an event the harness itself
    /// delivers, before the core reads it.
    // Only spawn and exit change the harness's pid book; `Event` has far too many
    // variants to enumerate them all here.
    #[allow(clippy::wildcard_enum_match_arm)]
    fn book_event(&mut self, event: &Event) {
        match event {
            Event::Spawned { replica, pids, .. } => {
                if let Some(pid) = pids.first().copied() {
                    self.alive_engine_pids.insert(pid);
                    let ops: Vec<OpId> = self
                        .op_replica
                        .iter()
                        .filter_map(|(op, target)| (*target == *replica).then_some(*op))
                        .collect();
                    for op in ops {
                        self.op_pid.insert(op, pid);
                    }
                }
            }
            Event::ProcessExited { pid, .. } => {
                self.alive_engine_pids.remove(pid);
            }
            _ => {}
        }
    }

    /// The effects of one event, or of a clock jump, run through the harness.
    fn apply_effects(&mut self, effects: &[Effect]) {
        if std::env::var_os("FLOWTILLA_FUZZ_PANIC_DEBUG").is_some() {
            let debug = self.debug();
            LAST_DEBUG.with(|last| *last.borrow_mut() = Some(debug));
        }
        self.note_effects(effects);
        self.observe(effects);
        self.drain_due();
        self.check_state();
        self.fold_replies();
    }

    /// The harness's own reports a run of effects owed, delivered in order.
    fn drain_due(&mut self) {
        let mut guard = 0;
        while !self.due.is_empty() && guard < 16 {
            guard += 1;
            let owed = self.due.remove(0);
            let described = describe_event(&owed);
            self.note(format!("  (actor) {described}"));
            self.record(&owed);
            self.book_event(&owed);
            let effects = self.driver.step(owed);
            self.observe(&effects);
            self.check_state();
        }
        self.due.clear();
    }

    /// What the effects mean for the harness's books.
    // Only the reply effects record an answered turn; the other `Reply` variants
    // carry nothing this book reads, so the catch-all stays.
    #[allow(clippy::wildcard_enum_match_arm)]
    fn observe(&mut self, effects: &[Effect]) {
        for effect in effects {
            match effect {
                Effect::StartOp { op, replica, kind, .. } => {
                    self.note(format!("  (actor) start op {op:?} on {replica:?} {kind:?}"));
                    if !self.open.iter().any(|(started, _)| started == op) {
                        self.open.push((*op, *kind));
                    }
                    self.op_replica.insert(*op, *replica);
                    // The actor reports the spawn of the engine it started, so
                    // the replica carries a process the rules can read (R1.2).
                    if *kind == OpKind::Load {
                        let generation = self
                            .driver
                            .core()
                            .replicas
                            .get(replica)
                            .and_then(|entry| generation_of(&entry.state))
                            .unwrap_or(Generation(1));
                        let pid = self.next_pid;
                        self.next_pid += 1;
                        self.due.push(Event::Spawned {
                            replica: *replica,
                            generation,
                            pids: vec![pid],
                        });
                    }
                }
                // The room-making loop re-reads the machine after every evict
                // (R4.6 step 4): the actor answers with a fresh reading.
                Effect::ReadRam => {
                    let snapshot = self.snapshot(false);
                    self.due.push(Event::Hw(snapshot));
                }
                Effect::Reply(reply) => {
                    match reply {
                        Reply::Failed { turn, .. } => {
                            // (g) after a worker error, no turn is failed twice.
                            let count = self.failed_replies.entry(*turn).or_default();
                            *count = count.saturating_add(1);
                            let count = *count;
                            if self.worker_error_seen && count > 1 {
                                self.found(
                                    "DOUBLE-FAIL",
                                    format!(
                                        "turn {turn:?} was answered with its {count}th Failed after a worker error"
                                    ),
                                );
                            }
                            self.answered.insert(*turn);
                        }
                        Reply::Granted { turn, .. } => {
                            self.answered.insert(*turn);
                            // TG1b-2: the route stamps a granted request's start
                            // and reports it back, drawn sometimes and never
                            // always (`report_start`).
                            self.report_start(*turn);
                            // TG1b-2 run (ii): a `/slots` read also sees the
                            // engine's own row for the request, drawn the same
                            // way (`report_slot_seen`).
                            self.report_slot_seen();
                        }
                        Reply::Turn { turn } => {
                            self.answered.insert(*turn);
                        }
                        _ => {}
                    }
                    self.replies.push(reply.clone());
                }
                Effect::Log { line } => {
                    let mut lines = self.last_lines.borrow_mut();
                    lines.push(line.clone());
                    if lines.len() > 25 {
                        lines.remove(0);
                    }
                }
                // The probe the core asks for is the harness's own: `book_reserve`
                // already feeds the `PidLiveness` the watcher reads back (R2.2 step 6).
                Effect::ApplyVramReserve { replica, .. } => {
                    // The actor's side task finishes and reports, whatever
                    // the outcome; the core's gate opens on the report.
                    self.due.push(Event::VramApplied { replica: *replica });
                }
                Effect::Kill { .. }
                | Effect::PersistRamNeeds
                | Effect::PidProbe { .. }
                | Effect::RequestAccounted { .. }
                | Effect::TotalsReset { .. }
                | Effect::SwapNote(_) => {}
            }
        }
    }

    /// The route's start report for a granted request (TG1b-2): drawn sometimes
    /// and never always, and sometimes for a turn that already ended - the
    /// ignore path, since a granted turn's guard only ever sends
    /// `request_ended`. The report goes on `due`, so [`Run::drain_due`] hands it
    /// over the way it hands over a spawn report, and the core's invariant check
    /// runs over the live entries it leaves.
    fn report_start(&mut self, turn: TurnId) {
        if !self.rng.chance(START_REPORT_PERCENT) {
            return;
        }
        let start = self.start_of();
        self.due.push(Event::TurnStarted { turn, start });
        if !self.rng.chance(STALE_START_PERCENT) {
            return;
        }
        let Some(spent) = self.spent_turn() else {
            return;
        };
        let start = self.start_of();
        self.due.push(Event::TurnStarted { turn: spent, start });
    }

    /// A `/slots` read's engine row for a turn the fuzz knows (TG1b-2 run (ii),
    /// `Event::SlotSeen`): drawn sometimes and never always, for a turn this run
    /// joined - still running, or one that already ended, which is the core's
    /// ignore path - with a slot below 4, the range the fuzz's own starts carry
    /// as `total`. Like [`Run::report_start`]'s reports it goes on `due`, so
    /// [`Run::drain_due`] hands it over and the core's invariant check runs over
    /// the live entry it writes.
    fn report_slot_seen(&mut self) {
        if !self.rng.chance(SLOT_SEEN_PERCENT) {
            return;
        }
        let known = self.joins.len();
        let at = self.rng.index(known);
        let Some(turn) = self.joins.get(at).copied() else {
            return;
        };
        let slot = u32::try_from(self.rng.below(4)).unwrap_or(0);
        self.due.push(Event::SlotSeen { turn, slot });
    }

    /// One start the route would stamp: `total` 1..=4, a drawn clock read, the
    /// chat path, the fuzz's model name, and a cap on new tokens or none.
    fn start_of(&mut self) -> TurnStart {
        let ticks = u32::try_from(self.rng.below(1_000)).unwrap_or(0);
        let started_unix_s = 1_700_000_000.0 + f64::from(ticks) / 8.0;
        let max_tokens = match self.rng.below(4) {
            0 => None,
            drawn => Some(u32::try_from(drawn * 37).unwrap_or(37)),
        };
        TurnStart {
            started_unix_s,
            path: "/v1/chat/completions",
            model: Arc::from("fuzz"),
            max_tokens,
            total: u32::try_from(self.rng.between(1, 4)).unwrap_or(1),
            figures: std::sync::Arc::default(),
        }
    }

    /// A turn this run joined that is no longer running, for the ignore path:
    /// the core keeps no live entry for one, whatever the report says.
    fn spent_turn(&mut self) -> Option<TurnId> {
        let spent: Vec<TurnId> = self
            .joins
            .iter()
            .copied()
            .filter(|turn| {
                !matches!(
                    self.driver.core().turns.get(turn).map(|entry| &entry.state),
                    Some(TurnState::Running { .. })
                )
            })
            .collect();
        if spent.is_empty() {
            return None;
        }
        spent.get(self.rng.index(spent.len())).copied()
    }

    /// The answers the effects carried, folded into the harness's books.
    // Only the reserve/release replies move the book; the other `Reply` variants
    // carry nothing the harness reads, and naming all of them would be noise.
    #[allow(clippy::wildcard_enum_match_arm)]
    fn fold_replies(&mut self) {
        let replies = std::mem::take(&mut self.replies);
        let reserved: Vec<ReserveAnswer> = replies
            .iter()
            .filter_map(|reply| match reply {
                Reply::Reserved { answer, .. } => Some(answer.clone()),
                _ => None,
            })
            .collect();
        let released: Vec<(Vec<Card>, Option<String>)> = replies
            .iter()
            .filter_map(|reply| match reply {
                Reply::Released { cards, held_by } => Some((cards.clone(), held_by.clone())),
                _ => None,
            })
            .collect();
        if reserved.is_empty() && released.is_empty() {
            return;
        }
        let view = self.view();
        let shown: BTreeMap<Card, String> = view
            .iter()
            .filter_map(|row| row.reserved_by.clone().map(|holder| (row.card, holder)))
            .collect();
        for answer in reserved {
            let Some(booking) = self.booking.take() else { continue };
            let holder = booking.holder.clone();
            let asked = booking.cards.clone();
            reference_reserve(&mut self.reference, &booking, &answer, &shown);
            // (e) an ok answer shows its holder on every card it asked for, in
            // the very view it answers with.
            if answer == ReserveAnswer::Ok {
                for card in &asked {
                    if shown.get(card) != Some(&holder) {
                        self.found(
                            "ANSWER",
                            format!(
                                "a reserve for card {card} by {holder} answered ok, but the card shows {:?}",
                                shown.get(card)
                            ),
                        );
                    }
                }
            }
        }
        for (cards, held_by) in released {
            let before = self.before_release.take().unwrap_or_default();
            if held_by.is_some() {
                // (e) a release naming another holder's card frees nothing.
                for (card, was) in &before {
                    if let Some(holder) = was {
                        if shown.get(card).map(String::as_str) != Some(holder.as_str()) {
                            self.found(
                                "ANSWER",
                                format!(
                                    "a release naming {:?} freed card {card} of holder {holder} (it now shows {:?})",
                                    held_by,
                                    shown.get(card)
                                ),
                            );
                        }
                        if self.release_holder.as_deref() == Some(holder.as_str())
                            && shown.get(card).map(String::as_str) == Some(holder.as_str())
                            && held_by.as_deref() == Some(holder.as_str())
                        {
                            self.found(
                                "ANSWER",
                                format!("a release by {holder} freed card {card} of nobody but {holder}"),
                            );
                        }
                    }
                }
            } else {
                for card in &cards {
                    self.reference.expected.remove(card);
                    self.reference.group.remove(card);
                }
            }
        }
    }

    // ---------- the card view (R2.9): the public face the oracles read ----------

    // A card read always answers with its rows; the `expect` names that promise.
    #[allow(clippy::expect_used)]
    fn view(&mut self) -> Vec<CardRow> {
        let views = Event::Views(Views::Cards);
        self.record(&views);
        let effects = self.driver.step(views);
        let rows = effects
            .iter()
            .find_map(|effect| match effect {
                Effect::Reply(Reply::Cards(rows)) => Some(rows.clone()),
                Effect::Reply(_)
                | Effect::StartOp { .. }
                | Effect::Kill { .. }
                | Effect::PersistRamNeeds
                | Effect::ReadRam
                | Effect::PidProbe { .. }
                | Effect::ApplyVramReserve { .. }
                | Effect::RequestAccounted { .. }
                | Effect::TotalsReset { .. }
                | Effect::Log { .. }
                | Effect::SwapNote(_) => None,
            })
            .expect("the read answers its rows");
        // The read is an oracle's read, not a reply the harness is answering:
        // folding the read's effects would run another reply-checking read and
        // turn one oracle into a cascade of events inside one action.
        self.observe(&effects);
        self.drain_due();
        self.check_state();
        rows
    }

    fn view_map(&mut self) -> BTreeMap<Card, Option<String>> {
        self.view().into_iter().map(|row| (row.card, row.reserved_by)).collect()
    }

    // ---------- the clock ----------

    /// One beat: the core's next deadline when one is armed ahead of now, the
    /// overdue one delivered at once, and a small step when nothing is armed.
    /// The clock never moves backwards.
    fn tick(&mut self) {
        // Every branch below hands the core a `Tick` (an overdue one, the one at
        // the next deadline, or the one `advance` arms), so the kind is recorded
        // here the way `pump` records every other event (task A5).
        self.record(&Event::Tick);
        let effects = match self.driver.core().next_deadline {
            Some(at) if at < self.driver.now() => self.driver.step(Event::Tick),
            Some(_) => self.driver.advance_to_next_deadline(),
            None => self.driver.advance(TICK),
        };
        self.apply_effects(&effects);
    }

    /// A clock jump of `by`, delivering every deadline the core armed on the way.
    fn jump(&mut self, by: Duration) {
        // `advance` arms a `Tick` at the target whatever the way held, so the
        // kind is recorded here too (task A5).
        self.record(&Event::Tick);
        let mut guard = 0;
        while self
            .driver
            .core()
            .next_deadline
            .is_some_and(|at| at < self.driver.now())
            && guard < 8
        {
            guard += 1;
            let effects = self.driver.step(Event::Tick);
            self.apply_effects(&effects);
        }
        let effects = self.driver.advance(by);
        self.apply_effects(&effects);
    }

    /// Step until nothing is in flight, answering every op the core started.
    fn settle(&mut self, ticks: usize, answer: Ans) -> bool {
        for _ in 0..ticks {
            self.answer_ops(answer);
            self.end_running_turns();
            if self.quiet() {
                return true;
            }
            self.tick();
        }
        self.answer_ops(answer);
        self.quiet()
    }

    /// Nothing is in flight: no queued turn, no open op, no swap, no unload, no
    /// sleep transition, no reserve waiting on a hold.
    fn quiet(&self) -> bool {
        let core = self.driver.core();
        core.queue.is_empty()
            && self.open_live().is_empty()
            && core.swap.is_none()
            && core.unloading.is_none()
            && core.sleep.op.is_none()
            && core.pending.is_empty()
    }

    /// The ops the core started and has not answered: the `StartOp` log is the
    /// actor's own order, and an op a swap claimed but never started is not one
    /// the actor is running.
    fn open_live(&self) -> Vec<(OpId, OpKind)> {
        self.open
            .iter()
            .copied()
            .filter(|(op, _)| self.driver.core().ops.contains_key(op))
            .collect()
    }

    /// Answer every open op the way a fake engine of that kind would under `ans`.
    ///
    /// A `Busy` or an injected failure is the first answer to that op only: the
    /// Python's injected load fault and its held start are one-shot, and an engine
    /// that said busy answers later. An op the core still carries after its answer
    /// therefore stays open for the next settle.
    fn answer_ops(&mut self, ans: Ans) {
        let mut attempted = BTreeSet::new();
        let mut guard = 0;
        while guard < 64 {
            guard += 1;
            let Some((op, kind)) = self
                .open
                .iter()
                .copied()
                .find(|(op, _)| !attempted.contains(op) && self.driver.core().ops.contains_key(op))
            else {
                break;
            };
            attempted.insert(op);
            let attempts = self.op_attempts.entry(op).or_default();
            *attempts = attempts.saturating_add(1);
            let engine_died = self
                .op_pid
                .get(&op)
                .is_some_and(|pid| !self.alive_engine_pids.contains(pid));
            let result = answer_of(kind, ans, *attempts == 1, engine_died, &mut self.rng);
            // `complete_op` is the core's `OpDone` (driver.rs), so the kind is
            // recorded here the way `pump` records every other event (task A5).
            self.record_kind("OpDone");
            let effects = self.driver.complete_op(op, result);
            self.apply_effects(&effects);
            if !self.driver.core().ops.contains_key(&op) {
                self.open.retain(|(open, _)| *open != op);
                self.op_replica.remove(&op);
                self.op_pid.remove(&op);
            }
        }
    }

    /// The engine released every request that runs (T11), so a swap that needs
    /// `running == 0` can start.
    fn end_running_turns(&mut self) {
        let running: Vec<(TurnId, ReplicaId, Generation)> = self
            .driver
            .core()
            .turns
            .iter()
            .filter_map(|(turn, entry)| match entry.state {
                TurnState::Running { replica, generation } => Some((*turn, replica, generation)),
                TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
            })
            .collect();
        for (turn, replica, generation) in running {
            let ended = Event::RequestEnded {
                turn,
                replica,
                generation,
                summary: None,
            };
            self.record(&ended);
            let effects = self.driver.step(ended);
            self.observe(&effects);
            self.fold_replies();
        }
    }

    // ---------- the state reads the oracles and the actions need ----------

    fn slot_turn(&self, slot: usize) -> Option<TurnId> {
        self.slots.get(slot).and_then(|slot| *slot)
    }

    fn turn_state(&self, turn: TurnId) -> Option<TurnState> {
        self.driver.core().turns.get(&turn).map(|entry| entry.state.clone())
    }

    fn free_slot(&mut self, turn: TurnId) {
        for slot in &mut self.slots {
            if *slot == Some(turn) {
                *slot = None;
            }
        }
    }

    // ---------- the reading of the machine ----------

    fn snapshot(&mut self, clean: bool) -> Snapshot {
        let taken_at = self.driver.now();
        let cards = self
            .machine
            .cards
            .iter()
            .map(|card| {
                let (free_mib, processes) = if clean {
                    (Some(CLEAN_FREE_MIB), Some(Vec::new()))
                } else {
                    let free = match self.rng.below(10) {
                        0 => None,
                        1 => Some(8 * 1024),
                        2 => Some(90 * 1024),
                        _ => Some(CLEAN_FREE_MIB),
                    };
                    let procs = match self.rng.below(5) {
                        0 => None,
                        1 => Some(Vec::new()),
                        2 => Some(vec![GpuProcess {
                            pid: OUTSIDE_PID,
                            used_mib: Some(2 * 1024),
                        }]),
                        _ => Some(vec![GpuProcess {
                            pid: OUTSIDE_PID,
                            used_mib: Some(8 * 1024),
                        }]),
                    };
                    (free, procs)
                };
                CardReading {
                    nvml_index: *card,
                    cuda_index: Some(*card),
                    total_mib: Some(TOTAL_MIB),
                    free_mib,
                    processes,
                }
            })
            .collect();
        Snapshot {
            taken_at,
            cards,
            available_ram_mib: if clean {
                Some(CLEAN_RAM_MIB)
            } else {
                match self.rng.below(4) {
                    0 => None,
                    1 => Some(3 * 1024),
                    _ => Some(64 * 1024),
                }
            },
        }
    }

    // ---------- the actions ----------

    // One arm per `Act` variant, so the whole action vocabulary is one read away;
    // the harness's own books are handed over whole where a clone would do.
    #[allow(
        clippy::too_many_lines,
        clippy::semicolon_if_nothing_returned,
        clippy::assigning_clones
    )]
    fn apply(&mut self, step: &Step) {
        let line = step.describe(&self.machine);
        match step.act.clone() {
            Act::Join(index, own_generation) => {
                let Some(model) = self.machine.models.get(index).cloned() else {
                    self.note(line);
                    return;
                };
                let turn = self.driver.core().next_turn();
                self.joins.push(turn);
                self.take_slot(turn);
                self.step(
                    line,
                    Event::Join(Join {
                        turn,
                        model: model.id,
                        holds: true,
                        own_generation,
                        session: None,
                        prefix: String::new(),
                    }),
                );
            }
            Act::Leave(slot) => self.gone(line, slot, true),
            Act::Unsubmitted(slot) => self.gone(line, slot, false),
            Act::Ended(slot) => {
                let Some(turn) = self.slot_turn(slot) else {
                    self.note(format!("{line} - nothing standing"));
                    return;
                };
                match self.turn_state(turn) {
                    Some(TurnState::Running { replica, generation }) => {
                        self.note(format!("{line} (turn {turn:?})"));
                        self.pump(Event::RequestEnded {
                            turn,
                            replica,
                            generation,
                            summary: None,
                        });
                        self.free_slot(turn);
                    }
                    _ => self.note(format!("{line} - turn {turn:?} is not running")),
                }
            }
            Act::Preload(index) => {
                let Some(model) = self.machine.models.get(index).cloned() else {
                    self.note(line);
                    return;
                };
                let turn = self.driver.core().next_turn();
                self.step(line, Event::Preload(Preload { turn, model: model.id }));
            }
            Act::Load(index) => {
                let Some(model) = self.machine.models.get(index).cloned() else {
                    self.note(line);
                    return;
                };
                let turn = self.driver.core().next_turn();
                self.step(line, Event::Load(Load { turn, model: model.id }));
            }
            Act::Unload(index) => {
                let Some(model) = self.machine.models.get(index).cloned() else {
                    self.note(line);
                    return;
                };
                self.step(
                    line,
                    Event::Unload(Unload {
                        model: model.id,
                        replica: None,
                        idle_for: None,
                        started_at: None,
                    }),
                );
            }
            Act::Reserve(cards, holder) => {
                if !self.driver.core().config.co_resident {
                    self.note(format!("{line} - the co-resident option is off"));
                    return;
                }
                self.reserve(line, cards, holder)
            }
            Act::Release(cards, holder) => {
                if !self.driver.core().config.co_resident {
                    self.note(format!("{line} - the co-resident option is off"));
                    return;
                }
                let list: Vec<Card> = cards
                    .iter()
                    .filter_map(|index| self.machine.cards.get(*index).copied())
                    .collect();
                if list.is_empty() {
                    self.note(format!("{line} - no such card"));
                    return;
                }
                let before: Vec<(Card, Option<String>)> = self
                    .view_map()
                    .into_iter()
                    .filter(|(card, _)| list.contains(card))
                    .collect();
                self.before_release = Some(before);
                let named = holder.map(holder_name);
                self.release_holder = named.clone();
                self.step(
                    line,
                    Event::Release(Release {
                        cards: list,
                        holder: named,
                    }),
                );
            }
            Act::VramReserve(reserve_mib) => {
                self.step(
                    line,
                    Event::VramReserve {
                        reserve_mib: Some(reserve_mib),
                        skip: Vec::new(),
                    },
                );
            }
            Act::HolderExit(holder) => {
                if !self.driver.core().config.co_resident {
                    self.note(format!("{line} - the co-resident option is off"));
                    return;
                }
                let name = holder_name(holder);
                let pid = holder_pid(holder);
                let was = self.alive.remove(&pid);
                self.reference.drop_dead_pid(&name, pid);
                self.step(
                    format!("{line} (was {})", if was { "alive" } else { "already gone" }),
                    Event::HolderExited {
                        identity: identity(pid),
                    },
                );
            }
            Act::Probe(holder, alive) => {
                if !self.driver.core().config.co_resident {
                    self.note(format!("{line} - the co-resident option is off"));
                    return;
                }
                let name = holder_name(holder);
                let pid = holder_pid(holder);
                if !alive {
                    self.alive.remove(&pid);
                    self.reference.drop_dead_pid(&name, pid);
                }
                self.step(
                    line,
                    Event::PidLiveness {
                        identity: identity(pid),
                        alive,
                    },
                );
            }
            Act::Hw => {
                let snapshot = self.snapshot(false);
                self.step(line, Event::Hw(snapshot));
            }
            Act::Answer => {
                self.note(line);
                self.answer_ops(step.ans);
            }
            Act::TickNext => {
                self.note(line);
                self.tick();
            }
            Act::Step(ms) => {
                self.note(line);
                self.jump(Duration::from_millis(ms));
            }
            Act::WorkerError => {
                self.worker_error_seen = true;
                // The head the actor hands the guard is the pass's choice; the
                // fuzz reads the queue's head model, the turn the next pass
                // would take (`queue.front()`).
                let head = self
                    .driver
                    .core()
                    .queue
                    .front()
                    .and_then(|turn| self.driver.core().turns.get(turn))
                    .map(|entry| entry.model);
                let error = Outcome::EngineDied {
                    message: WORKER_ERROR_MESSAGE.to_string(),
                };
                // The guard is an event now (task A5): the core is driven only
                // through `Core::handle`, like every other action's.
                self.step(line, Event::WorkerError { head, error });
            }
            Act::EngineExit => match self.live_engine() {
                Some((pid, generation)) => {
                    self.step(format!("{line} (pid {pid})"), Event::ProcessExited { pid, generation });
                }
                None => self.note(format!("{line} - no engine is live")),
            },
            Act::KillRequested => {
                // The Core answers with the one `Effect::Kill` and keeps every
                // book, and `observe` lets the Kill pass, so any pid is safe; a
                // live engine's is named when one is live (task A5).
                let pid = self.live_engine().map_or(FIRST_ENGINE_PID, |(pid, _)| pid);
                self.step(line, Event::KillRequested { pid });
            }
            Act::PersistFailed => {
                self.step(
                    line,
                    Event::PersistFailed {
                        reason: "the ledger write failed".to_string(),
                    },
                );
            }
            Act::SleepControl => {
                self.step(line, Event::SleepControl(SleepControl { wake: true }));
            }
        }
        if !matches!(step.act, Act::Answer) {
            self.answer_ops(step.ans);
        }
    }

    /// A live engine's pid and the generation its replica carries, for the
    /// `ProcessExited` the `EngineExit` action draws (task A5): the first pid of
    /// a replica's tree that the harness still says is alive. `None` where no
    /// spawned engine stands on a replica any more.
    fn live_engine(&self) -> Option<(u32, Generation)> {
        let core = self.driver.core();
        for (replica, tree) in &core.pids {
            let Some(pid) = tree.first().copied() else {
                continue;
            };
            if !self.alive_engine_pids.contains(&pid) {
                continue;
            }
            let Some(generation) = core.replicas.get(replica).and_then(|entry| generation_of(&entry.state)) else {
                continue;
            };
            return Some((pid, generation));
        }
        None
    }

    /// A turn is taken out of the queue: `Leave` (T11) or the handler's
    /// `Unsubmitted` (task 5a, `docs/plan.md` §6), which the core folds the same way.
    // `line` is the caller's already-formatted action line, handed over whole.
    #[allow(clippy::needless_pass_by_value)]
    fn gone(&mut self, line: String, slot: usize, leave: bool) {
        let Some(turn) = self.slot_turn(slot) else {
            self.note(format!("{line} - nothing standing"));
            return;
        };
        let event = if leave {
            Event::Leave(turn)
        } else {
            Event::Unsubmitted(turn)
        };
        self.note(format!("{line} (turn {turn:?})"));
        self.pump(event);
        if matches!(self.turn_state(turn), Some(TurnState::Left | TurnState::Failed)) {
            self.free_slot(turn);
        }
    }

    fn take_slot(&mut self, turn: TurnId) {
        for slot in &mut self.slots {
            if slot.is_none() {
                *slot = Some(turn);
                return;
            }
        }
    }

    /// One reserve, its liveness reading and its answer window. At most one
    /// reserve stands unanswered, so an answer can be matched with the booking
    /// it belongs to; a POST that does not answer within its window is the
    /// liveness finding (oracle a, the Python's `CARDS_S`).
    // `line` is the caller's already-formatted action line, handed over whole.
    #[allow(clippy::needless_pass_by_value)]
    fn reserve(&mut self, line: String, cards: Vec<usize>, holder: usize) {
        if !self.settle_reserve() {
            self.found("LIVENESS", "a reserve's POST was not answered within its window");
            self.booking = None;
        }
        let list: Vec<Card> = cards
            .iter()
            .filter_map(|index| self.machine.cards.get(*index).copied())
            .collect();
        if list.is_empty() {
            self.note(format!("{line} - no such card"));
            return;
        }
        let (name, pid) = HOLDERS.get(holder).copied().unwrap_or(HOLDERS[0]);
        // An overlap over a standing hold is a drawn action again: its drain
        // used to end the old under a running turn that holds nothing, which
        // broke `RunningTurnNotResident` (seed 2824, and the skip that hid it).
        // A holder whose process is gone cannot book without naming it: the
        // harness knows the exit, while a pid-less Core request has no way to.
        let with_pid = self.rng.chance(70) || !self.alive.contains(&pid);
        let pid = with_pid.then_some(pid);
        let turn = self.driver.core().next_turn();
        self.booking = Some(Booking {
            cards: list.clone(),
            holder: name.to_string(),
            pid,
        });
        for card in &list {
            self.reference.unknown.insert(*card);
        }
        let line = if let Some(pid) = pid {
            format!("{line} pid {pid}")
        } else {
            line
        };
        self.step(
            line,
            Event::Reserve(Reserve {
                cards: list,
                holder: name.to_string(),
                pid,
                turn,
            }),
        );
        // The watcher reads the pid the reserve named: without that reading a
        // booking stays parked (R2.2 step 6) and nothing drains behind it.
        if let Some(pid) = pid {
            let alive = self.alive.contains(&pid);
            self.step(
                format!(
                    "  (watcher) pid {pid} of {name} is {}",
                    if alive { "alive" } else { "gone" }
                ),
                Event::PidLiveness {
                    identity: identity(pid),
                    alive,
                },
            );
        }
        if !self.settle_reserve() {
            self.found(
                "LIVENESS",
                format!("a reserve by {name} was not answered within its window"),
            );
            self.booking = None;
        }
    }

    /// Settle until no reserve waits on a hold; true when none does.
    fn settle_reserve(&mut self) -> bool {
        for _ in 0..RESERVE_TICKS {
            if self.driver.core().pending.is_empty() {
                return true;
            }
            self.answer_ops(Ans::Ok);
            self.end_running_turns();
            self.tick();
        }
        self.driver.core().pending.is_empty()
    }

    // ---------- the oracles ----------

    // The oracles are one long read of the whole state; splitting them would
    // spread the books they share across several functions.
    #[allow(clippy::too_many_lines)]
    fn oracles(&mut self, where_: &str) {
        // (b) the core's own checker, over the state the last event left.
        self.driver.assert_invariants();
        let view = self.view();
        let mut out: Vec<(String, String)> = Vec::new();
        // The books the oracles read, taken once so the reports below are free.
        let core = self.driver.core();
        let holds: Vec<(String, Vec<Card>, Option<PidIdentity>, HoldState)> = core
            .holds
            .values()
            .map(|hold| {
                (
                    hold.holder.clone(),
                    hold.cards.iter().copied().collect(),
                    hold.pid,
                    hold.state.clone(),
                )
            })
            .collect();
        let picks: Vec<(String, Vec<Card>)> = core
            .choice
            .iter()
            .filter_map(|(model, placement)| {
                let cards = core.placements.get(placement)?.cards.clone()?;
                Some((self.machine.name_of(*model), cards.iter().copied().collect()))
            })
            .collect();
        let shown: BTreeMap<Card, Option<String>> =
            view.iter().map(|row| (row.card, row.reserved_by.clone())).collect();
        let errors: BTreeSet<Card> = view
            .iter()
            .filter(|row| row.last_error.is_some())
            .map(|row| row.card)
            .collect();
        // (b) the public view: `reserved_by` only for a live hold, and never
        // beside a non-hold resident (R2.9, `check_invariants` item 4).
        for row in &view {
            let Some(holder) = &row.reserved_by else { continue };
            let standing = holds
                .iter()
                .any(|(name, cards, _, _)| name == holder && cards.contains(&row.card));
            if !standing {
                out.push((
                    "CLEAN".to_string(),
                    format!(
                        "card {} is reserved_by {holder} but no live hold stands for it",
                        row.card
                    ),
                ));
            }
            let resident = holds.iter().any(|(name, cards, _, state)| {
                name == holder && cards.contains(&row.card) && *state == HoldState::Resident
            });
            if resident && !row.residents.is_empty() {
                out.push((
                    "CLEAN".to_string(),
                    format!(
                        "card {} is reserved_by {holder} and still lists the non-hold residents {:?}",
                        row.card, row.residents
                    ),
                ));
            }
        }
        // (d) the reference book: what the answers promised, card for card.
        for (card, (holder, pid)) in &self.reference.expected {
            if self.reference.unknown.contains(card) {
                continue;
            }
            let reserved = shown.get(card).cloned().flatten();
            if let Some(pid) = pid {
                if !self.alive.contains(pid) {
                    if reserved.is_some() {
                        out.push((
                            "REF".to_string(),
                            format!("card {card} is still reserved by {reserved:?} after holder {holder}'s pid {pid} exited"),
                        ));
                    }
                    continue;
                }
            }
            if reserved.as_deref() != Some(holder.as_str()) {
                if reserved.is_none() && errors.contains(card) {
                    continue;
                }
                out.push((
                    "REF".to_string(),
                    format!("card {card} shows {reserved:?} but holder {holder} (pid {pid:?}) still expects it"),
                ));
            }
        }
        for (card, reserved) in &shown {
            if reserved.is_some()
                && !self.reference.expected.contains_key(card)
                && !self.reference.unknown.contains(card)
            {
                out.push((
                    "REF".to_string(),
                    format!("card {card} is reserved by {reserved:?} but the model expects no hold there"),
                ));
            }
        }
        // A holder whose process exited keeps no cards (R2.7), and a booking
        // may not sit unread once the harness has read its pid.
        for (holder, cards, pid, state) in &holds {
            if let Some(pid) = pid {
                if !self.alive.contains(&pid.pid) {
                    out.push((
                        "LIVENESS".to_string(),
                        format!(
                            "a {state:?} hold still stands for {cards:?} after holder {holder}'s pid {} exited",
                            pid.pid
                        ),
                    ));
                }
                if pid.start_time_ticks == 0 {
                    out.push((
                        "LIVENESS".to_string(),
                        format!(
                            "a hold for {holder} over {cards:?} is still parked on the unread pid {}",
                            pid.pid
                        ),
                    ));
                }
            }
        }
        // (f) sticky choice (R1.9): a pick never stands on a card a hold holds.
        let standing: BTreeSet<Card> = holds
            .iter()
            .flat_map(|(_, cards, _, _)| cards.iter().copied())
            .collect();
        for (model, cards) in &picks {
            for card in cards {
                if standing.contains(card) {
                    out.push((
                        "STICKY".to_string(),
                        format!("{model} picked card {card}, which a live hold stands for"),
                    ));
                }
            }
        }
        for (oracle, detail) in out {
            self.found(&oracle, format!("{detail} [{where_}]"));
        }
    }

    // ---------- the end of a seed: drain, clean up, and ask every model once more ----------

    /// (a) liveness once the generator stops adding work: every op answered well,
    /// every granted request released, the clock walked over the core's own
    /// deadlines, and then the answers read.
    fn drain(&mut self) {
        for _ in 0..DRAIN_TICKS {
            self.answer_ops(Ans::Ok);
            self.end_running_turns();
            if self.quiet() {
                break;
            }
            self.tick();
        }
        self.answer_ops(Ans::Ok);
        self.end_running_turns();
        let (queued, blocked) = {
            let core = self.driver.core();
            let queued: Vec<(TurnId, ModelId, String)> = core
                .queue
                .iter()
                .filter_map(|turn| {
                    let model = core.turns.get(turn)?.model;
                    self.model_known(model)
                        .then(|| (*turn, model, format!("{turn:?}({})", self.machine.name_of(model))))
                })
                .collect();
            let blocked = self.queue_blocked();
            (queued, blocked)
        };
        if !queued.is_empty() && !blocked {
            let queued: Vec<String> = queued.into_iter().map(|(_, _, text)| text).collect();
            self.found(
                "LIVENESS",
                format!(
                    "the queue did not drain within {DRAIN_TICKS} beats: {queued:?} (swap={:?}, unloading={:?}, sleep={:?})",
                    self.driver.core().swap.as_ref().map(|swap| swap.target),
                    self.driver.core().unloading,
                    self.driver.core().sleep.op.map(|op| format!("{op:?}")),
                ),
            );
        }
        if !self.open_live().is_empty() {
            self.found(
                "LIVENESS",
                format!("ops are still running at the end: {:?}", self.open_live()),
            );
        }
        // Every join the run made was answered: granted and then released, or
        // failed. A turn still queued is one no client ever got an answer for,
        // and a running one a request the engine never released. A turn the
        // reclaim (review A1-1) took out of the books is the same question:
        // only a terminal turn is ever removed, and `answered` records every
        // grant and failure the core gave, so a reclaimed turn that was never
        // answered is a finding, not a skip (the `?` that used to be here made
        // it one - the liveness blind spot round 2's review names).
        let unanswered: Vec<(TurnId, String)> = if self.queue_blocked() {
            Vec::new()
        } else {
            self.joins
                .clone()
                .into_iter()
                .filter_map(|turn| {
                    let Some(entry) = self.driver.core().turns.get(&turn) else {
                        return if self.answered.contains(&turn) {
                            None
                        } else {
                            Some((turn, "reclaimed without an answer".to_string()))
                        };
                    };
                    let model = self.model_of(entry.model)?;
                    if self.an_engine_cannot_end(&model) {
                        return None;
                    }
                    match &entry.state {
                        TurnState::Queued { .. } => Some((turn, "never answered".to_string())),
                        TurnState::Running { .. } => Some((turn, "granted and never released".to_string())),
                        TurnState::Failed if !self.answered.contains(&turn) => {
                            Some((turn, "failed with no answer".to_string()))
                        }
                        TurnState::Failed | TurnState::Left => None,
                    }
                })
                .collect()
        };
        for (turn, why) in unanswered {
            self.found(
                "LIVENESS",
                format!("join {turn:?} for {} was {why}", self.turn_model(turn)),
            );
        }
    }

    fn turn_model(&self, turn: TurnId) -> String {
        self.driver
            .core()
            .turns
            .get(&turn)
            .map_or_else(|| "?".to_string(), |entry| self.machine.name_of(entry.model))
    }

    /// Whether the fuzz can honestly ask for liveness from this model. A model
    /// with unknown cards has no shape the fuzz can call serveable (S6), so its
    /// request may wait for the queue deadline without that being the fuzz's
    /// oracle.
    fn model_known(&self, model: ModelId) -> bool {
        self.machine
            .models
            .iter()
            .any(|one| one.id == model && one.cards.is_some())
    }

    fn model_of(&self, model: ModelId) -> Option<Model> {
        self.machine.models.iter().find(|one| one.id == model).cloned()
    }

    /// The queue's first model the fuzz cannot honestly demand service for. A
    /// swap, an ending or a supervision gap anywhere can keep the router from
    /// reaching the head, and this single-threaded harness cannot tell the
    /// router's fault from an unfinished supervision task.
    fn queue_blocked(&self) -> bool {
        let core = self.driver.core();
        if core.swap.is_some()
            || core.unloading.is_some()
            || core.sleep.op.is_some()
            || core.sleep.external_sleep.is_some()
            || core.errors.values().any(|why| engine_cannot_end(why))
            || core.replicas.values().any(|entry| {
                let ReplicaState::Stuck { pid, .. } = &entry.state else {
                    return false;
                };
                // A `Stuck` engine the harness cannot end is not the router's
                // fault - it is one thread and no processes. A corpse is: the
                // death was reported and nothing moved it (the review's A-H1),
                // and `corpses` says so as a finding of its own.
                self.alive_engine_pids.contains(pid)
            })
        {
            return true;
        }
        self.current_resident_gap()
    }

    /// A model still stands in `residents` with no engine left in any state that
    /// could answer for it: its engine died while idle, the `ProcessExited` report
    /// moved the replica to `Cold`, and the model stays resident and current for the
    /// pass to restart it (`schedule::restart_dead_engine`, a restartable head's
    /// swap with no olds). The fuzz cannot tell that restart wait from a queue
    /// stuck for good, so it does not call a queue behind that record its own
    /// liveness bug.
    fn current_resident_gap(&self) -> bool {
        self.driver
            .core()
            .residents
            .iter()
            .any(|model| !self.model_has_engine(*model))
    }

    /// Whether `model` has any replica the router could still drive.
    fn model_has_engine(&self, model: ModelId) -> bool {
        self.driver.core().replicas.values().any(|entry| {
            entry.model == model && !matches!(entry.state, ReplicaState::Cold | ReplicaState::Parked { .. })
        })
    }

    /// The operator gives every card back and the machine reads clean, so what
    /// stands afterwards is the router's own doing; then each model is asked once
    /// more (oracle a's final request).
    fn finish(&mut self) {
        self.wake_external_sleep();
        let cards = self.machine.cards.clone();
        if self.driver.core().config.co_resident {
            self.release_holder = None;
            self.step(
                "operator release of every card".to_string(),
                Event::Release(Release { cards, holder: None }),
            );
        } else {
            let _ = cards;
        }
        for _ in 0..RESERVE_TICKS {
            if self.driver.core().holds.is_empty() && self.quiet() {
                break;
            }
            self.answer_ops(Ans::Ok);
            self.end_running_turns();
            self.tick();
        }
        let standing: Vec<(String, Vec<Card>)> = self
            .driver
            .core()
            .holds
            .values()
            .map(|hold| (hold.holder.clone(), hold.cards.iter().copied().collect()))
            .collect();
        if !standing.is_empty() {
            self.found(
                "LIVENESS",
                format!("holds remain after every holder released or exited: {standing:?}"),
            );
        }
        self.oracles("at the end");
        for index in 0..self.machine.models.len() {
            self.final_request(index);
        }
        self.oracles("after the final requests");
        // The server stops (F11): the epilogue every seed ends with, so the fuzz
        // draws `Event::Stop` too (task A5). `on_stop` releases the books, fails
        // what is queued and asks for the engines to end; the core is stopping -
        // which the invariants read (I7's exemption) - and they still hold.
        self.step("server stop".to_string(), Event::Stop);
        self.driver.assert_invariants();
    }

    /// E2 keeps every automatic turn out while a model is externally asleep, so
    /// the final requests need the control handed back first.
    fn wake_external_sleep(&mut self) {
        for _ in 0..RESERVE_TICKS {
            if self.driver.core().sleep.external_sleep.is_none() && self.driver.core().sleep.op.is_none() {
                return;
            }
            self.pump(Event::SleepControl(SleepControl { wake: true }));
            self.answer_ops(Ans::Ok);
            self.tick();
        }
        if self.driver.core().sleep.external_sleep.is_some() {
            self.found("LIVENESS", "the model stayed externally asleep past every /wake");
        }
    }

    /// (a) with every card given back and nothing else waiting, a request to each
    /// model is served. A refusal is honest only where the router truly cannot
    /// serve: an engine it cannot end, standing where the model would load.
    fn final_request(&mut self, index: usize) {
        let Some(model) = self.machine.models.get(index).cloned() else {
            return;
        };
        if model.cards.is_none() {
            return;
        }
        let clean = self.snapshot(true);
        self.step("  (final) a clean reading".to_string(), Event::Hw(clean));
        let turn = self.driver.core().next_turn();
        self.step(
            format!("  (final) join {}", model.name),
            Event::Join(Join {
                turn,
                model: model.id,
                holds: true,
                own_generation: false,
                session: None,
                prefix: String::new(),
            }),
        );
        let mut error = None;
        let mut served = false;
        let mut ended = false;
        for _ in 0..FINAL_TICKS {
            match self.turn_state(turn) {
                Some(TurnState::Running { replica, generation }) => {
                    served = true;
                    let release = Event::RequestEnded {
                        turn,
                        replica,
                        generation,
                        summary: None,
                    };
                    self.record(&release);
                    let effects = self.driver.step(release);
                    self.observe(&effects);
                    self.fold_replies();
                    ended = true;
                    break;
                }
                Some(TurnState::Failed) => {
                    error = self
                        .driver
                        .core()
                        .turns
                        .get(&turn)
                        .and_then(|entry| entry.error.clone());
                    break;
                }
                Some(TurnState::Left) | None => break,
                Some(TurnState::Queued { .. }) => {}
            }
            self.answer_ops(Ans::Ok);
            self.tick();
        }
        let _ = ended;
        self.answer_ops(Ans::Ok);
        if served {
            return;
        }
        if let Some(why) = error {
            if !self.queue_blocked() && !self.an_engine_cannot_end(&model) {
                self.found(
                    "LIVENESS",
                    format!("the final request to {} was refused: {why}", model.name),
                );
            }
            return;
        }
        if self.queue_blocked() || self.an_engine_cannot_end(&model) {
            return;
        }
        self.found(
            "LIVENESS",
            format!(
                "the final request to {} was not served within {FINAL_TICKS} beats (state {:?})",
                model.name,
                self.turn_state(turn)
            ),
        );
    }

    /// Whether an engine the router cannot end stands where `model` would load:
    /// the one refusal this fuzz cannot call a bug, because the Python's
    /// `NoUnload` engine leaves the same `EngineStuck` behind.
    fn an_engine_cannot_end(&self, model: &Model) -> bool {
        let core = self.driver.core();
        if core.unloading == Some(model.id) || core.errors.get(&model.id).is_some_and(|why| engine_cannot_end(why)) {
            return true;
        }
        if !self.model_has_engine(model.id) {
            return true;
        }
        core.replicas.values().any(|entry| {
            let ReplicaState::Stuck { pid, .. } = &entry.state else {
                return false;
            };
            // A corpse is a finding, not an excuse (the review's A-H1): the
            // engine is gone, so nothing stands where the model would load.
            if !self.alive_engine_pids.contains(pid) {
                return false;
            }
            match (entry.cards.as_ref(), model.cards.as_ref()) {
                (None, _) | (_, None) => true,
                (Some(at), Some(want)) => !at.is_disjoint(want),
            }
        })
    }

    fn debug(&self) -> String {
        let core = self.driver.core();
        format!(
            "  debug: now={:?} current={:?} residents={:?} queue={:?} running={} running_by={:?} swap={:?} unloading={:?} choice={:?} open={:?} open_live={:?} ops={:?} pending={:?} holds={:?} errors={:?} boot={:?} room={:?} restarts={:?} vram_wait={:?} snapshot={:?} deadline={:?}\n  debug replicas={:?}\n  debug models={:?}\n  debug placements={:?}\n",
            self.driver.now(),
            core.current,
            core.residents,
            core.queue,
            core.running,
            core.running_by,
            core.swap,
            core.unloading,
            core.choice,
            self.open,
            self.open_live(),
            core.ops,
            core.pending,
            core.holds,
            core.errors,
            core.boot_error,
            core.room,
            core.restarts,
            core.vram_wait,
            core.snapshot.as_ref().map(|(_, at)| *at),
            core.next_deadline,
            core.replicas
                .iter()
                .map(|(id, r)| (*id, r.model, r.cards.clone(), r.state.clone()))
                .collect::<Vec<_>>(),
            core.models
                .iter()
                .map(|(id, m)| (*id, m.name.clone(), m.replicas.clone(), m.placements.clone(), m.active))
                .collect::<Vec<_>>(),
            core.placements.clone(),
        )
    }

    /// The replay report: the findings, the last 50 lines of the action log and
    /// what the core said last.
    // The report is built by appending formatted lines to one `String`.
    #[allow(clippy::format_push_string)]
    fn report(&self, seed: u64) -> String {
        let mut out = format!("fuzz seed {seed} found {} finding(s):\n", self.findings.len());
        for line in &self.findings {
            out.push_str(&format!("  {line}\n"));
        }
        let log = self.log.borrow();
        let from = if std::env::var_os("FLOWTILLA_FUZZ_FULL_LOG").is_some() {
            0
        } else {
            log.len().saturating_sub(50)
        };
        out.push_str(&format!("  the last {} lines:\n", log.len() - from));
        for line in &log[from..] {
            out.push_str(&format!("    {line}\n"));
        }
        let lines = self.last_lines.borrow();
        if !lines.is_empty() {
            out.push_str("  the core's last lines:\n");
            for line in lines.iter() {
                out.push_str(&format!("    | {line}\n"));
            }
        }
        out.push_str(&self.debug());
        out.push_str(&format!(
            "  replay with: FLOWTILLA_FUZZ_SEED={seed} cargo nextest run -p flowtilla-router --test fuzz\n"
        ));
        out
    }
}

/// A hold's state as one word, for a finding's message.
/// Whether an error names an engine the router cannot end, and so names a wedge
/// the final requests cannot honestly demand service through.
fn engine_cannot_end(why: &str) -> bool {
    why.contains("could not be ended") || why.contains("cannot be ended") || why.contains("still busy")
}

/// The generation a replica's state is at.
fn generation_of(state: &ReplicaState) -> Option<Generation> {
    match state {
        ReplicaState::Cold => None,
        ReplicaState::Loading { generation, .. }
        | ReplicaState::Resident { generation, .. }
        | ReplicaState::Parked { generation, .. }
        | ReplicaState::Asleep { generation, .. }
        | ReplicaState::Waking { generation, .. }
        | ReplicaState::Parking { generation, .. }
        | ReplicaState::Sleeping { generation, .. }
        | ReplicaState::Unloading { generation, .. }
        | ReplicaState::Exiting { generation, .. }
        | ReplicaState::Killing { generation, .. }
        | ReplicaState::Stuck { generation, .. } => Some(*generation),
    }
}

/// One event as one line of the replay log.
fn describe_event(event: &Event) -> String {
    match event {
        Event::Join(join) => format!("join {:?} as turn {:?}", join.model, join.turn),
        Event::Leave(turn) => format!("leave {turn:?}"),
        Event::Unsubmitted(turn) => format!("unsubmitted {turn:?}"),
        Event::Preload(preload) => format!("preload {:?} on turn {:?}", preload.model, preload.turn),
        Event::Load(load) => format!("/v1/load {:?} on turn {:?}", load.model, load.turn),
        Event::Unload(unload) => format!("/unload {:?}", unload.model),
        Event::Reserve(reserve) => format!("reserve {:?} by {:?}", reserve.cards, reserve.holder),
        Event::Place(place) => format!("place {} by {:?}", place.count, place.holder),
        Event::Release(release) => format!("release {:?} by {:?}", release.cards, release.holder),
        Event::VramReserve { reserve_mib, .. } => format!("every engine keeps {reserve_mib:?} MiB free"),
        Event::VramApplied { replica } => format!("vram apply on {replica:?} finished"),
        Event::TotalsReset { model, ticket } => format!("totals reset of {model:?} (ticket {ticket})"),
        Event::TotalsResetDone { ticket, ok } => format!("totals reset outcome (ticket {ticket}, ok {ok})"),
        Event::SleepControl(control) => (if control.wake { "/wake" } else { "/sleep" }).to_string(),
        Event::Stop => "stop".to_string(),
        Event::Views(_) => "a read".to_string(),
        Event::Registered { model, name } => format!("registered {name} ({model:?})"),
        Event::Spawned { replica, pids, .. } => format!("replica {replica:?} spawned as {pids:?}"),
        Event::OpDone { op, result } => format!("op {op:?} answered {result:?}"),
        Event::RequestEnded { turn, replica, .. } => format!("the engine released {turn:?} on {replica:?}"),
        Event::TurnStarted { turn, start } => format!("the route started {turn:?} at {}", start.started_unix_s),
        Event::SlotSeen { turn, slot } => format!("a /slots read saw {turn:?} on slot {slot}"),
        Event::ProcessExited { pid, .. } => format!("process {pid} exited"),
        Event::KillRequested { pid } => format!("a kill of {pid}"),
        Event::HolderExited { identity } => format!("holder pid {} exited", identity.pid),
        Event::PidLiveness { identity, alive } => {
            format!(
                "holder pid {} is {}",
                identity.pid,
                if *alive { "alive" } else { "gone" }
            )
        }
        Event::PersistFailed { reason } => format!("the needs ledger failed: {reason}"),
        Event::Hw(snapshot) => format!("a reading of {} cards", snapshot.cards.len()),
        Event::Tick => "a tick".to_string(),
        Event::WorkerError { head, error } => format!("the worker pass dies for {head:?}: {error}"),
    }
}

/// The kind of an event - its variant's name - for the coverage test that shows
/// the fuzz draws every variant (task A5). The match is exhaustive (no `_`), so
/// a new variant breaks the build until it is named here; the test then checks
/// the fuzz actually delivered one (see `the_fuzz_draws_every_event_variant`).
fn event_kind(event: &Event) -> &'static str {
    match event {
        Event::Join(_) => "Join",
        Event::Leave(_) => "Leave",
        Event::Unsubmitted(_) => "Unsubmitted",
        Event::Preload(_) => "Preload",
        Event::Load(_) => "Load",
        Event::Unload(_) => "Unload",
        Event::Reserve(_) => "Reserve",
        Event::Place(_) => "Place",
        Event::Release(_) => "Release",
        Event::SleepControl(_) => "SleepControl",
        Event::VramReserve { .. } => "VramReserve",
        Event::VramApplied { .. } => "VramApplied",
        Event::TotalsReset { .. } => "TotalsReset",
        Event::TotalsResetDone { .. } => "TotalsResetDone",
        Event::Stop => "Stop",
        Event::Views(_) => "Views",
        Event::Registered { .. } => "Registered",
        Event::Spawned { .. } => "Spawned",
        Event::OpDone { .. } => "OpDone",
        Event::RequestEnded { .. } => "RequestEnded",
        Event::TurnStarted { .. } => "TurnStarted",
        Event::SlotSeen { .. } => "SlotSeen",
        Event::ProcessExited { .. } => "ProcessExited",
        Event::KillRequested { .. } => "KillRequested",
        Event::HolderExited { .. } => "HolderExited",
        Event::PidLiveness { .. } => "PidLiveness",
        Event::PersistFailed { .. } => "PersistFailed",
        Event::Hw(_) => "Hw",
        Event::Tick => "Tick",
        Event::WorkerError { .. } => "WorkerError",
    }
}

/// The answer a fake engine of one kind gives under one policy: what its owner
/// reads (`Load` takes `Loaded` or an error and nothing else, `Park` a `Parked`,
/// and the other kinds their success result).
// Several `OpKind`s share the same `Done` answer; the arms stay spelled out so a
// new kind does not silently fall into one of them.
#[allow(clippy::match_same_arms)]
fn answer_of(kind: OpKind, ans: Ans, first: bool, engine_died: bool, rng: &mut Rng) -> Result<OpResult, Outcome> {
    let died = || Outcome::EngineDied {
        message: "the engine exited before it was ready".to_string(),
    };
    if engine_died && matches!(kind, OpKind::Load) {
        return Err(died());
    }
    match kind {
        OpKind::Load if matches!(ans, Ans::Err) && first => Err(died()),
        OpKind::Load => Ok(OpResult::Loaded {
            measured_mib: if rng.chance(30) { Some(4 * 1024) } else { None },
        }),
        OpKind::Unload if rng.chance(15) => Ok(OpResult::NotLoaded),
        OpKind::Unload => Ok(OpResult::Done),
        OpKind::Park if rng.chance(15) => Ok(OpResult::EndedAsleep { held_mib: 2 * 1024 }),
        OpKind::Park => Ok(OpResult::Parked { held_mib: 4 * 1024 }),
        OpKind::Evict => Ok(OpResult::Done),
        OpKind::Sleep if rng.chance(20) => Ok(OpResult::Already),
        OpKind::Sleep => Ok(OpResult::Done),
        OpKind::WakeFromSleep if rng.chance(20) => Ok(OpResult::Already),
        OpKind::WakeFromSleep => Ok(OpResult::Done),
    }
}

/// One seed on its own: the same path the seed loop takes, so a single seed can
/// be replayed under a debugger.
// Builds the panic report's log by appending one formatted line per entry.
#[allow(clippy::format_collect)]
fn run_seed(seed: u64) -> Option<String> {
    PANIC_LOG.with(|log| log.borrow_mut().clear());
    LAST_DEBUG.with(|last| *last.borrow_mut() = None);
    let held = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut run = Run::new(seed);
        let mut steps = draw(&mut run.rng, &run.machine);
        if let Ok(text) = std::env::var("FLOWTILLA_FUZZ_MAX_STEPS") {
            if let Ok(n) = text.parse::<usize>() {
                steps.truncate(n);
            }
        }
        if let Ok(text) = std::env::var("FLOWTILLA_FUZZ_DROP") {
            let drop: Vec<usize> = text
                .split(',')
                .filter_map(|one| one.trim().parse::<usize>().ok())
                .collect();
            let mut keep = Vec::new();
            for (at, step) in steps.into_iter().enumerate() {
                if !drop.contains(&at) {
                    keep.push(step);
                }
            }
            steps = keep;
        }
        for step in &steps {
            run.apply(step);
            run.settle(BURST_TICKS, step.ans);
            run.oracles("after the action");
        }
        run.drain();
        run.finish();
        run
    }));
    match held {
        Ok(run) => {
            if run.findings.is_empty() {
                None
            } else {
                Some(run.report(seed))
            }
        }
        Err(payload) => {
            let note = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|text| (*text).to_string()))
                .unwrap_or_else(|| "the run panicked".to_string());
            let log = PANIC_LOG.with(|log| log.borrow().clone());
            let log = log.iter().map(|line| format!("    {line}\n")).collect::<String>();
            Some(format!(
                "seed {seed} broke the core: {note}\n  the last lines:\n{log}  replay with: FLOWTILLA_FUZZ_SEED={seed} cargo nextest run -p flowtilla-router --test fuzz"
            ))
        }
    }
}

/// The fuzz: 300 seeds by default, `FLOWTILLA_FUZZ_SEEDS` for the slow tier,
/// `FLOWTILLA_FUZZ_SEED` to replay one.
#[test]
fn fuzz_seeds() {
    let single = std::env::var("FLOWTILLA_FUZZ_SEED")
        .ok()
        .and_then(|text| text.parse::<u64>().ok());
    let seeds = single.map_or_else(
        || {
            std::env::var("FLOWTILLA_FUZZ_SEEDS")
                .ok()
                .and_then(|text| text.parse::<u64>().ok())
                .unwrap_or(DEFAULT_SEEDS)
        },
        |_| 1,
    );
    let first = single.unwrap_or(0);
    // The core's invariant panic is one finding among many, so its default hook
    // would only bury the report this test prints.
    let hook = panic::take_hook();
    panic::set_hook(Box::new(|_| {
        if let Some(debug) = LAST_DEBUG.with(|last| last.borrow().clone()) {
            println!("{debug}");
        }
    }));
    let mut failed = Vec::new();
    for at in 0..seeds {
        let seed = first + at;
        if let Some(report) = run_seed(seed) {
            println!("{report}");
            failed.push(seed);
        }
    }
    panic::set_hook(hook);
    println!(
        "summary: {seeds} seed(s) drew {} worker-error action(s)",
        WORKER_ERROR_DRAWS.load(Ordering::Relaxed)
    );
    assert!(
        failed.is_empty(),
        "the fuzz found {} seed(s) of {seeds}: {failed:?}; each is printed above with its last 50 actions",
        failed.len()
    );
}

/// How many seeds the every-variant coverage test runs: the default count, so a
/// variant whose act is drawn at one point in a hundred (`VramReserve`, and the
/// three task-A5 acts) is drawn many times over.
const COVERAGE_SEEDS: u64 = 300;

/// One seed driven the way `run_seed` drives it - every drawn action, then the
/// drain, the finish and its stop epilogue - and the run handed back for its
/// `drawn` book. The oracles run as they do in a real seed, so a seed that
/// breaks the core fails this test too.
fn drive_seed(seed: u64) -> Run {
    let mut run = Run::new(seed);
    let steps = draw(&mut run.rng, &run.machine);
    for step in &steps {
        run.apply(step);
        run.settle(BURST_TICKS, step.ans);
        run.oracles("after the action");
    }
    run.drain();
    run.finish();
    run
}

/// Task A5: the fuzz draws every `Event` variant. The list below holds one event
/// of every variant, and `event_kind`'s match is exhaustive over `Event`, so a
/// new variant breaks the build until it is named in both - and then this test
/// fails until the fuzz actually delivers one, which is what "the fuzz draws
/// every `Event` variant" asks of a closing task's gate.
// The list is the gate's whole point: one event of every `Event` variant, so the
// function is long by design (the same reason `Core::handle`'s one match is).
#[allow(clippy::too_many_lines)]
#[test]
fn the_fuzz_draws_every_event_variant() {
    let every_variant = [
        Event::Join(Join {
            turn: TurnId(0),
            model: ModelId(0),
            holds: false,
            own_generation: false,
            session: None,
            prefix: String::new(),
        }),
        Event::Leave(TurnId(0)),
        Event::Unsubmitted(TurnId(0)),
        Event::Preload(Preload {
            turn: TurnId(0),
            model: ModelId(0),
        }),
        Event::Load(Load {
            turn: TurnId(0),
            model: ModelId(0),
        }),
        Event::Unload(Unload {
            model: ModelId(0),
            replica: None,
            idle_for: None,
            started_at: None,
        }),
        Event::Reserve(Reserve {
            cards: Vec::new(),
            holder: String::new(),
            pid: None,
            turn: TurnId(0),
        }),
        Event::Release(Release {
            cards: Vec::new(),
            holder: None,
        }),
        Event::SleepControl(SleepControl { wake: true }),
        Event::VramReserve {
            reserve_mib: Some(0),
            skip: Vec::new(),
        },
        Event::VramApplied { replica: ReplicaId(0) },
        Event::Stop,
        Event::Views(Views::Cards),
        Event::Registered {
            model: ModelId(0),
            name: String::new(),
        },
        Event::Spawned {
            replica: ReplicaId(0),
            generation: Generation(1),
            pids: Vec::new(),
        },
        Event::OpDone {
            op: OpId(0),
            result: Ok(OpResult::Done),
        },
        Event::RequestEnded {
            turn: TurnId(0),
            replica: ReplicaId(0),
            generation: Generation(1),
            summary: None,
        },
        Event::TurnStarted {
            turn: TurnId(0),
            start: TurnStart {
                started_unix_s: 0.0,
                path: "/v1/chat/completions",
                model: Arc::from("fuzz"),
                max_tokens: None,
                total: 1,
                figures: std::sync::Arc::default(),
            },
        },
        Event::SlotSeen {
            turn: TurnId(0),
            slot: 0,
        },
        Event::ProcessExited {
            pid: 0,
            generation: Generation(1),
        },
        Event::KillRequested { pid: 0 },
        Event::HolderExited {
            identity: PidIdentity {
                pid: 0,
                start_time_ticks: 0,
            },
        },
        Event::PidLiveness {
            identity: PidIdentity {
                pid: 0,
                start_time_ticks: 0,
            },
            alive: true,
        },
        Event::PersistFailed { reason: String::new() },
        Event::Hw(Snapshot {
            taken_at: Instant::now(),
            cards: Vec::new(),
            available_ram_mib: None,
        }),
        Event::Tick,
        Event::WorkerError {
            head: None,
            error: Outcome::EngineDied { message: String::new() },
        },
    ];
    let expected: BTreeSet<&'static str> = every_variant.iter().map(event_kind).collect();
    assert_eq!(
        expected.len(),
        every_variant.len(),
        "the list names every variant exactly once"
    );

    let mut drawn = BTreeSet::new();
    for seed in 0..COVERAGE_SEEDS {
        drawn.extend(drive_seed(seed).drawn.borrow().iter().copied());
    }
    let missing: Vec<&'static str> = expected.iter().copied().filter(|kind| !drawn.contains(kind)).collect();
    let unknown: Vec<&'static str> = drawn.iter().copied().filter(|kind| !expected.contains(kind)).collect();
    assert!(
        missing.is_empty() && unknown.is_empty(),
        "the fuzz draws every Event variant: never drawn {missing:?}; drawn but not a variant {unknown:?}"
    );
}

/// The seed's own run, printed in full, for a hand replay:
/// `FLOWTILLA_FUZZ_TRACE=<n>` runs seed `n` and prints its whole action log.
#[test]
fn fuzz_trace_of_one_seed() {
    let Ok(text) = std::env::var("FLOWTILLA_FUZZ_TRACE") else {
        return;
    };
    let Ok(seed) = text.parse::<u64>() else {
        return;
    };
    let mut run = Run::new(seed);
    let steps = draw(&mut run.rng, &run.machine);
    for step in &steps {
        run.apply(step);
        run.settle(BURST_TICKS, step.ans);
    }
    run.drain();
    run.finish();
    let log = run.log.borrow();
    for line in log.iter() {
        println!("{line}");
    }
    println!("findings: {:?}", run.findings);
    let _ = Core::new(Config::default());
}
