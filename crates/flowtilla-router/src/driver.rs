//! The Core-level test driver: an ordered script of commands and events with
//! clock jumps (`docs/plan.md` §6, task I-A).
//!
//! One thread, no I/O: a [`Driver`] holds a [`Core`], a fake clock (a base
//! [`Instant`] plus an offset, so a script's jumps are exact) and the log of
//! every effect the core produced. A script is an ordered list of events; a
//! clock jump is an [`Driver::advance`], which arms the core's next deadline.

use std::time::{Duration, Instant};

use crate::core::invariants::check_at;
use crate::core::state::{Config, Core};
use crate::core::types::{Effect, Event, Join, ModelId, OpId, OpResult, Outcome, TurnId};

/// A `Core` with a clock and an effect log, for a test to drive.
#[derive(Debug)]
pub struct Driver {
    core: Core,
    base: Instant,
    offset: Duration,
    effects: Vec<Effect>,
    steps: usize,
}

impl Driver {
    /// A driver over a new [`Core`] with `config`, its clock at `Instant::now()`.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self {
            core: Core::new(config),
            base: Instant::now(),
            offset: Duration::ZERO,
            effects: Vec::new(),
            steps: 0,
        }
    }

    /// What the clock reads now: the base plus every jump so far.
    #[must_use]
    pub fn now(&self) -> Instant {
        self.base + self.offset
    }

    /// The core behind the driver, to read.
    #[must_use]
    pub fn core(&self) -> &Core {
        &self.core
    }

    /// The core behind the driver, to set up a state a script needs.
    #[must_use]
    pub fn core_mut(&mut self) -> &mut Core {
        &mut self.core
    }

    /// One event through the core at the clock's reading; its effects are
    /// logged and returned.
    pub fn step(&mut self, event: Event) -> Vec<Effect> {
        let now = self.now();
        self.steps += 1;
        let effects = self.core.handle(event, now);
        self.effects.extend(effects.iter().cloned());
        self.effects[self.effects.len() - effects.len()..].to_vec()
    }

    /// Jump the clock and hand the core its next deadline as a [`Event::Tick`]:
    /// a `Tick` at every deadline the core arms on the way, then one at the
    /// target, so a 3 s jump does not skip the 100 ms park retry or the 1 s
    /// `HOLD_ANSWER_S` ordering (rules R2.3, R2.5, S7; M11).
    pub fn advance(&mut self, by: Duration) -> Vec<Effect> {
        let target = self.now() + by;
        let mut effects = Vec::new();
        let mut last: Option<Instant> = None;
        while let Some(deadline) = self.core.next_deadline {
            if deadline > target || last.is_some_and(|at| deadline <= at) {
                break;
            }
            last = Some(deadline);
            self.offset = deadline - self.base;
            effects.extend(self.step(Event::Tick));
        }
        self.offset = target - self.base;
        effects.extend(self.step(Event::Tick));
        effects
    }

    /// Step the clock to the core's next deadline and `Tick` there; with
    /// nothing armed, do nothing (M11).
    pub fn advance_to_next_deadline(&mut self) -> Vec<Effect> {
        let Some(deadline) = self.core.next_deadline else {
            return Vec::new();
        };
        self.offset = deadline - self.base;
        self.step(Event::Tick)
    }

    /// How many events the driver has stepped, `Tick`s included (M11).
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// A request taking a turn (rule T2): the turn's id comes from the core's
    /// counter, as the actor's will.
    pub fn join(&mut self, model: ModelId) -> TurnId {
        let turn = self.core.next_turn();
        self.step(Event::Join(Join {
            turn,
            model,
            holds: true,
            own_generation: false,
            session: None,
            prefix: String::new(),
        }));
        turn
    }

    /// An effect task finishing (design.md §4.1).
    pub fn complete_op(&mut self, op: OpId, result: Result<OpResult, Outcome>) -> Vec<Effect> {
        self.step(Event::OpDone { op, result })
    }

    /// Every effect the driver has logged, in order.
    #[must_use]
    pub fn effects(&self) -> &[Effect] {
        &self.effects
    }

    /// Where the log stands now, for [`Driver::effects_since`].
    #[must_use]
    pub fn mark(&self) -> usize {
        self.effects.len()
    }

    /// The effects logged since `mark`.
    ///
    /// # Panics
    ///
    /// When `mark` is past the end of the log.
    #[must_use]
    pub fn effects_since(&self, mark: usize) -> &[Effect] {
        &self.effects[mark..]
    }

    /// Run the invariants over the core (design.md §4.7).
    ///
    /// # Panics
    ///
    /// When the core breaks an invariant, naming the violation.
    pub fn assert_invariants(&self) {
        if let Err(violation) = check_at(&self.core, self.now()) {
            panic!("the core broke an invariant: {violation:?}");
        }
    }
}

/// How many seeds the reference fuzz runs.
///
/// Python: `FUZZ_SEEDS = 50`, `serve/tests/test_router_fuzz.py` L196-210
/// (`docs/design-rules-cards-ram.md` §6). A harness bound, not a router rule,
/// so it sits with the driver and not in `bounds.rs`.
pub const FUZZ_SEEDS: u64 = 50;

/// How long a fuzzed chat request may take.
///
/// Python: the 10 s chat bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_CHAT_S: Duration = Duration::from_secs(10);

/// How long a fuzzed cards POST may take.
///
/// Python: the 2 s cards bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_CARDS_POST_S: Duration = Duration::from_secs(2);

/// How long a fuzzed settle may take.
///
/// Python: the 4 s settle bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_SETTLE_S: Duration = Duration::from_secs(4);

/// How long a fuzzed thread may run.
///
/// Python: the 15 s thread bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_THREAD_S: Duration = Duration::from_secs(15);

/// How long the final request of a fuzz run may take.
///
/// Python: the 10 s final bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_FINAL_S: Duration = Duration::from_secs(10);

/// How many cards a fuzz run reserves.
///
/// Python: the 2-card bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_CARDS: u32 = 2;
