//! The Core-level test driver: an ordered script of commands and events with
//! clock jumps (`docs/plan.md` §6, task I-A).
//!
//! One thread, no I/O: a [`Driver`] holds a [`Core`], a fake clock (a base
//! [`Instant`] plus an offset, so a script's jumps are exact) and the log of
//! every effect the core produced. A script is an ordered list of events; a
//! clock jump is an [`Driver::advance`], which arms the core's next deadline.

use std::time::{Duration, Instant};

use crate::core::invariants::check;
use crate::core::state::{Config, Core};
use crate::core::types::{Effect, Event, Join, ModelId, OpId, OpResult, Outcome, TurnId};

/// A `Core` with a clock and an effect log, for a test to drive.
#[derive(Debug)]
pub struct Driver {
    core: Core,
    base: Instant,
    offset: Duration,
    effects: Vec<Effect>,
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
        let effects = self.core.handle(event, now);
        self.effects.extend(effects.iter().cloned());
        self.effects[self.effects.len() - effects.len()..].to_vec()
    }

    /// Jump the clock and hand the core its next deadline as a [`Event::Tick`].
    pub fn advance(&mut self, by: Duration) -> Vec<Effect> {
        self.offset += by;
        self.step(Event::Tick)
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
        if let Err(violation) = check(&self.core) {
            panic!("the core broke an invariant: {violation:?}");
        }
    }
}
