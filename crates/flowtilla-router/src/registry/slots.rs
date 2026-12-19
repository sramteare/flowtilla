//! The slots and the registry's state: one slot per configured model,
//! `starting` until its checks finish, then `ready` (its Service is on the
//! router) or `failed` (the reason is kept). Name resolution - the lookup
//! from a requested name to a `ModelId` - is the slot's own rule: a slot
//! answers to its listed name, its model file's name, and the names its
//! Service serves.
//!
//! `Registry` and everything that moves it stand here: the Python's whole
//! `Registry` class plus the registration pass of `server.py`. The answer
//! type the wait produces is [`super::wait`], what a pass leaves behind and
//! the start-up load failure's decision [`super::checks`] - pure data with no
//! back edge here, which is what keeps the module graph acyclic.
//!
//! Python: `serve/startup.py` (rule 12c): `Slot`, `Registry` whole;
//! `serve/router.py` L529-544, L567-576: `multi`, `registering`,
//! `starting_text`, `_front`, `await_model`, `shown`.

use std::time::Instant;

use crate::bounds::REGISTER_WAIT_S;
use crate::core::types::{Effect, IdSource, ModelId, TurnId};

use super::checks::Pass;
use super::wait::Await;

/// Where a slot stands: its model is `starting` (its checks have not finished),
/// `ready` (registered, the router serves it) or `failed` (the reason is kept).
///
/// Python: `startup.py` L17 `STARTING, READY, FAILED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    /// The model's start-up checks are still running.
    Starting,
    /// The model is registered: its id is on the router.
    Ready,
    /// The model's checks failed; `Slot::error` keeps the reason.
    Failed,
}

/// One configured model as the command line and config file name it:
/// `(name, model file name[, configured max_context])` of
/// `Registry.__init__`'s entries, in the config's order.
///
/// Python: an entry of `Registry(entries)` (`serve/startup.py` L52-55).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotEntry {
    /// The id `/v1/models` lists: the alias, else the model file's name.
    pub name: String,
    /// The model file's name, a request route too.
    pub file: String,
    /// The configured context, 0 where the config said none; the placeholder
    /// row reports it (rule 12c).
    pub max_context: u64,
}

impl SlotEntry {
    /// An entry with its configured context.
    #[must_use]
    pub fn new(name: impl Into<String>, file: impl Into<String>, max_context: u64) -> Self {
        Self {
            name: name.into(),
            file: file.into(),
            max_context,
        }
    }
}

impl From<(&str, &str)> for SlotEntry {
    /// An entry as the config wrote it without a context.
    fn from((name, file): (&str, &str)) -> Self {
        Self::new(name, file, 0)
    }
}

/// One configured model and where its start-up stands (rule 12c).
///
/// Python: `Slot` (`serve/startup.py` L37-49). The `model` id is reserved at
/// the registry's making, so a request that waits for this slot already knows
/// the id its `Join` will name once the slot is ready (`docs/design.md` §3.2:
/// ids come from the shared counter).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slot {
    /// The slot's position in the config's order.
    pub index: usize,
    /// The id `/v1/models` lists: the alias until the Service replaces it with
    /// the model's own name (`Registry.ready`).
    pub name: String,
    /// The model file's name, a request route too.
    pub file: String,
    /// The configured context, 0 where the config said none.
    pub max_context: u64,
    /// Where the start-up stands.
    pub state: SlotState,
    /// Why the checks failed, kept for the status and the refused request
    /// (`Slot.error`).
    pub error: Option<String>,
    /// The model this slot will register, reserved when the registry was made.
    pub model: ModelId,
    /// The names the registered Service serves on top of the slot's own
    /// (`svc.served_names()`, `serve/service.py` L165-171).
    pub names: Vec<String>,
}

impl Slot {
    /// True where a requested name names this model: the listed name, the
    /// model file's name, or one the Service says it serves.
    ///
    /// Rule 12c, `Slot.answers_to` (`serve/startup.py` L47-48).
    #[must_use]
    pub fn answers_to(&self, name: &str) -> bool {
        name == self.name || name == self.file || self.names.iter().any(|served| served == name)
    }
}

/// What one entry's engine check hands to the registration: the Service's own
/// name and the names it serves - what `Registry.ready(index, svc)` reads off
/// the Service in the Python (`svc.model`, `svc.served_names()`, rule 12c).
///
/// Python: the `Service` built by `build_model` (`serve/server.py` L417), as
/// far as the registry sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checked {
    /// `svc.model`: the name the model rows and the waiters' reasons carry.
    pub model: String,
    /// `svc.served_names()`: the request names the model answers to.
    pub names: Vec<String>,
}

impl Checked {
    /// A model that answers to its own name alone, beside the slot's file name
    /// the slot answers to anyway (rule 12c, `Slot.answers_to`).
    #[must_use]
    pub fn served(model: impl Into<String>) -> Self {
        let model = model.into();
        let names = vec![model.clone()];
        Self { model, names }
    }
}

/// What a parked request waits under: the requested name (the Python's
/// `Registry.wait` key, re-resolved on every wake - the real name of a model
/// whose file was not read yet can still arrive), or the reserved `ModelId`
/// the actor's gate holds a `Join` under (ids are reserved when the registry
/// is made, so an id names at most one slot, forever).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum WaitKey {
    /// The name the request asked for.
    Name(String),
    /// The model id the request's command named.
    Model(ModelId),
}

/// A request parked by [`Registry::await_model`](super::wait) or
/// [`Registry::await_model_id`]: its id, what it waits under, and the instant
/// its wait ran out.
///
/// Python: a thread standing in `Registry.wait` with its `end` deadline.
#[derive(Debug, Clone)]
pub(super) struct Waiter {
    /// The request's turn id, which its answer names.
    pub(super) turn: TurnId,
    /// The name or model id the request asked for.
    pub(super) key: WaitKey,
    /// When the wait gives up: `REGISTER_WAIT_S` after the request came
    /// (`Registry.wait`'s `end`, bound `REGISTER_WAIT_S`).
    pub(super) deadline: std::time::Instant,
}

/// Why a model did not start, as the start-up status names it.
///
/// Python: an entry of `Registry.status()["failed"]` (`serve/startup.py` L111).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedModel {
    /// The refused model's listed name.
    pub model: String,
    /// The reason its checks kept.
    pub error: Option<String>,
}

/// Where the registration stands, for `/v1/status` and the page.
///
/// Python: `Registry.status()` (`serve/startup.py` L106-111).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupStatus {
    /// Whether every slot has left `starting` (`Registry.done`).
    pub done: bool,
    /// How many models are configured.
    pub total: usize,
    /// How many have left `starting`.
    pub checked: usize,
    /// The refused models and their reasons, in the config's order.
    pub failed: Vec<FailedModel>,
}

impl StartupStatus {
    /// `"starting"` while the registration runs, `"ready"` once it is over -
    /// the Python's `state` of the same dict.
    #[must_use]
    pub fn state(&self) -> &'static str {
        if self.done {
            "ready"
        } else {
            "starting"
        }
    }
}

/// A model row of `/v1/models` for a slot with no Service: straight from the
/// config, with its state.
///
/// Python: `Registry.placeholder` (`serve/startup.py` L113-118) without the
/// `created` stamp, which is the HTTP layer's clock (task 6b). A `ready` slot
/// rows from its Service instead (`Router._row`), which is the model's own -
/// so [`Registry::rows`] answers the starting and refused ones only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRow {
    /// The listed name.
    pub id: String,
    /// `"model"`, as every model row says.
    pub object: &'static str,
    /// `"basalt"`, as every model row says.
    pub owned_by: &'static str,
    /// `"starting"` or `"failed"`.
    pub status_value: &'static str,
    /// The reason a `failed` row carries.
    pub status_error: Option<String>,
    /// The configured context, 0 where the config said none.
    pub n_ctx: u64,
}

/// The frame the page reads while the server is starting.
///
/// Python: `Router.starting_frame` (`serve/router.py` L620-623): the start-up
/// status and the model rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupFrame {
    /// Where the registration stands.
    pub startup: StartupStatus,
    /// The rows of the models not registered yet.
    pub models: Vec<ModelRow>,
}

/// The start-up registry: the configured models and their slots (rule 12c).
/// One owner, no locks: like the `Core`, it takes `now` as an argument and
/// waits for nothing of its own - the actor drives the registration and calls
/// [`Registry::tick`](super::wait) when a wait runs out.
///
/// Python: `Registry` (`serve/startup.py` L51-118) together with the registry
/// reads of `Router` (`serve/router.py` L529-544). The requests parked in
/// `waiters` are the Python's threads blocked in `Registry.wait`; the wake is
/// [`super::wait`], the check pass [`super::checks`].
#[derive(Debug)]
pub struct Registry {
    /// The configured models, in the config's order (`Registry.slots`).
    pub(super) slots: Vec<Slot>,
    /// Whether every slot has left `starting` (`Registry.done`).
    pub(super) done: bool,
    /// A failure of the whole start, not of one model: the server ends
    /// (`Registry.fatal`).
    pub(super) fatal: Option<String>,
    /// The first model registered: what the routes that need a model show
    /// (`Router._front`, set by `add_service`).
    pub(super) front: Option<usize>,
    /// The requests waiting for a slot to leave `starting`.
    pub(super) waiters: Vec<Waiter>,
}

impl Registry {
    /// The registry of `entries`, in the config's order: every slot starts
    /// `starting` and its model's id is reserved from `ids`, the counter the
    /// actor and the handlers share (`docs/design.md` §3.2).
    ///
    /// The server listens with this state already up: the page, `/v1/models`
    /// and the start-up status answer while every check still runs (rule 12c,
    /// `serve/startup.py` L1-4: "the server listens first").
    pub fn new(ids: &IdSource, entries: impl IntoIterator<Item = impl Into<SlotEntry>>) -> Self {
        let slots = entries
            .into_iter()
            .enumerate()
            .map(|(index, entry)| {
                let entry = entry.into();
                Slot {
                    index,
                    name: entry.name,
                    file: entry.file,
                    max_context: entry.max_context,
                    state: SlotState::Starting,
                    error: None,
                    model: ids.next_model(),
                    names: Vec::new(),
                }
            })
            .collect();
        Self {
            slots,
            done: false,
            fatal: None,
            front: None,
            waiters: Vec::new(),
        }
    }

    /// The registry of entries that already carry their model's id
    /// ([`Setup::startup_for`](crate::api::Setup::startup_for) over
    /// [`Setup::stage_model`](crate::api::Setup::stage_model)'s ids): the
    /// slots stand over the STAGED ids, so a `Join` for a staged model parks
    /// at its own slot and the READY registration installs the staged entry
    /// under it (`registry::on_registered`). No fresh reservation is drawn -
    /// one would book a second model per name, which is exactly what the
    /// Python's `add_service` avoids by joining the books only at READY
    /// (`serve/router.py` 699-713 @ basalt 0db0a4faa).
    pub fn with_ids(entries: impl IntoIterator<Item = (ModelId, SlotEntry)>) -> Self {
        let slots = entries
            .into_iter()
            .enumerate()
            .map(|(index, (model, entry))| Slot {
                index,
                name: entry.name,
                file: entry.file,
                max_context: entry.max_context,
                state: SlotState::Starting,
                error: None,
                model,
                names: Vec::new(),
            })
            .collect();
        Self {
            slots,
            done: false,
            fatal: None,
            front: None,
            waiters: Vec::new(),
        }
    }

    /// The slots, in the config's order.
    #[must_use]
    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }

    /// The slot answering to `name`, the first in the config's order
    /// (`Registry.slot_for`): the request route's lookup from a name to a
    /// slot, and through it to a `ModelId` (rule 12c).
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<usize> {
        self.slots.iter().position(|slot| slot.answers_to(name))
    }

    /// Where the registration stands (rule 12c, `Registry.status`).
    #[must_use]
    pub fn status(&self) -> StartupStatus {
        status_of(&self.slots, self.done)
    }

    /// Whether the start is still registering (rule 12c, `Router.registering`:
    /// `/health` answers `starting` while this holds).
    #[must_use]
    pub fn registering(&self) -> bool {
        !self.done
    }

    /// Whether every slot has left `starting` (`Registry.done`).
    #[must_use]
    pub fn done(&self) -> bool {
        self.done
    }

    /// The failure of the whole start, if there was one: the server ends
    /// (Python: `main()`'s loop raises on `registry.fatal` and returns 2).
    #[must_use]
    pub fn fatal(&self) -> Option<&str> {
        self.fatal.as_deref()
    }

    /// Whether more than one model is configured (`Router.multi`,
    /// `serve/router.py` L536-537): with one, a request that names no model
    /// goes to it; with several, it names nothing and the caller answers 404.
    #[must_use]
    pub fn multi(&self) -> bool {
        self.slots.len() > 1
    }

    /// The text the start-up 503 carries (rule 12c, `Router.starting_text`,
    /// `serve/router.py` L541-544).
    #[must_use]
    pub fn starting_text(&self) -> String {
        let status = self.status();
        format!(
            "the server is starting: {} of {} models checked; try again shortly",
            status.checked, status.total
        )
    }

    /// The model rows of the slots with no Service yet, in the config's order
    /// (`Router.models` with a registry, `serve/router.py` L600-602, over
    /// `Registry.placeholder`): a `ready` slot rows from its Service and is
    /// not answered here (task 6b reads the model for it).
    #[must_use]
    pub fn rows(&self) -> Vec<ModelRow> {
        self.slots
            .iter()
            .filter(|slot| slot.state != SlotState::Ready)
            .map(|slot| ModelRow {
                id: slot.name.clone(),
                object: "model",
                owned_by: "basalt",
                status_value: if slot.state == SlotState::Failed {
                    "failed"
                } else {
                    "starting"
                },
                status_error: slot.error.clone(),
                n_ctx: slot.max_context,
            })
            .collect()
    }

    /// The page's start-up frame (rule 12c, `Router.starting_frame`).
    #[must_use]
    pub fn frame(&self) -> StartupFrame {
        StartupFrame {
            startup: self.status(),
            models: self.rows(),
        }
    }

    /// What the routes that need a model show (rule 12c, `Router.front` and
    /// `Router.shown`): the first registered model, or the `ServerStarting`
    /// answer the HTTP layer maps to a 503 with `Retry-After` (rule R4.10) -
    /// `/metrics`, `/slots` and the rest of them hold for nothing else.
    #[must_use]
    pub fn shown(&self) -> Await {
        match self.front {
            Some(index) => Await::Proceed {
                model: self.slots[index].model,
            },
            None => Await::Starting {
                message: self.starting_text(),
            },
        }
    }

    /// Hold a request for `name` until that model is registered, at most
    /// `REGISTER_WAIT_S`: [`Await::Starting`] (the 503 with `Retry-After`)
    /// when it is not by then, [`Await::Failed`] when its checks failed,
    /// [`Await::Unknown`] for a name nothing answers to once all are checked
    /// (rule 12c, `Router.await_model` + `Registry.wait`).
    ///
    /// The Python blocks its handler thread inside `Registry.wait`'s loop;
    /// here the first round of that loop runs at once - the slot's state
    /// first, the finish after it - and what is still open stands parked.
    pub fn await_model(&mut self, name: &str, turn: TurnId, now: Instant) -> Await {
        if let Some(answer) = self.outcome_for(name) {
            return answer;
        }
        self.waiters.push(Waiter {
            turn,
            key: WaitKey::Name(name.to_string()),
            deadline: now + REGISTER_WAIT_S,
        });
        Await::Held
    }

    /// Hold a request whose command names model `model` until that slot
    /// registers, at most `REGISTER_WAIT_S`, answering like
    /// [`Registry::await_model`] - by the slot its reserved id names, since a
    /// `Join` reaches the actor as an id, not a name. The actor's gate stands
    /// between the handler's command and `Core::handle` (the core only ever
    /// sees the `Join` of a registered model); the answers it gets from here
    /// are `Proceed` (re-send the command), the two 503s, or `Unknown` for an
    /// id no slot carries - ids are reserved once, so one nothing carries can
    /// never arrive and is not worth parking.
    pub fn await_model_id(&mut self, model: ModelId, turn: TurnId, now: Instant) -> Await {
        if let Some(answer) = self.outcome_for_model(model) {
            return answer;
        }
        self.waiters.push(Waiter {
            turn,
            key: WaitKey::Model(model),
            deadline: now + REGISTER_WAIT_S,
        });
        Await::Held
    }

    /// When the earliest parked wait runs out, `None` with nothing parked:
    /// the beat the actor arms its timer at so a held wait is answered at its
    /// bound with no other event (the Python's `cv.wait_for` timeout).
    #[must_use]
    pub fn next_wait_deadline(&self) -> Option<Instant> {
        self.waiters.iter().map(|waiter| waiter.deadline).min()
    }

    /// The state to read while the registration runs: the slots, the finish
    /// and the fatal, as one value the actor publishes for the HTTP layer
    /// (which never mutates it - the actor is the registry's only owner). The
    /// parked waiters stay inside: an HTTP handler reads state, not requests.
    #[must_use]
    pub fn view(&self) -> StartupView {
        StartupView {
            slots: self.slots.clone(),
            done: self.done,
            fatal: self.fatal.clone(),
            front: self.front,
            waiting: self.waiters.len(),
        }
    }

    /// The first model registered stands: the slot leaves `starting` with the
    /// Service's names (`svc.model` and `svc.served_names()`), and the waiters
    /// wake (rule 12c, `Registry.ready` and `add_service`'s `_front`).
    pub fn ready(&mut self, index: usize, checked: Checked) -> Vec<(TurnId, Await)> {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.state = SlotState::Ready;
            slot.name = checked.model;
            slot.names = checked.names;
        }
        if self.front.is_none() {
            self.front = Some(index);
        }
        self.wake()
    }

    /// The slot's checks failed: the model is refused alone and the reason is
    /// kept (rule 12c, `Registry.failed` - the per-model refusal).
    pub fn failed(&mut self, index: usize, why: &str) -> Vec<(TurnId, Await)> {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.state = SlotState::Failed;
            slot.error = Some(why.to_string());
        }
        self.wake()
    }

    /// Every slot has left `starting`: the registration is over (rule 12c,
    /// `Registry.finish`) and a name nothing answers to is spent from now on.
    pub fn finish(&mut self) -> Vec<(TurnId, Await)> {
        self.done = true;
        self.wake()
    }

    /// A failure of the whole start, not of one model: the server ends
    /// (rule 12c, `Registry.abort` - Python `main()` returns 2 on `fatal`).
    pub fn abort(&mut self, why: &str) -> Vec<(TurnId, Await)> {
        self.fatal = Some(why.to_string());
        self.done = true;
        self.wake()
    }

    /// The actor's beat: the waits whose `REGISTER_WAIT_S` ran out answer
    /// with the start-up 503 (rule 12c, `Registry.wait`'s `left <= 0`
    /// outcome). The driver's clock jump followed by this call is the Python's
    /// condition-variable timeout. The loop's own order stands: a slot that
    /// left `starting` answers the waiter before its bound is looked at.
    pub fn tick(&mut self, now: Instant) -> Vec<(TurnId, Await)> {
        // The state and the finish answer first, as `Registry.wait` re-checks
        // them before its deadline on every wake.
        let mut answers = self.wake();
        let mut kept: Vec<Waiter> = Vec::new();
        for waiter in std::mem::take(&mut self.waiters) {
            if waiter.deadline <= now {
                answers.push((
                    waiter.turn,
                    Await::Starting {
                        message: self.starting_text(),
                    },
                ));
            } else {
                kept.push(waiter);
            }
        }
        self.waiters = kept;
        answers
    }

    /// How many requests stand waiting (the Python's blocked threads).
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.waiters.len()
    }

    /// Check each configured model with the engine and register it, in the
    /// config's order (rule 12c, `register()`): `check` is the entry's engine
    /// check - the adapter's probe in the running server, the test's stand-in
    /// for it - and answers with the Service's names or with the reason the
    /// model cannot be served.
    ///
    /// A model that fails is named on the log and refused alone (the Python's
    /// `refuse()` -> `registry.failed`); the others register. With none
    /// passing, the start gives up (`give_up("no model passed its checks")` ->
    /// `registry.abort`): the server ends on `fatal`, which `main()` answers 2.
    pub fn run_checks(&mut self, check: &mut dyn FnMut(&Slot) -> Result<Checked, String>) -> Pass {
        let mut effects: Vec<Effect> = Vec::new();
        let mut answers: Vec<(TurnId, Await)> = Vec::new();
        let mut served = false;
        for index in 0..self.slots.len() {
            match check(&self.slots[index]) {
                Ok(checked) => {
                    served = true;
                    answers.extend(self.ready(index, checked));
                }
                Err(why) => {
                    // refuse(): the model's own reason on stderr, and the slot
                    // fails while the others go on registering.
                    effects.push(Effect::Log {
                        line: format!("[server] error: model '{}': {}", self.slots[index].name, why),
                    });
                    answers.extend(self.failed(index, &why));
                }
            }
        }
        if served {
            answers.extend(self.finish());
        } else {
            // give_up(): no model passed its checks - the whole start fails.
            effects.push(Effect::Log {
                line: "[server] error: no model passed its checks".to_string(),
            });
            answers.extend(self.abort("no model passed its checks"));
        }
        Pass { effects, answers }
    }

    /// The wake of `Registry.wait`'s loop over every parked request: a slot
    /// that left `starting` answers by state, the finish answers the rest,
    /// and what is still open stands (`Registry.ready`/`failed`/`finish`'s
    /// `cv.notify_all()`).
    fn wake(&mut self) -> Vec<(TurnId, Await)> {
        let mut answers = Vec::new();
        let mut kept: Vec<Waiter> = Vec::new();
        for waiter in std::mem::take(&mut self.waiters) {
            let outcome = match &waiter.key {
                WaitKey::Name(name) => self.outcome_for(name),
                WaitKey::Model(model) => self.outcome_for_model(*model),
            };
            match outcome {
                Some(answer) => answers.push((waiter.turn, answer)),
                None => kept.push(waiter),
            }
        }
        self.waiters = kept;
        answers
    }

    /// The same loop body read through a model's reserved id: a slot carries
    /// its id from the registry's making, so the id names it through the
    /// rename `ready` does and an id no slot carries can never arrive.
    fn outcome_for_model(&self, model: ModelId) -> Option<Await> {
        match self.slots.iter().position(|slot| slot.model == model) {
            Some(index) => match self.slots[index].state {
                SlotState::Ready => Some(Await::Proceed { model }),
                SlotState::Failed => Some(Self::refused(&self.slots[index])),
                // A start finished over a slot still `starting` (an aborted
                // start): the Python's loop answers it `starting` too.
                SlotState::Starting if self.done => Some(Await::Starting {
                    message: self.starting_text(),
                }),
                SlotState::Starting => None,
            },
            None => Some(Await::Unknown),
        }
    }

    /// The loop body of `Registry.wait` without the timeout: `ready`,
    /// `failed`, and once `done` also `unknown` and a still-starting slot's
    /// `starting`. `None` keeps the request parked.
    fn outcome_for(&self, name: &str) -> Option<Await> {
        match self.lookup(name) {
            Some(index) => match self.slots[index].state {
                SlotState::Ready => Some(Await::Proceed {
                    model: self.slots[index].model,
                }),
                SlotState::Failed => Some(Self::refused(&self.slots[index])),
                SlotState::Starting if self.done => Some(Await::Starting {
                    message: self.starting_text(),
                }),
                SlotState::Starting => None,
            },
            None if self.done => Some(Await::Unknown),
            None => None,
        }
    }

    /// The refused model's answer: the Python's
    /// `ModelUnavailable(f"{slot.name} did not start: {slot.error}")`
    /// (`serve/router.py` L574).
    fn refused(slot: &Slot) -> Await {
        Await::Failed {
            message: format!(
                "{} did not start: {}",
                slot.name,
                slot.error.clone().unwrap_or_default()
            ),
        }
    }
}

/// Where the registration stands from its slots and its done word (rule 12c,
/// `Registry.status`, `serve/startup.py` L106-111): the one computation both
/// the registry and the published [`StartupView`] read, so the two can never
/// drift.
fn status_of(slots: &[Slot], done: bool) -> StartupStatus {
    StartupStatus {
        done,
        total: slots.len(),
        checked: slots.iter().filter(|slot| slot.state != SlotState::Starting).count(),
        failed: slots
            .iter()
            .filter(|slot| slot.state == SlotState::Failed)
            .map(|slot| FailedModel {
                model: slot.name.clone(),
                error: slot.error.clone(),
            })
            .collect(),
    }
}

/// The registry's state as one publishable value: what the routes read while
/// the server starts - the slots and their names (name resolution, rule 12c's
/// `Slot::answers_to`), the finish, the fatal, the front (`Router._front`)
/// and how many requests stand waiting. The actor publishes it every time the
/// registry moves and the HTTP layer only ever reads it, so the registry keeps
/// its one owner (`docs/design.md` §3.1) the way the sampler's last `Hw`
/// snapshot does (§3.4): a last value, never a lock.
///
/// Python: the `Router` reads `serve/router.py` L529-544 over
/// `serve/startup.py`'s `Registry`, which the handler thread shares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupView {
    /// The configured slots, in the config's order (`Registry.slots`).
    pub slots: Vec<Slot>,
    /// Whether every slot has left `starting` (`Registry.done`).
    pub done: bool,
    /// The failure of the whole start (`Registry.fatal`).
    pub fatal: Option<String>,
    /// The first registered model's slot (`Router._front`).
    pub front: Option<usize>,
    /// How many requests stand waiting (the Python's blocked threads).
    pub waiting: usize,
}

impl StartupView {
    /// The slot answering to `name` (`Registry.slot_for`): the route's lookup
    /// from a name to a slot - the listed name, the model file's name, or a
    /// name the registered Service serves (rule 12c, `Slot::answers_to`).
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<usize> {
        self.slots.iter().position(|slot| slot.answers_to(name))
    }

    /// The model the name resolves to (`Router.service_for` through
    /// `Registry.slot_for`): a slot of any state answers with its reserved id;
    /// a name nothing answers to with `None` - the caller's 404.
    #[must_use]
    pub fn model_of(&self, name: &str) -> Option<ModelId> {
        self.lookup(name).map(|index| self.slots[index].model)
    }

    /// Whether the start is still registering (rule 12c, `Router.registering`).
    #[must_use]
    pub fn registering(&self) -> bool {
        !self.done
    }

    /// Whether every slot has left `starting` (`Registry.done`).
    #[must_use]
    pub fn done(&self) -> bool {
        self.done
    }

    /// Where the registration stands (`Registry.status`, `serve/startup.py`
    /// L106-111): the figures `/health`'s start-up 503 carries under its
    /// `startup` field (`serve/handler.py` 561-562), read off the published
    /// state.
    #[must_use]
    pub fn status(&self) -> StartupStatus {
        status_of(&self.slots, self.done)
    }

    /// The failure of the whole start, if there was one (`Registry.fatal`).
    #[must_use]
    pub fn fatal(&self) -> Option<&str> {
        self.fatal.as_deref()
    }

    /// The text the start-up 503 carries (rule 12c, `Router.starting_text`).
    #[must_use]
    pub fn starting_text(&self) -> String {
        let checked = self
            .slots
            .iter()
            .filter(|slot| slot.state != SlotState::Starting)
            .count();
        format!(
            "the server is starting: {checked} of {} models checked; try again shortly",
            self.slots.len()
        )
    }

    /// The model the routes that need a model show (rule 12c, `Router.front`
    /// and `Router.shown`): the first registered model, or `None` - what the
    /// HTTP layer answers the start-up 503 with, the text of
    /// [`StartupView::starting_text`] and the `Retry-After` (rule R5.1:
    /// `shown()` runs first, 503 + Retry-After while starting).
    #[must_use]
    pub fn shown(&self) -> Option<ModelId> {
        self.front.map(|index| self.slots[index].model)
    }

    /// The first round of the Python's `Registry.wait` loop over this
    /// published state: the answer the name has now, or [`Await::Held`] for
    /// the reader to wait out on the wake-up, bounded by `REGISTER_WAIT_S`
    /// (`crates/flowtilla-server/src/routes`). The same decision as the
    /// owner's `outcome_for`: a reader never parks a request in the owner's
    /// registry, it re-looks when the published value moves.
    #[must_use]
    pub fn outcome_of(&self, name: &str) -> Await {
        match self.lookup(name) {
            Some(index) => match self.slots[index].state {
                SlotState::Ready => Some(Await::Proceed {
                    model: self.slots[index].model,
                }),
                SlotState::Failed => Some(Await::Failed {
                    message: format!(
                        "{} did not start: {}",
                        self.slots[index].name,
                        self.slots[index].error.clone().unwrap_or_default()
                    ),
                }),
                SlotState::Starting if self.done => Some(Await::Starting {
                    message: self.starting_text(),
                }),
                SlotState::Starting => None,
            },
            None if self.done => Some(Await::Unknown),
            None => None,
        }
        .unwrap_or(Await::Held)
    }
}
