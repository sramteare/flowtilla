//! The answer a start-up request gets (rule 12c). The Python blocks the
//! handler's thread in `Registry.wait` for at most `REGISTER_WAIT_S` and then
//! `await_model` raises `ServerStarting` - the 503 with `Retry-After` - or
//! `ModelUnavailable` with the refused model's reason; a name nothing answers
//! to once every slot is checked is the caller's 404. The state machine that
//! produces these answers - the park, the wake, the bound - is
//! [`super::slots::Registry`]'s; this module is the answer itself and the two
//! reads the HTTP layer (task 6b) needs to map it.
//!
//! Python: `serve/router.py` L529-533 and L567-576 (`await_model`, `front`,
//! `shown`) and the `ServerStarting`/`ModelUnavailable` arms of
//! `serve/handler.py`.

use std::time::Duration;

use crate::bounds::RETRY_AFTER_S;
use crate::core::types::{Effect, ModelId, Outcome, Reply};

/// What `Router.await_model` does with a request (rule 12c,
/// `serve/router.py` L567-576): lets it through, holds it, or answers it with
/// one of the two start-up errors (or, after the finish, with the caller's
/// 404). The same answer closes a parked wait.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Await {
    /// The model is registered (rule 12c, `await_model` returning well): the
    /// request's `Join` names `model`; the Python continues to `service_for`.
    Proceed {
        /// The model the name resolved to.
        model: ModelId,
    },
    /// The request stands waiting for its slot (the Python is blocked in
    /// `Registry.wait`); [`super::slots::Registry::tick`] or a registration
    /// answers it.
    Held,
    /// `ServerStarting` (`serve/engine/errors.py`): the 503 the HTTP layer
    /// answers with `Retry-After` (rule 12c's bound, or the finish finding the
    /// slot still `starting` after an aborted start).
    Starting {
        /// The start-up text: how many models are checked of how many.
        message: String,
    },
    /// `ModelUnavailable`: the model's checks failed; the 503 carries its
    /// reason and no `Retry-After` (rule 12c, `serve/router.py` L574:
    /// `f"{slot.name} did not start: {slot.error}"`).
    Failed {
        /// The refused model's reason.
        message: String,
    },
    /// No slot answers to the name once every slot has been checked: the
    /// request is the caller's 404 (rule 12c, `Registry.wait`'s `unknown` and
    /// `await_model`'s early return, `serve/router.py` L570-571).
    Unknown,
}

impl Await {
    /// The `Retry-After` the answer carries (rule R4.10, `RETRY_AFTER_S`):
    /// only the start-up 503 has one - a refused model asks for no retry.
    #[must_use]
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Starting { .. } => Some(Duration::from_secs(RETRY_AFTER_S)),
            Self::Proceed { .. } | Self::Held | Self::Failed { .. } | Self::Unknown => None,
        }
    }

    /// The `Reply` the HTTP layer maps (task 6b): both start-up answers arrive
    /// as `Outcome::ModelUnavailable`, which `flowtilla-api` answers 503
    /// `server_error` with the text as it is (`serve/handler.py` L872-873);
    /// `retry_after` says whether the header stands with it. The answers that
    /// are not errors - the request going on, standing, or the caller's 404 -
    /// are not replies.
    #[must_use]
    pub fn reply(&self) -> Option<Effect> {
        match self {
            Self::Starting { message } | Self::Failed { message } => Some(Effect::Reply(Reply::Error {
                error: Outcome::ModelUnavailable {
                    message: message.clone(),
                },
            })),
            Self::Proceed { .. } | Self::Held | Self::Unknown => None,
        }
    }
}
