//! The Anthropic messages API (lane D, plan §6): the request going down and the
//! events coming back. Python: basalt @ 0db0a4faa serve/api/anthropic.py and
//! serve/frontend.py `anthropic_to_messages`.
//!
//! [`request`] is the messages body going down (LD1): the blocks, the tools, the
//! thinking ask, the cap and the stop strings as a `GenRequest`, every refusal in
//! the Python's own words. [`events`] and [`collect`] are the answer coming back
//! (LD2): the stream's frames and the collected message. Translation only, as
//! `docs/plan.md` §3 asks of this crate: no axum type, no router state.

pub mod collect;
pub mod events;
pub mod request;
