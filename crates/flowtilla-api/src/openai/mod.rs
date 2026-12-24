//! The `OpenAI` chat API: the request's fields, the prompt, and the answer and
//! SSE shapes (single source, `docs/plan.md` §3, closing task C3; grown by
//! phase-2 task LC1, `docs/plan.md` §6).
//!
//! Python: `serve/handler.py` 1036-1083 `_openai` with `serve/frontend.py`'s
//! `openai_to_messages` and its `_object_list`/`_parts_of`/`_text_of`, and
//! `serve/api/openai.py`'s writers (`openai_collect` and the chunk writer). The
//! bodies here are those writers' text, byte for byte and key order for key
//! order, so a client sees the same bytes from either server.
//!
//! Translation only, as `docs/plan.md` §3 asks of this crate: no axum type, no
//! router state, no socket and no timeout. The HTTP that surrounds it - reading
//! the body under the payload cap and the socket deadline, the status line, the
//! `Retry-After`, the stream's channel and its write stall - stays in
//! `crates/flowtilla-server/src/routes/chat.rs`, which calls these.
//!
//! The module is split by the direction of the translation (LC1):
//!
//! * [`request`] - the chat body going down: the messages, the sampling, the
//!   stop strings, the cap, the tools and the choice, the response format and
//!   the grammar, the logprob ask, the reasoning words and the session key,
//!   every refusal in the Python's own words;
//! * [`response`] - the answer coming back: the collected `chat.completion`
//!   body and the finish-reason map;
//! * [`sse`] - the streamed answer: the chunk writer and the frames.
//!
//! `openai` stays the public path: this module root is the public entry, and
//! the three submodules below are its public halves. There is deliberately no
//! `pub use` re-export here: a re-export in the root is a root -> submodule use
//! edge the layer table (`tools/api-layers.toml`, `openai = ["errors"]`) does
//! not carry, and the table takes new entries only (task LC1). Callers name the
//! halves - `flowtilla_api::openai::request::...`, `::response::...`,
//! `::sse::...` - which is what `routes/chat.rs` does.

pub mod kobold;
pub mod request;
pub mod response;
pub mod sse;
