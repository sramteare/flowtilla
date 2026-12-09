//! The Anthropic messages API (lane D, plan §6): the request going down and the
//! events coming back. Python: basalt @ 0db0a4faa serve/api/anthropic.py and
//! serve/frontend.py `anthropic_to_messages`.

pub mod collect;
pub mod events;
