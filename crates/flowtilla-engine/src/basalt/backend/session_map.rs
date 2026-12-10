//! What the session task reads OUT of the READY/INFO pair, one request and one `DONE`/`BDONE`, and
//! writes IN to the core vocabulary: [`facts_of`], [`spec_of`], [`claimed`], [`engine_error`] and
//! [`cost_of`] (brief `logs/briefs/la4-r3a-session-task.md` item 2, the 400-line rule split from
//! [`session_run`](super::session_run)).

use crate::backend::Ready;
use crate::basalt::sampling::{from_gen, sampling_words};
use crate::basalt::session::{
    BatchFacts, EngineFacts, InfoFacts, Prompt as SessionPrompt, SessionError, SessionSpec, TextPrompt,
};
use crate::basalt::wire::{Command, Last};
use crate::generate::{FinishReason, GenRequest, Prompt, Timings, Usage};
use crate::outcome::EngineError;

/// The [`EngineFacts`] of one READY/INFO pair (process.py:108-113, 391-399); `silence_s` is
/// the effective `ENGINE_SILENCE_S` (P74, `0.0` waits forever) the caller runs the cores
/// under ([`SilenceBounds::engine_silence_s`](super::session_task::SilenceBounds)).
pub(super) fn facts_of(ready: &Ready, can_stop: bool, silence_s: f64) -> EngineFacts {
    let word = |key: &str| {
        ready
            .info
            .get(key)
            .and_then(|value| value.parse::<i64>().ok())
            .unwrap_or(0)
    };
    let on = |key: &str| word(key) != 0;
    EngineFacts {
        can_stop,
        // The per-request STREAM_STALL_S / FIRST_TOKEN_S bounds of R3b stand beside it
        // (`session_run_bounds`), and the `SlotBoard::progress_at` mirror of `batch_progress`
        // (P558-559, P1757) is still to come - the stamp is wall-clock microseconds.
        silence_s,
        info: InfoFacts {
            text_prompt: on("text_prompt"),
            solo_any_slot: on("solo_any_slot"),
            slot0_solo: on("slot0_solo"),
        },
        eos_ids: ready
            .info
            .get("eos_ids")
            .map(|list| list.split(',').filter_map(|word| word.trim().parse().ok()).collect())
            .unwrap_or_default(),
        max_context: i64::from(ready.max_context),
        batch: BatchFacts {
            continuous: on("continuous"),
            slot_cache: on("slot_cache"),
            prefill_yield_media: on("prefill_yield_media"),
        },
        // `slot_ctx = int(info.get("slot_context") or 0) or self.max_context` (P1660): the slot's
        // OWN context whenever it is above 0, the engine's only when the word is 0 or missing -
        // never the larger of the two (fix run fb2 F6). An engine that takes no slots has no
        // slot context.
        slot_context: (word("batch_slots") > 0).then(|| {
            let own = word("slot_context");
            if own > 0 {
                own
            } else {
                i64::from(ready.max_context)
            }
        }),
    }
}

/// The [`SessionSpec`] of one request: ids as they came, a text prompt as the engine holds it, and
/// the sampling words of `from_gen` over an empty default set - the model file's own defaults are
/// the wiring's to hand in (the brief's "an empty default is fine here").
pub(super) fn spec_of(req: &GenRequest) -> Result<SessionSpec, EngineError> {
    let prompt = match &req.input {
        Prompt::Tokens(ids) => SessionPrompt::Ids(ids.iter().map(|&id| i64::from(id)).collect()),
        Prompt::Text(text) => SessionPrompt::Text(TextPrompt {
            // The `settle` clamp of `max_new` and the `plain`/`cut` spans are the glue's tokenizer
            // business (`batch.rs` module doc); the batched engine holds the text as it is.
            body: text.clone().into_bytes(),
            plain: Vec::new(),
            cuts: Vec::new(),
            clip: false,
        }),
        // The template is the adapter's, not the engine's (`docs/design.md` §5.1, plan §5).
        Prompt::Messages(_) => return Err(EngineError::Unsupported("generate from a message list")),
    };
    Ok(SessionSpec {
        prompt,
        max_new: i64::from(req.max_new),
        keys: sampling_words(&from_gen(req, &[])),
        embeddings: None,
        session: req.session.clone(),
        pin_session: false,
    })
}

/// The `slot_thread` stamp (P2003): the core that sends a run into a slot owns that slot's lines
/// from then on - `SGEN <slot>` (P1511-1515) and `BGEN <slot>` (P1660-1662).
pub(super) fn claimed(cmd: &Command) -> Option<usize> {
    let slot = match cmd {
        Command::SGen { slot, .. }
        | Command::SGenI { slot, .. }
        | Command::BGen { slot, .. }
        | Command::BGenI { slot, .. } => *slot,
        Command::Gen { .. }
        | Command::GenI { .. }
        | Command::GenT { .. }
        | Command::Prompt { .. }
        | Command::PromptI { .. }
        | Command::PMatch { .. }
        | Command::PFree { .. }
        | Command::Stop
        | Command::BStop { .. }
        | Command::BYield { .. }
        | Command::Vram(_)
        | Command::Sleep
        | Command::Wake
        | Command::Trace
        | Command::Enc(_)
        | Command::EncV { .. }
        | Command::Stats
        | Command::Quit => return None,
    };
    usize::try_from(slot).ok()
}

/// The [`EngineError`] of one core end: Python's `request_err` is the request's fault (an HTTP
/// 400) and its `EngineError` a 500 (`errors.py`: "a 500, not the request's fault"), while
/// `EngineSilent` and `EngineDied` are the process ending.
pub(super) fn engine_error(end: &SessionError) -> EngineError {
    match end {
        SessionError::Request { message, .. } => EngineError::Failed {
            status: Some(400),
            kind: "invalid_request_error".to_string(),
            message: message.clone(),
        },
        SessionError::Engine { message, .. } => EngineError::Failed {
            status: None,
            kind: "engine_error".to_string(),
            message: message.clone(),
        },
        SessionError::Silent(why) => EngineError::Died { note: why.clone() },
        SessionError::Died => EngineError::Died {
            note: "the engine process ended mid-request".to_string(),
        },
        SessionError::NoRoom { prompt, context } => EngineError::Failed {
            status: Some(400),
            kind: "context_no_room".to_string(),
            message: format!("{prompt} prompt tokens do not fit the {context} token context"),
        },
    }
}

/// What an `End(Done{last})` cost and how long it took: the `DONE`/`BDONE` fields the tally left
/// in `last` (`generate.rs`'s `Usage`/`Timings`: `generated`, `prompt_tokens`, `reused`,
/// `prompt_ms`, `decode_ms`; zeros where the engine reported none).
pub(super) fn cost_of(last: &Last) -> (FinishReason, Usage, Timings) {
    let whole = |count: Option<i64>| u32::try_from(count.unwrap_or(0)).unwrap_or(u32::MAX);
    let finish = match last.finish.as_deref() {
        Some("length") => FinishReason::Length,
        Some("cancel") => FinishReason::Cancel,
        Some("error") => FinishReason::Error,
        // `stop` - and any word the engine wrote that means no end of its own.
        _ => FinishReason::Stop,
    };
    (
        finish,
        Usage {
            prompt_tokens: whole(last.prompt_tokens),
            completion_tokens: whole(last.generated),
            cached_tokens: whole(last.reused),
            // IR-2: the engine's DONE line has no reasoning count (S2381 is the
            // Shaper's own `thinking_n`); the session takes it from the sink.
            reasoning_tokens: 0,
        },
        Timings {
            prompt_ms: last.prompt_ms.unwrap_or(0.0),
            generate_ms: last.decode_ms.unwrap_or(0.0),
        },
    )
}
