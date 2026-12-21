//! What the session task reads OUT of the READY/INFO pair, one request and one `DONE`/`BDONE`, and
//! writes IN to the core vocabulary: [`facts_of`], [`spec_of`], [`claimed`], [`engine_error`],
//! [`cost_of`] and [`engine_end_error`] (brief `logs/briefs/la4-r3a-session-task.md` item 2, the
//! 400-line rule split from [`session_run`](super::session_run); IR-1/2/9 r2 adds
//! [`engine_end_error`]).

use super::session_task::PassWords;
use crate::backend::Ready;
use crate::basalt::sampling::{from_gen, sampling_words, Num};
use crate::basalt::session::{
    BatchFacts, EngineFacts, InfoFacts, Prompt as SessionPrompt, SessionError, SessionSpec, TextPrompt,
};
use crate::basalt::wire::{Command, Last};
use crate::generate::{FinishReason, GenRequest, Prompt, Timings, Usage};
use crate::outcome::{EngineError, ENGINE_ERROR_KIND};

/// The [`EngineFacts`] of one READY/INFO pair (process.py:108-113, 391-399); `silence_s` is
/// the effective `ENGINE_SILENCE_S` (P74, `0.0` waits forever) the caller runs the cores
/// under ([`SilenceBounds::engine_silence_s`](super::session_task::SilenceBounds)).
/// `profile` is the wire profile picked at READY: `pmatch_turn` comes from
/// it here (never a hardcoded default — a V07 profile is strict, a V010
/// profile accepts `:turn`), and `media_cache` comes from the INFO word.
pub(super) fn facts_of(
    ready: &Ready,
    can_stop: bool,
    silence_s: f64,
    profile: &crate::basalt::wire_profile::WireProfile,
) -> EngineFacts {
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
            // From the wire profile picked at READY (see the fn doc).
            pmatch_turn: profile.pmatch_turn,
            // An INFO fact, read off the READY/INFO pair like the others.
            media_cache: on("media_cache"),
        },
        eos_ids: ready
            .info
            .get("eos_ids")
            .map(|list| list.split(',').filter_map(|word| word.trim().parse().ok()).collect())
            .unwrap_or_default(),
        max_context: i64::from(ready.max_context),
        // P399, P436, P447: a READY with a context names BOTH `max_context` and
        // `known_ctx` - one publish, the same figure (the two only part ways
        // across a failed restart, and a task's snapshot never outlives its
        // engine's READY).
        known_ctx: i64::from(ready.max_context),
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
        // The generation is the task's, not the READY's: `Task::new` stamps it.
        generation: 0,
    }
}

/// The [`SessionSpec`] of one request: ids as they came, a text prompt as the engine holds it, and
/// the sampling words of `from_gen` over an empty default set - the model file's own defaults are
/// the wiring's to hand in (the brief's "an empty default is fine here").
///
/// `own` is the session's own prompt for a text request (S round 1c, `Task::start`): the
/// `TextPrompt` the request's cap and clip were resolved into. When it is `Some`, the spec's
/// prompt is it; `None` keeps today's reading of `req.input`.
pub(super) fn spec_of(req: &GenRequest, own: Option<&SessionPrompt>) -> Result<SessionSpec, EngineError> {
    pass_spec_of(req, &PassWords::of_request(req), own)
}

/// The [`SessionSpec`] of ONE pass of a request (`LE1b` r1a, the shape of Python's per-pass
/// `engine.generate(prompt, cap, sampling, ...)`, S1918-1930): the pass's prompt ids replace the
/// request's own (`prompt + seg + extra`, S2258) while a `None` keeps it, the pass's cap is
/// `max_new`, and the keys are the request's `from_gen` words with `REPLY_KEY` = `reply_at`
/// (S2259), `GPROMPT_KEY` = `grammar_at` (S2261-2268, and `sampling_words` sends it only with a
/// grammar, sampling.rs 241-246) and each ban id REPLACING the request's own bias value with
/// -100.0 (Python's `bias[tid] = -100.0` over the request's dict copy, S2246-2248). The session
/// and its pin stay the request's own (the same session key gives the engine's prompt cache).
///
/// `own` is the session's own prompt for a text request (S round 1c): when `pass.prompt` is
/// `None` and `own` is `Some(p)`, the spec's prompt is `p.clone()` - the resolved text prompt
/// with its clip; a continuation's ids still replace it, and `None` keeps today's reading of
/// `req.input`.
pub(super) fn pass_spec_of(
    req: &GenRequest,
    pass: &PassWords,
    own: Option<&SessionPrompt>,
) -> Result<SessionSpec, EngineError> {
    let prompt = match &pass.prompt {
        Some(ids) => SessionPrompt::Ids(ids.iter().map(|&id| i64::from(id)).collect()),
        None => match own {
            Some(own) => own.clone(),
            None => match &req.input {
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
            },
        },
    };
    let mut wire = from_gen(req, &[]);
    wire.reply = pass.reply_at.map(|at| Num::Int(i128::from(at)));
    match &pass.prompt {
        // Pass 1 sends the request's own sampling, its grammar mark as the prompt assembly
        // settled it (basalt @ 0db0a4faa, serve/service.py L1868-1880).
        None => wire.gprompt = pass.grammar_at.map(|at| Num::Int(i128::from(at))),
        // `LE1b` r1d T3: a continuation under a grammar sets the mark only inside the extended
        // prompt and otherwise REMOVES it (L2262-2272: `if gprompt0 is not None and 0 <
        // gprompt0 < len(prompt)` set, `elif GPROMPT_KEY in sampling` drop); without a grammar
        // the block never runs and the sampling keeps what it had.
        Some(ids) => {
            if req.grammar.is_some() {
                wire.gprompt = pass
                    .grammar_at
                    .filter(|&at| at > 0 && usize::try_from(at).is_ok_and(|at| at < ids.len()))
                    .map(|at| Num::Int(i128::from(at)));
            }
        }
    }
    if !pass.ban_ids.is_empty() {
        let mut bias = wire.logit_bias.take().unwrap_or_default();
        for id in &pass.ban_ids {
            let id = i64::from(*id);
            match bias.iter_mut().find(|(banned, _)| *banned == id) {
                Some(entry) => entry.1 = -100.0,
                None => bias.push((id, -100.0)),
            }
        }
        wire.logit_bias = Some(bias);
    }
    Ok(SessionSpec {
        prompt,
        max_new: i64::from(pass.cap),
        keys: sampling_words(&wire),
        embeddings: None,
        session: req.session.clone(),
        pin_session: req.pin_session,
        last_slot: None,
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
        | Command::CacheClear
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
            kind: ENGINE_ERROR_KIND.to_string(),
            message: message.clone(),
        },
        SessionError::Silent(why) => EngineError::Died { note: why.clone() },
        SessionError::Died => EngineError::Died {
            note: "the engine process ended mid-request".to_string(),
        },
        SessionError::ContextOverflow {
            prompt,
            context,
            max_new,
            message,
            ..
        } => EngineError::ContextOverflow {
            prompt: *prompt,
            context: *context,
            max_new: *max_new,
            message: message.clone(),
        },
    }
}

/// What an `End(Done{last})` cost and how long it took: the `DONE`/`BDONE` fields the tally left
/// in `last` (`generate.rs`'s `Usage`/`Timings`: `generated`, `prompt_tokens`, `reused`,
/// `prompt_ms`, `decode_ms`; zeros where the engine reported none).
///
/// IR-1/2/9 r2: `finish` words "error" and "room" are not a finish at all here -
/// [`engine_end_error`] turns them into the request's `EngineError` before this runs, so the
/// words that reach the match are `length`, `cancel`, `stop` and whatever else the engine wrote.
pub(super) fn cost_of(last: &Last) -> (FinishReason, Usage, Timings) {
    let whole = |count: Option<i64>| u32::try_from(count.unwrap_or(0)).unwrap_or(u32::MAX);
    let finish = match last.finish.as_deref() {
        Some("length") => FinishReason::Length,
        Some("cancel") => FinishReason::Cancel,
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

/// The [`EngineError`] an `End(Done{last})` must turn into: `basalt @ 0db0a4faa,
/// serve/service.py 2130-2137` (see `sed -n 2126,2140p`) ends the request by raising
/// `EngineError(err)` when the last DONE's `finish` is "error" or "room"; every other word
/// (`stop`, `length`, `cancel`, anything unrecognised) returns `None` so the Done path stands.
///
/// The variant matches what [`engine_error`] already gives a `SessionError::Engine`: a definite
/// answer to THIS request, not the request's fault (no HTTP 400) and not the engine process
/// ending - `Failed { status: None, kind: "engine_error", message }`.
pub(super) fn engine_end_error(last: &Last) -> Option<EngineError> {
    let message = match last.finish.as_deref() {
        // serve/service.py 2133-2134 (the room branch of the `finish in ("error","room")` guard).
        Some("room") => Some(
            "the KV pool had no room for this conversation to grow while every running request waited \
             for room; the conversation is kept, so asking again continues it",
        ),
        // serve/service.py 2135-2136 (the else branch of the same guard).
        Some("error") => Some("the grammar allowed no token to continue the reply; the engine log has the state"),
        _ => None,
    }?;
    Some(EngineError::Failed {
        status: None,
        kind: ENGINE_ERROR_KIND.to_string(),
        message: message.to_string(),
    })
}

#[cfg(test)]
mod tests;
