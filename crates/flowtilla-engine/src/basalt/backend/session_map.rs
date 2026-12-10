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
    pass_spec_of(req, &PassWords::of_request(req))
}

/// The [`SessionSpec`] of ONE pass of a request (`LE1b` r1a, the shape of Python's per-pass
/// `engine.generate(prompt, cap, sampling, ...)`, S1918-1930): the pass's prompt ids replace the
/// request's own (`prompt + seg + extra`, S2258) while a `None` keeps it, the pass's cap is
/// `max_new`, and the keys are the request's `from_gen` words with `REPLY_KEY` = `reply_at`
/// (S2259), `GPROMPT_KEY` = `grammar_at` (S2261-2268, and `sampling_words` sends it only with a
/// grammar, sampling.rs 241-246) and each ban id REPLACING the request's own bias value with
/// -100.0 (Python's `bias[tid] = -100.0` over the request's dict copy, S2246-2248). The session
/// and its pin stay the request's own (the same session key gives the engine's prompt cache).
pub(super) fn pass_spec_of(req: &GenRequest, pass: &PassWords) -> Result<SessionSpec, EngineError> {
    let prompt = match &pass.prompt {
        Some(ids) => SessionPrompt::Ids(ids.iter().map(|&id| i64::from(id)).collect()),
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
    };
    let mut wire = from_gen(req, &[]);
    wire.reply = pass.reply_at.map(|at| Num::Int(i128::from(at)));
    wire.gprompt = pass.grammar_at.map(|at| Num::Int(i128::from(at)));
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
        kind: "engine_error".to_string(),
        message: message.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Step 0 guard (`LE1b` r1a): the whole [`SessionSpec`] of a plain text request - the text as
    /// the engine holds it (`TextPrompt` with empty spans/cuts and no clip, `session_map.rs`
    /// 70-77), the cap as given, no sampling words (empty, `sampling_words` 154-158), no
    /// session, no pin.
    #[test]
    fn spec_of_plain_text_request_is_pinned() {
        let req = GenRequest::text("hi".to_string(), 16);
        let Ok(spec) = spec_of(&req) else {
            panic!("a text request is supported");
        };
        assert_eq!(
            spec,
            SessionSpec {
                prompt: SessionPrompt::Text(TextPrompt {
                    body: b"hi".to_vec(),
                    plain: Vec::new(),
                    cuts: Vec::new(),
                    clip: false,
                }),
                max_new: 16,
                keys: String::new(),
                embeddings: None,
                session: None,
                pin_session: false,
            }
        );
    }

    /// Step 0 guard (`LE1b` r1a): an ids prompt with sampling words, a logit bias and a grammar -
    /// the ids as given (`session_map.rs` 69), and the `keys` in `sampling_words` order
    /// (sampling.rs 158-257): ` temperature=`, ` top_k=`, then ` logit_bias=` sorted by id with
    /// `%g` values (279-295), then ` grammar=` with the compact text verbatim (311-334).
    #[test]
    fn spec_of_sampling_bias_grammar_is_pinned() {
        let mut req = GenRequest::new(Prompt::Tokens(vec![7, 8]), 32);
        req.sampling.temperature = Some(0.7);
        req.sampling.top_k = Some(40);
        req.sampling.logit_bias = vec![(5, -1.0)];
        req.grammar = Some(r#"{"type":"object"}"#.to_string());
        let Ok(spec) = spec_of(&req) else {
            panic!("an ids request is supported");
        };
        assert_eq!(spec.prompt, SessionPrompt::Ids(vec![7, 8]));
        assert_eq!(spec.max_new, 32);
        assert_eq!(
            spec.keys,
            " temperature=0.7 top_k=40 logit_bias=5:-1 grammar={\"type\":\"object\"}"
        );
        assert_eq!(spec.embeddings, None);
        assert_eq!(spec.session, None);
        assert!(!spec.pin_session, "spec_of pins no session today (session_map.rs 87)");
    }

    /// Step 0 guard (`LE1b` r1a): the request's session key rides into the spec as it stands
    /// (`session_map.rs` 86, process.py:1455-1458), and `pin_session` stays `false` (87).
    #[test]
    fn spec_of_session_key_and_pin_are_pinned() {
        let mut req = GenRequest::text("go".to_string(), 8);
        req.session = Some("conv-1".to_string());
        let Ok(spec) = spec_of(&req) else {
            panic!("a text request is supported");
        };
        assert_eq!(spec.max_new, 8);
        assert_eq!(spec.keys, "");
        assert_eq!(spec.session.as_deref(), Some("conv-1"));
        assert!(!spec.pin_session, "spec_of pins no session today (session_map.rs 87)");
    }

    /// `LE1b` r1a: a continuation pass - `prompt + seg` ids (S2258) replace the prompt, `cap` is
    /// `max_new`, and `REPLY_KEY` (S2259) rides the keys as ` reply=N` (sampling.rs 247-250).
    #[test]
    fn pass_spec_of_continuation_sends_ids_and_reply() {
        let req = GenRequest::text("hi".to_string(), 8);
        let pass = PassWords {
            prompt: Some(vec![1, 2, 3]),
            cap: 64,
            ban_ids: Vec::new(),
            reply_at: Some(11),
            grammar_at: None,
        };
        let Ok(spec) = pass_spec_of(&req, &pass) else {
            panic!("a text request with an ids continuation is supported");
        };
        assert_eq!(spec.prompt, SessionPrompt::Ids(vec![1, 2, 3]));
        assert_eq!(spec.max_new, 64);
        assert_eq!(spec.keys, " reply=11");
    }

    /// `LE1b` r1a: the reasoning ban REPLACES the request's own value for a banned id
    /// (`bias[tid] = -100.0`, S2246-2248), never a second entry for it; the keys stay sorted.
    #[test]
    fn pass_spec_of_ban_replaces_the_requests_bias_value() {
        let mut req = GenRequest::new(Prompt::Tokens(vec![1]), 8);
        req.sampling.logit_bias = vec![(5, -0.5)];
        let pass = PassWords {
            prompt: None,
            cap: 8,
            ban_ids: vec![5, 9],
            reply_at: None,
            grammar_at: None,
        };
        let Ok(spec) = pass_spec_of(&req, &pass) else {
            panic!("an ids request is supported");
        };
        assert_eq!(spec.keys, " logit_bias=5:-100,9:-100");
        assert!(!spec.keys.contains("-0.5"), "the replaced value is gone: {}", spec.keys);
    }

    /// `LE1b` r1a: `GPROMPT_KEY` goes out ONLY with a grammar (`gp = if gram.is_empty() { "" }
    /// else {...}`, sampling.rs 241-246; Python sends the key only under `if has_grammar`,
    /// S2261-2268): a `grammar_at` on a grammarless request sends no ` gprompt` word.
    #[test]
    fn pass_spec_of_grammar_at_without_a_grammar_sends_nothing() {
        let req = GenRequest::text("hi".to_string(), 8);
        let pass = PassWords {
            prompt: None,
            cap: 8,
            ban_ids: Vec::new(),
            reply_at: None,
            grammar_at: Some(4),
        };
        let Ok(spec) = pass_spec_of(&req, &pass) else {
            panic!("a text request is supported");
        };
        assert_eq!(spec.keys, "");
    }

    /// `LE1b` r1a: with a grammar the ` gprompt=` word follows the ` grammar=` word
    /// (sampling.rs 241-254; S2261-2268).
    #[test]
    fn pass_spec_of_grammar_at_with_a_grammar_sends_gprompt() {
        let mut req = GenRequest::text("hi".to_string(), 8);
        req.grammar = Some(r#"{"type":"object"}"#.to_string());
        let pass = PassWords {
            prompt: None,
            cap: 8,
            ban_ids: Vec::new(),
            reply_at: None,
            grammar_at: Some(4),
        };
        let Ok(spec) = pass_spec_of(&req, &pass) else {
            panic!("a text request is supported");
        };
        assert_eq!(spec.keys, " grammar={\"type\":\"object\"} gprompt=4");
    }

    /// The word the DONE line writes in its `finish` slot.
    fn last_with_finish(finish: Option<&str>) -> Last {
        Last {
            finish: finish.map(str::to_string),
            ..Last::default()
        }
    }

    /// Brief test 1 (r2): a DONE whose `finish` is "error" maps to Python's grammar
    /// `EngineError` (basalt @ 0db0a4faa, serve/service.py 2130-2137) - so
    /// `session_run_steps.rs::finish` sends the Error terminal and no Done. The variant is the
    /// one `engine_error` already uses for `SessionError::Engine` (`Failed{None, "engine_error"}`):
    /// an engine-side fault of THIS request, not the request's fault (no HTTP 400).
    #[test]
    fn an_engine_done_error_ends_as_an_error_not_a_done() {
        match engine_end_error(&last_with_finish(Some("error"))) {
            Some(EngineError::Failed { status, kind, message }) => {
                assert_eq!(status, None, "the engine's own fault carries no HTTP status");
                assert_eq!(
                    kind, "engine_error",
                    "the same kind session_map's `engine_error` gives a `SessionError::Engine`"
                );
                assert_eq!(
                    message, "the grammar allowed no token to continue the reply; the engine log has the state",
                    "Python's grammar message verbatim (serve/service.py:2136)"
                );
            }
            other => panic!("an engine DONE 'error' must end the request as EngineError, got {other:?}"),
        }
    }

    /// Brief test 2 (r2): a DONE whose `finish` is "room" maps to Python's room `EngineError`
    /// (basalt @ 0db0a4faa, serve/service.py 2130-2137) - not the Stop `cost_of` writes today.
    #[test]
    fn an_engine_done_room_ends_as_an_error_not_a_done() {
        match engine_end_error(&last_with_finish(Some("room"))) {
            Some(EngineError::Failed { status, kind, message }) => {
                assert_eq!(status, None, "the engine's own fault carries no HTTP status");
                assert_eq!(
                    kind, "engine_error",
                    "the same kind session_map's `engine_error` gives a `SessionError::Engine`"
                );
                assert_eq!(
                    message,
                    "the KV pool had no room for this conversation to grow while every running request waited \
                     for room; the conversation is kept, so asking again continues it",
                    "Python's room message verbatim (serve/service.py:2133-2134)"
                );
            }
            other => panic!("an engine DONE 'room' must end the request as EngineError, got {other:?}"),
        }
    }

    /// Every other word keeps the Done path: `engine_end_error` says None for a finish word that
    /// is not "error" or "room", including the absent one `last_of_done` can leave on a partial tally.
    #[test]
    fn a_done_without_error_or_room_finish_has_no_engine_end_error() {
        for word in [None, Some("stop"), Some("length"), Some("cancel"), Some("unknown")] {
            assert!(
                engine_end_error(&last_with_finish(word)).is_none(),
                "a DONE finish {word:?} must still end the request as a Done"
            );
        }
    }
}
