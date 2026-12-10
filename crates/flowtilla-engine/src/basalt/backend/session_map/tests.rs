//! The unit tests of [`session_map`](super), moved out by the 400-line rule (`LE1b` r1c):
//! the `spec_of`/`pass_spec_of` word guards and the engine-end `finish` words.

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
