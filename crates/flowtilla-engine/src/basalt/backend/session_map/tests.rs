//! The unit tests of [`session_map`](super), moved out by the 400-line rule (`LE1b` r1c):
//! the `spec_of`/`pass_spec_of` word guards and the engine-end `finish` words.

use super::*;

fn profile(pmatch_turn: bool) -> crate::basalt::wire_profile::WireProfile {
    crate::basalt::wire_profile::WireProfile {
        protocol: if pmatch_turn {
            crate::basalt::wire_profile::ProtocolId::V010
        } else {
            crate::basalt::wire_profile::ProtocolId::V07
        },
        version: None,
        pmatch_turn,
        media_cache: false,
        fallback: false,
        unverified: false,
    }
}

fn ready_with(info: &[(&str, &str)]) -> Ready {
    Ready {
        slots: 2,
        max_context: 4096,
        info: info.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        capabilities: None,
    }
}

/// `facts_of` takes the wire profile: `pmatch_turn` follows it (V07 strict,
/// V010 accepts `:turn`), and `media_cache` follows the INFO word on every
/// profile — no hardcoded default in either direction.
#[test]
fn facts_of_takes_pmatch_turn_and_media_cache_from_profile_and_info() {
    let ready = ready_with(&[("media_cache", "1")]);
    assert!(facts_of(&ready, true, 300.0, &profile(true)).info.pmatch_turn);
    assert!(!facts_of(&ready, true, 300.0, &profile(false)).info.pmatch_turn);
    assert!(facts_of(&ready, true, 300.0, &profile(false)).info.media_cache);
    assert!(facts_of(&ready, true, 300.0, &profile(true)).info.media_cache);
    let ready = ready_with(&[("media_cache", "0")]);
    assert!(!facts_of(&ready, true, 300.0, &profile(true)).info.media_cache);
    let ready = ready_with(&[]);
    assert!(!facts_of(&ready, true, 300.0, &profile(true)).info.media_cache);
}

/// Step 0 guard (`LE1b` r1a): the whole [`SessionSpec`] of a plain text request - the text as
/// the engine holds it (`TextPrompt` with empty spans/cuts and no clip, `session_map.rs`
/// 70-77), the cap as given, no sampling words (empty, `sampling_words` 154-158), no
/// session, no pin.
#[test]
fn spec_of_plain_text_request_is_pinned() {
    let req = GenRequest::text("hi".to_string(), 16);
    let Ok(spec) = spec_of(&req, None) else {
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
            last_slot: None,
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
    let Ok(spec) = spec_of(&req, None) else {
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
    assert!(!spec.pin_session, "a request that pins nothing stays unpinned");
}

/// Step 0 guard (`LE1b` r1a): the request's session key rides into the spec as it stands
/// (`session_map.rs` 86, process.py:1455-1458), and the request's own pin rides with it
/// (CC1: `req.pin_session` into `SessionSpec.pin_session`, serve/service.py 1923-1927).
#[test]
fn spec_of_session_key_and_pin_are_pinned() {
    let mut req = GenRequest::text("go".to_string(), 8);
    req.session = Some("conv-1".to_string());
    let Ok(spec) = spec_of(&req, None) else {
        panic!("a text request is supported");
    };
    assert_eq!(spec.max_new, 8);
    assert_eq!(spec.keys, "");
    assert_eq!(spec.session.as_deref(), Some("conv-1"));
    assert!(!spec.pin_session, "the request pins nothing, so the spec pins nothing");
    req.pin_session = true;
    let Ok(spec) = spec_of(&req, None) else {
        panic!("a text request is supported");
    };
    assert!(spec.pin_session, "the request's pin flows through spec_of");
}

/// CC1: the pin flows through `pass_spec_of` too - every pass of a request carries the request's
/// own pin, as Python's per-pass `engine.generate(..., pin_session=...)` does (serve/service.py
/// 1923-1927 hands the same `pin_session` to every pass).
#[test]
fn pass_spec_of_carries_the_requests_pin() {
    let mut req = GenRequest::text("go".to_string(), 8);
    req.session = Some("conv-1".to_string());
    req.pin_session = true;
    let pass = PassWords {
        prompt: None,
        cap: 8,
        ban_ids: Vec::new(),
        reply_at: None,
        grammar_at: None,
    };
    let Ok(spec) = pass_spec_of(&req, &pass, None) else {
        panic!("a text request is supported");
    };
    assert_eq!(spec.session.as_deref(), Some("conv-1"));
    assert!(spec.pin_session, "the pass keeps the request's pin");
    let mut plain = GenRequest::text("go".to_string(), 8);
    plain.pin_session = false;
    let Ok(spec) = pass_spec_of(&plain, &pass, None) else {
        panic!("a text request is supported");
    };
    assert!(!spec.pin_session, "a request that pins nothing stays unpinned");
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
    let Ok(spec) = pass_spec_of(&req, &pass, None) else {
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
    let Ok(spec) = pass_spec_of(&req, &pass, None) else {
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
    let Ok(spec) = pass_spec_of(&req, &pass, None) else {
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
    let Ok(spec) = pass_spec_of(&req, &pass, None) else {
        panic!("a text request is supported");
    };
    assert_eq!(spec.keys, " grammar={\"type\":\"object\"} gprompt=4");
}

/// `LE1b` r1d T3: the words of one pass over a grammar request (`{"type":"object"}`), its
/// prompt the ids `prompt` (a continuation) or the request's own (`None`, pass 1).
fn grammar_pass(prompt: Option<Vec<u32>>, grammar_at: Option<u32>, grammar: bool) -> String {
    let mut req = GenRequest::new(Prompt::Tokens(vec![7, 8]), 8);
    if grammar {
        req.grammar = Some(r#"{"type":"object"}"#.to_string());
    }
    let pass = PassWords {
        prompt,
        cap: 8,
        ban_ids: Vec::new(),
        reply_at: None,
        grammar_at,
    };
    let Ok(spec) = pass_spec_of(&req, &pass, None) else {
        panic!("an ids request is supported");
    };
    spec.keys
}

/// T3 branch 1: pass 1 sends the request's own sampling untouched (basalt @ 0db0a4faa,
/// serve/service.py L1868-1880 settle pass 1's `GPROMPT_KEY` before the loop; L2257-2272 only
/// rewrite it on a continuation): the first pass's grammar mark goes out as given.
#[test]
fn the_first_pass_keeps_the_requests_gprompt() {
    assert_eq!(
        grammar_pass(None, Some(1), true),
        " grammar={\"type\":\"object\"} gprompt=1"
    );
}

/// T3 branch 2: a continuation whose offset lies inside the extended prompt sets it
/// (L2269-2270 `if gprompt0 is not None and 0 < gprompt0 < len(prompt)`).
#[test]
fn a_continuation_inside_its_prompt_sets_gprompt() {
    assert_eq!(
        grammar_pass(Some(vec![1, 2, 3, 4, 5]), Some(3), true),
        " grammar={\"type\":\"object\"} gprompt=3"
    );
}

/// T3 branch 3: a continuation with no offset (`gprompt0 = None`, L2267-2268) under a grammar
/// REMOVES the key (L2271-2272 `elif GPROMPT_KEY in sampling`).
#[test]
fn a_continuation_without_an_offset_removes_gprompt() {
    assert_eq!(
        grammar_pass(Some(vec![1, 2, 3, 4, 5]), None, true),
        " grammar={\"type\":\"object\"}"
    );
}

/// T3 branch 4: an offset NOT inside the extended prompt (`gprompt0 >= len(prompt)`) fails
/// L2269's `0 < gprompt0 < len(prompt)` and the key is removed (L2271-2272).
#[test]
fn a_continuation_offset_outside_its_prompt_removes_gprompt() {
    assert_eq!(
        grammar_pass(Some(vec![1, 2, 3]), Some(3), true),
        " grammar={\"type\":\"object\"}",
        "len(prompt) = 3: 3 < 3 is false"
    );
    assert_eq!(
        grammar_pass(Some(vec![1, 2, 3]), Some(9), true),
        " grammar={\"type\":\"object\"}",
        "9 lies past the 3-id prompt"
    );
}

/// T3 branch 5: without a grammar the block of L2262-2272 never runs - the continuation's
/// sampling carries no `GPROMPT_KEY` word whatever the offset says.
#[test]
fn a_continuation_without_a_grammar_leaves_gprompt_alone() {
    assert_eq!(grammar_pass(Some(vec![1, 2, 3, 4, 5]), Some(3), false), "");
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
