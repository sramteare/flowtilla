//! C1a round 3b run 2b-2: the continuation's `reply=` and the prompt's ids, against Python's own
//! `PromptText.ids()` on a REAL BPE.
//!
//! Python continues a reply at `base_len = len(prompt.ids())` (`basalt @ 0db0a4faa,
//! serve/service.py` 2257-2260): the second pass's `reply=` is that number and its prompt starts
//! with those ids. `data/le1b_r2/rendered_ids.rs` runs on `fake_bpe`, a byte-per-character
//! tokenizer, so there `reply=` is the byte count and says nothing about tokenization. The model
//! here carries the tiny Qwen4 tokenizer dir `crates/flowtilla-server/tests/data/lc5b_tok/` (byte
//! alphabet 0..255, the six type-3 specials 256..261, one merge `a b`), where a special is ONE id
//! and a prompt's ids are NOT its UTF-8 bytes.
//!
//! Every figure comes from `tests/data/le1b_r2/reply_golden.json` at run time - what
//! `tools/c1a_reply_fixtures.py` recorded from Python's `PromptText.ids()` (serve/prompt.py 45-53)
//! - so no id, no length and no text is typed into this file.
//!
//! (g2) is the corpus's second case, and the reference REFUSES it: the dir's one merge `a b` merges
//! to `ab`, which is not among its 262 vocabulary entries, so Python's tokenizer raises
//! `KeyError: BPE produced a token outside the vocabulary: 'ab'` for any piece holding the pair
//! (`tools/tokenizer.py` 273-281) and the port raises `BpeError::TokenOutsideVocab`
//! (`crates/flowtilla-models/src/bpe.rs` 557-565). The corpus records that refusal instead of ids,
//! and what is pinned here is the same refusal end to end: the background encode fails, the
//! continuation fails with the encoder's own text and pass 1 is the only run the engine saw.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use flowtilla_engine::basalt::render::{encode_rendered, render_text};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, Role};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::bpe::Bpe;

use super::rendered_ids::{messages_req, refusal, rendered_model, wait_for_runs, CTX, WORDS};
use crate::fixture::{collect, maker, Served, MAX_NEW};

/// The tiny Qwen4 tokenizer dir the server's lc5b kit runs on
/// (`crates/flowtilla-server/tests/data/lc5b_tok`, the pattern `basalt_c2_render_of.rs` 50-53 uses).
fn tokenizer_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-server/tests/data/lc5b_tok")
}

/// The lc5b tokenizer as a `Bpe`: its four sections, and `pre` off tokenizer.json's own `"pre"` -
/// or `"qwen35"` when it carries none, as `serve/server.py` 364's `tokenizer_of` does. Leaked for
/// the `&'static` `RenderModel.tok` is.
fn lc5b() -> &'static Bpe {
    let dir = tokenizer_dir();
    let read = |name: &str| {
        std::fs::read_to_string(dir.join(name)).unwrap_or_else(|why| panic!("the tokenizer dir holds {name}: {why}"))
    };
    let pre = serde_json::from_str::<serde_json::Value>(&read("tokenizer.json"))
        .unwrap_or_else(|why| panic!("tokenizer.json is JSON: {why}"))
        .get("pre")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("qwen35")
        .to_string();
    Box::leak(Box::new(
        Bpe::from_parts(&read("vocab.json"), &read("merges.txt"), &read("token_type.json"), &pre)
            .unwrap_or_else(|why| panic!("the lc5b sections build a Bpe: {why}")),
    ))
}

/// The golden corpus, read at run time: `tools/c1a_reply_fixtures.py`'s record of what Python's
/// `PromptText.ids()` answers for each case on that tokenizer.
fn golden() -> serde_json::Value {
    let path = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-engine/tests/data/le1b_r2/reply_golden.json"
    ));
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|why| panic!("the golden corpus is there at {}: {why}", path.display()));
    serde_json::from_str(&raw).unwrap_or_else(|why| panic!("the golden corpus is JSON: {why}"))
}

/// One case of the golden corpus by name.
fn case(name: &str) -> serde_json::Value {
    let corpus = golden();
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the golden corpus holds cases"));
    cases
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("the golden corpus holds {name}"))
        .clone()
}

/// One case's integer figure.
fn number(case: &serde_json::Value, key: &str) -> u64 {
    case[key]
        .as_u64()
        .unwrap_or_else(|| panic!("{}: {} is a number", case["name"], key))
}

/// One case's string figure.
fn string_of(case: &serde_json::Value, key: &str) -> String {
    case[key]
        .as_str()
        .unwrap_or_else(|| panic!("{}: {} is a string", case["name"], key))
        .to_string()
}

/// One case's ids.
fn ids_of(case: &serde_json::Value) -> Vec<u32> {
    case["ids"]
        .as_array()
        .unwrap_or_else(|| panic!("{}: ids is a list", case["name"]))
        .iter()
        .map(|id| {
            id.as_u64()
                .unwrap_or_else(|| panic!("{}: an id is a number", case["name"]))
        })
        .map(|id| u32::try_from(id).unwrap_or_else(|why| panic!("{}: an id fits a u32 ({why})", case["name"])))
        .collect()
}

/// The byte count of a `PROMPT` header line's second word, when it carries one.
fn prompt_count(head: &str) -> Option<usize> {
    head.split_whitespace().nth(1)?.parse().ok()
}

/// Every `PROMPT` of the recording, in order: its whole header line (to the `\n`) and the `nbytes`
/// body bytes that follow it. A body carries no trailing newline and newlines of its own, so the
/// recording is never split into lines first (the reader `tests/basalt_c2_chat_binary.rs`
/// 492-511 uses).
fn prompts(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    const HEAD: &[u8] = b"PROMPT ";
    let mut out = Vec::new();
    let mut at = 0usize;
    while let Some(found) = bytes[at..].windows(HEAD.len()).position(|window| window == HEAD) {
        let head_at = at + found;
        let Some(break_at) = bytes[head_at..].iter().position(|byte| *byte == b'\n') else {
            break;
        };
        let head = String::from_utf8_lossy(&bytes[head_at..head_at + break_at]).into_owned();
        let nbytes = prompt_count(&head).unwrap_or_else(|| panic!("a PROMPT header carries a byte count: {head:?}"));
        let body_at = head_at + break_at + 1;
        let body = bytes
            .get(body_at..body_at + nbytes)
            .unwrap_or_else(|| panic!("the recording ends inside the {nbytes}-byte body of {head:?}"))
            .to_vec();
        out.push((head, body));
        at = body_at + nbytes;
    }
    out
}

/// The offset the next command starts at when a well-formed `PROMPT` head stands at `at`: past its
/// header line and its `nbytes` body bytes, or `None` when no such head stands there.
fn prompt_span(bytes: &[u8], at: usize) -> Option<usize> {
    if !bytes[at..].starts_with(b"PROMPT ") {
        return None;
    }
    let break_at = bytes[at..].iter().position(|byte| *byte == b'\n')?;
    let head = String::from_utf8_lossy(&bytes[at..at + break_at]).into_owned();
    let n = prompt_count(&head)?;
    Some((at + break_at + 1 + n).min(bytes.len()))
}

/// The recording without every `PROMPT` head and its body bytes, split into lines: what is left
/// holds the engine's command lines.
fn command_lines(bytes: &[u8]) -> Vec<String> {
    let mut kept = Vec::with_capacity(bytes.len());
    let mut at = 0usize;
    while at < bytes.len() {
        if let Some(next) = prompt_span(bytes, at) {
            at = next;
        } else {
            kept.push(bytes[at]);
            at += 1;
        }
    }
    String::from_utf8_lossy(&kept).lines().map(str::to_string).collect()
}

/// The ids of the recording's `PROMPTI` lines, in order: a continued prompt goes to the engine as
/// ids (`process.py` 1880-1881), so this is the second pass's whole prompt - the golden ids, the
/// ids pass 1 generated and the close's extras.
fn continued_ids(bytes: &[u8]) -> Vec<Vec<u32>> {
    command_lines(bytes)
        .iter()
        .filter(|line| line.starts_with("PROMPTI "))
        .map(|line| {
            line["PROMPTI ".len()..]
                .split(',')
                .map(|id| {
                    id.parse()
                        .unwrap_or_else(|why| panic!("a PROMPTI id is a number ({why}): {line}"))
                })
                .collect()
        })
        .collect()
}

/// The `reply=<n>` word of a run line: the base length a continuation's prompt is counted from
/// (`sampling.rs` 247-250, S2259-2260).
fn reply_of(line: &str) -> i64 {
    line.split(' ')
        .find_map(|word| word.strip_prefix("reply="))
        .and_then(|count| count.parse().ok())
        .unwrap_or_else(|| panic!("a continued run carries `reply=`: {line}"))
}

/// The text the background encode of one request fails with on the lc5b tokenizer: the same render
/// and the same tokenizer the served model carries, so a failure is compared with the encoder's own
/// text and not with a typed one (as `rendered_ids.rs` 90-97's `encode_failure` does).
fn lc5b_refusal(request: &GenRequest) -> String {
    let model = rendered_model(lc5b());
    let (text, _cap) =
        render_text(&model, request, CTX).expect("the text path's render does not encode, so it takes this request");
    encode_rendered(&model, &text)
        .expect_err("the lc5b tokenizer refuses a prompt holding the dir's one merge")
        .to_string()
}

/// A golden case's own request, off its wire: the one user turn of its content and the cap it
/// asked for, thinking on and the gate (C) on - the request the reference rendered.
fn wire_request(golden: &serde_json::Value) -> GenRequest {
    let wire: serde_json::Value = serde_json::from_str(&string_of(golden, "request_wire"))
        .unwrap_or_else(|why| panic!("{}: the wire is JSON ({why})", golden["name"]));
    let content = wire["messages"][0]["content"]
        .as_str()
        .unwrap_or_else(|| panic!("{}: the wire's first turn is text", golden["name"]));
    let max_new = wire["max_tokens"]
        .as_u64()
        .unwrap_or_else(|| panic!("{}: the wire carries max_tokens", golden["name"]));
    assert_eq!(
        max_new,
        u64::from(MAX_NEW),
        "{}: the case asks the fixture's own cap",
        golden["name"]
    );
    let message = ChatMessage::new(Role::User, vec![ContentPart::Text(content.to_string())]);
    let mut request = GenRequest::new(Prompt::Messages(vec![message]), MAX_NEW);
    request.reasoning.thinking = true;
    request.render_ok = true;
    request
}

/// (g1) A rendered prompt on a REAL BPE continues at Python's own base length. The served model
/// carries the lc5b tokenizer, so the prompt's ids are not its UTF-8 bytes - the two `<|im_end|>`
/// and the trailing `<think>` are one id each - and the continuation says so: its `GEN` line
/// carries `reply=` of the golden `base_len` (S2257/S2260, service.py 2257-2260) and its `PROMPTI`
/// ids start with the golden `ids`, exactly that prefix. Pass 1's `PROMPT` is Python's own text and
/// its own header words (`PromptText.header_words()`, prompt.py 91-95).
#[tokio::test]
async fn a_rendered_prompt_continues_at_pythons_base_len() {
    let golden = case("hello_thinking");
    let want_ids = ids_of(&golden);
    let want_base = number(&golden, "base_len");
    let want_text = string_of(&golden, "text");
    let want_words = string_of(&golden, "header_words");
    let bytes: Vec<u32> = want_text.as_bytes().iter().map(|byte| u32::from(*byte)).collect();
    assert_eq!(want_base, want_ids.len() as u64, "the golden's base_len is len(ids)");
    assert_ne!(want_ids, bytes, "a real BPE does not answer a prompt's UTF-8 bytes");
    let engine = Served::tee_rendered(
        "reply-golden-hello",
        maker(""),
        &WORDS,
        Arc::new(rendered_model(lc5b())),
    );
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(messages_req(), 1).await;
    wait_for_runs(&engine, 2).await;
    let ended = collect(&mut stream).await;
    let recording = engine.recording();
    let runs = engine.runs();
    engine.unload().await;
    assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
    let text_prompts = prompts(&recording);
    assert_eq!(text_prompts.len(), 1, "pass 1 is the only text prompt: {runs:?}");
    let (head, body) = &text_prompts[0];
    assert_eq!(
        head,
        &format!("PROMPT {}{want_words}", body.len()),
        "the PROMPT header carries Python's own byte count and header words (prompt.py 91-95)"
    );
    assert_eq!(
        String::from_utf8_lossy(body),
        want_text,
        "the PROMPT body is Python's own text"
    );
    let second = runs
        .iter()
        .find(|line| line.contains("reply="))
        .unwrap_or_else(|| panic!("the continuation carries a `reply=`: {runs:?}"));
    assert_eq!(
        reply_of(second),
        i64::try_from(want_base).expect("the golden's base_len fits an i64"),
        "the continuation's `reply=` is Python's `len(prompt.ids())` (service.py 2257-2260): {runs:?}"
    );
    let continued = continued_ids(&recording);
    assert_eq!(continued.len(), 1, "ONE continued prompt went out: {runs:?}");
    assert!(
        continued[0].starts_with(&want_ids),
        "the continued prompt starts with Python's own ids, exactly that prefix: {:?} vs {want_ids:?}",
        continued[0]
    );
}

/// (g2) The corpus's second case - the `a b` merge and special text inside a user turn - and the
/// reference REFUSES it: the merge's product `ab` is outside the dir's 262-entry vocabulary, so
/// Python's tokenizer raises a `KeyError` and the corpus records that refusal instead of ids
/// (`"refused"`, no `"ids"`). What the port does with the same request is pinned here: the
/// background encode fails with the encoder's own text, the continuation fails the request on a 500
/// `server_error` carrying it, and pass 1 is the only run the engine saw - the lc5b twin of
/// `rendered_ids.rs` 225-249's (s3) on the junction tokenizer.
#[tokio::test]
async fn a_rendered_prompt_the_tokenizer_refuses_fails_its_continuation() {
    let golden = case("merge_and_specials");
    let refused = string_of(&golden, "refused");
    assert!(
        golden.get("ids").is_none(),
        "{}: the reference answered no ids for it ({refused})",
        golden["name"]
    );
    let request = wire_request(&golden);
    let why = lc5b_refusal(&request);
    let engine = Served::tee_rendered(
        "reply-golden-merge",
        maker(""),
        &WORDS,
        Arc::new(rendered_model(lc5b())),
    );
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(request, 1).await;
    let error = refusal(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    let EngineError::Failed { status, kind, message } = error else {
        panic!("the case the reference refuses ({refused}) fails the request: {error:?}")
    };
    assert_eq!(status, Some(500), "the encode's failure is the engine's own 500");
    assert_eq!(kind, "server_error", "the failure is the server's, not the request's");
    assert_eq!(
        message, why,
        "the request carries the tokenizer's own text, not a message of our own (Python: {refused})"
    );
    assert_eq!(runs.len(), 1, "the continuation never reaches the engine: {runs:?}");
}
