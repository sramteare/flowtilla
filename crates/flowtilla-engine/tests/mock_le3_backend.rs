//! LE3 run r1: `MockBackend` - the Rust `MockEngine` (LA6) as a `Backend` over
//! the LE1 sink: every engine token goes through the request's `TokenSink`
//! (`shaper_sinks` on the corpus's Qwen model) exactly as the Basalt session
//! pushes it (`src/basalt/backend/session_run_steps.rs` 192-212, end 269-296).
//! The engine replays scripts as token ids (`basalt @ 0db0a4faa,
//! serve/engine/mock.py` 1-82).
//!
//! The model kit is `data/shaping_le1/sink_units.rs` over the corpus's Qwen
//! dialect (`data/shaping_la7/shaper_dialect.rs`), as the LE1 crates load it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, Ready};
use flowtilla_engine::capabilities::MemoryModel;
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, FinishReason, GenEvent, GenStream, Lease, Prompt, Role, ToolCallDelta, Usage,
};
use flowtilla_engine::mock::backend::MockBackend;
use flowtilla_engine::mock::{MockEngine, MockOptions};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::shaping::shaper_sinks;

#[path = "mock_le3_backend/review.rs"]
mod review;
#[path = "mock_le3_backend/review_fixes.rs"]
mod review_fixes;
#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
#[path = "data/shaping_le1/sink_units.rs"]
mod sink_units;

#[path = "support/dialects.rs"]
mod dialects;
use sink_units::{
    base_req, budgetless_think_req, drive, end_tok, facts, ids, leaked_tok, model, sink_for, texts, tools,
};

/// The bound on every await: the mock answers without a GPU, so anything
/// slower is a hang.
const T: Duration = Duration::from_secs(10);

/// A whole written call: the LA8 `CALL_TEXT` (`shaping_la8_tool_calls.rs` 41-44)
/// with the `search` tool of the LE1 kit.
const CALL_TEXT: &str = concat!(
    "<tool_call>\n<function=search>\n<parameter=q>\n2+2\n</parameter",
    ">\n</function>\n</tool_call>"
);

/// The mock backend serving `script` through the Qwen shaper sinks.
fn backend_for(script: &str, opts: MockOptions) -> MockBackend {
    let tok = leaked_tok();
    let engine = Arc::new(MockEngine::from_scripts(&tok, &[script.to_string()], opts).expect("the script tokenizes"));
    MockBackend::new(engine, shaper_sinks(Arc::new(model(tok))))
}

/// What a driven stream says at its end.
#[derive(Debug)]
struct Ended {
    content: String,
    reasoning: String,
    calls: Vec<ToolCallDelta>,
    finish: FinishReason,
    usage: Usage,
    stop_sequence: Option<String>,
}

/// Read the stream to its `Done`, bounded throughout; every await timed.
async fn read_end(stream: &mut GenStream) -> Ended {
    let mut ended = Ended {
        content: String::new(),
        reasoning: String::new(),
        calls: Vec::new(),
        finish: FinishReason::Error,
        usage: Usage::default(),
        stop_sequence: None,
    };
    loop {
        let event = tokio::time::timeout(T, stream.next())
            .await
            .expect("the stream ends well inside the bound")
            .expect("the backend reports its end");
        match event {
            // IR-11: the mock sends no count; a count is not a reply token either way.
            GenEvent::Counted { .. } => {}
            GenEvent::Delta(delta) => {
                ended.content.push_str(&delta.content);
                ended.reasoning.push_str(&delta.reasoning);
                ended.calls.extend(delta.tool_calls);
            }
            GenEvent::Done {
                finish_reason,
                usage,
                stop_sequence,
                ..
            } => {
                ended.finish = finish_reason;
                ended.usage = usage;
                ended.stop_sequence = stop_sequence;
                return ended;
            }
            GenEvent::Error(err) => panic!("the mock failed the request: {err}"),
        }
    }
}

/// The process-less start, bounded: Ready at once with the engine's context.
async fn start(b: &MockBackend, generation: u64) -> Ready {
    tokio::time::timeout(
        T,
        b.start(
            &LaunchSpec::new("mock", "/packs/mock.gguf"),
            Generation(generation),
            Box::new(|_spawned| {}),
        ),
    )
    .await
    .expect("a process-less start waits on nothing")
    .expect("the mock starts")
}

/// The lease of the generation `start` just used.
fn lease(generation: u64) -> Lease {
    Lease { replica: 0, generation }
}

/// A plain script streams its text and the engine's end token ends it on Stop.
/// The appended end token never reaches the output: the Shaper's stop-id check
/// (`shaping/shaper_token.rs` 71) catches it before decode.
#[tokio::test]
async fn a_plain_script_streams_its_text_and_ends_on_stop() {
    let tok = leaked_tok();
    let b = backend_for("hello", MockOptions::default());
    let mut req = base_req();
    req.input = Prompt::Tokens(ids(tok, "q"));
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes a tokens prompt");
    let ended = read_end(&mut stream).await;
    assert_eq!(ended.content, "hello", "the script streamed as text");
    assert_eq!(ended.finish, FinishReason::Stop, "the end token ends the reply");
    assert_eq!(ended.usage.prompt_tokens, 1, "the ids prompt is the prompt");
    // 5 byte tokens of "hello" + the script's end token (mock.py appends it).
    assert_eq!(ended.usage.completion_tokens, 6, "the engine consumed its whole script");
    assert_eq!(ended.stop_sequence, None, "no stop string ended it");
}

/// A thinking script splits reasoning and content, and the sink's reasoning
/// count rides the usage (IR-2).
#[tokio::test]
async fn a_thinking_script_splits_reasoning_and_content() {
    let b = backend_for("<think>\nhmm\n</think>\n\nhi", MockOptions::default());
    let req = budgetless_think_req();
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes a text prompt");
    let ended = read_end(&mut stream).await;
    assert!(ended.reasoning.contains("hmm"), "the thinking is reasoning: {ended:?}");
    assert_eq!(ended.content, "hi", "the answer after the closed thinking");
    assert!(
        ended.usage.reasoning_tokens > 0,
        "the sink's thinking_n fills the usage: {:?}",
        ended.usage
    );
    assert_eq!(ended.finish, FinishReason::Stop);
}

/// A whole call of the offered tools ends the reply on `ToolCalls`.
#[tokio::test]
async fn a_tool_call_script_ends_on_tool_calls() {
    let b = backend_for(CALL_TEXT, MockOptions::default());
    let mut req = base_req();
    req.tools = tools();
    req.max_new = 256; // the call's text is longer than the unit cap (LA8 call_cfg)
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the tools request");
    let ended = read_end(&mut stream).await;
    let named: Vec<&ToolCallDelta> = ended.calls.iter().filter(|c| c.name.is_some()).collect();
    assert_eq!(named.len(), 1, "the one call announced itself once: {:?}", ended.calls);
    assert_eq!(named[0].name.as_deref(), Some("search"));
    let args: String = ended.calls.iter().map(|c| c.arguments.as_str()).collect();
    assert!(
        args.contains("2+2"),
        "the streamed fragments carry the argument: {:?}",
        ended.calls
    );
    assert_eq!(ended.finish, FinishReason::ToolCalls, "openai.py 150: whole and stop");
}

/// The cap stops the engine at `max_new` tokens and the reply ends on Length.
#[tokio::test]
async fn the_cap_ends_on_length() {
    let b = backend_for("the quick brown fox jumps over the lazy dog", MockOptions::default());
    let mut req = base_req();
    req.max_new = 3;
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the capped request");
    let ended = read_end(&mut stream).await;
    assert_eq!(ended.usage.completion_tokens, 3, "the engine answered its cap");
    assert_eq!(ended.finish, FinishReason::Length, "the cap is length, not stop");
}

/// A stop string cuts the content, stops the ENGINE early, and the reply keeps
/// the Stop word and its `stop_sequence`; the sink's stop is not a client cancel
/// (LE1 H1: it must not drop the sink's final Delta).
#[tokio::test]
async fn a_stop_string_stops_the_engine_and_keeps_stop() {
    let tok = leaked_tok();
    let b = backend_for("hello world", MockOptions::default());
    let mut req = base_req();
    req.stop = vec!["lo".to_string()];
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the stop request");
    let ended = read_end(&mut stream).await;
    // The script up to the stop string: "hello world"[..3] is what stays.
    assert_eq!(
        ended.content,
        "hello world"[..3],
        "the content is cut at the stop string"
    );
    assert_eq!(ended.finish, FinishReason::Stop, "the sink maps its stop to Stop");
    assert_eq!(
        ended.stop_sequence.as_deref(),
        Some("lo"),
        "the hit stop string rides the Done"
    );
    let script_len = u32::try_from(ids(tok, "hello world").len() + 1).unwrap(); // + the end token
    assert!(
        ended.usage.completion_tokens < script_len,
        "the engine stopped early: {:?} < {script_len}",
        ended.usage.completion_tokens
    );
    assert!(
        !stream.state().cancelled(),
        "a sink stop is not a client cancel: the producer's state stays uncancelled"
    );
}

/// A client cancel (delayed engine, cancel after the first delta) ends on
/// Cancel and stops the engine.
#[tokio::test]
async fn a_client_cancel_ends_on_cancel() {
    let opts = MockOptions {
        delay: Duration::from_millis(20),
        ..MockOptions::default()
    };
    let b = backend_for("hello world", opts);
    let req = base_req();
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the request");
    let first = tokio::time::timeout(T, stream.next())
        .await
        .expect("the delayed engine still speaks")
        .expect("a delta comes first");
    match first {
        GenEvent::Delta(_) => {}
        other @ (GenEvent::Done { .. } | GenEvent::Error(_) | GenEvent::Counted { .. }) => {
            panic!("the first event is a delta, not {other:?}")
        }
    }
    stream.cancel();
    let ended = read_end(&mut stream).await;
    assert_eq!(ended.finish, FinishReason::Cancel, "the client's cancel stands");
    assert!(
        ended.usage.completion_tokens < 12,
        "the cancel stopped the engine: {:?}",
        ended.usage.completion_tokens
    );
}

/// A Messages prompt is refused: the mock engine takes ids or text.
#[tokio::test]
async fn a_messages_prompt_is_refused() {
    let b = backend_for("hello", MockOptions::default());
    let mut req = base_req();
    req.input = Prompt::Messages(vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Text("hi".to_string())],
    )]);
    let outcome = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate answers at once");
    match outcome {
        Err(EngineError::Failed { status, kind, .. }) => {
            assert_eq!(status, Some(400), "a bad prompt is the request's fault");
            assert_eq!(kind, "invalid_request_error", "the OpenAI bad-request kind");
        }
        other => panic!("a messages prompt is refused, not {other:?}"),
    }
}

/// The capabilities, the at-once Ready, the pending exit and the usable reload.
#[tokio::test]
async fn capabilities_say_what_the_mock_can_do() {
    let b = backend_for("hello", MockOptions::default());
    let caps = b.capabilities();
    assert!(caps.can_unload, "the mock can be unloaded");
    assert!(
        !caps.can_park && !caps.can_sleep && !caps.can_vram,
        "no GPU memory to hold"
    );
    assert!(caps.tools, "the shaper parses calls");
    assert!(caps.token_prompts, "ids and text prompts");
    assert!(!caps.logprobs && !caps.grammar && !caps.vision && !caps.prompt_cache);
    assert_eq!(caps.memory_model, MemoryModel::MappedWeights, "nothing is held in RAM");
    assert!(caps.multi_card.is_empty(), "single card");

    let ready = start(&b, 7).await;
    assert_eq!(ready.max_context, 32768, "the engine's own context");

    let pending = tokio::time::timeout(Duration::from_millis(100), b.exited()).await;
    assert!(pending.is_err(), "exited stays pending until unload");
    tokio::time::timeout(T, b.unload())
        .await
        .expect("unload waits on nothing")
        .expect("the mock unloads");
    let exit = tokio::time::timeout(T, b.exited())
        .await
        .expect("the exit comes after unload");
    assert_eq!(exit.pid, 0, "no pid tree: the mock has no process");
    assert_eq!(exit.generation, Generation(7), "the exit echoes the started generation");

    // The engine stays usable: a new start, and the script still answers.
    start(&b, 8).await;
    let mut stream = tokio::time::timeout(T, b.generate(lease(8), base_req()))
        .await
        .expect("generate returns at once")
        .expect("the re-started mock takes the request");
    let ended = read_end(&mut stream).await;
    assert_eq!(ended.content, "hello", "the engine replays after a reload");
}

/// The backend feeds the SAME sink the LE1 kit drives directly: the kit's
/// `drive` over a `sink_for` sink and the backend's stream agree on the text.
#[tokio::test]
async fn the_backend_feeds_the_same_sink_the_kit_drives() {
    let tok = leaked_tok();
    let m = model(tok);
    let req = base_req();
    let mut sink = sink_for(&m, &req, facts());
    let mut deltas = drive(&mut *sink, tok, "hello");
    deltas.push(sink.push(end_tok(tok), None));
    let (want, want_reasoning) = texts(&deltas);
    let b = backend_for("hello", MockOptions::default());
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the request");
    let ended = read_end(&mut stream).await;
    assert_eq!(ended.content, want, "the same sink, the same content");
    assert_eq!(ended.reasoning, want_reasoning, "the same sink, the same reasoning");
}
