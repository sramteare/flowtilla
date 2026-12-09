//! LC5: `ToolCallDelta.id` and `.name` are "set on the call's first fragment"
//! (`generate.rs` L166-178; Python `serve/api/openai.py` L132-145), but some
//! upstreams repeat them on every fragment, and a consumer following the
//! contract then sees the same call named again per piece. The stream loop
//! normalises each chunk through `keep_firsts_only` (`openai_child::stream`)
//! before passing the delta on; `parse_chunk` stays stateless.
//!
//! The end-to-end half drives `forward` against the scripted fake
//! (`tests/fake_openai/fake.rs`), the same harness `openai_child_lb3.rs` uses.
//! The shared fake also serves other test binaries; nothing of it may read as
//! dead code here, so the tests below touch every part of it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "fake_openai/fake.rs"]
mod fake;

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Resp, Route, Step};
use flowtilla_engine::generate::{
    channel, ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, GenStream, Prompt, Role, ToolCallDelta,
};
use flowtilla_engine::openai_child::stream::{forward, keep_firsts_only};
use flowtilla_engine::outcome::EngineError;

async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .expect("the test stayed inside its bound")
}

fn chat_req() -> GenRequest {
    GenRequest {
        input: Prompt::Messages(vec![ChatMessage {
            role: Role::User,
            content: vec![ContentPart::Text("hi".to_string())],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }]),
        max_new: 16,
        ..GenRequest::text(String::new(), 0)
    }
}

async fn collect_until_terminal(stream: &mut GenStream) -> Vec<GenEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let terminal = matches!(event, GenEvent::Done { .. } | GenEvent::Error(_));
        events.push(event);
        if terminal {
            break;
        }
    }
    events
}

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

const EAGER_HEAD: Duration = Duration::from_secs(30);

fn spawn_forward(
    port: u16,
    req: &GenRequest,
    producer: flowtilla_engine::generate::Producer,
    stall: Duration,
    head: Duration,
) -> tokio::task::JoinHandle<()> {
    let req = std::sync::Arc::new(req.clone());
    tokio::spawn(async move {
        forward(addr(port), "m", &req, producer, stall, head).await;
    })
}

fn sse(json: &str) -> Step {
    Step::Chunk(format!("data: {json}\n\n").into_bytes())
}

fn tool_fragment(index: u32, id: &str, name: &str, arguments: &str) -> String {
    format!(
        r#"{{"choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":{index},"id":"{id}","function":{{"name":"{name}","arguments":"{arguments}"}}}}]}}}}]}}"#
    )
}

/// The fragments' `id`/`name` as the consumer saw them, plus the joined
/// argument text and the piece count.
fn tool_view(events: &[GenEvent]) -> (Vec<String>, Vec<String>, String, usize) {
    let (mut ids, mut names, mut arguments) = (Vec::new(), Vec::new(), String::new());
    let mut pieces = 0;
    for event in events {
        if let GenEvent::Delta(delta) = event {
            for c in &delta.tool_calls {
                pieces += 1;
                if let Some(id) = &c.id {
                    ids.push(id.clone());
                }
                if let Some(name) = &c.name {
                    names.push(name.clone());
                }
                arguments.push_str(&c.arguments);
            }
        }
    }
    (ids, names, arguments, pieces)
}

// ------------------------------------------------------------ keep_firsts_only

fn call(index: u32, id: &str, name: &str, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: Some(id.to_string()),
        name: Some(name.to_string()),
        arguments: arguments.to_string(),
    }
}

fn stripped(index: u32, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: None,
        name: None,
        arguments: arguments.to_string(),
    }
}

#[test]
fn keep_firsts_only_passes_id_and_name_once_per_index() {
    // Three chunks as a repeating upstream sends them: index 0 carries id
    // "c1" and name "f" on all three; index 1 opens on the second chunk
    // ("its own first fragment", keeping its own id and name) and repeats
    // on the third.
    let mut seen = BTreeSet::new();
    let mut chunks = vec![
        vec![call(0, "c1", "f", "{\"q\":")],
        vec![call(0, "c1", "f", " \"x\""), call(1, "c2", "g", "{}")],
        vec![call(0, "c1", "f", "}"), call(1, "c2", "g", "")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut seen, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![call(0, "c1", "f", "{\"q\":")],
            vec![stripped(0, " \"x\""), call(1, "c2", "g", "{}")],
            vec![stripped(0, "}"), stripped(1, "")],
        ],
        "only each index's first fragment keeps its id and name; arguments pass unchanged"
    );
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        vec![0, 1],
        "both indexes are marked seen"
    );
}

// ------------------------------------------------------------------- forward

#[tokio::test]
async fn forward_passes_tool_call_id_and_name_only_on_the_first_fragment() {
    let run = async {
        // A repeating upstream: every fragment of index 0 carries id "c1"
        // and name "f" - the shape some upstreams send, against the contract
        // that only the first fragment names the call.
        let steps = vec![
            Step::SseHead(200),
            sse(&tool_fragment(0, "c1", "f", r#"{\"q\":"#)),
            sse(&tool_fragment(0, "c1", "f", r#"\"x\""#)),
            sse(&tool_fragment(0, "c1", "f", "}")),
            sse("[DONE]"),
        ];
        // A GET route the completions call must never take.
        let f = start(vec![
            Route::post("/v1/chat/completions", vec![steps]),
            Route::get(
                "/health",
                vec![vec![Step::Send(Resp {
                    status: 200,
                    headers: Vec::new(),
                    body: b"ok".to_vec(),
                })]],
            ),
        ]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        let (ids, names, arguments, pieces) = tool_view(&events);
        assert_eq!(pieces, 3, "every fragment still reaches the consumer");
        assert_eq!(ids, vec!["c1".to_string()], "the id rides the first fragment only");
        assert_eq!(names, vec!["f".to_string()], "the name rides the first fragment only");
        assert_eq!(arguments, "{\"q\":\"x\"}", "the argument pieces join whole");
        match events.last().expect("a terminal event") {
            GenEvent::Done { finish_reason, .. } => {
                assert_eq!(*finish_reason, FinishReason::Stop, "[DONE] finishes");
            }
            GenEvent::Error(e) => panic!("errored: {e}"),
            GenEvent::Delta(_) => panic!("delta last"),
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        // One recorded POST, the child_chat_body JSON with the JSON headers;
        // the decoy GET route was never taken.
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "one request");
        assert_eq!(seen[0].method, "POST");
        assert_eq!(seen[0].path, "/v1/chat/completions");
        assert!(seen[0].query.is_empty(), "no query string");
        assert!(
            String::from_utf8_lossy(&seen[0].body).contains("max_tokens"),
            "the recorded POST is the request body"
        );
        assert!(
            seen[0]
                .headers
                .contains(&("content-type".to_string(), "application/json".to_string())),
            "content type: {:?}",
            seen[0].headers
        );
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_leaves_a_normal_stream_untouched() {
    let run = async {
        // The recorded llama.cpp stream: no tool calls at all, so the
        // normalisation passes it through exactly as `parse_chunk` gave it.
        let resp = fixture("llama_server/chat_stream_ok.sse");
        let f = start(vec![Route::post("/v1/chat/completions", vec![sse_steps(&resp)])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        let content: String = events
            .iter()
            .map(|e| match e {
                GenEvent::Delta(d) => d.content.clone(),
                GenEvent::Done { .. } | GenEvent::Error(_) => String::new(),
            })
            .collect();
        assert_eq!(content, "Hello!", "deltas in order, untouched");
        let (ids, names, _, pieces) = tool_view(&events);
        assert!(ids.is_empty() && names.is_empty() && pieces == 0, "no tool calls");
        match events.last().expect("a terminal event") {
            GenEvent::Done { finish_reason, .. } => assert_eq!(*finish_reason, FinishReason::Stop),
            GenEvent::Error(e) => panic!("errored: {e}"),
            GenEvent::Delta(_) => panic!("delta last"),
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_passes_the_first_fragment_before_an_early_close() {
    let run = async {
        // One fragment with its id and name, a stall the gap bound tolerates,
        // then the connection closes without finishing: the first fragment
        // reached the consumer named, and the close is the stream error.
        let steps = vec![
            Step::SseHead(200),
            sse(&tool_fragment(0, "c1", "f", r#"{\"q\":"#)),
            Step::Stall(Duration::from_millis(120)),
            Step::Close,
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        let (ids, names, arguments, pieces) = tool_view(&events);
        assert_eq!(pieces, 1, "the one fragment reached the consumer");
        assert_eq!(ids, vec!["c1".to_string()], "the first fragment kept its id");
        assert_eq!(names, vec!["f".to_string()], "the first fragment kept its name");
        assert_eq!(arguments, "{\"q\":", "the argument piece rode whole");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::Failed { status, kind, message }) => {
                assert_eq!(*status, None, "a broken stream is not an HTTP status");
                assert_eq!(kind, "stream");
                assert!(message.contains("ended before"), "the early close is named: {message}");
            }
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. } | GenEvent::Error(_)) => {
                panic!("not the close error: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_a_non_stream_error_answer_still_errors() {
    let run = async {
        // The normalisation touches only tool-call fragments: a plain 500
        // before the stream opens is still the engine's error.
        let steps = vec![Step::Send(Resp {
            status: 500,
            headers: vec![("content-type".to_string(), "application/json".to_string())],
            body: br#"{"error":{"message":"boom","type":"server_error","code":500}}"#.to_vec(),
        })];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::Failed { status, kind, message }) => {
                assert_eq!(*status, Some(500));
                assert_eq!(kind, "server_error");
                assert_eq!(message, "boom");
            }
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. } | GenEvent::Error(_)) => {
                panic!("not the engine's error: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}
