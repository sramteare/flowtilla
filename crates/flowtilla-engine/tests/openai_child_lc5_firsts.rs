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

use std::collections::BTreeMap;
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
            reasoning_content: None,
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

/// A tool-call fragment with **no** `index` key: `parse_chunk`'s `as_u32`
/// default puts it at index 0.
fn tool_fragment_no_index(id: &str, name: &str, arguments: &str) -> String {
    format!(
        r#"{{"choices":[{{"index":0,"delta":{{"tool_calls":[{{"id":"{id}","function":{{"name":"{name}","arguments":"{arguments}"}}}}]}}}}]}}"#
    )
}

/// A tool-call fragment carrying **neither** `id` nor `function.name` - only
/// argument text for the call already open at its index (the `OpenAI` shape:
/// the id rides the call's first fragment, later fragments carry text).
fn tool_fragment_args_only(index: u32, arguments: &str) -> String {
    format!(
        r#"{{"choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":{index},"function":{{"arguments":"{arguments}"}}}}]}}}}]}}"#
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

/// Every fragment the consumer saw, per piece: its `id`, its `name` and its
/// argument text - the exact shape `keep_firsts_only` left on each fragment.
fn piece_view(events: &[GenEvent]) -> Vec<(Option<String>, Option<String>, String)> {
    let mut pieces = Vec::new();
    for event in events {
        if let GenEvent::Delta(delta) = event {
            for c in &delta.tool_calls {
                pieces.push((c.id.clone(), c.name.clone(), c.arguments.clone()));
            }
        }
    }
    pieces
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

/// A fragment that carries a name but no id, as an upstream that never sends
/// ids sends its first fragments.
fn unnamed(index: u32, name: &str, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: None,
        name: Some(name.to_string()),
        arguments: arguments.to_string(),
    }
}

/// A fragment that carries an id but no name: the call's name arrives on a
/// later fragment.
fn id_only(index: u32, id: &str, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: Some(id.to_string()),
        name: None,
        arguments: arguments.to_string(),
    }
}

/// A fragment whose `id` is the **empty string** (`"id": ""`), which is to be
/// read as absent, plus the name it carries.
fn empty_id(index: u32, name: &str, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: Some(String::new()),
        name: Some(name.to_string()),
        arguments: arguments.to_string(),
    }
}

/// A fragment whose `id` **and** `function.name` are the empty string
/// (`"id": ""`, `"name": ""`), both of which are to be read as absent.
fn empty_id_and_name(index: u32, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index,
        id: Some(String::new()),
        name: Some(String::new()),
        arguments: arguments.to_string(),
    }
}

type LastPairs = BTreeMap<u32, (Option<String>, Option<String>)>;

fn last_pairs() -> LastPairs {
    BTreeMap::new()
}

#[test]
fn keep_firsts_only_passes_id_and_name_once_per_index() {
    // Three chunks as a repeating upstream sends them: index 0 carries id
    // "c1" and name "f" on all three; index 1 opens on the second chunk
    // ("its own first fragment", keeping its own id and name) and repeats
    // on the third.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![call(0, "c1", "f", "{\"q\":")],
        vec![call(0, "c1", "f", " \"x\""), call(1, "c2", "g", "{}")],
        vec![call(0, "c1", "f", "}"), call(1, "c2", "g", "")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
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
        last.keys().copied().collect::<Vec<_>>(),
        vec![0, 1],
        "both indexes have a stored pair now"
    );
}

#[test]
fn keep_firsts_only_opens_a_second_new_call_at_a_seen_index() {
    // The bug this replaces: an upstream that omits `index` piles every call
    // onto index 0, so index 0 carries call "c1" (name "f") on two fragments
    // and then a **different** call "c2" (name "g"). Dropping every later id
    // and name at a seen index would merge them and lose the second call; the
    // new id opens a new call.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![call(0, "c1", "f", "{\"")],
        vec![call(0, "c1", "f", "}")],
        vec![call(0, "c2", "g", "{}")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![call(0, "c1", "f", "{\"")],
            vec![stripped(0, "}")],
            vec![call(0, "c2", "g", "{}")],
        ],
        "the repeat of c1 is cleared, the new id c2 opens a new call and keeps its name"
    );
}

#[test]
fn keep_firsts_only_keeps_the_name_for_a_second_call_of_the_same_function() {
    // Two calls of the SAME function at index 0: same name, different ids.
    // The comparison is per call, not per field - the new id makes the whole
    // fragment a new call, so it keeps its name too.
    let mut last = last_pairs();
    let mut chunks = vec![vec![call(0, "c1", "f", "{}")], vec![call(0, "c2", "f", "{}")]];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![vec![call(0, "c1", "f", "{}")], vec![call(0, "c2", "f", "{}")]],
        "the second call of f keeps its id c2 AND its name f"
    );
}

#[test]
fn keep_firsts_only_opens_calls_by_name_when_no_ids_are_sent() {
    // An upstream that sends no ids at all: "f" opens, repeats, then a
    // different name opens the next call.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![unnamed(0, "f", "{}")],
        vec![unnamed(0, "f", "")],
        vec![unnamed(0, "g", "[]")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![unnamed(0, "f", "{}")],
            vec![stripped(0, "")],
            vec![unnamed(0, "g", "[]")],
        ],
        "without ids: f kept, its repeat cleared, g kept"
    );
}

#[test]
fn keep_firsts_only_gives_a_late_name_to_the_call_whose_id_opened_it() {
    // (c1,"f") -> (c2,no name) -> (no id,"f") at index 0: c2 is a new call
    // by its id, and "f" is c2's own name arriving one fragment late. The
    // pair stored for c2 must NOT inherit c1's name, or the late "f" equals
    // the stored name and is cleared, leaving c2 unnamed.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![call(0, "c1", "f", "{}")],
        vec![id_only(0, "c2", "{}")],
        vec![unnamed(0, "f", "")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![call(0, "c1", "f", "{}")],
            vec![id_only(0, "c2", "{}")],
            vec![unnamed(0, "f", "")],
        ],
        "c1 keeps both, c2 keeps its id, the late name f reaches c2"
    );
}

#[test]
fn keep_firsts_only_gives_a_late_name_to_a_call_whose_repeated_id_reopens_it() {
    // A1: index 0 opens with (c1, no name) and the NEXT fragment repeats the
    // same id while finally bringing the name. The fragment is not a new call
    // (same id), yet the stored name is still `None`, so the name must reach
    // the consumer and be stored; only the repeated id is cleared. Clearing
    // both leaves the call unnamed for the rest of the stream.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![id_only(0, "c1", "{\"")],
        vec![call(0, "c1", "f", "}")],
        vec![call(0, "c1", "f", "")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![id_only(0, "c1", "{\"")],
            vec![unnamed(0, "f", "}")],
            vec![stripped(0, "")],
        ],
        "the repeated id is cleared while the name the index was still missing is passed once"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("f".to_string()))),
        "the pair stored for index 0 now carries both the id and the late name"
    );
}

#[test]
fn keep_firsts_only_treats_an_empty_id_as_absent_on_a_seen_index() {
    // A2: index 0 carries ("c1","f") and the next fragment repeats the name
    // with `"id": ""`. An empty id is absent, so the fragment repeats the
    // current call (it neither opens a new call nor counts as a different id)
    // and loses both fields.
    let mut last = last_pairs();
    let mut chunks = vec![vec![call(0, "c1", "f", "{\"")], vec![empty_id(0, "f", "}")]];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![vec![call(0, "c1", "f", "{\"")], vec![stripped(0, "}")]],
        "an empty id opens no new call: the repeat is cleared"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("f".to_string()))),
        "the empty id never becomes the stored id"
    );
}

#[test]
fn keep_firsts_only_opens_a_new_call_by_name_for_a_first_empty_id() {
    // A2: `"id": ""` on the very first fragment at index 0 is an id-absent
    // fragment, so the name opens the call and the empty id is not passed on.
    let mut last = last_pairs();
    let mut chunks = vec![vec![empty_id(0, "g", "{}")], vec![stripped(0, "")]];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![vec![unnamed(0, "g", "{}")], vec![stripped(0, "")]],
        "the first fragment opens the call by name and drops the empty id"
    );
    assert_eq!(
        last.get(&0),
        Some(&(None, Some("g".to_string()))),
        "the stored id stays absent, so a later real id is this call's late id"
    );
    let mut later = vec![call(0, "c1", "g", "[]")];
    keep_firsts_only(&mut last, &mut later);
    assert_eq!(
        later,
        vec![id_only(0, "c1", "[]")],
        "the real id after the empty one repeats the stored name, so it is the SAME call's late id: the id passes, the repeated name is cleared"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("g".to_string()))),
        "the late id joins the name-opened pair"
    );
}

#[test]
fn keep_firsts_only_treats_an_empty_name_as_absent_on_a_seen_index() {
    // A2 gap: index 0 carries ("c1","f") and the next fragment repeats the
    // call with `"id": ""` **and** `"name": ""`. Both are absent, so the
    // fragment repeats the current call and loses both fields: ONE call, not a
    // second one named "". An empty `name` counts as absent exactly like an
    // empty `id` does.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![call(0, "c1", "f", "{\"")],
        vec![empty_id_and_name(0, "}")],
        vec![call(0, "c1", "f", "")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![call(0, "c1", "f", "{\"")],
            vec![stripped(0, "}")],
            vec![stripped(0, "")],
        ],
        "the empty id and name open no new call: the arguments join one call"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("f".to_string()))),
        "neither empty value is ever stored for index 0"
    );
}

#[test]
fn keep_firsts_only_opens_no_call_by_name_for_a_first_empty_name() {
    // A2 gap on the FIRST fragment at an index: `"id": ""` and `"name": ""`
    // are both absent, so the fragment passes neither field and is treated
    // exactly like a first fragment that carries neither (arguments only): the
    // index gets a pair with both absent, and no call is opened by an empty
    // name. The name-less pair leaves the index open for the name that follows.
    let mut last = last_pairs();
    let mut chunks = vec![vec![empty_id_and_name(0, "{}")], vec![stripped(0, "")]];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![vec![stripped(0, "{}")], vec![stripped(0, "")]],
        "the empty id and name are not passed on"
    );
    assert_eq!(
        last.get(&0),
        Some(&(None, None)),
        "both stay absent in the stored pair, as for a first fragment carrying neither"
    );
    let mut later = vec![unnamed(0, "g", "[]")];
    keep_firsts_only(&mut last, &mut later);
    assert_eq!(
        later,
        vec![unnamed(0, "g", "[]")],
        "the first real name at the index still opens the call"
    );
}

#[test]
fn keep_firsts_only_passes_a_late_id_to_the_call_whose_name_opened_it() {
    // F1, the mirror of the late-name rule: index 0 opens by name ("f", no
    // id) and the NEXT fragment brings the call's id while repeating the
    // name. The id differs from the stored `None`, but the stored id is
    // absent and the name matches, so it is the SAME call's late id: the id
    // is passed and stored, and only the repeated name is cleared - name "f"
    // must reach the consumer once, not once per fragment.
    let mut last = last_pairs();
    let mut chunks = vec![
        vec![unnamed(0, "f", "{\"")],
        vec![call(0, "c1", "f", "}")],
        vec![call(0, "c1", "f", "")],
    ];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![
            vec![unnamed(0, "f", "{\"")],
            vec![id_only(0, "c1", "}")],
            vec![stripped(0, "")],
        ],
        "the late id is passed once and the repeated name never names the call twice"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("f".to_string()))),
        "the stored pair now carries the late id next to the opening name"
    );
}

#[test]
fn keep_firsts_only_passes_a_late_id_that_brought_no_name() {
    // F1's "or it has none" branch: the call opened by name "g" and the
    // fragment that finally brings id "c2" carries no name at all - still
    // the same call's late id, passed on; a NEW call would have to arrive
    // with a different name.
    let mut last = last_pairs();
    let mut chunks = vec![vec![unnamed(0, "g", "{}")], vec![id_only(0, "c2", "")]];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![vec![unnamed(0, "g", "{}")], vec![id_only(0, "c2", "")]],
        "the name-less late id reaches the consumer"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c2".to_string()), Some("g".to_string()))),
        "the late id is stored beside the opening name"
    );
}

#[test]
fn keep_firsts_only_still_opens_a_new_call_by_id_with_a_different_name() {
    // The boundary of the late-id rule: stored (no id, "f"), a fragment
    // brings id "c1" AND a different name "g" - the name mismatch rules out
    // a late id, so it is a new call and keeps both fields.
    let mut last = last_pairs();
    let mut chunks = vec![vec![unnamed(0, "f", "{}")], vec![call(0, "c1", "g", "[]")]];
    for c in &mut chunks {
        keep_firsts_only(&mut last, c);
    }
    assert_eq!(
        chunks,
        vec![vec![unnamed(0, "f", "{}")], vec![call(0, "c1", "g", "[]")]],
        "a different name beside the id opens the new call - it keeps both"
    );
}

#[test]
fn keep_firsts_only_starts_a_name_opened_call_with_no_id() {
    // F2: (c1,"f") -> (no id,"g") -> (c1,no name) at index 0. "g" opens a
    // NEW call, and a new call stores the id it carried - here none - so the
    // pair stored for "g" has NO id: it does not inherit the previous
    // call's c1. The c1 fragment then is the "g" call's late id (the stored
    // id is absent and the fragment brings no name) and is passed on.
    // Fragment 1 passes id c1 AND name f, fragment 2 passes only name g,
    // fragment 3 passes only id c1.
    let mut last = last_pairs();
    let mut first = vec![call(0, "c1", "f", "{}")];
    keep_firsts_only(&mut last, &mut first);
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("f".to_string()))),
        "c1/f opens the first call with both stored"
    );
    let mut second = vec![unnamed(0, "g", "{}")];
    keep_firsts_only(&mut last, &mut second);
    assert_eq!(
        last.get(&0),
        Some(&(None, Some("g".to_string()))),
        "the call opened by name g stores NO id, not the previous call's c1"
    );
    let mut third = vec![id_only(0, "c1", "{}")];
    keep_firsts_only(&mut last, &mut third);
    assert_eq!(
        (first, second, third),
        (
            vec![call(0, "c1", "f", "{}")],
            vec![unnamed(0, "g", "{}")],
            vec![id_only(0, "c1", "{}")],
        ),
        "c1/f passes whole, g passes its name only, c1 passes as the late id of g"
    );
    assert_eq!(
        last.get(&0),
        Some(&(Some("c1".to_string()), Some("g".to_string()))),
        "the late id joins g's pair"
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
            GenEvent::Delta(_) | GenEvent::Counted { .. } => panic!("a delta or a count came last"),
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
async fn forward_opens_two_calls_piled_on_the_default_index() {
    let run = async {
        // An upstream that omits `index` puts every call at index 0
        // (`as_u32`'s default) and repeats id and name on every fragment:
        // two distinct calls - "c1"/"f" then "c2"/"g" - sit at index 0, each
        // repeated on a second fragment. The consumer must open both.
        let steps = vec![
            Step::SseHead(200),
            sse(&tool_fragment_no_index("c1", "f", r#"{\"a\":1}"#)),
            sse(&tool_fragment_no_index("c1", "f", "")),
            sse(&tool_fragment_no_index("c2", "g", r#"{\"b\":2}"#)),
            sse(&tool_fragment_no_index("c2", "g", "")),
            sse("[DONE]"),
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        let (ids, names, arguments, pieces) = tool_view(&events);
        assert_eq!(pieces, 4, "every fragment still reaches the consumer");
        assert_eq!(
            ids,
            vec!["c1".to_string(), "c2".to_string()],
            "each new id opens its call"
        );
        assert_eq!(
            names,
            vec!["f".to_string(), "g".to_string()],
            "exactly the two opening fragments carry a name"
        );
        assert_eq!(arguments, "{\"a\":1}{\"b\":2}", "both calls' arguments arrive whole");
        match events.last().expect("a terminal event") {
            GenEvent::Done { finish_reason, .. } => {
                assert_eq!(*finish_reason, FinishReason::Stop, "[DONE] finishes");
            }
            GenEvent::Error(e) => panic!("errored: {e}"),
            GenEvent::Delta(_) | GenEvent::Counted { .. } => panic!("a delta or a count came last"),
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

#[tokio::test]
async fn forward_splits_two_calls_at_one_index_with_the_id_on_the_first_fragment_only() {
    let run = async {
        // F3 end to end, the OpenAI shape: one index carries two calls and
        // the id rides each call's FIRST fragment only - the later fragment
        // of a call carries nothing but argument text: c1/"f" gets "a" then
        // "b", c2/"g" gets "c" then "d". The second call's id must open a
        // second call, and "b" must join c1/f rather than look like its own
        // fragment of anything.
        let steps = vec![
            Step::SseHead(200),
            sse(&tool_fragment(0, "c1", "f", "a")),
            sse(&tool_fragment_args_only(0, "b")),
            sse(&tool_fragment(0, "c2", "g", "c")),
            sse(&tool_fragment_args_only(0, "d")),
            sse("[DONE]"),
        ];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert_eq!(
            piece_view(&events),
            vec![
                (Some("c1".to_string()), Some("f".to_string()), "a".to_string()),
                (None, None, "b".to_string()),
                (Some("c2".to_string()), Some("g".to_string()), "c".to_string()),
                (None, None, "d".to_string()),
            ],
            "call 1 is c1/f with \"a\" then \"b\", call 2 is c2/g with \"c\" then \"d\""
        );
        let (ids, names, arguments, pieces) = tool_view(&events);
        assert_eq!(pieces, 4, "every fragment reaches the consumer");
        assert_eq!(ids, vec!["c1".to_string(), "c2".to_string()], "each id exactly once");
        assert_eq!(names, vec!["f".to_string(), "g".to_string()], "each name exactly once");
        assert_eq!(arguments, "abcd", "the argument text joins in order");
        match events.last().expect("a terminal event") {
            GenEvent::Done { finish_reason, .. } => {
                assert_eq!(*finish_reason, FinishReason::Stop, "[DONE] finishes");
            }
            GenEvent::Error(e) => panic!("errored: {e}"),
            GenEvent::Delta(_) | GenEvent::Counted { .. } => panic!("a delta or a count came last"),
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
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
                GenEvent::Counted { .. } | GenEvent::Done { .. } | GenEvent::Error(_) => String::new(),
            })
            .collect();
        assert_eq!(content, "Hello!", "deltas in order, untouched");
        let (ids, names, _, pieces) = tool_view(&events);
        assert!(ids.is_empty() && names.is_empty() && pieces == 0, "no tool calls");
        match events.last().expect("a terminal event") {
            GenEvent::Done { finish_reason, .. } => assert_eq!(*finish_reason, FinishReason::Stop),
            GenEvent::Error(e) => panic!("errored: {e}"),
            GenEvent::Delta(_) | GenEvent::Counted { .. } => panic!("a delta or a count came last"),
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
            other @ (GenEvent::Delta(_) | GenEvent::Counted { .. } | GenEvent::Done { .. } | GenEvent::Error(_)) => {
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
            other @ (GenEvent::Delta(_) | GenEvent::Counted { .. } | GenEvent::Done { .. } | GenEvent::Error(_)) => {
                panic!("not the engine's error: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}
