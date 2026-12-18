//! RC1b-R2: a recording the in-server recorder made replays through
//! `tools/recorder/replay.py` against a second plain server - the Rust store
//! and the Python replayer are one format end to end.
//!
//! One collected chat and one streamed chat are recorded over the fake backend,
//! then `replay.py --pace asap` replays the store against a second server with
//! no recorder: every row answers 200, and the streamed row's `chunks` show the
//! replayer received the stream's pieces as they went. The helpers are copied
//! from `recorder_rc1_middleware.rs`: tests are separate crates, so sharing is
//! not an option.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::recorder::store::list_record_files;
use flowtilla_server::recorder::{
    Recorder, RecorderConfig, DEFAULT_MAX_BYTES, DEFAULT_RECORD_CAP, DEFAULT_RETAIN_DAYS,
};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// A scratch directory under the system temp dir, removed on drop. The store
/// and the replay's out file live inside one, outside every git checkout as
/// both the recorder's and `replay.py`'s rules require.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("flowtilla_rc1b_replay_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch dir");
        Self(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A recorder over a store in `scratch`.
fn make_recorder(scratch: &Scratch) -> Arc<Recorder> {
    let config = RecorderConfig {
        store: scratch.join("store"),
        retain_days: DEFAULT_RETAIN_DAYS,
        max_bytes: DEFAULT_MAX_BYTES,
        record_cap: usize::try_from(DEFAULT_RECORD_CAP).expect("the cap fits in a usize"),
    };
    Arc::new(Recorder::new(config).expect("the recorder starts"))
}

/// Every record line in the store, as JSON, in file then line order.
fn read_records(recorder: &Recorder) -> Vec<Value> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(recorder.store_path())
        .expect("the store reads")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    let mut records = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file).expect("the day file reads");
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            records.push(serde_json::from_str(line).expect("every record line is JSON"));
        }
    }
    records
}

/// Wait, bounded, until `expected` records are on disk and the writer queue is
/// flushed, then read every record.
async fn wait_for_records(recorder: &Recorder, expected: usize) -> Vec<Value> {
    for _ in 0..500 {
        if recorder.flush() {
            let records = read_records(recorder);
            if records.len() >= expected {
                return records;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{expected} record(s) did not land in the store");
}

/// The port a [`TestServer`] holds on loopback (its `url`'s tail).
fn port_of(server: &TestServer) -> u16 {
    server
        .url()
        .rsplit(':')
        .next()
        .and_then(|port| port.parse().ok())
        .expect("the url carries a port")
}

/// A raised server (engines up), recording through `recorder` when one is
/// given and plain - no recorder - when it is not.
async fn raised(
    recorder: Option<Arc<Recorder>>,
    models: &[&str],
    backends: Vec<Arc<dyn ReplicaBackend>>,
) -> TestServer {
    let server = TestServer::start_with(models, backends, move |cfg| cfg.recorder = recorder)
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");
    server
}

/// The messages every chat test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// A Rust recording replays through `tools/recorder/replay.py`: the store the
/// recorder wrote - one collected and one streamed chat - feeds the Python
/// replayer against a second plain server, and every row answers 200 with the
/// streamed row's `chunks` showing the pieces it received.
#[tokio::test]
async fn a_rust_recording_replays_through_replay_py() {
    let scratch = Scratch::new("run");
    let recorder = make_recorder(&scratch);
    let server = raised(Some(Arc::clone(&recorder)), &["A"], vec![fake_backend("A")]).await;

    // One collected chat and one streamed chat, both answered and recorded.
    let (status, _) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "the collected chat answers");
    let mut streamed = chat("A");
    streamed["stream"] = json!(true);
    let (status, _) = server.post("/v1/chat/completions", streamed).await;
    assert_eq!(status, 200, "the streamed chat answers");
    let records = wait_for_records(&recorder, 2).await;
    assert_eq!(records.len(), 2, "both answers are recorded: {records:?}");

    // The replay target: a second plain server (no recorder) over the same
    // fake backend.
    let target = raised(None, &["A"], vec![fake_backend("A")]).await;
    let target_url = format!("http://127.0.0.1:{}", port_of(&target));

    // The store's day file(s) give the `--date` that pairs with every `--store`
    // (`replay.py`'s `main` requires the two in equal numbers).
    let files = list_record_files(recorder.store_path());
    assert!(!files.is_empty(), "the store holds a day file");
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let script = repo.join("tools").join("recorder").join("replay.py");
    let out = scratch.join("replay.jsonl");
    let mut args: Vec<String> = vec![
        "-I".to_owned(),
        script.display().to_string(),
        "--target".to_owned(),
        target_url,
    ];
    for (_day, name, _full) in &files {
        args.push("--store".to_owned());
        args.push(recorder.store_path().display().to_string());
        args.push("--date".to_owned());
        args.push(name.trim_end_matches(".jsonl").to_owned());
    }
    args.push("--out".to_owned());
    args.push(out.display().to_string());
    args.push("--pace".to_owned());
    args.push("asap".to_owned());

    // The replay runs on a blocking thread so the servers keep serving while
    // python3 replays (tokio's `process` feature is not among the test deps).
    let output = tokio::task::spawn_blocking(move || std::process::Command::new("python3").args(&args).output())
        .await
        .expect("the blocking task joins");
    let output = output.unwrap_or_else(|err| panic!("replay.py runs: {err}"));
    assert!(
        output.status.success(),
        "replay.py exited with {}: stderr: {}stdout: {}",
        output
            .status
            .code()
            .map_or_else(|| "a signal".to_owned(), |code| code.to_string()),
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );

    // Exactly two result rows, every one a 200.
    let text = std::fs::read_to_string(&out).expect("the out file reads");
    let lines: Vec<&str> = text.lines().filter(|line| !line.trim().is_empty()).collect();
    assert_eq!(lines.len(), 2, "exactly two result rows: {text}");
    let rows: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("every row is JSON"))
        .collect();
    for row in &rows {
        assert_eq!(row["status"], 200, "every replayed answer is 200: {row}");
        assert!(row["error"].is_null(), "no replay error: {row}");
    }

    // The streamed row is the one whose body is the SSE stream; its `chunks`
    // field holds the pieces the replayer read off the wire, in order.
    let streamed_row = rows
        .iter()
        .find(|row| row["body"].as_str().is_some_and(|body| body.contains("[DONE]")))
        .expect("the streamed row is the one whose body ends at [DONE]");
    let chunks = streamed_row["chunks"]
        .as_array()
        .expect("the row's chunks are an array");
    assert!(
        chunks.len() >= 2,
        "the streamed row received the stream in pieces: {streamed_row}"
    );
    let collected = rows
        .iter()
        .find(|row| {
            row["body"]
                .as_str()
                .is_some_and(|body| body.contains("chat.completion") && !body.contains("[DONE]"))
        })
        .expect("the collected row is the one that is not the SSE stream");
    let body: Value = serde_json::from_str(collected["body"].as_str().expect("the body is text"))
        .expect("the collected row's body is the JSON completion");
    assert_eq!(
        body["object"], "chat.completion",
        "the collected row replays the chat completion: {collected}"
    );
}
