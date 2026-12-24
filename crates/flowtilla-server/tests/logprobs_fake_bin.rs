//! Ports basalt @ 0db0a4faa `serve/tests/test_logprobs.py` (`Api`, lines 307-450)
//! to the real `flowtilla` binary over `conformance/fake-engine/fake_batch.py`.
//! The fake emits `P`/`BP` lines with the pick at `-0.25`, then alternatives
//! `32 + i` at `-0.25 - 2 * i` when a request carries `logprobs=K`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "support/proc_guard.rs"]
mod proc_guard;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use flowtilla_engine::basalt::pack::sha256;
use proc_guard::{become_subreaper, end_tree, REAP_WAIT};
use serde_json::{json, Value};

const TEST_BUDGET: Duration = Duration::from_secs(100);
const BOOT_WAIT: Duration = Duration::from_secs(45);
const READ_WAIT: Duration = Duration::from_secs(30);
const CTX: i64 = 65536;
const ALIAS: &str = "fake";
const SLOTS: i64 = 2;

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/logprobs_fake_bin")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn tee() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/basalt_la4/tee_engine.py")
}

fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok")
}

fn engine_bin(dir: &Path, extra: &[String]) -> String {
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let argv_log = dir.join("engine.argv");
    let bin = dir.join("run_engine.sh");
    let extras = extra.join(" ");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx} {extras}\n",
        argv = argv_log.display(),
        tee = tee().display(),
        rec = rec.display(),
        hold = hold.display(),
        slots = SLOTS,
        ctx = CTX,
        extras = extras,
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

struct Sec<'a> {
    name: &'a str,
    data: &'a [u8],
}

struct Head {
    magic: [u8; 8],
    version: u32,
    n: Option<u32>,
    file_bytes: Option<u64>,
}

impl Default for Head {
    fn default() -> Self {
        Self {
            magic: *b"BASALTMF",
            version: 2,
            n: None,
            file_bytes: None,
        }
    }
}

fn write_pack(path: &Path, head: &Head, secs: &[Sec]) {
    let mut entries = Vec::new();
    let mut offset = 65_536_u64;
    let mut body = Vec::new();
    for s in secs {
        entries.push((s.name, offset, s.data.len() as u64, sha256(s.data)));
        body.extend_from_slice(s.data);
        offset += s.data.len() as u64;
    }
    let n = head
        .n
        .unwrap_or_else(|| u32::try_from(entries.len()).expect("the section count fits u32"));
    let file_bytes = head.file_bytes.unwrap_or(offset);
    let mut out = Vec::new();
    out.extend_from_slice(&head.magic);
    out.extend_from_slice(&head.version.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&file_bytes.to_le_bytes());
    out.extend_from_slice(&[0_u8; 40]);
    for (name, off, size, digest) in &entries {
        let mut entry = [0_u8; 128];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[64..72].copy_from_slice(&off.to_le_bytes());
        entry[72..80].copy_from_slice(&size.to_le_bytes());
        entry[80..112].copy_from_slice(digest);
        out.extend_from_slice(&entry);
    }
    out.resize(65_536, 0);
    out.extend_from_slice(&body);
    fs::write(path, &out).unwrap_or_else(|why| panic!("the pack {} writes: {why}", path.display()));
}

fn write_model_pack(dir: &Path) {
    let meta = serde_json::to_vec(&json!({
        "name": ALIAS,
        "gguf_kv": {"general.architecture": "qwen4exp", "tokenizer.chat_protocol": "qwen4"},
    }))
    .expect("the meta is valid JSON");
    let tok_dir = tokenizer();
    let read = |name: &str| {
        fs::read(tok_dir.join(name)).unwrap_or_else(|err| panic!("the tokenizer file {name} reads: {err}"))
    };
    let secs = [
        Sec {
            name: "meta",
            data: &meta,
        },
        Sec {
            name: "tokenizer/vocab.json",
            data: &read("vocab.json"),
        },
        Sec {
            name: "tokenizer/merges.txt",
            data: &read("merges.txt"),
        },
        Sec {
            name: "tokenizer/token_type.json",
            data: &read("token_type.json"),
        },
        Sec {
            name: "tokenizer/tokenizer.json",
            data: &read("tokenizer.json"),
        },
    ];
    let packs = dir.join("packs");
    fs::create_dir_all(&packs).expect("the packs dir creates");
    write_pack(&packs.join("fake.basalt"), &Head::default(), &secs);
}

fn write_config(dir: &Path) -> PathBuf {
    write_model_pack(dir);
    let config = json!({
        "version": 2, "server": {}, "engine": {},
        "models": [{"model": "packs/fake.basalt", "alias": ALIAS, "ready": CTX}],
    });
    let path = dir.join("config.json");
    fs::write(
        &path,
        serde_json::to_string_pretty(&config).expect("the config is valid JSON"),
    )
    .expect("the config file writes");
    path
}

fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    String::from_utf8_lossy(&raw[raw.len().saturating_sub(2000)..]).into_owned()
}

struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    fn start(dir: &Path, engine_extra: &[String], cli_extra: &[String]) -> Self {
        become_subreaper();
        let bin = engine_bin(dir, engine_extra);
        let config = write_config(dir);
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let home = dir.join("home");
        fs::create_dir_all(&home).expect("the home dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let (child, port) = boot_port::spawn_on_fresh_port(
            |port| {
                let out = fs::File::create(&out_log).expect("the stdout log opens");
                let err = fs::File::create(&err_log).expect("the stderr log opens");
                let mut cmd = Command::new(env!("CARGO_BIN_EXE_flowtilla"));
                cmd.arg("--config")
                    .arg(&config)
                    .arg("--engine-bin")
                    .arg(&bin)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .args(cli_extra)
                    .current_dir(dir)
                    .env("HOME", &home)
                    .env("XDG_CACHE_HOME", &cache)
                    .env("RUST_LOG", "info")
                    .stdout(Stdio::from(out))
                    .stderr(Stdio::from(err));
                boot_port::Spawned {
                    child: cmd.spawn().expect("the flowtilla binary spawns"),
                    err_log: err_log.clone(),
                }
            },
            boot_port::fresh_ports(),
        );
        Self {
            child,
            port,
            out_log,
            err_log,
        }
    }

    fn tails(&self) -> String {
        let descendants = proc_guard::descendants(proc_guard::own_pid());
        format!(
            "stdout tail:\n{}\nstderr tail:\n{}\nprocesses: {descendants:?}",
            tail(&self.out_log),
            tail(&self.err_log)
        )
    }
}

impl Drop for Boot {
    fn drop(&mut self) {
        end_tree(REAP_WAIT);
        let _ = self.child.try_wait();
    }
}

struct Reply {
    status: u16,
    body: Vec<u8>,
}

fn unchunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let stop = body[i..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map_or(body.len(), |n| i + n);
        let size = usize::from_str_radix(
            String::from_utf8_lossy(&body[i..stop]).split(';').next().unwrap_or(""),
            16,
        )
        .unwrap_or(0);
        if size == 0 {
            break;
        }
        i = (stop + 2).min(body.len());
        let end = (i + size).min(body.len());
        out.extend_from_slice(&body[i..end]);
        i = end;
        if body[i..].starts_with(b"\r\n") {
            i += 2;
        } else if body.get(i) == Some(&b'\n') {
            i += 1;
        }
    }
    out
}

fn wire(method: &str, path: &str, body: &[u8]) -> Vec<u8> {
    let length = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: graceful-stop\r\nAccept: */*\r\n{length}Connection: close\r\n\r\n"
    )
    .into_bytes();
    req.extend_from_slice(body);
    req
}

fn exchange(port: u16, req: &[u8], deadline: Instant) -> Reply {
    let left = || {
        let bound = deadline.saturating_duration_since(Instant::now()).min(READ_WAIT);
        (bound >= Duration::from_millis(1)).then_some(bound)
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Some(bound) = left() else {
        return Reply {
            status: 0,
            body: Vec::new(),
        };
    };
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        return Reply {
            status: 0,
            body: Vec::new(),
        };
    };
    if socket.write_all(req).is_err() {
        return Reply {
            status: 0,
            body: Vec::new(),
        };
    }
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    while let Some(bound) = left() {
        let _ = socket.set_read_timeout(Some(bound));
        match socket.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => break,
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&data).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let chunked = text.lines().any(|line| {
        line.to_ascii_lowercase().starts_with("transfer-encoding:") && line.to_ascii_lowercase().contains("chunked")
    });
    let payload = match data.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => data[n + 4..].to_vec(),
        None => Vec::new(),
    };
    Reply {
        status,
        body: if chunked { unchunk(&payload) } else { payload },
    }
}

fn wait_health(boot: &mut Boot, within: Duration) {
    let deadline = Instant::now() + within;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        if exchange(boot.port, &wire("GET", "/health", &[]), deadline).status == 200 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /health never answered 200: {}",
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

struct Rig {
    boot: Boot,
    deadline: Instant,
}

impl Rig {
    fn new(name: &str, engine_extra: &[String], cli_extra: &[String]) -> Self {
        let dir = scratch(name);
        let mut boot = Boot::start(&dir, engine_extra, cli_extra);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    fn post(&self, path: &str, body: &Value) -> Reply {
        let payload = serde_json::to_vec(body).expect("the body is JSON");
        exchange(self.boot.port, &wire("POST", path, &payload), self.deadline)
    }
}

fn merge(base: Value, extra: Value) -> Value {
    let Value::Object(mut base) = base else {
        panic!("the default request is an object");
    };
    let Value::Object(extra) = extra else {
        panic!("the extra request is an object");
    };
    for (key, value) in extra {
        base.insert(key, value);
    }
    Value::Object(base)
}

fn chat_request(extra: Value, stream: bool) -> Value {
    merge(
        json!({
            "model": ALIAS,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 64,
            "reasoning_effort": "none",
            "stream": stream,
        }),
        extra,
    )
}

fn messages_request(extra: Value, stream: bool) -> Value {
    merge(
        json!({
            "model": ALIAS,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        }),
        extra,
    )
}

fn responses_request(extra: Value, stream: bool) -> Value {
    merge(
        json!({
            "model": ALIAS,
            "input": "hi",
            "max_output_tokens": 64,
            "reasoning": {"effort": "none"},
            "stream": stream,
        }),
        extra,
    )
}

fn parse_frames(body: &[u8]) -> Vec<Value> {
    let text = std::str::from_utf8(body).expect("the response body is UTF-8");
    text.lines()
        .filter(|line| line.starts_with("data: {"))
        .map(|line| serde_json::from_str(&line[6..]).expect("each data frame is JSON"))
        .collect()
}

fn parsed(reply: Reply, stream: bool) -> Value {
    let Reply { status, body } = reply;
    let text = String::from_utf8_lossy(&body);
    assert_eq!(status, 200, "POST returned an error body: {text}");
    if stream {
        Value::Array(parse_frames(&body))
    } else {
        serde_json::from_slice(&body).expect("the response body is JSON")
    }
}

fn post_chat(rig: &Rig, extra: Value, stream: bool) -> Value {
    let body = chat_request(extra, stream);
    parsed(rig.post("/v1/chat/completions", &body), stream)
}

fn post_messages(rig: &Rig, extra: Value, stream: bool) -> Value {
    let body = messages_request(extra, stream);
    parsed(rig.post("/v1/messages", &body), stream)
}

fn post_responses(rig: &Rig, extra: Value, stream: bool) -> Value {
    let body = responses_request(extra, stream);
    parsed(rig.post("/v1/responses", &body), stream)
}

fn check_entries(content: &str, entries: &[Value], top: usize) {
    let joined = entries
        .iter()
        .map(|entry| entry["token"].as_str().expect("each entry token is a string"))
        .collect::<String>();
    assert_eq!(joined, content);
    for entry in entries {
        assert_eq!(entry["logprob"].as_f64(), Some(-0.25));
        let bytes = entry["bytes"]
            .as_array()
            .expect("each entry has a bytes array")
            .iter()
            .map(|byte| {
                u8::try_from(byte.as_u64().expect("each byte is an unsigned integer")).expect("each byte fits u8")
            })
            .collect::<Vec<_>>();
        assert_eq!(
            String::from_utf8(bytes).expect("the entry bytes decode as UTF-8"),
            entry["token"].as_str().expect("each entry token is a string")
        );
        let top_entries = entry["top_logprobs"].as_array().expect("each entry has top_logprobs");
        assert_eq!(top_entries.len(), top);
        if top > 0 {
            assert_eq!(top_entries[0]["token"], entry["token"]);
            assert_eq!(
                top_entries[top - 1]["logprob"].as_f64(),
                Some(-0.25 - 2.0 * f64::from(u32::try_from(top - 1).expect("the alternative index fits u32")))
            );
        }
    }
}

#[test]
fn test_solo() {
    let rig = Rig::new("solo", &[], &[]);
    let response = post_chat(&rig, json!({"logprobs": true, "top_logprobs": 3}), false);
    let choice = &response["choices"][0];
    assert_eq!(choice["message"]["content"].as_str(), Some("ok, done."));
    check_entries(
        "ok, done.",
        choice["logprobs"]["content"]
            .as_array()
            .expect("the choice has logprob entries"),
        3,
    );
}

#[test]
fn test_without_logprobs_nothing_changes() {
    let rig = Rig::new("without_logprobs", &[], &[]);
    let response = post_chat(&rig, json!({}), false);
    let choice = response["choices"][0].as_object().expect("the choice is an object");
    let message = choice["message"].as_object().expect("the message is an object");
    assert!(!choice.contains_key("logprobs"));
    assert!(!message.contains_key("logprobs"));
}

#[test]
fn test_streaming() {
    let rig = Rig::new("streaming", &[], &[]);
    let response = post_chat(&rig, json!({"logprobs": true}), true);
    let chunks = response.as_array().expect("the streamed response is a list");
    let mut entries = Vec::new();
    let mut text = String::new();
    for chunk in chunks {
        let choice = chunk["choices"][0].as_object().expect("the choice is an object");
        let delta = choice["delta"].as_object().expect("the delta is an object");
        let content = delta.get("content").and_then(Value::as_str).unwrap_or("");
        text.push_str(content);
        if !content.is_empty() {
            assert!(
                choice.contains_key("logprobs"),
                "a content delta carries its tokens' entries: {choice:?}"
            );
        }
        if let Some(content) = choice
            .get("logprobs")
            .and_then(|logprobs| logprobs.get("content"))
            .and_then(Value::as_array)
        {
            entries.extend(content.iter().cloned());
        }
    }
    assert_eq!(text, "ok, done.");
    check_entries(&text, &entries, 0);
}

#[test]
fn test_batch_slots() {
    let rig = Rig::new("batch_slots", &[], &[]);
    let rig_ref = &rig;
    let responses = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for i in 0..3_usize {
            handles.push(scope.spawn(move || {
                post_chat(
                    rig_ref,
                    json!({"logprobs": true, "top_logprobs": 2 + i, "max_tokens": 64}),
                    false,
                )
            }));
        }
        handles
            .into_iter()
            .enumerate()
            .map(|(i, handle)| (i, handle.join().expect("the chat thread panics")))
            .collect::<Vec<_>>()
    });
    for (i, response) in responses {
        let choice = &response["choices"][0];
        assert_eq!(choice["message"]["content"].as_str(), Some("ok, done."));
        check_entries(
            "ok, done.",
            choice["logprobs"]["content"]
                .as_array()
                .expect("the choice has logprob entries"),
            2 + i,
        );
    }
}

#[test]
fn test_responses_endpoint() {
    let rig = Rig::new("responses_endpoint", &[], &[]);
    let response = post_responses(
        &rig,
        json!({"include": ["message.output_text.logprobs"], "top_logprobs": 2}),
        false,
    );
    let part = response["output"]
        .as_array()
        .expect("the response output is an array")
        .iter()
        .find(|output| output["type"].as_str() == Some("message"))
        .expect("the response has a message output")["content"][0]
        .clone();
    assert_eq!(part["text"].as_str(), Some("ok, done."));
    check_entries(
        "ok, done.",
        part["logprobs"].as_array().expect("the message part has logprobs"),
        2,
    );
}

#[test]
fn test_anthropic_messages() {
    let rig = Rig::new("anthropic_messages", &[], &[]);
    let response = post_messages(&rig, json!({"logprobs": true, "top_logprobs": 2}), false);
    let text = response["content"]
        .as_array()
        .expect("the messages content is an array")
        .iter()
        .map(|block| block.get("text").and_then(Value::as_str).unwrap_or(""))
        .collect::<String>();
    assert_eq!(text, "ok, done.");
    check_entries(
        "ok, done.",
        response["logprobs"]["content"]
            .as_array()
            .expect("the messages response has logprobs"),
        2,
    );
    let events = post_messages(&rig, json!({"logprobs": true}), true);
    let events = events.as_array().expect("the messages stream is a list");
    let deltas = events
        .iter()
        .filter(|event| event["type"].as_str() == Some("content_block_delta"))
        .collect::<Vec<_>>();
    let mut text_entries = Vec::new();
    let mut thought = String::new();
    let mut thought_entries = Vec::new();
    for event in &deltas {
        match event["delta"]["type"].as_str() {
            Some("text_delta") => {
                text_entries.extend(
                    event["logprobs"]
                        .as_array()
                        .expect("each text delta has logprobs")
                        .iter()
                        .cloned(),
                );
            }
            Some("thinking_delta") => {
                thought.push_str(
                    event["delta"]["thinking"]
                        .as_str()
                        .expect("each thinking delta has thinking text"),
                );
                thought_entries.extend(
                    event["logprobs"]
                        .as_array()
                        .expect("each thinking delta has logprobs")
                        .iter()
                        .cloned(),
                );
            }
            _ => {}
        }
    }
    check_entries(&text, &text_entries, 0);
    let thought = thought.trim_end_matches('\n');
    check_entries(thought, &thought_entries, 0);
    let plain = post_messages(&rig, json!({}), false);
    assert!(!plain
        .as_object()
        .expect("the messages response is an object")
        .contains_key("logprobs"));
    let reply = rig.post("/v1/messages", &messages_request(json!({"top_logprobs": 2}), false));
    assert_eq!(
        reply.status,
        400,
        "messages without logprobs but with top_logprobs returned: {}",
        String::from_utf8_lossy(&reply.body)
    );
}

#[test]
fn test_stop_string() {
    let rig = Rig::new("stop_string", &[], &[]);
    let response = post_chat(&rig, json!({"logprobs": true, "stop": [" done"]}), false);
    let choice = &response["choices"][0];
    assert_eq!(choice["message"]["content"].as_str(), Some("ok,"));
    check_entries(
        "ok,",
        choice["logprobs"]["content"]
            .as_array()
            .expect("the choice has logprob entries"),
        0,
    );
}

#[test]
fn test_responses_streaming() {
    let rig = Rig::new("responses_streaming", &[], &[]);
    let response = post_responses(
        &rig,
        json!({"stream": true, "include": ["message.output_text.logprobs"], "top_logprobs": 1}),
        true,
    );
    let events = response.as_array().expect("the responses stream is a list");
    let deltas = events
        .iter()
        .filter(|event| event["type"].as_str() == Some("response.output_text.delta"))
        .collect::<Vec<_>>();
    let text = deltas
        .iter()
        .map(|event| event["delta"].as_str().expect("each output delta has text"))
        .collect::<String>();
    assert_eq!(text, "ok, done.");
    let mut entries = Vec::new();
    for event in &deltas {
        entries.extend(
            event["logprobs"]
                .as_array()
                .expect("each output delta has logprobs")
                .iter()
                .cloned(),
        );
    }
    check_entries(&text, &entries, 1);
    let done = events
        .iter()
        .find(|event| event["type"].as_str() == Some("response.output_text.done"))
        .expect("the responses stream has an output_text.done event");
    check_entries(
        &text,
        done["logprobs"].as_array().expect("the done event has logprobs"),
        1,
    );
}

#[test]
fn test_bad_request() {
    let rig = Rig::new("bad_request", &[], &[]);
    let body = chat_request(json!({"top_logprobs": 2}), false);
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        400,
        "request {body} returned: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let error: Value = serde_json::from_slice(&reply.body).expect("the error body is JSON");
    let message = error["error"]["message"].as_str().expect("the error has a message");
    assert!(message.contains("top_logprobs"), "expected top_logprobs in {message}");
}

#[test]
fn test_engine_refusal_is_a_400() {
    let rig = Rig::new("engine_refusal", &[], &[]);
    let body = chat_request(
        json!({"logprobs": true, "messages": [{"role": "user", "content": "PIPELINED"}]}),
        false,
    );
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        400,
        "request {body} returned: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let error: Value = serde_json::from_slice(&reply.body).expect("the error body is JSON");
    let message = error["error"]["message"].as_str().expect("the error has a message");
    assert!(message.contains("pipelined"), "expected pipelined in {message}");
    let response = post_chat(&rig, json!({}), false);
    assert_eq!(response["choices"][0]["message"]["content"].as_str(), Some("ok, done."));
}
