//! The request monitor feed: a real binary over the fake engine records
//! streamed and collected chat / messages requests in memory, never records
//! `/v1/completions`, and `--no-monitor` keeps the rings empty. Raw-socket
//! HTTP, modelled on `graceful_stop_bin.rs`'s boot helpers.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "support/proc_guard.rs"]
#[allow(dead_code)] // shared with graceful_stop_bin; this binary uses only part of it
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

fn chat_body(prompt: &str) -> Value {
    json!({"model": ALIAS, "messages": [{"role": "user", "content": prompt}], "max_tokens": 55, "stream": true})
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/monitor_recording_bin")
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

/// Engine wrapper: the tee around the fake, with `extra` words appended for
/// the fake. A `--quit-delay` in `extra` instead runs the fake through the
/// quit-delay wrapper (`tests/graceful_stop/quit_delay_engine.py`), which
/// strips `--quit-delay S` before spawning the verbatim fake and sleeps S
/// after the child exits on QUIT; the tee would pass the flag through to
/// the fake, which does not understand it.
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
        format!(
            "stdout tail:\n{}\nstderr tail:\n{}",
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

    fn monitor(&self) -> Value {
        let reply = exchange(self.boot.port, &wire("GET", "/api/monitor", &[]), self.deadline);
        assert_eq!(
            reply.status,
            200,
            "GET /api/monitor answers 200: {}",
            String::from_utf8_lossy(&reply.body)
        );
        serde_json::from_slice(&reply.body).expect("the monitor answer is JSON")
    }

    fn monitor_detail(&self, id: &str) -> Value {
        let reply = exchange(
            self.boot.port,
            &wire("GET", &format!("/api/monitor?id={id}"), &[]),
            self.deadline,
        );
        assert_eq!(
            reply.status,
            200,
            "GET /api/monitor?id= answers 200: {}",
            String::from_utf8_lossy(&reply.body)
        );
        serde_json::from_slice(&reply.body).expect("the monitor detail is JSON")
    }

    /// Poll `GET /api/monitor` (bounded, on the condition) until at least
    /// `count` requests are listed and every listed one has `finished_at`.
    fn wait_finished(&self, count: usize) -> Value {
        loop {
            let listed = self.monitor();
            let requests = listed["requests"].as_array().cloned().unwrap_or_default();
            if requests.len() >= count && requests.iter().all(|row| row["finished_at"].is_number()) {
                return listed;
            }
            assert!(
                Instant::now() < self.deadline,
                "GET /api/monitor never listed {count} finished request(s): {listed} {}",
                self.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Poll `GET /api/monitor` (bounded, on the condition) until one request
    /// is listed; the hub handles the feed after the client reads the answer.
    fn wait_one(&self) -> Value {
        loop {
            let listed = self.monitor();
            if listed["requests"]
                .as_array()
                .is_some_and(|requests| !requests.is_empty())
            {
                return listed;
            }
            assert!(
                Instant::now() < self.deadline,
                "GET /api/monitor never listed a request: {}",
                self.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// (1) A streamed chat request is recorded: path, alias, completed, 200,
/// stream, the full reply text in `output`, the pretty request JSON in
/// `input`; the detail answers by id.
#[test]
fn streamed_chat_is_recorded_with_output_and_input() {
    let rig = Rig::new("streamed_chat", &[], &[]);
    let body = chat_body("hi");
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        200,
        "the stream answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        String::from_utf8_lossy(&reply.body).contains("data: [DONE]"),
        "the stream ends on [DONE]"
    );
    let listed = rig.wait_one();
    assert_eq!(listed["capacity"], json!(100), "capacity is 100 per configured model");
    let requests = listed["requests"].as_array().expect("requests is a list");
    assert_eq!(requests.len(), 1, "one record: {listed}");
    let row = &requests[0];
    assert_eq!(row["path"], json!("/v1/chat/completions"));
    assert_eq!(row["model"], json!(ALIAS));
    assert_eq!(row["state"], json!("completed"));
    assert_eq!(row["http_status"], json!(200));
    assert_eq!(row["stream"], json!(true));
    let id = row["id"].as_str().expect("the record has an id").to_string();
    let detail = rig.monitor_detail(&id);
    assert_eq!(detail["id"], json!(id));
    assert_eq!(detail["output"], json!("ok, done."));
    assert_eq!(
        detail["input"],
        json!(serde_json::to_string_pretty(&body).expect("the request body pretty-prints")),
        "input is the pretty request JSON"
    );
    assert_eq!(detail["http_status"], json!(200));
    assert_eq!(detail["state"], json!("completed"));
}

/// (2) A collected chat request is recorded with `response` the raw JSON body.
#[test]
fn collected_chat_is_recorded_with_the_response_body() {
    let rig = Rig::new("collected_chat", &[], &[]);
    let body =
        json!({"model": ALIAS, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 55, "stream": false});
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        200,
        "the collect answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let listed = rig.wait_one();
    let row = &listed["requests"][0];
    assert_eq!(row["http_status"], json!(200));
    assert_eq!(row["stream"], json!(false));
    assert_eq!(row["state"], json!("completed"));
    let detail = rig.monitor_detail(row["id"].as_str().expect("the record has an id"));
    assert_eq!(
        detail["response"].as_str(),
        Some(String::from_utf8_lossy(&reply.body).as_ref()),
        "response is the raw JSON body"
    );
    let parsed: Value =
        serde_json::from_str(detail["response"].as_str().expect("response is text")).expect("response is JSON");
    assert_eq!(parsed["choices"][0]["message"]["content"], json!("ok, done."));
}

/// (3) A streamed `/v1/messages` request is recorded with its path and the
/// reply text in `output`.
#[test]
fn streamed_messages_is_recorded() {
    let rig = Rig::new("streamed_messages", &[], &[]);
    let body =
        json!({"model": ALIAS, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 55, "stream": true});
    let reply = rig.post("/v1/messages", &body);
    assert_eq!(
        reply.status,
        200,
        "the stream answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let listed = rig.wait_one();
    let row = &listed["requests"][0];
    assert_eq!(row["path"], json!("/v1/messages"));
    assert_eq!(row["state"], json!("completed"));
    assert_eq!(row["http_status"], json!(200));
    let detail = rig.monitor_detail(row["id"].as_str().expect("the record has an id"));
    assert_eq!(detail["output"], json!("ok, done."));
}

/// (4) A `/v1/completions` request is never recorded.
#[test]
fn completions_is_not_recorded() {
    let rig = Rig::new("completions", &[], &[]);
    let body = json!({"model": ALIAS, "prompt": "hi", "max_tokens": 55, "stream": true});
    let reply = rig.post("/v1/completions", &body);
    assert_eq!(
        reply.status,
        200,
        "the stream answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    // Give the hub its chance to (wrongly) record, then assert the list.
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        assert_eq!(rig.monitor()["requests"], json!([]), "completions stays unrecorded");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// (5) `--no-monitor` keeps the rings empty.
#[test]
fn no_monitor_keeps_the_rings_empty() {
    let rig = Rig::new("no_monitor", &[], &["--no-monitor".to_string()]);
    let body =
        json!({"model": ALIAS, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 55, "stream": false});
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        200,
        "the collect answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(rig.monitor(), json!({"requests": [], "in_flight": 0, "capacity": 100}));
}

/// (6) `capacity` is 100 per configured model (one model: 100).
#[test]
fn capacity_is_100_per_model() {
    let rig = Rig::new("capacity", &[], &[]);
    assert_eq!(rig.monitor(), json!({"requests": [], "in_flight": 0, "capacity": 100}));
}

/// (7) A streamed chat refused by body validation (`max_tokens` below -1)
/// is recorded as an error with the 400 and the full error message: the
/// monitor began after the model resolved, before validation.
#[test]
fn streamed_chat_refused_by_validation_is_recorded_as_error() {
    let rig = Rig::new("streamed_bad_value", &[], &[]);
    let body =
        json!({"model": ALIAS, "messages": [{"role": "user", "content": "hi"}], "max_tokens": -2, "stream": true});
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        400,
        "the bad value answers 400: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        String::from_utf8_lossy(&reply.body).contains("\"message\": \"max_tokens: expected an integer >= -1, not -2\""),
        "the 400 names the bad value: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let listed = rig.wait_finished(1);
    let row = &listed["requests"][0];
    assert_eq!(row["path"], json!("/v1/chat/completions"));
    assert_eq!(row["state"], json!("error"));
    assert_eq!(row["http_status"], json!(400));
    assert_eq!(row["stream"], json!(true));
    assert_eq!(
        row["error"],
        json!({"message": "max_tokens: expected an integer >= -1, not -2"})
    );
    let detail = rig.monitor_detail(row["id"].as_str().expect("the record has an id"));
    assert_eq!(
        detail["error"],
        json!({"message": "max_tokens: expected an integer >= -1, not -2"})
    );
    assert_eq!(detail["state"], json!("error"));
    assert_eq!(detail["http_status"], json!(400));
    assert!(
        detail["response"]
            .as_str()
            .expect("response is text")
            .contains("max_tokens: expected an integer >= -1, not -2"),
        "the recorded response carries the full message: {detail}"
    );
}

/// (8) No queue-refusal setup exists in this rig: the queue is unbounded
/// and `control_wait` has no config knob (3600 s default), so filling the
/// slots with the tee's `--hold-gen` only queues a third request. This
/// instead records a streamed refusal that goes through the grant and the
/// engine-start check: an image on a model started without image input is
/// refused 400 before headers, and its record is an error, not a
/// completed 200.
#[test]
fn streamed_chat_refused_after_grant_is_recorded_as_error() {
    let rig = Rig::new("streamed_image_refused", &[], &[]);
    let body = json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}}
        ]}],
        "max_tokens": 55,
        "stream": true
    });
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(
        reply.status,
        400,
        "the image refusal answers 400: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        String::from_utf8_lossy(&reply.body)
            .contains("this server was started without image input (--vision), so it cannot read images"),
        "the 400 names the image fault: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let listed = rig.wait_finished(1);
    let row = &listed["requests"][0];
    assert_eq!(row["state"], json!("error"));
    assert_eq!(row["http_status"], json!(400));
    assert_eq!(
        row["error"],
        json!({"message": "this server was started without image input (--vision), so it cannot read images"})
    );
}

#[test]
fn monitor_list_reports_in_flight_while_a_stream_is_running() {
    let rig = Rig::new("in_flight", &[], &[]);
    let hold = rig
        .boot
        .out_log
        .parent()
        .expect("the boot log has a parent")
        .join("hold");
    fs::write(&hold, b"").expect("the hold file creates");
    let port = rig.boot.port;
    let body = serde_json::to_vec(&chat_body("hi")).expect("the body is JSON");
    let reply = std::thread::scope(|scope| {
        let handle = scope.spawn(move || {
            exchange(
                port,
                &wire("POST", "/v1/chat/completions", &body),
                Instant::now() + TEST_BUDGET,
            )
        });
        let listed = loop {
            let listed = rig.monitor();
            if listed["in_flight"] == json!(1) {
                break listed;
            }
            assert!(
                Instant::now() < rig.deadline,
                "GET /api/monitor never reported one request in flight: {listed} {}",
                rig.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        };
        assert_eq!(listed["in_flight"], json!(1));
        fs::remove_file(&hold).expect("the hold file is released");
        let reply = handle.join().expect("the streamed client joins");
        assert_eq!(
            reply.status,
            200,
            "the stream answers 200: {}",
            String::from_utf8_lossy(&reply.body)
        );
        reply
    });
    assert!(String::from_utf8_lossy(&reply.body).contains("data: [DONE]"));
    let listed = loop {
        let listed = rig.monitor();
        if listed["in_flight"] == json!(0) {
            break listed;
        }
        assert!(
            Instant::now() < rig.deadline,
            "GET /api/monitor never reported zero requests in flight: {listed} {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert_eq!(listed["in_flight"], json!(0));
}

/// (9) A client that disconnects mid-stream: the record still ends,
/// with `finished_at` set and a state other than `queued`.
#[test]
fn disconnect_mid_stream_ends_the_record() {
    let rig = Rig::new("disconnect", &[], &[]);
    // Hold the engine's GEN chunks so the reply cannot finish before the
    // client drops; the hold is released after the drop.
    let hold = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/monitor_recording_bin/disconnect/hold");
    fs::write(&hold, b"").expect("the hold file creates");
    let port = rig.boot.port;
    let body = serde_json::to_vec(&chat_body("hi")).expect("the body is JSON");
    let handle = std::thread::spawn(move || {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let Ok(mut socket) = TcpStream::connect_timeout(&addr, Duration::from_secs(30)) else {
            return;
        };
        let _ = socket.set_read_timeout(Some(Duration::from_secs(30)));
        let _ = socket.write_all(&wire("POST", "/v1/chat/completions", &body));
        // Read the headers, then drop the socket mid-stream.
        let mut buf = [0_u8; 4096];
        let _ = socket.read(&mut buf);
        drop(socket);
    });
    // Bounded wait for the record to begin, then release the engine.
    let _ = rig.wait_one();
    let _ = fs::remove_file(&hold);
    handle.join().expect("the client thread joins");
    let listed = rig.wait_finished(1);
    let row = &listed["requests"][0];
    assert!(row["finished_at"].is_number(), "the disconnected record ends: {row}");
    assert_ne!(row["state"], json!("queued"), "the record is not left queued: {row}");
    assert_ne!(row["state"], json!("running"), "the record is not left running: {row}");
}

/// (10) A streamed `/v1/responses` request is recorded with its path and
/// its output text.
#[test]
fn streamed_responses_is_recorded() {
    let rig = Rig::new("streamed_responses", &[], &[]);
    let body = json!({"model": ALIAS, "input": "hi", "stream": true, "max_output_tokens": 55});
    let reply = rig.post("/v1/responses", &body);
    assert_eq!(
        reply.status,
        200,
        "the stream answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let listed = rig.wait_finished(1);
    let row = &listed["requests"][0];
    assert_eq!(row["path"], json!("/v1/responses"));
    assert_eq!(row["state"], json!("completed"));
    assert_eq!(row["http_status"], json!(200));
    let detail = rig.monitor_detail(row["id"].as_str().expect("the record has an id"));
    assert_eq!(detail["output"], json!("ok, done."));
}

/// (11) A streamed chat's record carries the engine's timings: the fake
/// engine's DONE line reports prompt_ms 5.0 and a non-zero generate_ms,
/// and the finish fallback fills them where the finish chunk has none.
#[test]
fn streamed_chat_record_has_timings() {
    let rig = Rig::new("streamed_timings", &[], &[]);
    let body = chat_body("hi");
    let reply = rig.post("/v1/chat/completions", &body);
    assert_eq!(reply.status, 200, "the stream answers 200");
    let listed = rig.wait_finished(1);
    let row = &listed["requests"][0];
    let detail = rig.monitor_detail(row["id"].as_str().expect("the record has an id"));
    let timings = detail["timings"].as_object().expect("timings is an object");
    assert!(!timings.is_empty(), "timings are non-empty: {detail}");
    assert_eq!(detail["timings"]["prompt_ms"], json!(5.0));
    let generate_ms = detail["timings"]["generate_ms"]
        .as_f64()
        .expect("generate_ms is a number");
    assert!(generate_ms > 0.0, "generate_ms is positive: {detail}");
}
