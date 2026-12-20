//! EU5 step B rehearsal: a promotion and a rollback of one model, against
//! the REAL `flowtilla` binary and the conformance fake engine - no GPU,
//! no live router, no real engine. Four phases, each a fresh boot over the
//! same config except the model's `"engine-bin"` (the EU3 promotion move):
//!
//! a. baseline: the fake as is (`INFO engine=0.0.1`) - the model answers a
//!    chat request and `/v1/rollback_signals` is `[]`.
//! b. promote to a refused engine: the fake's `INFO` rewritten to
//!    `engine=0.11.0`, with `"server": {"lazy": true}` so the load is
//!    deferred to a chat request instead of the eager first load - the
//!    version gate refuses that load, a sticky `boot_failed` signal
//!    names the model, the gate's text and that `engine_bin`, the
//!    server still answers `/health`, and
//!    `tools/canary/rollback_signal.py` exits 1.
//! c. roll back: the phase-a script again, over phase b's same scratch
//!    dir, cache and config file (only `"engine-bin"` changes) - the
//!    model answers, phase b's `boot_failed` row is gone, signals are
//!    `[]`, the watcher exits 0.
//! d. promote to an engine speaking a word the router does not know: one
//!    `ENCM 3 ok` line after `READY` - the model still answers and the
//!    signals show `not_understood` with `unknown_word 1`.
//!
//! The helpers are copied only as far as this test needs them, from
//! `basalt_s_binary.rs` (the `Boot`/`boot_port`/`proc_guard` spawn, the
//! minimal real pack from `tests/data/lc5b_tok`, the raw-socket HTTP
//! exchange). Scratch lives under `logs/tmp/eu5_rehearsal`, ports are free
//! loopback ports, and every phase stops its binary before the next boots.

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
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::{json, Value};

/// The bound of the start-up wait: the eager load launches the fake and
/// waits for its `READY` (or, in phase b, for the gate's refusal to settle).
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of polling `/v1/rollback_signals` for the entry a phase pins.
const SIGNAL_WAIT: Duration = Duration::from_secs(30);
/// The bound of one chat request.
const CHAT_WAIT: Duration = Duration::from_secs(30);
/// The bound of the server's exit after our own SIGTERM.
const STOP_WAIT: Duration = Duration::from_secs(15);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(30);
/// The context the fake advertises (`--ready`).
const CTX: i64 = 4096;
/// The model's alias, the id a request names.
const ALIAS: &str = "fake";
/// The fake's slots: the scripts' `--max-running`, so it advertises
/// `text_prompt=1`.
const SLOTS: i64 = 2;
/// The words `--list-flags` answers: the probe runs before the engine, and
/// the script must exit 0 on it instead of starting the fake.
const FLAG_LIST: &str = "--list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan";

/// A scratch dir of this test under `logs/tmp/` (no `/tmp`, no `/dev/null`).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/eu5_rehearsal")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The conformance fake engine every phase's script runs.
fn fake_batch() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/fake-engine/fake_batch.py")
}

/// The tokenizer dir the pack's `tokenizer/*` sections carry: the tiny
/// qwen4 pack `tests/data/lc5b_tok/` (the pattern `basalt_s_binary.rs` uses).
fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok")
}

/// Write `script` at `dir/name`, executable, and return its path.
fn write_script(dir: &Path, name: &str, script: &str) -> String {
    let bin = dir.join(name);
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// The phase-a/c engine: a script that answers `--list-flags` and otherwise
/// execs the fake as is, with the two words the config cannot carry.
fn plain_engine(dir: &Path) -> String {
    write_script(
        dir,
        "engine.sh",
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' {flags}; exit 0; fi\nexec python3 \"{fake}\" \"$@\" --max-running {slots} --ready {ctx}\n",
            flags = FLAG_LIST,
            fake = fake_batch().display(),
            slots = SLOTS,
            ctx = CTX
        ),
    )
}

/// The stdout proxy behind the phase-b/d engines: spawns the fake, pumps
/// the parent's stdin to the child's stdin raw (a byte thread, so the
/// router's `PROMPT` bodies never see a line filter), and forwards the
/// child's stdout line by line with one edit per mode:
///
/// - `rewrite`: the `INFO` line's `engine=0.0.1` becomes `engine=0.11.0`.
/// - `unknown`: after the first `READY` line is forwarded, one
///   `ENCM 3 ok` line is emitted, then forwarding resumes.
fn proxy_source() -> &'static str {
    r#"import os, subprocess, sys, threading

mode, fake = sys.argv[1], sys.argv[2]
child = subprocess.Popen([sys.executable, fake, *sys.argv[3:]], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

def pump_stdin():
    try:
        while True:
            # os.read returns as soon as any bytes arrive; a buffered
            # read(8192) would hold a short PROMPT body back until EOF.
            chunk = os.read(0, 8192)
            if not chunk:
                break
            child.stdin.write(chunk)
            child.stdin.flush()
    except (BrokenPipeError, ValueError):
        pass
    finally:
        try:
            child.stdin.close()
        except Exception:
            pass

threading.Thread(target=pump_stdin, daemon=True).start()
sent = False
out = sys.stdout
for raw in child.stdout:
    text = raw.decode(errors="replace")
    if mode == "rewrite" and text.startswith("INFO"):
        text = text.replace("engine=0.0.1", "engine=0.11.0")
    out.write(text)
    out.flush()
    if mode == "unknown" and not sent and text.startswith("READY"):
        sent = True
        out.write("ENCM 3 ok\n")
        out.flush()
child.wait()
"#
}

/// The phase-b/d engine: a script that answers `--list-flags` and otherwise
/// runs the fake through [`proxy_source`] in `mode`.
fn proxy_engine(dir: &Path, mode: &str) -> String {
    let proxy = dir.join("proxy_engine.py");
    fs::write(&proxy, proxy_source()).expect("the proxy writes into the scratch dir");
    write_script(
        dir,
        &format!("engine-{mode}.sh"),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' {flags}; exit 0; fi\nexec python3 \"{proxy}\" \"{mode}\" \"{fake}\" \"$@\" --max-running {slots} --ready {ctx}\n",
            flags = FLAG_LIST,
            proxy = proxy.display(),
            mode = mode,
            fake = fake_batch().display(),
            slots = SLOTS,
            ctx = CTX
        ),
    )
}

/// One section to write: its name, its bytes, and the digest its index
/// entry stores (`None`: the real sha256 of the bytes).
struct Sec<'a> {
    name: &'a str,
    data: &'a [u8],
    digest: Option<[u8; 32]>,
}

/// The header fields a pack writer takes; everything else stays valid.
struct Head {
    magic: [u8; 8],
    version: u32,
    /// `None`: the number of sections written.
    n: Option<u32>,
    /// `None`: what the sections need.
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

/// The header window of a pack: the first 64 KiB hold the header and the
/// section index.
const HEADER_BYTES: usize = 65536;

/// Write the pack at `path`: the header, the index inside the first 64 KiB,
/// the sections right after.
fn write_pack(path: &Path, head: &Head, secs: &[Sec]) {
    let mut entries = Vec::new();
    let mut offset = HEADER_BYTES as u64;
    let mut body = Vec::new();
    for s in secs {
        let digest = s.digest.unwrap_or_else(|| sha256(s.data));
        entries.push((s.name, offset, s.data.len() as u64, digest));
        body.extend_from_slice(s.data);
        offset += s.data.len() as u64;
    }
    let n = head.n.unwrap_or_else(|| {
        u32::try_from(entries.len()).unwrap_or_else(|why| panic!("the section count fits u32: {why}"))
    });
    let file_bytes = head.file_bytes.unwrap_or(offset);
    let mut out = Vec::new();
    out.extend_from_slice(&head.magic);
    out.extend_from_slice(&head.version.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&file_bytes.to_le_bytes());
    out.extend_from_slice(&[0u8; 40]);
    for (name, off, size, digest) in &entries {
        let mut entry = [0u8; 128];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[64..72].copy_from_slice(&off.to_le_bytes());
        entry[72..80].copy_from_slice(&size.to_le_bytes());
        entry[80..112].copy_from_slice(digest);
        out.extend_from_slice(&entry);
    }
    out.resize(HEADER_BYTES, 0);
    out.extend_from_slice(&body);
    fs::write(path, &out).unwrap_or_else(|why| panic!("the pack {} writes: {why}", path.display()));
}

/// The model file the config names: a real minimal Qwen4 pack - a meta
/// naming the `qwen4exp` architecture and the `qwen4` chat protocol, plus
/// the tiny qwen4 tokenizer files as the `tokenizer/*` sections. The fake
/// engine never reads it; the binary's start-up does.
fn write_model_pack(dir: &Path) {
    let meta = serde_json::to_vec(&json!({
        "name": ALIAS,
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "tokenizer.chat_protocol": "qwen4",
        },
    }))
    .unwrap_or_else(|err| panic!("the meta is valid JSON: {err}"));
    let tok_dir = tokenizer();
    let read = |name: &str| {
        fs::read(tok_dir.join(name)).unwrap_or_else(|err| panic!("the tokenizer file {name} reads: {err}"))
    };
    let secs = [
        Sec {
            name: "meta",
            data: &meta,
            digest: None,
        },
        Sec {
            name: "tokenizer/vocab.json",
            data: &read("vocab.json"),
            digest: None,
        },
        Sec {
            name: "tokenizer/merges.txt",
            data: &read("merges.txt"),
            digest: None,
        },
        Sec {
            name: "tokenizer/token_type.json",
            data: &read("token_type.json"),
            digest: None,
        },
        Sec {
            name: "tokenizer/tokenizer.json",
            data: &read("tokenizer.json"),
            digest: None,
        },
    ];
    let packs = dir.join("packs");
    fs::create_dir_all(&packs).unwrap_or_else(|err| panic!("the packs dir creates: {err}"));
    write_pack(&packs.join("fake.basalt"), &Head::default(), &secs);
}

/// The v2 `--config` of one phase: one Basalt model over the real minimal
/// pack, with `"engine-bin"` set to the phase's script - the one key a
/// promotion changes. `"ready"` is the context, as in `basalt_s_binary.rs`.
/// `lazy` sets `"server": {"lazy": true}` (a server option, not a model
/// key, `crates/flowtilla-config/src/schema.rs`; the first model's merged
/// settings carry it), which keeps the eager first load from running.
fn write_config(dir: &Path, engine_bin: &str) -> PathBuf {
    write_config_lazy(dir, engine_bin, false)
}

fn write_config_lazy(dir: &Path, engine_bin: &str, lazy: bool) -> PathBuf {
    write_model_pack(dir);
    let mut server = json!({});
    if lazy {
        server["lazy"] = json!(true);
    }
    let config = json!({
        "version": 2,
        "server": server,
        "engine": {},
        "models": [{
            "model": "packs/fake.basalt",
            "alias": ALIAS,
            "engine-bin": engine_bin,
            "ready": CTX,
        }],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for assertion messages.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The started binary: the child we own, its port and its two log files.
/// Its `Drop` ends exactly this test's process tree.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over `config`,
    /// with the model's file `"engine-bin"` deciding its engine and
    /// `cli_engine` only the `--engine-bin` fallback for models with none.
    fn start(dir: &Path, config: &Path, cli_engine: &str) -> Self {
        become_subreaper();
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
                let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                    .arg("--config")
                    .arg(config)
                    .arg("--engine-bin")
                    .arg(cli_engine)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .current_dir(dir)
                    .env("HOME", &home)
                    .env("XDG_CACHE_HOME", &cache)
                    .env("RUST_LOG", "info")
                    .stdout(Stdio::from(out))
                    .stderr(Stdio::from(err))
                    .spawn()
                    .expect("the flowtilla binary spawns");
                boot_port::Spawned {
                    child,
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

    /// The tails of both logs, for an assertion message.
    fn tails(&self) -> String {
        format!(
            "stdout tail:\n{}\nstderr tail:\n{}",
            tail(&self.out_log),
            tail(&self.err_log)
        )
    }

    /// The router's base URL on this boot's free loopback port.
    fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

impl Drop for Boot {
    fn drop(&mut self) {
        end_tree(REAP_WAIT);
        let _ = self.child.try_wait();
    }
}

/// Stop a phase's binary with our own SIGTERM and wait for its exit; the
/// `Drop` that follows ends any engine left in the tree.
fn stop(boot: &mut Boot) {
    let pid = boot.child.id();
    if boot.child.try_wait().expect("try_wait the flowtilla child").is_none() {
        let deadline = Instant::now() + STOP_WAIT;
        let mut kill = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .spawn()
            .expect("kill TERM on our own child");
        while kill.try_wait().expect("try_wait the kill").is_none() {
            assert!(
                Instant::now() < deadline,
                "kill -TERM did not return within {} s",
                STOP_WAIT.as_secs()
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        while boot.child.try_wait().expect("try_wait the flowtilla child").is_none() {
            assert!(
                Instant::now() < deadline,
                "flowtilla did not exit within {} s of our SIGTERM: {}",
                STOP_WAIT.as_secs(),
                boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    // The engine should follow its server out; give it a brief grace and
    // leave any straggler to the Drop's end_tree.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !descendants(own_pid()).is_empty() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The answer of a socket that never answered.
fn no_answer() -> Reply {
    Reply {
        status: 0,
        body: Vec::new(),
    }
}

/// One answer of the binary: its status and body.
struct Reply {
    status: u16,
    body: Vec<u8>,
}

/// The bytes after an answer's header block.
fn payload_of(answer: &[u8]) -> Vec<u8> {
    match answer.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => answer[n + 4..].to_vec(),
        None => Vec::new(),
    }
}

/// One hand-written HTTP/1.1 request with `Connection: close`.
fn wire(method: &str, path: &str, body: &[u8]) -> Vec<u8> {
    let length = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: eu5-rehearsal\r\nAccept: */*\r\n\
         {length}Connection: close\r\n\r\n"
    );
    let mut req = head.into_bytes();
    req.extend_from_slice(body);
    req
}

/// Send one request on a fresh socket and read the answer until EOF, the
/// per-read [`READ_WAIT`] or `deadline`. A refused connect is an empty
/// answer, not a panic: the health poll starts before the bind.
fn exchange(port: u16, req: &[u8], deadline: Instant) -> Reply {
    let left = || {
        let bound = deadline.saturating_duration_since(Instant::now()).min(READ_WAIT);
        (bound >= Duration::from_millis(1)).then_some(bound)
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Some(bound) = left() else {
        return no_answer();
    };
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        return no_answer();
    };
    let Some(bound) = left() else {
        return no_answer();
    };
    let _ = socket.set_write_timeout(Some(bound));
    if socket.write_all(req).is_err() {
        return no_answer();
    }
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    while let Some(bound) = left() {
        let _ = socket.set_read_timeout(Some(bound));
        match socket.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => break,
            Err(e) => panic!("the answer reads: {e}"),
        }
    }
    let text = String::from_utf8_lossy(&data).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let body = payload_of(&data);
    Reply { status, body }
}

/// `GET /health` until it answers 200.
fn wait_health(boot: &mut Boot, within: Duration) {
    let deadline = Instant::now() + within;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        let reply = exchange(boot.port, &wire("GET", "/health", &[]), deadline);
        if reply.status == 200 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /health never answered 200 within {} s (last: {}): {}",
            within.as_secs(),
            reply.status,
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// One `GET /health` must answer 200 (the server is still up).
fn assert_health(boot: &Boot) {
    let deadline = Instant::now() + CHAT_WAIT;
    let reply = exchange(boot.port, &wire("GET", "/health", &[]), deadline);
    assert_eq!(
        reply.status,
        200,
        "GET /health still answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
}

/// One `GET /v1/rollback_signals` parsed: status 200 and JSON, or a panic.
fn signals_now(boot: &Boot) -> Value {
    let deadline = Instant::now() + CHAT_WAIT;
    let reply = exchange(boot.port, &wire("GET", "/v1/rollback_signals", &[]), deadline);
    assert_eq!(
        reply.status,
        200,
        "GET /v1/rollback_signals answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    serde_json::from_slice(&reply.body).expect("/v1/rollback_signals answers JSON")
}

/// Poll `/v1/rollback_signals` until `wanted` holds for its body, or panic
/// naming the last body and the log tails.
fn poll_signals(boot: &Boot, wanted: impl Fn(&Value) -> bool, what: &str) -> Value {
    let deadline = Instant::now() + SIGNAL_WAIT;
    loop {
        let got = signals_now(boot);
        if wanted(&got) {
            return got;
        }
        assert!(
            Instant::now() < deadline,
            "no {what} in /v1/rollback_signals within {} s (last: {got}): {}",
            SIGNAL_WAIT.as_secs(),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// `POST /v1/chat/completions` with one user message for [`ALIAS`].
fn chat(boot: &Boot) -> Reply {
    let deadline = Instant::now() + CHAT_WAIT;
    let body = serde_json::to_vec(&json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": "Say hi."}],
    }))
    .expect("the chat body is JSON");
    exchange(boot.port, &wire("POST", "/v1/chat/completions", &body), deadline)
}

/// The chat answer a serving model gives: 200 with a non-empty choice.
fn assert_answers(boot: &Boot) {
    let reply = chat(boot);
    assert_eq!(
        reply.status,
        200,
        "the chat request answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let body: Value = serde_json::from_slice(&reply.body).expect("the chat answer is JSON");
    assert!(
        body["choices"].as_array().is_some_and(|choices| !choices.is_empty()),
        "the chat answer carries a choice: {body}"
    );
}

/// Run `tools/canary/rollback_signal.py` with `args` against `boot`, and
/// return its exit code, stdout and stderr.
fn rollback_signal(boot: &Boot, args: &[&str]) -> (i32, String, String) {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/canary/rollback_signal.py");
    let output = Command::new("python3")
        .arg(&script)
        .arg("--url")
        .arg(boot.url())
        .args(args)
        .output()
        .expect("rollback_signal.py runs");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Phase a: the fake as is - the model answers, no signals.
fn phase_a() {
    let dir = scratch("a-baseline");
    let engine = plain_engine(&dir);
    let config = write_config(&dir, &engine);
    let mut boot = Boot::start(&dir, &config, &engine);
    wait_health(&mut boot, BOOT_WAIT);
    assert_answers(&boot);
    assert_eq!(
        signals_now(&boot),
        json!({"rollback_signals": []}),
        "a healthy baseline carries no rollback signal"
    );
    stop(&mut boot);
}

/// Phase b: promote to `engine=0.11.0` - the model is `"lazy"`, so a
/// chat request triggers its load and the version gate refuses it; the
/// sticky `boot_failed` signal names model, gate text and `engine_bin`,
/// the server still answers `/health`, and the watcher script exits 1.
/// Returns the scratch dir and config file phase c reuses.
fn phase_b() -> (PathBuf, PathBuf) {
    let dir = scratch("bc-promotion-rollback");
    let fallback = plain_engine(&dir);
    let engine = proxy_engine(&dir, "rewrite");
    let config = write_config_lazy(&dir, &engine, true);
    let mut boot = Boot::start(&dir, &config, &fallback);
    wait_health(&mut boot, BOOT_WAIT);
    // Trigger the deferred load: the gate refuses it, so the chat
    // request is refused and the server stays up.
    let reply = chat(&boot);
    assert_ne!(
        reply.status,
        200,
        "the chat request triggering the refused load is refused: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let got = poll_signals(
        &boot,
        |body| body["rollback_signals"].as_array().is_some_and(|rows| rows.len() == 1),
        "one boot_failed entry",
    );
    let row = &got["rollback_signals"][0];
    assert_eq!(row["model"], json!(ALIAS), "the signal names the model: {got}");
    assert_eq!(row["reason"], json!("boot_failed"), "the signal is boot_failed: {got}");
    assert!(
        row["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("newer than every verified version")),
        "the detail carries the gate's text: {got}"
    );
    assert_eq!(
        row["engine_bin"],
        json!(engine),
        "the signal names the promoted engine: {got}"
    );
    let (code, stdout, stderr) = rollback_signal(&boot, &["--model", ALIAS]);
    assert_eq!(
        code, 1,
        "rollback_signal.py exits 1 on a signal: stdout={stdout} stderr={stderr}"
    );
    assert!(
        stdout.contains(&format!("SIGNAL {ALIAS} boot_failed:")),
        "the watcher prints the SIGNAL line: {stdout}"
    );
    assert!(stdout.contains(&engine), "the SIGNAL line names the engine: {stdout}");
    assert_health(&boot);
    stop(&mut boot);
    (dir, config)
}

/// Phase c: roll back to the phase-a script over phase b's same scratch
/// dir, cache and config file - only `"engine-bin"` changes - so the
/// rollback is a restart over the same state. The model answers again,
/// phase b's `boot_failed` row is gone, no signals, the watcher exits 0.
fn phase_c(dir: &Path, config: &Path) {
    let engine = plain_engine(dir);
    let rewritten = write_config_lazy(dir, &engine, true);
    assert_eq!(rewritten, config, "phase c reuses phase b's config file");
    let mut boot = Boot::start(dir, config, &engine);
    wait_health(&mut boot, BOOT_WAIT);
    assert_answers(&boot);
    let signals = signals_now(&boot);
    assert!(
        !signals["rollback_signals"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row["reason"] == "boot_failed")),
        "the phase-b boot_failed row is gone after the rollback: {signals}"
    );
    assert_eq!(
        signals,
        json!({"rollback_signals": []}),
        "a rolled-back model carries no rollback signal"
    );
    let (code, _stdout, _stderr) = rollback_signal(&boot, &["--model", ALIAS, "--watch", "1", "--timeout", "5"]);
    assert_eq!(code, 0, "the watcher exits 0 when no signal appears");
    stop(&mut boot);
}

/// Phase d: promote to an engine that speaks `ENCM` after `READY` - the
/// model still answers, and the signals show `not_understood`.
fn phase_d() {
    let dir = scratch("d-unknown-word");
    let fallback = plain_engine(&dir);
    let engine = proxy_engine(&dir, "unknown");
    let config = write_config(&dir, &engine);
    let mut boot = Boot::start(&dir, &config, &fallback);
    wait_health(&mut boot, BOOT_WAIT);
    assert_answers(&boot);
    let got = poll_signals(
        &boot,
        |body| body["rollback_signals"].as_array().is_some_and(|rows| rows.len() == 1),
        "one not_understood entry",
    );
    let row = &got["rollback_signals"][0];
    assert_eq!(row["model"], json!(ALIAS), "the signal names the model: {got}");
    assert_eq!(
        row["reason"],
        json!("not_understood"),
        "the signal is not_understood: {got}"
    );
    assert!(
        row["detail"]
            .as_str()
            .is_some_and(|detail| detail.contains("unknown_word 1")),
        "the detail counts one unknown word: {got}"
    );
    assert_eq!(
        row["engine_bin"],
        json!(engine),
        "the signal names the promoted engine: {got}"
    );
    let (code, stdout, stderr) = rollback_signal(&boot, &["--model", ALIAS, "--watch", "1", "--timeout", "10"]);
    assert_eq!(
        code, 1,
        "the watcher exits 1 on a signal: stdout={stdout} stderr={stderr}"
    );
    assert!(
        stdout.contains(&format!("SIGNAL {ALIAS} not_understood:")),
        "the watcher prints the SIGNAL line: {stdout}"
    );
    stop(&mut boot);
}

/// The rehearsal: baseline, promotion refused by the gate, rollback, and a
/// promotion speaking an unknown protocol word - four fresh boots, one
/// config key changed between them.
#[test]
fn eu5_promotion_rehearsal() {
    phase_a();
    let (dir, config) = phase_b();
    phase_c(&dir, &config);
    phase_d();
}
