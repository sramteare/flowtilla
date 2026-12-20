//! CC1: the conversation cache end to end - the session key, the pin header and
//! the cache reuse - through the REAL `flowtilla` binary, the Basalt backend and
//! the stdin wire, to the conformance fake engine (`conformance/fake-engine/
//! fake_batch.py`) under the raw-byte tee, and back.
//!
//! The harness is `tests/basalt_c2_chat_binary.rs`'s (the `Rig`/`Boot` start-up,
//! the hand-written HTTP/1.1 with the test's own headers, the raw-byte tee
//! around the conformance fake, the written qwen4 pack that attaches the chat
//! render) with the fake's words parameterized per test: `--max-running`,
//! `--reuse`, `--slotcache`, `--slot0solo`, `--soloany`, `--continuous`.
//!
//! What the wire can and cannot show, and what each test therefore reads:
//!
//! * The session string itself never travels the wire - the engine's slot core
//!   uses it to place runs (`session/board.rs` `pick_slot`/`claim_slot`), so the
//!   recording's `BGEN`/`SGEN` slot words are the only ground truth for "this
//!   conversation landed in that slot" (the fake's own `--log` is the Python
//!   test's ground truth, `serve/tests/test_parallel.py` 1130-1160).
//! * The reuse figure is the fake's `DONE` `reused` word (`fake_batch.py` 247),
//!   which the session core reads into `Usage.cached_tokens`
//!   (`session_map.rs` `cost_of`), and the chat answer carries it as
//!   `usage.prompt_tokens_details.cached_tokens` (`flowtilla-api` `usage_json`).
//! * A pin (`x-session-conversations: 1`, `serve/handler.py` 185-188) shows up
//!   as ONE slot over two OVERLAPPING requests of one session: the second waits
//!   on the session's own busy slot (`board.rs` `pick_slot`'s pin arm) instead
//!   of taking a free unowned one. The overlap is real: the fake runs under
//!   `--continuous`, so every request is admitted into a slot (a `BGEN` run
//!   decays through batch windows, `fake_batch.py` 101-133, and answers the
//!   queue between them), the second request is sent only once the first's
//!   `BGEN` line is in the recording, and its prompts hold `LONGREPLY` so the
//!   fake paces its reply (`fake_batch.py` 78-84).
//! * The Responses route is open (LD-R slice c1: its translation now carries
//!   everything the render reads - `render_ok: true`, `flowtilla-api`
//!   `responses/request.rs`), so its pin test drives the same overlapping
//!   serialization on `/v1/responses` that the chat and Messages routes show.
//!
//! The rules of the run are the S binary tests': no `/tmp` and no `/dev/null`
//! (every file lives under `logs/tmp/cc1_session_cache`), free ports from
//! binding `127.0.0.1:0`, every wait bounded, a signal only ever to this test's
//! own process tree, and no HTTP client crate (`reqwest` is banned here): the
//! requests are hand-written HTTP/1.1 on a `TcpStream`.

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

use flowtilla_engine::basalt::pack;
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::{json, Value};

/// The whole test's budget, from the boot to the end of its teardown: one deadline under
/// nextest's 120 s termination (`.config/nextest.toml`: 4 periods of 30 s), so the `Boot`'s drop
/// always runs.
const TEST_BUDGET: Duration = Duration::from_secs(100);
/// The bound of the start-up wait: the eager load launches the fake and waits for its `READY`.
const BOOT_WAIT: Duration = Duration::from_secs(45);
/// The bound of the server's exit after our own SIGTERM, part of the teardown's reserve.
const STOP_WAIT: Duration = Duration::from_secs(20);
/// The grace the stopped binary's engine tree may take to leave this test's tree.
const TREE_GRACE: Duration = Duration::from_secs(10);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(30);
/// The context the fake advertises (`--ready`): every expected cap is computed from it.
const CTX: i64 = 4096;
/// The model's alias, the id `/v1/models` lists and a request names.
const ALIAS: &str = "basalt";

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`, no `/dev/null`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/cc1_session_cache")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The raw-byte tee of `crates/flowtilla-engine/tests/basalt_la4/tee_engine.py`, which records
/// every stdin byte it relays and starts `conformance/fake-engine/fake_batch.py` on the rest.
fn tee() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/basalt_la4/tee_engine.py")
}

/// The tokenizer dir the pack's `tokenizer/*` sections carry: the tiny qwen4 dir
/// `tests/data/c2_tok/` (the set `tests/basalt_c2_chat_binary.rs`'s pack A carries, for the
/// reason its own doc names: PK2 reads the tokenizer off the pack at boot).
fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/c2_tok")
}

/// One tokenizer file of [`tokenizer`]'s dir as bytes.
fn read_tok(name: &str) -> Vec<u8> {
    fs::read(tokenizer().join(name)).unwrap_or_else(|err| panic!("the tokenizer file {name} reads: {err}"))
}

/// The `tokenizer/tokenizer.json` section naming `pre: qwen4` (the pack's dialect, as
/// `tests/basalt_c2_chat_binary.rs`'s `tokenizer_json`).
fn tokenizer_json() -> Vec<u8> {
    let mut value: Value = serde_json::from_slice(&read_tok("tokenizer.json")).expect("c2_tok's tokenizer.json parses");
    value["pre"] = json!("qwen4");
    serde_json::to_vec(&value).expect("the tokenizer.json section serializes")
}

/// Write the pack at `path`: the 64-byte header, the 128-byte index entries inside the first
/// 64 KiB, the sections right after, every digest the real sha256 (the minimal pack writer of
/// `tests/basalt_c2_chat_binary.rs`, copied).
fn write_pack(path: &Path, secs: &[(&str, &[u8])]) {
    const HEADER_BYTES: usize = 65536;
    let mut entries = Vec::new();
    let mut offset = HEADER_BYTES as u64;
    let mut body = Vec::new();
    for &(name, data) in secs {
        entries.push((name, offset, data.len() as u64, pack::sha256(data)));
        body.extend_from_slice(data);
        offset += data.len() as u64;
    }
    let n = u32::try_from(entries.len()).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(b"BASALTMF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&n.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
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
    fs::write(path, &out).expect("the pack writes");
}

/// The model file the config names: the qwen4exp pack with the `qwen4` chat protocol and NO
/// template section - the shape `tests/basalt_c2_chat_binary.rs`'s pack A is, so the binary
/// attaches the Qwen4 render and a chat/messages request becomes the text path's PROMPT.
fn write_model_pack(dir: &Path) {
    let meta = serde_json::to_vec(&json!({
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "tokenizer.chat_protocol": "qwen4",
        },
    }))
    .expect("the meta is valid JSON");
    let vocab = read_tok("vocab.json");
    let merges = read_tok("merges.txt");
    let token_type = read_tok("token_type.json");
    let tok_json = tokenizer_json();
    let packs = dir.join("packs");
    fs::create_dir_all(&packs).expect("the packs dir creates");
    write_pack(
        &packs.join("model.basalt"),
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", &vocab),
            ("tokenizer/merges.txt", &merges),
            ("tokenizer/token_type.json", &token_type),
            ("tokenizer/tokenizer.json", &tok_json),
        ],
    );
}

/// The engine binary of one test: a scratch-dir script that runs the tee around the fake with
/// the slot count, the context and the test's own words (`--reuse`, `--slotcache`,
/// `--slot0solo`, `--soloany`, `--continuous`, ...).
fn engine_bin(dir: &Path, slots: i64, flags: &str) -> String {
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let argv_log = dir.join("engine.argv");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" \
         --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx} {flags}\n",
        argv = argv_log.display(),
        tee = tee().display(),
        rec = rec.display(),
        hold = hold.display(),
        slots = slots,
        ctx = CTX,
        flags = flags,
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// The restart-restore test's engine: the TEST-ONLY persisting stub
/// (`tests/data/cc1/persist_batch.py`, the conformance fake plus a conversation cache under
/// `--conversation-cache-dir`) instead of the tee-around-fake pair - the tee starts
/// `fake_batch.py` by name and cannot wrap the stub, and the stub records its own run and
/// PMATCH lines under `--log`. `--continuous` so every request runs admitted in a slot (a `BGEN`
/// line naming it, the ground truth this test reads), and `--reuse` so the fake's reuse figure
/// (its `DONE` `reused` word) comes from the `held` streams - which the stub persists, alongside
/// the slots' `held_slot`, under the scratch dir, so they survive the engine's death and the
/// restart `/v1/unload` + `/v1/load` brings.
fn stub_engine(dir: &Path) -> String {
    let stub = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/cc1/persist_batch.py");
    let log = dir.join("stub.log");
    let cache = dir.join("conversations");
    let bin = dir.join("run_stub.sh");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nexec python3 \"{stub}\" --max-running 2 --ready {ctx} --slotcache --continuous \
         --reuse --conversation-cache-dir \"{cache}\" --log \"{log}\"\n",
        stub = stub.display(),
        ctx = CTX,
        cache = cache.display(),
        log = log.display(),
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// The v2 `--config` of one test: one Basalt model over the written pack and `"ready"` the
/// context, plus - when the test names one - the server's `--session-headers` list (the option
/// `crates/flowtilla-config/src/schema.rs` 133 carries, read by `startup/mod.rs`
/// `session_headers_of`).
fn write_config(dir: &Path, session_headers: Option<&str>) -> PathBuf {
    write_model_pack(dir);
    let mut server = serde_json::Map::new();
    if let Some(headers) = session_headers {
        server.insert("session-headers".to_string(), json!(headers));
    }
    let config = json!({
        "version": 2,
        "server": Value::Object(server),
        "engine": {},
        "models": [{
            "model": "packs/model.basalt",
            "alias": ALIAS,
            "ready": CTX,
        }],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for every assertion message.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The started binary: the child we own, its port and its two log files. Its `Drop` ends
/// exactly this test's tree.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over `config` and the engine
    /// script `bin`, with `HOME` (the pack's cache dir lands under it), `XDG_CACHE_HOME` and
    /// `RUST_LOG` set and both streams redirected into files in the scratch dir.
    fn start(dir: &Path, config: &Path, bin: &str) -> Self {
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
                    .arg(bin)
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
}

impl Drop for Boot {
    fn drop(&mut self) {
        end_tree(REAP_WAIT);
        let _ = self.child.try_wait();
    }
}

/// The answer of a socket that never answered: status 0, no body.
fn no_answer() -> Reply {
    Reply {
        status: 0,
        body: Vec::new(),
    }
}

/// One answer of the binary: its status line's code and its body bytes (de-chunked when the
/// answer arrived chunked).
#[derive(Debug)]
struct Reply {
    status: u16,
    body: Vec<u8>,
}

/// The body of a `Transfer-Encoding: chunked` answer taken apart (the harness's own copy, as
/// `tests/basalt_c2_chat_binary.rs`'s).
fn unchunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let stop = body[i..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map_or(body.len(), |n| i + n);
        let head = String::from_utf8_lossy(&body[i..stop]).into_owned();
        let size = usize::from_str_radix(head.split(';').next().unwrap_or("").trim(), 16).unwrap_or(0);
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

/// The bytes after an answer's header block.
fn payload_of(answer: &[u8]) -> Vec<u8> {
    match answer.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => answer[n + 4..].to_vec(),
        None => Vec::new(),
    }
}

/// One hand-written HTTP/1.1 request with `Connection: close` and the test's own header
/// lines - the session headers and the pin header ride here - then `body` as the JSON POST.
fn wire_with(method: &str, path: &str, body: &[u8], headers: &[(&str, &str)]) -> Vec<u8> {
    let mut extra = String::new();
    for (name, value) in headers {
        extra.push_str(name);
        extra.push_str(": ");
        extra.push_str(value);
        extra.push_str("\r\n");
    }
    let length = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: cc1-session-cache\r\nAccept: */*\r\n\
         {extra}{length}Connection: close\r\n\r\n"
    );
    let mut req = head.into_bytes();
    req.extend_from_slice(body);
    req
}

/// Send one request on a fresh socket and read the answer until EOF, the per-read [`READ_WAIT`]
/// or the caller's absolute `deadline`, whichever comes first (the harness's own copy, as
/// `tests/basalt_s_binary.rs`'s `exchange`).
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
    let header = |want: &str| {
        text.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case(want).then(|| value.trim().to_string())
        })
    };
    let chunked = header("transfer-encoding").is_some_and(|value| value.contains("chunked"));
    let body = payload_of(&data);
    Reply {
        status,
        body: if chunked { unchunk(&body) } else { body },
    }
}

/// `GET /health` until it answers 200: the binary leaves the start-up 503 only once its eager
/// load has shown the model. A binary that died is said so with its log tails.
fn wait_health(boot: &mut Boot, within: Duration) {
    let deadline = Instant::now() + within;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        let reply = exchange(boot.port, &wire_with("GET", "/health", &[], &[]), deadline);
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

/// The engine's stdin recording of one test: every byte the tee relayed to the fake.
fn recording(dir: &Path) -> Vec<u8> {
    fs::read(dir.join("stdin.bin")).unwrap_or_default()
}

/// The recording with every `PROMPT <n>` head and its `n` body bytes taken out, split into
/// lines: what is left holds the engine's command lines (the harness's own copy, as
/// `tests/basalt_s_binary.rs`'s `commands`).
fn commands(bytes: &[u8]) -> Vec<String> {
    let mut kept = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"PROMPT ") {
            let mut j = i + b"PROMPT ".len();
            let mut digits = String::new();
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                digits.push(char::from(bytes[j]));
                j += 1;
            }
            if !digits.is_empty() && j < bytes.len() && bytes[j] == b'\n' {
                let n: usize = digits.parse().unwrap_or(usize::MAX);
                i = (j + 1 + n).min(bytes.len());
                continue;
            }
        }
        kept.push(bytes[i]);
        i += 1;
    }
    let mut lines: Vec<String> = String::from_utf8_lossy(&kept).split('\n').map(str::to_string).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// The run lines of a recording (the `GEN`/`GENI`/`BGEN`/`BGENI`/`SGEN`/`SGENI` heads), in
/// order.
fn runs(bytes: &[u8]) -> Vec<String> {
    commands(bytes)
        .into_iter()
        .filter(|line| {
            matches!(
                line.split_whitespace().next().unwrap_or(""),
                "GEN" | "GENI" | "BGEN" | "BGENI" | "SGEN" | "SGENI"
            )
        })
        .collect()
}

/// The slots of a recording's slot-carrying run lines (`BGEN`/`SGEN` and their image forms),
/// in order: the engine's own words for the slots it placed its requests in, the ground truth
/// every slot assertion below reads.
fn run_slots(bytes: &[u8]) -> Vec<u64> {
    runs(bytes)
        .into_iter()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let head = words.next().unwrap_or("");
            if matches!(head, "SGEN" | "SGENI" | "BGEN" | "BGENI") {
                words.next().and_then(|slot| slot.parse().ok())
            } else {
                None
            }
        })
        .collect()
}

/// Poll the recording until it carries at least `count` run lines, and answer their slots.
/// Bounded by `deadline`: a recording that never shows them is a failure with the binary's log
/// tails, never a hang.
fn wait_for_runs(dir: &Path, count: usize, deadline: Instant) -> Vec<u64> {
    loop {
        let bytes = recording(dir);
        let slots = run_slots(&bytes);
        if slots.len() >= count {
            return slots;
        }
        assert!(
            Instant::now() < deadline,
            "the recording never showed {count} run lines (showed {}): {}",
            slots.len(),
            tail(&dir.join("flowtilla.err.log"))
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// One request thread's answer, waited for until `deadline`.
fn answered(rx: &std::sync::mpsc::Receiver<Reply>, deadline: Instant) -> Reply {
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(reply) => return reply,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("the request's thread ended before it answered")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => assert!(
                Instant::now() < deadline,
                "the request never answered within the test budget"
            ),
        }
    }
}

/// One booted binary, its scratch dir and its deadline: the fixture every test below starts
/// from. `flags` are the fake's own words beyond the slot count and the context.
struct Rig {
    dir: PathBuf,
    boot: Boot,
    deadline: Instant,
}

impl Rig {
    fn new(name: &str, slots: i64, flags: &str, session_headers: Option<&str>) -> Self {
        let dir = scratch(name);
        let engine = engine_bin(&dir, slots, flags);
        let config = write_config(&dir, session_headers);
        let mut boot = Boot::start(&dir, &config, &engine);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            dir,
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    /// [`Rig::new`] over the persisting stub engine ([`stub_engine`]): the same boot, health
    /// wait and teardown, and only the engine differs.
    fn stub(name: &str) -> Self {
        let dir = scratch(name);
        let engine = stub_engine(&dir);
        let config = write_config(&dir, None);
        let mut boot = Boot::start(&dir, &config, &engine);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            dir,
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    /// One POST with the test's own header lines, on any route.
    fn post(&self, path: &str, body: &Value, headers: &[(&str, &str)]) -> Reply {
        let bytes = serde_json::to_vec(body).expect("the body is JSON");
        let req = wire_with("POST", path, &bytes, headers);
        exchange(self.boot.port, &req, self.deadline)
    }

    /// `POST /v1/chat/completions` with the session headers.
    fn chat(&self, messages: &Value, max_tokens: u32, headers: &[(&str, &str)]) -> Reply {
        let body = json!({
            "model": ALIAS,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": "none",
        });
        self.post("/v1/chat/completions", &body, headers)
    }

    /// The engine's stdin recording.
    fn recording(&self) -> Vec<u8> {
        recording(&self.dir)
    }

    /// The end of one test: our own SIGTERM to the binary, the wait for its exit, and then no
    /// live process left in this test's own tree.
    fn ended(&mut self) {
        let pid = self.boot.child.id();
        if self
            .boot
            .child
            .try_wait()
            .expect("try_wait the flowtilla child")
            .is_none()
        {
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
            loop {
                if self
                    .boot
                    .child
                    .try_wait()
                    .expect("try_wait the flowtilla child")
                    .is_some()
                {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "flowtilla did not exit within {} s of our SIGTERM: {}",
                    STOP_WAIT.as_secs(),
                    self.boot.tails()
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        let deadline = Instant::now() + TREE_GRACE;
        let left = loop {
            let left = descendants(own_pid())
                .into_iter()
                .filter(|pid| match fs::read_to_string(format!("/proc/{pid}/stat")) {
                    Ok(stat) => stat
                        .rfind(')')
                        .and_then(|end| stat[end + 1..].split_whitespace().next())
                        .is_some_and(|state| state != "Z" && state != "X"),
                    Err(err)
                        if err.kind() == std::io::ErrorKind::NotFound
                            || err.raw_os_error() == Some(rustix::io::Errno::SRCH.raw_os_error()) =>
                    {
                        false
                    }
                    Err(err) => panic!("/proc/{pid}/stat cannot be read: {err}"),
                })
                .collect::<Vec<u32>>();
            if left.is_empty() || Instant::now() >= deadline {
                break left;
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        assert!(
            left.is_empty(),
            "processes {left:?} of this test's own tree are still alive {} s after the binary stopped",
            TREE_GRACE.as_secs()
        );
    }
}

/// One chat turn's answer as the test reads it: the 200, the reply's text and the usage's
/// cached-token figure.
#[derive(Debug)]
struct Turn {
    status: u16,
    content: String,
    cached: u64,
}

fn turn_of(reply: &Reply) -> Turn {
    let body: Value =
        serde_json::from_slice(&reply.body).unwrap_or_else(|err| panic!("the answer is JSON: {err} ({reply:?})"));
    Turn {
        status: reply.status,
        content: body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        cached: body["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0),
    }
}

/// A conversation's first turn: the user message only.
fn first_turn(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// The conversation a first turn (`text`, replied `reply`) grows: the user turn, the assistant
/// turn the engine answered, and the next user turn.
fn grown(text: &str, reply: &str, next: &str) -> Value {
    json!([
        {"role": "user", "content": text},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": next},
    ])
}

/// The conversation `msgs` grows by one more turn: the assistant turn the engine answered and
/// the next user turn.
fn grown_by(msgs: &Value, reply: &str, next: &str) -> Value {
    let mut items = msgs.as_array().cloned().unwrap_or_default();
    items.push(json!({"role": "assistant", "content": reply}));
    items.push(json!({"role": "user", "content": next}));
    Value::Array(items)
}

// ---- the session key places the conversation ----------------------------------------------------------------------

/// Python: adapted `serve/tests/test_parallel.py::ParallelService::
/// test_the_same_session_lands_in_the_same_slot` (with the reuse evidence the Python test's
/// `kept` reads): two sessions' first turns land in their own slots although a third slot is
/// free, and each conversation's next turn - continuing its own - returns to the slot its K/V
/// sits in, with the fake's reuse figure (`DONE`'s `reused` word) carried into the answer's
/// `usage.prompt_tokens_details.cached_tokens`.
#[test]
fn the_same_session_lands_in_the_same_slot_and_reuses_its_conversation() {
    let mut rig = Rig::new("same_slot", 3, "--reuse --slotcache --slot0solo --soloany", None);
    let alpha = "alpha ".repeat(40);
    let beta = "beta ".repeat(30);
    let s1 = [("x-session-id", "s1")];
    let s2 = [("x-session-id", "s2")];
    let a1 = turn_of(&rig.chat(&first_turn(&alpha), 16, &s1));
    let b1 = turn_of(&rig.chat(&first_turn(&beta), 16, &s2));
    assert_eq!(a1.status, 200, "the first turn answers: {}", a1.content);
    assert_eq!(b1.status, 200, "the first turn answers: {}", b1.content);
    let after_first = run_slots(&rig.recording());
    assert_eq!(after_first.len(), 2, "two runs, one per session: {after_first:?}");
    assert_ne!(after_first[0], after_first[1], "two conversations, two slots");

    let a2 = turn_of(&rig.chat(&grown(&alpha, &a1.content, "second"), 16, &s1));
    let b2 = turn_of(&rig.chat(&grown(&beta, &b1.content, "second"), 16, &s2));
    assert_eq!(a2.status, 200, "the second turn answers: {}", a2.content);
    assert_eq!(b2.status, 200, "the second turn answers: {}", b2.content);
    let after_second = run_slots(&rig.recording());
    assert_eq!(after_second.len(), 4, "one run per turn: {after_second:?}");
    assert_eq!(
        after_second[2], after_first[0],
        "s1's next turn returns to s1's slot although a free slot stands"
    );
    assert_eq!(after_second[3], after_first[1], "s2's next turn returns to s2's slot");
    assert!(a2.cached > 0, "s1's turn reuses its conversation's start: {a2:?}");
    assert!(b2.cached > 0, "s2's turn reuses its conversation's start: {b2:?}");
    // The session key's own guard, and the reason the key must reach the engine at all: a THIRD
    // session asking with a prompt that continues what s1's slot holds (s1's latest turn) must
    // not take s1's slot - ownership keeps it out of the unowned pool - and lands in the free,
    // unowned slot instead. Without the session key the pick's `best` would follow the prompt's
    // held prefix straight into s1's slot (the plant this assertion exists for).
    let third = turn_of(&rig.chat(
        &grown_by(&grown(&alpha, &a1.content, "second"), &a2.content, "cross"),
        16,
        &[("x-session-id", "s3")],
    ));
    assert_eq!(third.status, 200, "the third session answers: {}", third.content);
    let all = run_slots(&rig.recording());
    assert_eq!(all.len(), 5, "one run per turn: {all:?}");
    assert_ne!(
        all[4], after_first[0],
        "s3 does not take s1's slot although its prompt continues s1's conversation: {all:?}"
    );
    rig.ended();
}

/// Python: adapted `serve/tests/test_parallel.py::ParallelService::
/// test_a_per_request_id_is_not_a_session` - the engine's `slot_owner` map is not a figure this
/// port exposes, so the test reads the wire instead: two OVERLAPPING requests carrying only
/// `x-client-request-id` (plus the pin header, which without a session must not serialize)
/// take two slots, where a request-id bound as a session would have pinned the second onto
/// the first's busy slot. The key reading itself is pinned at the API level
/// (`flowtilla-api`'s `a_per_request_id_is_not_a_session`).
#[test]
fn a_per_request_id_binds_no_session_slot_even_under_the_pin_header() {
    let mut rig = Rig::new("request_id", 2, "--continuous", None);
    let headers = [("x-client-request-id", "req-1"), ("x-session-conversations", "1")];
    let (tx, rx) = std::sync::mpsc::channel();
    let port = rig.boot.port;
    let deadline = rig.deadline;
    let body_a = json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": "blocker LONGREPLY ".repeat(4)}],
        "max_tokens": 64,
        "reasoning_effort": "none",
    });
    let req_a = wire_with(
        "POST",
        "/v1/chat/completions",
        &serde_json::to_vec(&body_a).unwrap(),
        &headers,
    );
    std::thread::spawn(move || {
        let reply = exchange(port, &req_a, deadline);
        tx.send(reply).expect("the answer sends");
    });
    wait_for_runs(&rig.dir, 1, deadline);
    let body_b = json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": "blocker LONGREPLY ".repeat(5)}],
        "max_tokens": 64,
        "reasoning_effort": "none",
    });
    let reply_b = rig.post("/v1/chat/completions", &body_b, &headers);
    assert_eq!(reply_b.status, 200, "the second request answers: {}", reply_b.status);
    assert_eq!(answered(&rx, deadline).status, 200, "the first request answers");
    let slots = run_slots(&rig.recording());
    assert_eq!(slots.len(), 2, "one run per request: {slots:?}");
    assert_ne!(
        slots[0], slots[1],
        "a request-id names no session, so nothing holds one slot: {slots:?}"
    );
    rig.ended();
}

/// Python: adapted `serve/tests/test_parallel.py::ParallelService::
/// test_opencode_and_custom_session_headers_take_precedence` (the custom half): with
/// `--session-headers x-custom-conv` configured, a request carrying BOTH the built-in
/// `x-session-id` and the custom header belongs to the CUSTOM one - a continuation of the
/// first request's conversation lands in a slot of its own, where the built-in header winning
/// would have returned it to the first slot (the session's own, holding the conversation).
#[test]
fn a_custom_session_header_takes_precedence_over_the_built_ones() {
    let mut rig = Rig::new("custom_header", 2, "--slot0solo --soloany", Some("x-custom-conv"));
    let alpha = "alpha ".repeat(40);
    let headers_one = [("x-session-id", "parent"), ("x-custom-conv", "c1")];
    let headers_two = [("x-session-id", "parent"), ("x-custom-conv", "c2")];
    let first = turn_of(&rig.chat(&first_turn(&alpha), 16, &headers_one));
    assert_eq!(first.status, 200, "the first turn answers: {}", first.content);
    let after_first = run_slots(&rig.recording());
    assert_eq!(after_first.len(), 1, "one run for the first turn: {after_first:?}");
    let second = turn_of(&rig.chat(&grown(&alpha, &first.content, "second"), 16, &headers_two));
    assert_eq!(second.status, 200, "the second turn answers: {}", second.content);
    let after_second = run_slots(&rig.recording());
    assert_eq!(after_second.len(), 2, "one run per turn: {after_second:?}");
    assert_ne!(
        after_second[1], after_first[0],
        "the custom header names the session, so the continuation takes a slot of its own"
    );
    rig.ended();
}

/// The body's own `session_id` (`serve/handler.py` 181-182, the last arm of `_session_id`)
/// reaches the engine and names the conversation's slot: a body session's continuation returns
/// to the slot the body session's first turn took, while a DIFFERENT body session's
/// continuation of the same conversation takes a slot of its own.
#[test]
fn the_body_session_id_reaches_the_engine_and_names_its_slot() {
    let mut rig = Rig::new("body_session", 2, "--slot0solo --soloany", None);
    let alpha = "alpha ".repeat(40);
    let body = |session: &str, messages: Value| json!({"session_id": session, "model": ALIAS, "messages": messages, "max_tokens": 16, "reasoning_effort": "none"});
    let first = turn_of(&rig.post("/v1/chat/completions", &body("bs-1", first_turn(&alpha)), &[]));
    assert_eq!(first.status, 200, "the first turn answers: {}", first.content);
    let after_first = run_slots(&rig.recording());
    assert_eq!(after_first.len(), 1, "one run for the first turn: {after_first:?}");
    let same = turn_of(&rig.post(
        "/v1/chat/completions",
        &body("bs-1", grown(&alpha, &first.content, "second")),
        &[],
    ));
    assert_eq!(same.status, 200, "the same body session answers: {}", same.content);
    let other = turn_of(&rig.post(
        "/v1/chat/completions",
        &body("bs-2", grown(&alpha, &first.content, "second")),
        &[],
    ));
    assert_eq!(other.status, 200, "the other body session answers: {}", other.content);
    let after = run_slots(&rig.recording());
    assert_eq!(after.len(), 3, "one run per turn: {after:?}");
    assert_eq!(
        after[1], after_first[0],
        "the body session's continuation returns to its own slot"
    );
    assert_ne!(
        after[2], after_first[0],
        "a different body session is a different conversation, in a slot of its own"
    );
    rig.ended();
}

// ---- the pin header -----------------------------------------------------------------------------------------------

/// Python: adapted `serve/tests/test_parallel.py::ParallelService::
/// test_x_session_conversations_1_pins_session_to_one_slot`: two OVERLAPPING requests of one
/// session carrying `x-session-conversations: 1` serialize on ONE slot - the second waits on
/// the session's own busy slot (`board.rs` `pick_slot`'s pin arm) - so the recording's run
/// lines carry one slot only. The overlap is real: under `--continuous` every request is
/// admitted into a slot and decays through batch windows, the second request rides only after
/// the first's `BGEN` is in the recording, and the `LONGREPLY` prompts pace the fake's reply.
#[test]
fn x_session_conversations_1_pins_the_session_to_one_slot() {
    let mut rig = Rig::new("pin_chat", 2, "--continuous", None);
    let headers = [("x-session-id", "pi-1"), ("x-session-conversations", "1")];
    let (slots, _content) = overlapping_pair(&mut rig, "/v1/chat/completions", &headers, chat_body);
    assert_eq!(slots.len(), 2, "both requests ran, one line each: {slots:?}");
    assert_eq!(
        slots[0], slots[1],
        "the pinned session serialized on its own single slot: {slots:?}"
    );
    rig.ended();
}

/// Python: adapted `serve/tests/test_parallel.py::ParallelService::
/// test_overlapping_requests_of_one_session_spread_over_slots`: the same two overlapping
/// requests WITHOUT the header spread over two slots - the session's first slot is busy with
/// the first request, so the second takes a free slot of its own - and a later turn of the
/// session still finds its conversation in the first slot.
#[test]
fn overlapping_requests_of_one_session_spread_over_slots_without_the_pin_header() {
    let mut rig = Rig::new("spread", 2, "--continuous", None);
    let headers = [("x-session-id", "pi-1")];
    let (slots, first_content) = overlapping_pair(&mut rig, "/v1/chat/completions", &headers, chat_body);
    assert_eq!(slots.len(), 2, "both requests ran, one line each: {slots:?}");
    assert_ne!(
        slots[0], slots[1],
        "one request per slot, neither queued behind the other: {slots:?}"
    );
    let after = turn_of(&rig.chat(
        &grown(
            &format!("blocker LONGREPLY {}", "alpha".repeat(10)),
            &first_content,
            "more",
        ),
        16,
        &headers,
    ));
    assert_eq!(after.status, 200, "the later turn answers: {}", after.content);
    let all = run_slots(&rig.recording());
    assert_eq!(all.len(), 3, "one run per turn: {all:?}");
    assert_eq!(
        all[2], slots[0],
        "the session's next turn finds its conversation in the slot it left holding it"
    );
    rig.ended();
}

/// The pin header on the Messages route (`serve/handler.py` 1617): the same serialization the
/// chat route shows, on `/v1/messages`'s own body.
#[test]
fn the_messages_route_pins_its_session_to_one_slot() {
    let mut rig = Rig::new("pin_messages", 2, "--continuous", None);
    let headers = [("x-session-id", "pi-1"), ("x-session-conversations", "1")];
    let (slots, _content) = overlapping_pair(&mut rig, "/v1/messages", &headers, messages_body);
    // The Messages body carries no `reasoning_effort`, so the Qwen4 dialect opens a thinking
    // block and each request runs as two passes (two run lines each) - the count is the
    // template's, and the pin's proof is that EVERY line sits in the one slot.
    assert!(slots.len() >= 2, "both requests ran: {slots:?}");
    assert!(
        slots.windows(2).all(|pair| pair[0] == pair[1]),
        "the pinned session serialized on its own single slot: {slots:?}"
    );
    rig.ended();
}

/// The pin header on the Responses route (`serve/handler.py` 1157 asks the pin too): the same
/// serialization the chat and Messages routes show, on `/v1/responses`'s own body. The
/// Responses translation now carries everything the render reads (LD-R slice c1, `render_ok:
/// true`), so the message list reaches the engine and the pin's slot serialization is observable
/// here as well.
#[test]
fn the_responses_route_pins_its_session_to_one_slot() {
    let mut rig = Rig::new("pin_responses", 2, "--continuous", None);
    let headers = [("x-session-id", "pi-1"), ("x-session-conversations", "1")];
    let (slots, _content) = overlapping_pair(&mut rig, "/v1/responses", &headers, responses_body);
    // The Responses body names no `reasoning_effort`, so the default effort may think and each
    // request may run as two passes (two run lines each) - the count is the template's, and the
    // pin's proof is that EVERY line sits in the one slot.
    assert!(slots.len() >= 2, "both requests ran: {slots:?}");
    assert!(
        slots.windows(2).all(|pair| pair[0] == pair[1]),
        "the pinned session serialized on its own single slot: {slots:?}"
    );
    rig.ended();
}

// ---- the overlapping pair every pin test drives --------------------------------------------------------------------

/// The chat body of one overlapping pin request.
fn chat_body(prompt: &str) -> Value {
    json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "reasoning_effort": "none",
    })
}

/// The Messages body of one overlapping pin request.
fn messages_body(prompt: &str) -> Value {
    json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
    })
}

/// The Responses body of one overlapping pin request: `input` as the string the route turns
/// into the conversation, the cap as `max_output_tokens`, no stream.
fn responses_body(prompt: &str) -> Value {
    json!({
        "model": ALIAS,
        "input": prompt,
        "max_output_tokens": 64,
    })
}

/// Two OVERLAPPING requests of one session on `path`: the first rides in its own thread, the
/// second is sent only once the first's run line is in the recording (its slot claimed and
/// busy), and both answers come back 200. The answer is the recording's run slots, in order,
/// and the first request's reply text (the conversation's first turn, for a continuation).
fn overlapping_pair(
    rig: &mut Rig,
    path: &str,
    headers: &[(&str, &str)],
    body_of: impl Fn(&str) -> Value,
) -> (Vec<u64>, String) {
    let (tx, rx) = std::sync::mpsc::channel();
    let port = rig.boot.port;
    let deadline = rig.deadline;
    let prompt_a = format!("blocker LONGREPLY {}", "alpha".repeat(10));
    let req_a = wire_with("POST", path, &serde_json::to_vec(&body_of(&prompt_a)).unwrap(), headers);
    std::thread::spawn(move || {
        let reply = exchange(port, &req_a, deadline);
        tx.send(reply).expect("the answer sends");
    });
    wait_for_runs(&rig.dir, 1, deadline);
    let reply_b = rig.post(
        path,
        &body_of(&format!("blocker LONGREPLY {}", "beta".repeat(14))),
        headers,
    );
    assert_eq!(
        reply_b.status, 200,
        "the second request answers 200: {}",
        reply_b.status
    );
    let reply_a = answered(&rx, deadline);
    assert_eq!(reply_a.status, 200, "the first request answers 200");
    let parsed = serde_json::from_slice::<Value>(&reply_a.body).ok();
    let content = parsed
        .as_ref()
        .and_then(|body| body["choices"][0]["message"]["content"].as_str().map(str::to_string))
        // The Messages route answers its own shape: the content block of the message.
        .or_else(|| {
            parsed
                .as_ref()
                .and_then(|body| body["content"][0]["text"].as_str().map(str::to_string))
        })
        .unwrap_or_default();
    (run_slots(&rig.recording()), content)
}

// ---- the restore after the engine's restart ------------------------------------------------------------------------

/// The lines of the persisting stub's own log (`--log`): the run lines it was sent and the
/// PMATCH replies it answered.
fn stub_log_lines(dir: &Path) -> Vec<String> {
    fs::read_to_string(dir.join("stub.log"))
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

/// The slots of the stub log's slot-carrying run lines (`BGEN`/`SGEN`), in order.
fn stub_run_slots(dir: &Path) -> Vec<u64> {
    stub_log_lines(dir)
        .into_iter()
        .filter(|line| line.starts_with("BGEN ") || line.starts_with("SGEN "))
        .filter_map(|line| line.split_whitespace().nth(1).and_then(|word| word.parse().ok()))
        .collect()
}

/// One control-route call, retried while the router answers 409 (the model busy): the restart
/// test's unload and load.
fn control(rig: &Rig, path: &str, body: &Value) -> Reply {
    let mut reply = rig.post(path, body, &[]);
    let deadline = Instant::now() + Duration::from_secs(30);
    while reply.status == 409 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
        reply = rig.post(path, body, &[]);
    }
    reply
}

/// The restart half of the restore proof: the conversation cache the Python engine keeps on disk
/// (`--conversation-cache-dir`, the `CONV ... restored=` figures of `serve/engine/process.py` 9).
/// Here the TEST-ONLY persisting stub keeps the held conversations under the scratch dir;
/// `/v1/unload` ends the engine process and `/v1/load` starts a new one, and the conversation's
/// next turn re-enters the SAME slot: the restarted engine's `PMATCH` answers the restored
/// conversation's match (the restore-carrying command), the run lands in the slot the
/// conversation left holding it, and the answer's cached-token figure reports the restored start
/// reused (`DONE`'s `reused` word).
///
/// The SLEEP half of the same proof is blocked by the wiring that remains, not
/// by the fake: the server now installs the real checkpoint driver
/// (`main.rs`'s `basalt_backend`, via `with_driver`), but `--idle-sleep` is
/// still a config option no server code reads and the conformance fake still
/// answers no `SLEEP`/`WAKE` at all (`fake_batch.py`'s loop knows none; an
/// unknown line is an `ERR`), so no idle-sleep path reaches the driver yet.
/// The stub therefore speaks the protocol and persists the conversations, and
/// this test drives the restart the server does offer (`/v1/unload` +
/// `/v1/load`).
#[test]
fn a_restarted_engine_restores_the_held_conversation() {
    let mut rig = Rig::stub("restore");
    let alpha = "alpha ".repeat(40);
    let s1 = [("x-session-id", "s1")];
    let first = turn_of(&rig.chat(&first_turn(&alpha), 16, &s1));
    assert_eq!(first.status, 200, "the first turn answers: {}", first.content);
    let before = stub_run_slots(&rig.dir);
    assert_eq!(before.len(), 1, "the first turn ran once: {before:?}");

    let unloaded = control(&rig, "/v1/unload", &json!({"model": ALIAS}));
    assert_eq!(
        unloaded.status,
        200,
        "the unload answers: {}",
        String::from_utf8_lossy(&unloaded.body)
    );
    let loaded = control(&rig, "/v1/load", &json!({"model": ALIAS}));
    assert_eq!(
        loaded.status,
        200,
        "the load answers: {}",
        String::from_utf8_lossy(&loaded.body)
    );

    let second = turn_of(&rig.chat(&grown(&alpha, &first.content, "second"), 16, &s1));
    assert_eq!(second.status, 200, "the second turn answers: {}", second.content);
    assert!(
        second.cached > 0,
        "the restarted engine reused the restored conversation's start: {second:?}"
    );
    // The engine process really did die and a NEW one started: the stub marks its own start with
    // its PID, and the log carries two different ones - the restore came from the cache dir, not
    // from a process that never ended.
    let lines = stub_log_lines(&rig.dir);
    let stubs: Vec<&str> = lines.iter().filter_map(|line| line.strip_prefix("STUB ")).collect();
    assert_eq!(stubs.len(), 2, "the stub started twice: {stubs:?}");
    assert_ne!(
        stubs[0], stubs[1],
        "the second start is a NEW engine process: {stubs:?}"
    );
    let after = stub_run_slots(&rig.dir);
    assert_eq!(after.len(), 2, "one run per turn: {after:?}");
    assert_eq!(
        after[1], before[0],
        "the conversation re-entered the slot it left holding it"
    );
    // The restore-carrying command: the restarted engine's PMATCH reported the restored match.
    let pmatch = stub_log_lines(&rig.dir)
        .into_iter()
        .rev()
        .find(|line| line.starts_with("PMATCH "))
        .unwrap_or_default();
    let restored: Vec<(usize, i64)> = pmatch
        .split_whitespace()
        .skip(2)
        .enumerate()
        .filter_map(|(slot, pair)| {
            pair.split_once(':')
                .and_then(|(match_word, _)| match_word.parse::<i64>().ok())
                .map(|m| (slot, m))
        })
        .filter(|(_, m)| *m > 0)
        .collect();
    assert!(
        !restored.is_empty(),
        "the restarted engine's PMATCH reported the restored conversation: {pmatch}"
    );
    assert_eq!(
        restored[0].0 as u64, before[0],
        "the match is the conversation's own slot: {pmatch}"
    );
    rig.ended();
}
