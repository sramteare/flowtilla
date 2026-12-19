//! TG1b-2: the running rows of `GET /slots` on the REAL `flowtilla` binary.
//!
//! One Basalt model whose `--engine-bin` is the conformance fake
//! (`conformance/fake-engine/fake_batch.py`, through
//! `tests/data/slots_tg1b2_engine/fake_batch.sh`), booted the way
//! `tests/boot_openai_child.rs` boots it - a scratch dir under `logs/tmp/`, a
//! free loopback port through `tests/support/boot_port.rs`, both streams in
//! files, plain HTTP/1.1 written by hand (the crate's dev-dependencies hold no
//! HTTP client and none is added) - and ONE streamed TEXT request sent to
//! `/v1/completions` while `GET /slots` is read beside it.
//!
//! What the request's own row must answer while it streams
//! (`basalt @ 0db0a4faa serve/service.py` 1148-1175): `is_processing`, the
//! served model's name, `generated` over 0, `tok_s` over 0.0 and `state`
//! `"decoding"` - and idle again once the request has ended (the row follows
//! the turn's own end, 1114-1123).
//!
//! It is a TEXT request and not a chat one because the Basalt backend of this
//! tree refuses a message-list prompt outright
//! (`crates/flowtilla-engine/src/basalt/backend/session_map.rs` 95:
//! `Prompt::Messages(_) => Err(EngineError::Unsupported("generate from a
//! message list"))`), which would fail this test for a reason that has nothing
//! to do with `/slots`. It can switch to `/v1/chat/completions` once Basalt
//! chat is wired.
//!
//! The rules of the run, as `boot_openai_child.rs`'s: no `/tmp` (every file
//! lives under `logs/tmp/`), no port 8000/8013, every wait bounded, and a
//! signal only ever goes to the `flowtilla` child this test spawned itself or
//! to the processes that child spawned - never to anybody else's.

use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use flowtilla_engine::basalt::pack::sha256;
use serde_json::{json, Value};

#[path = "support/boot_port.rs"]
mod boot_port;

use boot_port::{fresh_ports, spawn_on_fresh_port, Spawned};

/// The served model's alias: the `model` every one of its rows answers.
const MODEL: &str = "m";
/// The bound of waiting for the binary to boot and its eager load to finish.
const BOOT_WAIT: Duration = Duration::from_secs(90);
/// The bound of one raw socket read: the fake decodes one token per 20 ms
/// (`conformance/fake-engine/fake_batch.py` 20), so an answer never goes quiet
/// for longer than the whole stream.
const READ_WAIT: Duration = Duration::from_secs(30);
/// The poll interval of the `/slots` reads taken while the request streams.
const POLL: Duration = Duration::from_millis(5);
/// The bound of watching for the decoding row while the request streams.
const STREAM_WAIT: Duration = Duration::from_secs(30);
/// The bound of watching the row go idle again once the request has ended.
const IDLE_WAIT: Duration = Duration::from_secs(30);
/// The bound of the graceful stop of our own child, before it is ended by
/// force: the stop ladder ends the engines it spawned (`serve/server.py:884-890
/// @ basalt 0db0a4faa`).
const STOP_WAIT: Duration = Duration::from_secs(20);

/// A scratch dir of this test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tg1b2-slots-real")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the scratch dir creates under logs/tmp: {err}"));
    dir
}

/// `python3` is required: the engine bin runs the conformance fake with it. A
/// missing one fails the test by name, never skips.
fn require_python3() {
    let found = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join("python3"))
        .any(|candidate| fs::metadata(&candidate).is_ok_and(|meta| meta.is_file()));
    assert!(
        found,
        "python3 is required: the engine bin runs the conformance fake with it"
    );
}

/// The engine bin: the one-file `sh` wrapper beside this test's data, which
/// `exec`s the conformance fake. It must be executable - the Basalt backend
/// spawns it as a process.
fn engine_bin() -> PathBuf {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/slots_tg1b2_engine/fake_batch.sh");
    let meta = fs::metadata(&bin).unwrap_or_else(|err| panic!("the engine bin reads at {}: {err}", bin.display()));
    assert!(
        meta.is_file() && meta.permissions().mode() & 0o111 != 0,
        "the engine bin {} is not executable: chmod +x it",
        bin.display()
    );
    bin
}

/// The tokenizer dir the pack's `tokenizer/*` sections carry: the tiny qwen4
/// pack `tests/data/lc5b_tok/` (the pattern `lc5b_basalt_kit.rs` uses). PK2
/// reads the tokenizer off the pack, so the test's model file is a REAL
/// minimal pack built from these files (`main.rs` 1628-1655: the pack opens
/// at boot, `--tokenizer` is no longer read for a Basalt model).
fn tokenizer_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok")
}

/// One section to write: its name, its bytes, and the digest its index entry
/// stores (`None`: the real sha256 of the bytes). Copied from
/// `pk2_pack_boot/support.rs` (the module drags in items this test does not
/// use; the writer itself is what `PK2`'s boot needs).
struct Sec<'a> {
    name: &'a str,
    data: &'a [u8],
    digest: Option<[u8; 32]>,
}

/// The header fields a pack writer takes; everything else stays valid.
/// Copied from `pk2_pack_boot/support.rs`.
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
/// section index (basalt @ 0db0a4faa `tools/model_file.py` 27 `HEADER_BYTES`).
const HEADER_BYTES: usize = 65536;

/// Write the pack at `path`: the header, the index inside the first 64 KiB,
/// the sections right after - the layout Python's `ModelWriter` writes and
/// `ModelFile` reads (basalt @ 0db0a4faa `tools/model_file.py` 21-32,
/// 277-321), copied from `pk2_pack_boot/support.rs`'s `write_pack`.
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

/// The model file the config names (`packs/fake.basalt`, relative to the
/// boot's working dir): a real minimal Qwen4 pack - a meta naming the
/// `qwen4exp` architecture and the `qwen4` chat protocol (`pack_info` reads
/// both, `basalt @ 0db0a4faa, serve/engine/modelfile.py` 108-110) plus the
/// tiny qwen4 tokenizer files as the `tokenizer/*` sections (the set
/// `TOKENIZER_NEEDED` plus the `pre`-naming `tokenizer.json`,
/// `pk2_pack_boot.rs`'s `write_pack_at`). The fake ENGINE never reads it;
/// the binary's start-up does.
fn write_model_pack(dir: &Path) {
    let meta = serde_json::to_vec(&json!({
        "name": MODEL,
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "tokenizer.chat_protocol": "qwen4",
        },
    }))
    .unwrap_or_else(|err| panic!("the meta is valid JSON: {err}"));
    let tok_dir = tokenizer_dir();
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

/// The one-model, one-replica `--config` the binary boots on: a Basalt model
/// (no `"backend"` is Basalt, `flowtilla-config`'s `BACKEND_KINDS`) over the
/// real minimal pack `write_model_pack` writes to `packs/fake.basalt` (the
/// fake ENGINE never reads it; the binary's start-up does), with the engine's
/// own words. `--engine-bin` is NOT here: the config file refuses
/// `server.engine-bin` (`flowtilla-config/src/schema.rs` 638), so it comes
/// from the command line and the merge puts it in every model's words
/// (`main.rs` 1035-1046). `--tokenizer` is gone: PK2 reads the tokenizer off
/// the pack (`main.rs` 1650: it is no longer read for a Basalt model).
fn write_config(dir: &Path) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "models": [{"model": "packs/fake.basalt", "alias": MODEL,
                    "max-running": 2, "grammar": false}],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).unwrap_or_else(|err| panic!("the config is valid JSON: {err}"));
    fs::write(&path, text).unwrap_or_else(|err| panic!("the config file writes: {err}"));
    path
}

/// The last bytes of one of the binary's log files, for every assertion
/// message: a refused start-up is visible in the test failure itself.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(4000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The pids whose parent is `pid`, read from `/proc/<pid>/stat` (the processes
/// our child spawns are ours to end; nobody else's is ever signalled).
fn children_of(pid: u32) -> Vec<u32> {
    let mut kids = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return kids;
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if ppid_of(candidate) == Some(pid) {
            kids.push(candidate);
        }
    }
    kids
}

/// The parent pid of `pid` from its `/proc` stat line (the field after the
/// state, behind the comm's closing parenthesis).
fn ppid_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

/// True while `pid` still stands in `/proc`.
fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).is_dir()
}

/// One signal to one pid of our own: `kill -<name> <pid>`, its status passed
/// over (a pid that already went answers nothing).
fn signal(pid: u32, name: &str) {
    let _ = Command::new("kill")
        .args([format!("-{name}"), pid.to_string()])
        .status();
}

/// The started binary: the child we own, its port and its two log files. Its
/// `Drop` is the last guard - an assertion failing mid-test ends our own
/// `flowtilla` child with SIGTERM (its stop ladder ends the engine it spawned)
/// and whatever of its own children is left with SIGKILL, by pid, so a red test
/// still leaks no process.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a fresh loopback port over this test's
    /// config and the real minimal pack `write_model_pack` writes, with `HOME`
    /// (the pack's cache dir lands under it, never under the real `$HOME`),
    /// `XDG_CACHE_HOME` and `RUST_LOG` set and both streams redirected into
    /// files in the scratch dir. The port is taken and retried by
    /// `boot_port::spawn_on_fresh_port`, which watches the child for its
    /// ready line so a healthy one costs no part of the bound.
    fn start(dir: &Path) -> Self {
        let config = write_config(dir);
        write_model_pack(dir);
        let bin = engine_bin();
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).unwrap_or_else(|err| panic!("the cache dir creates: {err}"));
        let home = dir.join("home");
        fs::create_dir_all(&home).unwrap_or_else(|err| panic!("the home dir creates: {err}"));
        let mut out_log = dir.join("flowtilla.out.log");
        let mut err_log = dir.join("flowtilla.err.log");
        let (child, port) = spawn_on_fresh_port(
            |port| {
                out_log = dir.join(format!("flowtilla-{port}.out.log"));
                err_log = dir.join(format!("flowtilla-{port}.err.log"));
                let out = fs::File::create(&out_log).unwrap_or_else(|err| panic!("the stdout log opens: {err}"));
                let err = fs::File::create(&err_log).unwrap_or_else(|err| panic!("the stderr log opens: {err}"));
                let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                    .arg("--config")
                    .arg(&config)
                    .arg("--host")
                    .arg("127.0.0.1")
                    .arg("--port")
                    .arg(port.to_string())
                    .arg("--engine-bin")
                    .arg(&bin)
                    .current_dir(dir)
                    .env("HOME", &home)
                    .env("XDG_CACHE_HOME", &cache)
                    .env("RUST_LOG", "info")
                    .stdout(Stdio::from(out))
                    .stderr(Stdio::from(err))
                    .spawn()
                    .unwrap_or_else(|err| panic!("the flowtilla binary spawns: {err}"));
                Spawned {
                    child,
                    err_log: err_log.clone(),
                }
            },
            fresh_ports(),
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
        let pid = self.child.id();
        // The children are read BEFORE the router goes: once it has, they are
        // reparented and this test could no longer tell them from anybody's.
        let kids = children_of(pid);
        signal(pid, "TERM");
        let deadline = Instant::now() + STOP_WAIT;
        let mut status = self.child.try_wait().ok().flatten();
        while status.is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
            status = self.child.try_wait().ok().flatten();
        }
        if status.is_none() {
            signal(pid, "KILL");
        }
        for kid in kids {
            if alive(kid) {
                signal(kid, "KILL");
            }
        }
        let _ = self.child.wait();
    }
}

/// One hand-written HTTP/1.1 request with `Connection: close`; a POST carries
/// its JSON body with its `Content-Length`.
fn request(method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let mut head = match body {
        Some(text) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tg1b2-slots-test\r\n\
             Accept: */*\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            text.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tg1b2-slots-test\r\n\
             Accept: */*\r\nConnection: close\r\n\r\n"
        ),
    };
    if let Some(text) = body {
        head.push_str(text);
    }
    head.into_bytes()
}

/// Send `req` on a fresh socket and read the answer until EOF or the per-read
/// [`READ_WAIT`] ends it. A refused connect is an empty answer, not a panic:
/// the boot poll starts before the binary has bound its port. The blocking
/// socket lives on the blocking pool; the whole call is bounded by the timeout
/// it sets on itself.
async fn raw(port: u16, req: Vec<u8>) -> Vec<u8> {
    tokio::task::spawn_blocking(move || {
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        let Ok(mut socket) = TcpStream::connect_timeout(&addr, READ_WAIT) else {
            return Vec::new();
        };
        socket
            .set_read_timeout(Some(READ_WAIT))
            .unwrap_or_else(|err| panic!("the read bound stands: {err}"));
        socket
            .set_write_timeout(Some(READ_WAIT))
            .unwrap_or_else(|err| panic!("the write bound stands: {err}"));
        socket
            .write_all(&req)
            .unwrap_or_else(|err| panic!("the request is written: {err}"));
        let mut data: Vec<u8> = Vec::new();
        let mut buf = [0_u8; 8192];
        loop {
            match socket.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => data.extend_from_slice(&buf[..n]),
                Err(err)
                    if err.kind() == std::io::ErrorKind::WouldBlock || err.kind() == std::io::ErrorKind::TimedOut =>
                {
                    break
                }
                Err(err) => panic!("the answer reads: {err}"),
            }
        }
        data
    })
    .await
    .unwrap_or_else(|err| panic!("the blocking socket read ends: {err}"))
}

/// The status code of an answer's status line.
fn status_of(answer: &[u8]) -> Option<u16> {
    let first_line = String::from_utf8_lossy(answer).lines().next()?.to_owned();
    let mut words = first_line.split(' ');
    let version = words.next()?;
    version.starts_with("HTTP/").then(|| words.next()?.parse().ok())?
}

/// The bytes after the header block.
fn payload_of(answer: &[u8]) -> Vec<u8> {
    match answer.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => answer[n + 4..].to_vec(),
        None => Vec::new(),
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded`: the eager first
/// load has finished. A binary that died is said so with its log tails.
async fn wait_loaded(boot: &mut Boot) {
    let deadline = Instant::now() + BOOT_WAIT;
    loop {
        let exited = boot
            .child
            .try_wait()
            .unwrap_or_else(|err| panic!("try_wait the flowtilla child: {err}"));
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before the model loaded: {}",
            boot.tails()
        );
        let answer = raw(boot.port, request("GET", "/metrics", None)).await;
        if status_of(&answer) == Some(200) {
            let body: Value = serde_json::from_slice(&payload_of(&answer)).unwrap_or(Value::Null);
            // The row is the Python's `/v1/models` entry the assembly carries
            // (`Service.model_entry`, serve/service.py 114-124): `models[].id`
            // names the model, `models[].status.value` its word.
            let loaded = body.get("models").and_then(Value::as_array).is_some_and(|models| {
                models.iter().any(|model| {
                    model.get("id") == Some(&json!(MODEL))
                        && model.get("status").and_then(|status| status.get("value")) == Some(&json!("loaded"))
                })
            });
            if loaded {
                return;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the model never loaded within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// `GET /slots`'s rows, or a panic naming the answer.
async fn slots(port: u16) -> Vec<Value> {
    let answer = raw(port, request("GET", "/slots", None)).await;
    let text = String::from_utf8_lossy(&answer).into_owned();
    assert_eq!(status_of(&answer), Some(200), "GET /slots answered: {text}");
    let body: Value = serde_json::from_slice(&payload_of(&answer))
        .unwrap_or_else(|err| panic!("GET /slots answers JSON: {err} ({text})"));
    match body.as_array() {
        Some(rows) => rows.clone(),
        None => panic!("GET /slots answers a list: {body}"),
    }
}

/// The body of the one streamed TEXT request: `/v1/completions`, a prompt that
/// is a plain string (the Basalt backend tokenizes it in the engine - the fake's
/// INFO reports `text_prompt=1` at `--max-running 2`), and a cap the fake's
/// reply outlives.
fn body() -> String {
    json!({"model": MODEL, "prompt": "hello there", "stream": true, "max_tokens": 8}).to_string()
}

/// The rows' one running row, or `None` where no row runs.
fn running(rows: &[Value]) -> Vec<&Value> {
    rows.iter()
        .filter(|row| row.get("is_processing") == Some(&Value::Bool(true)))
        .collect()
}

/// Watch `GET /slots` while the request streams, and answer the row that runs
/// it: exactly one row is `is_processing`, it carries the served model, and it
/// answers `generated` over 0, `tok_s` over 0.0 and `state` `"decoding"`
/// (`basalt @ 0db0a4faa serve/service.py` 1150, 1158-1175 - a row is busy
/// exactly when a running request sits in it, and decoding IS the first token's
/// stamp being set, 1161). The rows that answer a prefill - no token out yet -
/// are waited past, not failed on.
async fn watch_decoding(port: u16) -> Value {
    let deadline = Instant::now() + STREAM_WAIT;
    loop {
        let last = slots(port).await;
        let busy = running(&last);
        if busy.len() == 1 {
            let row = busy[0];
            let decoding = row.get("state") == Some(&json!("decoding"))
                && row.get("model") == Some(&json!(MODEL))
                && row
                    .get("generated")
                    .and_then(Value::as_u64)
                    .is_some_and(|count| count > 0)
                && row.get("tok_s").and_then(Value::as_f64).is_some_and(|rate| rate > 0.0);
            if decoding {
                return row.clone();
            }
        }
        assert!(
            Instant::now() < deadline,
            "no row decoded within {} s while the request streamed: {} running of {}: {last:?}",
            STREAM_WAIT.as_secs(),
            running(&last).len(),
            last.len()
        );
        tokio::time::sleep(POLL).await;
    }
}

/// Watch `GET /slots` until the row the request ran in is idle again: the row
/// follows the turn's own end, not the client's (`basalt @ 0db0a4faa
/// serve/service.py` 1114-1123, 1150).
async fn wait_idle(port: u16, id: u64) {
    let deadline = Instant::now() + IDLE_WAIT;
    loop {
        let rows = slots(port).await;
        let row = rows
            .iter()
            .find(|row| row.get("id").and_then(Value::as_u64) == Some(id));
        let Some(row) = row else {
            panic!("the row {id} is gone from GET /slots: {rows:?}");
        };
        if row.get("is_processing") == Some(&Value::Bool(false)) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "row {id} never went idle within {} s: {rows:?}",
            IDLE_WAIT.as_secs()
        );
        tokio::time::sleep(POLL).await;
    }
}

/// TG1b-2: the real binary's `/slots` shows a streaming request decoding on its
/// own row - busy, the served model, `generated` and `tok_s` over 0, `state`
/// `"decoding"` - and idle again once the request has ended.
#[tokio::test]
async fn a_streaming_text_request_decodes_on_its_own_row_of_the_real_binary() {
    require_python3();
    let dir = scratch("streaming-decoding");
    let booted = tokio::task::spawn_blocking(move || Boot::start(&dir)).await;
    let mut boot = match booted {
        Ok(boot) => boot,
        Err(err) => panic!("the boot rig's task ends: {err}"),
    };
    wait_loaded(&mut boot).await;
    // The stream and the reads run beside each other: the request is what keeps
    // the turn - and the row with it - live, so the reads have to be taken
    // while it runs.
    let stream = tokio::spawn(raw(boot.port, request("POST", "/v1/completions", Some(&body()))));
    let row = watch_decoding(boot.port).await;
    let ended = match tokio::time::timeout(READ_WAIT, stream).await {
        Ok(ended) => ended,
        Err(elapsed) => panic!("the streamed request never ended within {elapsed:?}: {}", boot.tails()),
    };
    let answer = match ended {
        Ok(answer) => answer,
        Err(err) => panic!("the request's task died: {err}"),
    };
    assert!(
        !answer.is_empty(),
        "the streamed request answered nothing: {}",
        boot.tails()
    );
    let id = row
        .get("id")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("the running row's id is a number: {row:?}"));
    wait_idle(boot.port, id).await;
}
