//! C2a2: a `/v1/chat/completions` request through the REAL `flowtilla` binary reaches the Basalt
//! engine as the PROMPT the real Python renders for it - the golden corpus of `tools/le4_fixtures.py`
//! (basalt @ 0db0a4faa) over the wire the engine actually reads.
//!
//! The harness is `tests/basalt_s_binary.rs`'s - the `Rig`/`Boot` start-up, the hand-written
//! HTTP/1.1, the raw-byte tee around the conformance fake - with ONE difference: the model file is
//! a written PACK (the minimal pack writer of `tests/basalt_c2_render_of.rs`, copied), because the
//! chat render is the pack's (C2a1: `qwen4_render_of` reads the pack's arch, protocol and template
//! and hands `ServedBasalt` the Qwen4 render or nothing). Pack A is the live MXFP8 shape - arch
//! `qwen4exp`, `tokenizer.chat_protocol` `qwen4`, no template section - so the binary attaches the
//! render and a chat request becomes the text path's PROMPT; pack B is the plain Qwen shape - arch
//! `qwen4exp`, no protocol, no template - so the Qwen dialect gets no render and its message lists
//! stay refused.
//!
//! The goldens are `crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json`, written by
//! `tools/le4_fixtures.py` running the REAL Python: each `openai` case's `request_wire` - the request
//! exactly as Python received it, `"model": "basalt"` and all - goes out BYTE FOR BYTE as the body of
//! `POST /v1/chat/completions`, never parsed and re-serialized (the corpus's `request` is key-sorted,
//! so re-serializing it is not the bytes Python got), and the rig's alias IS that `basalt`, so the
//! request needs no edit at all. The recording's i-th PROMPT must be Python's own - the header line
//! `PROMPT <nbytes><header_words>`
//! (serve/engine/process.py 1889-1891) and the body `text` (= `body + tail`) as UTF-8 bytes. The
//! header carries the ` plain=...`/` cut=...` words after the byte count, so the readers below read
//! the whole header line to its `\n` and the count off its second word; a PROMPT body carries no
//! trailing newline and a rendered body carries newlines of its own, so the recording is read as
//! RAW BYTES, never as lines (the traps `tests/basalt_c1a_render_text.rs`'s doc names).
//!
//! The gate (C), lane D: the Basalt chat render runs for any `Prompt::Messages`, but a route's
//! translation must carry everything Python's render reads before its message list may be rendered.
//! `openai` does - its translation carries a non-empty `reasoning_content` of ANY role now
//! (`serve/frontend.py` 690-695), so (a) drives every rendered `openai` case, the reasoning ones
//! included, and none is skipped. `anthropic` does too (LD-R slice b: each text block its own
//! part, the `developer` role as the system turn it is, a turn's thinking joined into its
//! `reasoning_content`, the unnamed blocks dropped), so (c) drives ALL of its corpus cases against
//! Python's own HTTP answers. `responses` does too since LD-R slice c1: the translation carries what
//! the render reads, so (d) drives ALL of its corpus cases against Python's own HTTP answers - the
//! two named TR2 document cases (`DOCUMENT_GAPS` below) excepted, which still answer the 400
//! refusal with no PROMPT until `expand_documents` is ported, and the two named `--more-samplers`
//! cases (`MORE_SAMPLER_GAPS` below), whose handler answer is a 400 this port does not give - it
//! answers them 200, the pre-existing horde-sampler gate gap. Lane D's LD-R item opens the routes
//! one by one; `GenRequest::render_ok` is the switch each test below reads.
//!
//! The `openai` route's cases name `"model": "basalt"`; the Anthropic ones carry no `model` key at all
//! and most Responses ones carry none either (three do, and it is `basalt`), so every case goes out
//! unedited over the rig's single model, which the config aliases `basalt`.
//!
//! The rules of the run are the S binary tests': no `/tmp` (every file lives under
//! `logs/tmp/basalt_c2_chat_binary`), free ports from binding `127.0.0.1:0`, every wait bounded, a
//! signal only ever to this test's own process tree, and no HTTP client crate (`reqwest` is banned
//! here): the requests are hand-written HTTP/1.1 on a `TcpStream`, as `tool_gate.rs` does. The
//! engine is the conformance fake under the raw-byte tee (`--record`), at `--max-running 2` so it
//! advertises `text_prompt=1` (`fake_batch.py:77-80`). Each model's pack carries the tiny qwen4
//! tokenizer files of `tests/data/c2_tok` as its `tokenizer/*` sections, because PK2 reads the
//! tokenizer off the pack at boot (`main.rs` 1628-1655); `--tokenizer` is no longer used.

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
use std::net::{TcpListener, TcpStream};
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
/// The model's alias, the id `/v1/models` lists and a request names: the corpus's requests name
/// `basalt`, and the alias is that, so `request_wire` goes out unedited.
const ALIAS: &str = "basalt";
/// The fake's slots: the script's `--max-running`, so it advertises `text_prompt=1`.
const SLOTS: i64 = 2;
/// The header window of a pack: the first 64 KiB hold the header and the section index
/// (`basalt @ 0db0a4faa, tools/model_file.py` 27 `HEADER_BYTES`; the pack writer of
/// `tests/basalt_c2_render_of.rs`).
const HEADER_BYTES: usize = 65536;

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_c2_chat_binary")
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

/// The tokenizer dir the pack's `tokenizer/*` sections carry: the tiny qwen4
/// dir of this file, `tests/data/c2_tok/` (whose own README says why it is
/// `lc5b_tok` with no merge: `lc5b_tok`'s one merge `a b` has no `ab` vocabulary
/// entry, so a rendered prompt holding that pair fails the session's background
/// encode, and Python's real tokenizer has no such hole). PK2 reads the
/// tokenizer off the pack, so both packs carry these files as their
/// `tokenizer/*` sections (`main.rs` 1628-1655: the pack opens at boot,
/// `--tokenizer` is no longer read for a Basalt model).
fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/c2_tok")
}

/// One tokenizer file of [`tokenizer`]'s dir as bytes: a pack's `tokenizer/*`
/// section carries it. PK2's boot builds the kit from the pack's sections and
/// refuses a pack missing one of the three `TOKENIZER_NEEDED` files with
/// Python's `tokenizer missing` (`basalt @ 0db0a4faa, serve/server.py
/// 419-434` `build_model`, the refusal at 427-431).
fn read_tok(name: &str) -> Vec<u8> {
    fs::read(tokenizer().join(name)).unwrap_or_else(|err| panic!("the tokenizer file {name} reads: {err}"))
}

/// The `tokenizer/tokenizer.json` section naming `pre`: [`tokenizer`]'s
/// `tokenizer.json` read with its `pre` field set to `pre` - the pack's
/// dialect's (`qwen4` for the Qwen4 pack, `qwen35` for the plain Qwen one).
/// `tokenizer_of` reads `pre` off this section, defaulting a missing or
/// non-string `pre` to `"qwen35"` (`basalt @ 0db0a4faa, serve/server.py 365`).
fn tokenizer_json(pre: &str) -> Vec<u8> {
    let mut value: Value = serde_json::from_slice(&read_tok("tokenizer.json"))
        .unwrap_or_else(|err| panic!("c2_tok's tokenizer.json parses: {err}"));
    value["pre"] = json!(pre);
    serde_json::to_vec(&value).unwrap_or_else(|err| panic!("the tokenizer.json section serializes: {err}"))
}

/// The meta section with the `gguf_kv` (the pack writer of `tests/basalt_c2_render_of.rs`, which
/// copies `basalt_pk1_pack/support.rs`'s `meta_json`).
fn meta_json(gguf_kv: Value) -> Vec<u8> {
    let mut meta = serde_json::Map::new();
    meta.insert("gguf_kv".to_string(), gguf_kv);
    serde_json::to_vec(&Value::Object(meta)).unwrap()
}

/// Write the pack at `path`: the 64-byte header `<8sIIQ40s`, the 128-byte index entries inside the
/// first 64 KiB, the sections right after, every digest the real sha256 (the minimal pack writer
/// of `tests/basalt_c2_render_of.rs`, copied; `basalt @ 0db0a4faa, tools/model_file.py` 21-32,
/// 277-321).
fn write_pack(path: &Path, secs: &[(&str, &[u8])]) {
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
    fs::write(path, &out).unwrap();
}

/// Pack A, the live MXFP8 shape: arch `qwen4exp`, `tokenizer.chat_protocol` `qwen4`, NO template
/// section - the bundled template is not a Qwen4 one, so the pack decides exactly as if `template`
/// were `None` and the protocol alone picks Qwen4 (`serve/server.py` 494-498): the binary attaches
/// the chat render (`tests/basalt_c2_render_of.rs`'s test (b) shape). The pack carries the WHOLE
/// tokenizer set (`tests/data/c2_tok`: vocab, merges, token_type, and the `tokenizer.json`
/// naming `pre: qwen4`), because PK2's kit reads the tokenizer off the pack, not a `--tokenizer`
/// dir.
fn pack_a(dir: &Path) -> PathBuf {
    let path = dir.join("model.qwen4.basalt");
    let meta = meta_json(json!({
        "general.architecture": "qwen4exp",
        "tokenizer.chat_protocol": "qwen4",
    }));
    let vocab = read_tok("vocab.json");
    let merges = read_tok("merges.txt");
    let token_type = read_tok("token_type.json");
    let tok_json = tokenizer_json("qwen4");
    write_pack(
        &path,
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", &vocab),
            ("tokenizer/merges.txt", &merges),
            ("tokenizer/token_type.json", &token_type),
            ("tokenizer/tokenizer.json", &tok_json),
        ],
    );
    path
}

/// Pack B, the plain Qwen shape: arch `qwen4exp`, no protocol, no template - the Qwen dialect
/// (`tests/basalt_c2_render_of.rs`'s test (c) shape): no render, so its message lists stay
/// refused. The pack carries the WHOLE tokenizer set (`tests/data/c2_tok`, as pack A) with the
/// `tokenizer.json` naming `pre: qwen35` - the plain Qwen pre (`tokenizer_of` would default a
/// missing `tokenizer.json` to `qwen35` too; naming it keeps the copy explicit).
fn pack_b(dir: &Path) -> PathBuf {
    let path = dir.join("model.qwen.basalt");
    let meta = meta_json(json!({ "general.architecture": "qwen4exp" }));
    let vocab = read_tok("vocab.json");
    let merges = read_tok("merges.txt");
    let token_type = read_tok("token_type.json");
    let tok_json = tokenizer_json("qwen35");
    write_pack(
        &path,
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", &vocab),
            ("tokenizer/merges.txt", &merges),
            ("tokenizer/token_type.json", &token_type),
            ("tokenizer/tokenizer.json", &tok_json),
        ],
    );
    path
}

/// The engine binary of one test: a scratch-dir script that logs the argv the binary handed it,
/// then runs the tee around the fake with the two words the file cannot carry and a `--hold-gen
/// <dir>/hold` gate the tee strips for itself (no test of this file creates that file, so the flag
/// is inert here and the bytes travel as before).
fn engine_bin(dir: &Path) -> String {
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let argv_log = dir.join("engine.argv");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" \
         --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx}\n",
        argv = argv_log.display(),
        tee = tee().display(),
        rec = rec.display(),
        hold = hold.display(),
        slots = SLOTS,
        ctx = CTX,
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// The v2 `--config` of one test: one Basalt model (an entry with no `"backend"` is Basalt), its
/// model file the written PACK of the test, and `"ready"` the context - neither a server nor a
/// model option, so it becomes the engine word `--ready`. `--tokenizer` is gone: PK2 reads the
/// tokenizer off the pack (`main.rs` 1650: it is no longer read for a Basalt model).
fn write_config(dir: &Path, model: &Path) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "models": [{
            "model": model.display().to_string(),
            "alias": ALIAS,
            "ready": CTX,
        }],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for every assertion message: a refused
/// start-up is visible in the test failure itself (`tool_gate.rs` 181-185).
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The started binary: the child we own, its port and its two log files. Its `Drop` is the last
/// guard, as `tool_gate.rs` 259-330's is: it kills and reaps this test's whole process tree.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over this test's config (its model file
    /// the written pack at `model`) and engine script, with `HOME` (the pack's cache dir lands
    /// under it, never under the real `$HOME`), `XDG_CACHE_HOME` and `RUST_LOG` set and both
    /// streams redirected into files in the scratch dir.
    fn start(dir: &Path, model: &Path) -> Self {
        Self::start_on(dir, model, boot_port::fresh_ports())
    }

    /// [`Boot::start`] over the candidate ports of `ports`: the port race of 2026-12-11 (the flake
    /// this retry exists for) - a free port is taken by binding `127.0.0.1:0`, reading the port
    /// and DROPPING the listener, and only then the child is spawned on it, so another test's
    /// process can take the port in between and the binary refuses with
    /// `port <N> is in use (--port <N>)`; [`boot_port::spawn_on_fresh_port`] retries a candidate
    /// whose child exits saying its port is taken. `boot_port_race.rs` pins the helper itself.
    fn start_on(dir: &Path, model: &Path, ports: impl Iterator<Item = u16>) -> Self {
        // Before the spawn: every process the server starts, and every orphan of one, stays in
        // this test's own tree for `Drop`'s `end_tree`.
        become_subreaper();
        let config = write_config(dir, model);
        let bin = engine_bin(dir);
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        // PK2 creates the pack's cache dir under `$HOME/.cache/basalt` and never removes it
        // (`main.rs` 1635-1637), so HOME points at this test's scratch dir, never the real `$HOME`.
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
                    .arg(&config)
                    .arg("--engine-bin")
                    .arg(&bin)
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
            ports,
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
        // The whole tree of THIS test process: nextest runs each test in its own process, and
        // `Boot::start` made it a child subreaper, so the server, the tee, the fake and every
        // orphan of theirs are in it (`tool_gate.rs` 322-336).
        end_tree(REAP_WAIT);
        let _ = self.child.try_wait();
    }
}

/// The answer of a socket that never answered: status 0, no content type, no body.
fn no_answer() -> Reply {
    Reply {
        status: 0,
        content_type: String::new(),
        chunked: false,
        body: Vec::new(),
    }
}

/// One answer of the binary: its status line's code, its `Content-Type`, whether it arrived
/// chunked, and its body bytes (de-chunked when it did).
struct Reply {
    status: u16,
    content_type: String,
    chunked: bool,
    body: Vec<u8>,
}

/// The body of a `Transfer-Encoding: chunked` answer taken apart: every chunk's hex length line,
/// its bytes and the final `0` chunk out, so the frames read whole. A streamed answer arrives
/// this way (it carries no `Content-Length`) and a chunk boundary can fall anywhere in a frame.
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

/// One hand-written HTTP/1.1 request with `Connection: close`, as `tool_gate.rs` 344-352 writes
/// its GETs; `body` empty is a GET, non-empty a POST of that JSON.
fn wire(method: &str, path: &str, body: &[u8]) -> Vec<u8> {
    let length = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: c2a2-chat-binary\r\nAccept: */*\r\n\
         {length}Connection: close\r\n\r\n"
    );
    let mut req = head.into_bytes();
    req.extend_from_slice(body);
    req
}

/// Send one request on a fresh socket and read the answer until EOF, the per-read [`READ_WAIT`]
/// or the caller's absolute `deadline`, whichever comes first (as `tool_gate.rs` 354-378). A
/// refused connect, or a deadline already passed, is an empty answer, not a panic: the health
/// poll starts before the binary has bound its port.
fn exchange(port: u16, req: &[u8], deadline: Instant) -> Reply {
    // The bound one socket call may take at `now`: the shorter of [`READ_WAIT`] and what is left
    // before `deadline`, or `None` - expired - when that is under a millisecond (as
    // `tool_gate.rs` 380-390's `bound_left`: std rounds a sub-microsecond timeout down to a zero
    // timeval, which on Linux means NO timeout).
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
        content_type: header("content-type").unwrap_or_default(),
        chunked,
        body: if chunked { unchunk(&body) } else { body },
    }
}

/// `GET /health` until it answers 200: the binary leaves the start-up 503 only once its eager
/// load has shown the model, and a Basalt model's load is the engine's `READY` handshake
/// (`main.rs` 294-305). A binary that died is said so with its log tails.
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

/// The engine's stdin recording of one test: every byte the tee relayed to the fake.
fn recording(dir: &Path) -> Vec<u8> {
    fs::read(dir.join("stdin.bin")).expect("the tee recorded the engine's stdin")
}

/// A rig's recording, waiting for the tee to create it: the engine boots with the
/// binary, and a request refused before the session - a 400 translation refusal,
/// a 501 gate - can answer before the engine is up and the file exists, while a
/// request that reaches the session answers after it. The wait is the boot's own
/// pace (the engine always boots for a rig), not the request's.
fn recording_of(rig: &Rig) -> Vec<u8> {
    let rec = rig.dir.join("stdin.bin");
    let deadline = Instant::now() + BOOT_WAIT;
    while !rec.exists() {
        assert!(
            Instant::now() < deadline,
            "the tee's recording never appeared: {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    fs::read(&rec).expect("the tee recorded the engine's stdin")
}

/// The same read as [`recording`], except that an absent `stdin.bin` is the empty Vec: the tee
/// wrapper opens its `--record` file only AFTER starting the child
/// (`crates/flowtilla-engine/tests/basalt_la4/tee_engine.py`), and a refused request never makes
/// the engine write anything, so the file may never exist. Any OTHER error panics, naming it. Read
/// this only once the whole process tree has ended ([`Rig::ended`]), or an absent file may mean
/// "not yet" rather than "never".
fn recording_if_any(dir: &Path) -> Vec<u8> {
    match fs::read(dir.join("stdin.bin")) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(err) => panic!("the tee's recording cannot be read: {err}"),
    }
}

/// The two assertions every refusal test makes of a recording: it holds no `PROMPT` and no run
/// line. The messages name the recording (as lossy UTF-8) and the commands it holds.
fn assert_nothing_sent(name: &str, bytes: &[u8]) {
    assert!(
        !bytes.windows(b"PROMPT".len()).any(|window| window == b"PROMPT"),
        "{name}: the recording holds NO PROMPT: {}",
        String::from_utf8_lossy(bytes)
    );
    assert!(
        runs(bytes).is_empty(),
        "{name}: NO run line went to the engine: {:?}",
        commands(bytes)
    );
}

/// The byte count of a `PROMPT` header line's second word, when it carries one.
fn prompt_count(head: &str) -> Option<usize> {
    head.split_whitespace().nth(1)?.parse().ok()
}

/// Every `PROMPT` of the recording, in order: its whole header line (to the `\n`) and the `nbytes`
/// body bytes that follow it. Python hands the engine `PROMPT <nbytes><header_words>` and then the
/// text (serve/engine/process.py 1889-1891), and the header's ` plain=...`/` cut=...` words come
/// after the byte count, so the count is read off the header's second word and the body is the
/// bytes the header's own count names - a body carries no trailing newline and newlines of its
/// own, so nothing here splits the recording into lines.
fn prompt_bodies(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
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

/// The recording with every `PROMPT` head and its body bytes taken out, split into lines: what is
/// left holds the engine's command lines.
fn commands(bytes: &[u8]) -> Vec<String> {
    let mut kept = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if let Some(next) = prompt_span(bytes, i) {
            i = next;
        } else {
            kept.push(bytes[i]);
            i += 1;
        }
    }
    let mut lines: Vec<String> = String::from_utf8_lossy(&kept).split('\n').map(str::to_string).collect();
    if lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines
}

/// The run lines of a recording (the `GEN`/`GENI`/`BGEN`/`BGENI`/`SGEN`/`SGENI` heads), in order:
/// the heads `fake_batch.py` 160 answers.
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

/// One booted binary and its scratch dir, the fixture every test below starts from.
struct Rig {
    dir: PathBuf,
    boot: Boot,
    deadline: Instant,
}

impl Rig {
    /// The scratch dir of one test, the pack of the test written into it, and the binary booted
    /// over that pack.
    fn new(name: &str, pack: fn(&Path) -> PathBuf) -> Self {
        let dir = scratch(name);
        let model = pack(&dir);
        let mut boot = Boot::start(&dir, &model);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            dir,
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    /// `POST` to `path` with these body BYTES - taken as they are, never parsed or re-serialized -
    /// read to its end.
    fn post(&self, path: &str, body: &[u8]) -> Reply {
        let req = wire("POST", path, body);
        exchange(self.boot.port, &req, self.deadline)
    }

    /// `POST /v1/chat/completions` with these body BYTES - taken as they are, never parsed or
    /// re-serialized - read to its end.
    fn chat(&self, body: &[u8]) -> Reply {
        self.post("/v1/chat/completions", body)
    }

    /// The engine's stdin recording.
    fn recording(&self) -> Vec<u8> {
        recording(&self.dir)
    }

    /// The recording read AFTER the whole process tree has ended ([`Rig::ended`]), for the tests
    /// that assert nothing was sent. The order matters: the tee wrapper opens its `--record` file
    /// only after starting the child, and a refused request never makes the engine write anything,
    /// so reading before the tree ends could miss a `stdin.bin` that appears later - the file's
    /// absence at reply time would not yet mean the engine never started. After `ended`, an absent
    /// file really means nothing was ever sent, and a present one is complete.
    fn finished_recording(&mut self) -> Vec<u8> {
        self.ended();
        recording_if_any(&self.dir)
    }

    /// The end of one test: our own SIGTERM to the binary, the wait for its exit, and then no
    /// live process left in this test's own tree - no orphan tee, no orphan fake. The test
    /// process is a child subreaper ([`Boot::start`]), so an engine the server failed to end is
    /// still ours to see here, whatever its parent was (`tool_gate.rs` 238-256, 486-518).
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
            let left = live_tree();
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

/// The live processes of this test's own tree: every descendant of the test process but a
/// zombie, which has ended and only waits to be reaped (`/proc/<pid>/stat` state `Z`, or `X`
/// while it goes away; `tool_gate.rs` 207-232).
fn live_tree() -> Vec<u32> {
    descendants(own_pid())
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
        .collect()
}

/// The render corpus (`crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json`, written
/// by `tools/le4_fixtures.py` running the REAL Python, basalt @ 0db0a4faa).
fn corpus() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/data/basalt_le4/render_corpus.json");
    let raw = fs::read(&path).unwrap_or_else(|err| panic!("the corpus at {} reads: {err}", path.display()));
    serde_json::from_slice(&raw).expect("the corpus is JSON")
}

/// The corpus's cases of one `route`, in file order: every case of that route the corpus records a
/// render for (a case carrying `refused` is not one of these - Python refused it, so it never became
/// a PROMPT).
fn route_cases(route: &str) -> Vec<Value> {
    let corpus = corpus();
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus carries its cases: {corpus}"));
    cases
        .iter()
        .filter(|case| case.get("route").and_then(Value::as_str) == Some(route) && case.get("refused").is_none())
        .cloned()
        .collect()
}

/// Every case of one `route` in the corpus, in file order - the ones Python's `prepare` refused
/// (`refused`) included, because the real handler answered every one of them over HTTP and (c) holds
/// our answer to Python's for all of them, not only to the rendered ones.
fn all_route_cases(route: &str) -> Vec<Value> {
    let corpus = corpus();
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus carries its cases: {corpus}"));
    cases
        .iter()
        .filter(|case| case.get("route").and_then(Value::as_str) == Some(route))
        .cloned()
        .collect()
}

/// Python's own HTTP answers (`crates/flowtilla-engine/tests/data/basalt_le4/handler_answers.json`,
/// written by `tools/le4_handler_fixtures.py` POSTing each case's `request_wire` to the REAL Python
/// server - `serve.server --mock-engine` - at basalt @ 0db0a4faa): every case's `status`, and the
/// parsed `body` of every non-200. The goldens (c) compares against, slice b0's output.
fn handler_answers() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/data/basalt_le4/handler_answers.json");
    let raw = fs::read(&path).unwrap_or_else(|err| panic!("the handler answers at {} read: {err}", path.display()));
    serde_json::from_slice(&raw).expect("the handler answers are JSON")
}

/// A case's name, for every message.
fn case_name(case: &Value) -> String {
    case.get("name")
        .and_then(Value::as_str)
        .unwrap_or("<unnamed>")
        .to_string()
}

/// One case's `request_wire`: the request exactly as Python received it, as the bytes that go out on
/// the wire. A case without it, or without one that is a string, fails by name.
fn case_wire(case: &Value) -> Vec<u8> {
    let name = case_name(case);
    case.get("request_wire")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{name}: the case carries a request_wire string"))
        .as_bytes()
        .to_vec()
}

/// (a)'s loop: ONE binary on pack A, then every RENDERED case of `route` - its
/// `request_wire` BYTE FOR BYTE as the body of `POST {path}`, never parsed, never re-serialized, its
/// `"model"` (when it carries one) already the rig's alias - each answer read to its end before the
/// next goes out; and only then the recording is read ONCE, so the i-th PROMPT is the i-th case's:
/// its header line `PROMPT <nbytes><header_words>` (serve/engine/process.py 1889-1891) and its `text`
/// (= `body + tail`) as UTF-8 bytes, both the REAL Python's goldens. A case that answers non-2xx, or
/// sends no PROMPT, is a failure named with the case and its response body; none is skipped, so the
/// loop covers every rendered `openai` case, the reasoning ones included. Returns every failure line
/// in case order - empty is a pass.
fn drive_route(route: &str, path: &str, scratch: &str, want: usize) -> Vec<String> {
    let mut rig = Rig::new(scratch, pack_a);
    let cases: Vec<Value> = route_cases(route);
    assert_eq!(
        cases.len(),
        want,
        "the corpus carries the {want} rendered {route} cases"
    );
    // Every case goes out in file order, each answer read to its end before the next is sent.
    let mut replies = Vec::with_capacity(cases.len());
    for case in &cases {
        replies.push(rig.post(path, &case_wire(case)));
    }
    // The recording is read once, after every case went out: the i-th PROMPT is the i-th case's.
    let prompts = prompt_bodies(&rig.recording());
    let mut failures: Vec<String> = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let name = case_name(case);
        let reply = &replies[index];
        if !(200..300).contains(&reply.status) {
            failures.push(format!(
                "{name}: answered {} (want 2xx), body {}",
                reply.status,
                String::from_utf8_lossy(&reply.body)
            ));
            continue;
        }
        let Some((head, body)) = prompts.get(index) else {
            failures.push(format!(
                "{name}: no PROMPT #{} reached the engine; the case answered {} with body {}",
                index + 1,
                reply.status,
                String::from_utf8_lossy(&reply.body)
            ));
            continue;
        };
        let nbytes = case
            .get("nbytes")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| panic!("{name}: the case carries its nbytes"));
        let words = case
            .get("header_words")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{name}: the case carries its header_words"));
        let want_head = format!("PROMPT {nbytes}{words}");
        if head != &want_head {
            failures.push(format!(
                "{name}: the header line of PROMPT #{} is {head:?}, want {want_head:?}",
                index + 1
            ));
        }
        let want_body = case
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{name}: the case carries its text"));
        if body != want_body.as_bytes() {
            failures.push(format!(
                "{name}: the body bytes of PROMPT #{} are {} bytes, want {} (first difference at byte {})",
                index + 1,
                body.len(),
                want_body.len(),
                body.iter()
                    .zip(want_body.as_bytes())
                    .position(|(got, want)| got != want)
                    .unwrap_or_else(|| body.len().min(want_body.len()))
            ));
        }
    }
    if let Some((head, _)) = prompts.get(cases.len()) {
        failures.push(format!(
            "the recording holds {} PROMPTs for {} cases: PROMPT #{} is {head:?}",
            prompts.len(),
            cases.len(),
            cases.len() + 1
        ));
    }
    rig.ended();
    failures
}

/// (a) Every RENDERED `openai` corpus case through the real binary on
/// pack A: the case's `request_wire` goes out BYTE FOR BYTE as the body of `POST /v1/chat/completions`,
/// never parsed and never re-serialized, its `"model"` the rig's alias already, and the i-th PROMPT of
/// the recording - read ONCE, after every case went out - is the i-th case's own. A case that answers
/// non-200 or sends no PROMPT fails with its name and the response body; none is skipped, the two
/// `reasoning_content` cases - one on an assistant turn, one on a user turn - and the three
/// `preserve_reasoning` renders (false, true and the tool loop) included: this port's
/// translation carries a non-empty one on ANY role (`serve/frontend.py` 690-695) and the engine reads
/// `chat_template_kwargs.preserve_reasoning` (743), so each of them
/// reaches the engine as Python's PROMPT. The `openai-user_reasoning_content`
/// case pins that Python's Qwen4 template ignores a user turn's reasoning, so
/// it cannot catch a dropped user reasoning; tests/openai_reasoning_content.rs
/// covers the translation for any role. The corpus's 22nd openai case,
/// `openai-preserve_reasoning_not_a_bool`, Python refuses with a 400 before any PROMPT; the test
/// below pins that refusal.
#[test]
fn every_openai_corpus_case_reaches_the_engine_as_pythons_prompt() {
    let failures = drive_route("openai", "/v1/chat/completions", "corpus_all_cases", 23);
    assert!(
        failures.is_empty(),
        "every openai case reaches the engine as Python's PROMPT, but:\n{}",
        failures.join("\n")
    );
}

/// (b) The plain Qwen pack (pack B: arch `qwen4exp`, no protocol, no template) gets NO render
/// (`qwen4_render_of` answers `None` for any dialect but Qwen4), so its message lists stay refused:
/// the `openai-plain_user_no_max` request is answered with the binary's refusal - a **501**
/// `application/json`, not chunked, the body below pinned from one read - and the recording holds
/// NO PROMPT and NO run line. The refusal is `spec_of`'s `EngineError::Unsupported("generate from
/// a message list")` (`routes/turn.rs`'s `engine_error`: the one variant with no error object,
/// answered 501 with the server's own kind and the engine's own words), not a Python-shaped 400 -
/// Python's Qwen dialect renders, this port's has none yet.
#[test]
fn a_plain_qwen_pack_refuses_chat_and_sends_nothing() {
    let mut rig = Rig::new("plain_qwen_refusal", pack_b);
    let case = route_cases("openai")
        .into_iter()
        .find(|case| case.get("name").and_then(Value::as_str) == Some("openai-plain_user_no_max"))
        .expect("the corpus carries openai-plain_user_no_max");
    let name = case_name(&case);
    let reply = rig.chat(&case_wire(&case));
    assert_eq!(reply.status, 501, "{name}: the plain Qwen pack's chat refusal is 501");
    assert_eq!(
        reply.content_type, "application/json",
        "{name}: the refusal is JSON, got {:?}",
        reply.content_type
    );
    assert!(
        !reply.chunked,
        "{name}: the refusal is a collected answer, not a stream"
    );
    assert_eq!(
        String::from_utf8_lossy(&reply.body),
        r#"{"error": {"type": "server_error", "message": "generate from a message list is unsupported by this engine"}}"#,
        "{name}: the refusal body, pinned from one read"
    );
    let bytes = rig.finished_recording();
    assert_nothing_sent(&name, &bytes);
}

/// The one case of (c) whose golden is the corpus's own render and NOT the handler's answer: the
/// mock server's bundled `serve/chat_template.jinja:110` refuses a `developer` turn that is not
/// first ("System message must be at the beginning."), and that template is not the Qwen4 one - b0
/// runs the reference with `--mock-engine`, pack-less, on the plain Qwen dialect - while Python's
/// Qwen4 encoder renders a `developer` message as the system turn it is
/// (`crates/flowtilla-models/src/qwen4_encoding.rs` 340-341, Python 160-161) and
/// `render_corpus.json` records that render. The assertion in (c) holds that case's handler body to
/// the one message above, so this list cannot hide any other case.
const MOCK_TEMPLATE_REFUSALS: [&str; 1] = ["anthropic-developer_message_after_the_first"];

/// (c) Every `anthropic` corpus case through the REAL binary on pack A, against Python's own HTTP
/// answer for it - the route is open now (LD-R slice b: the translation carries the parts, the
/// `developer` role, the joined thinking and the silent file drop that Python's render reads), so
/// this drives all 200 cases, the rendered and the refused alike.
///
/// The goldens are two files, both read at run time. `render_corpus.json` (`tools/le4_fixtures.py`
/// over the REAL Python) carries each case's `request_wire` - the request exactly as Python received
/// it, which goes out BYTE FOR BYTE - and, for the cases it rendered, the PROMPT's `nbytes`,
/// `header_words` and `text`. `handler_answers.json` is slice b0's output: `tools/le4_handler_fixtures.py`
/// POSTed each `request_wire` to the REAL Python server (`serve.server --mock-engine`, basalt @
/// 0db0a4faa) and recorded the `status`, and the parsed `body` of every non-200. The handler is the
/// authority on the status: `prepare` renders some cases the handler then refuses before the render
/// (a late `system`/`developer` turn, a bad budget, format, stop, sampling, logprobs), so a case's
/// `text` is not a promise it answers 200.
///
/// ONE binary, all 200 cases out in file order, each answer read to its end before the next goes
/// out, and the number of PROMPTs the recording holds taken beside every reply: a case is compared
/// against the PROMPT(s) its OWN request added, so a case that sends none shifts nothing after it.
/// A case Python answered 200 must answer 200 here and send the PROMPT whose header line
/// `PROMPT <nbytes><header_words>` and body are the corpus's own; a case Python answered 400 must
/// answer 400 here with the same parsed JSON body. Every mismatch is collected with its case name
/// and both sides, and the test fails once at the end listing them all - never on the first.
#[test]
fn every_anthropic_corpus_case_answers_as_python_does() {
    let mut rig = Rig::new("anthropic_corpus_all", pack_a);
    let cases = all_route_cases("anthropic");
    let answers = handler_answers();
    let mut by_name: std::collections::HashMap<&str, &Value> = std::collections::HashMap::new();
    for answer in answers["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the handler answers carry their cases"))
    {
        if answer.get("route").and_then(Value::as_str) == Some("anthropic") {
            if let Some(name) = answer.get("name").and_then(Value::as_str) {
                by_name.insert(name, answer);
            }
        }
    }
    // Every case goes out in file order, each answer read to its end before the next is sent, and
    // beside every reply stands the number of PROMPTs the recording already held: a case's own
    // PROMPTs are the records its request added, so a case that sends none - refused here, or
    // rendered by Python and refused by this binary - shifts no case after it. The recording is
    // read through [`recording_of`], which waits for the tee to create it: the first mark stands
    // before any request, and the engine may not have written its first byte yet.
    let mut replies = Vec::with_capacity(cases.len());
    let mut marks: Vec<usize> = Vec::with_capacity(cases.len() + 1);
    for case in &cases {
        marks.push(prompt_bodies(&recording_of(&rig)).len());
        replies.push(rig.post("/v1/messages", &case_wire(case)));
    }
    let final_recording = recording_of(&rig);
    marks.push(prompt_bodies(&final_recording).len());
    let prompts = prompt_bodies(&final_recording);
    let mut failures: Vec<String> = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let name = case_name(case);
        let reply = &replies[index];
        let python = by_name
            .get(name.as_str())
            .unwrap_or_else(|| panic!("{name}: handler_answers carries an anthropic answer for it"));
        let python_status = python.get("status").and_then(Value::as_u64).unwrap_or(0);
        // The mock template's own refusal is not this route's answer: the case is held to the
        // corpus render instead, and only once its handler body is proven to be that one message.
        let mock_template = MOCK_TEMPLATE_REFUSALS.contains(&name.as_str());
        if mock_template {
            let want = json!({
                "error": {"message": "System message must be at the beginning.", "type": "invalid_request_error"}
            });
            assert_eq!(
                python_status, 400,
                "{name}: {MOCK_TEMPLATE_REFUSALS:?} lists the mock template's refusal, and the handler answered {python_status}"
            );
            let body = python.get("body").cloned().unwrap_or(Value::Null);
            assert_eq!(
                body, want,
                "{name}: the handler's body is the mock template's refusal, not the message the list stands for"
            );
        }
        let want_status = if mock_template { 200 } else { python_status };
        let rendered = reply.status == 200;
        let added = &prompts[marks[index]..marks[index + 1]];
        let prompt = added.first();
        match want_status {
            200 => {
                if rendered {
                    if added.len() > 1 {
                        failures.push(format!(
                            "{name}: answered 200 and added {} PROMPTs to the recording, want one",
                            added.len()
                        ));
                    }
                    let Some((head, body)) = prompt else {
                        failures.push(format!("{name}: answered 200 but no PROMPT reached the engine"));
                        continue;
                    };
                    let nbytes = case.get("nbytes").and_then(Value::as_u64).unwrap_or(0);
                    let words = case.get("header_words").and_then(Value::as_str).unwrap_or("");
                    let want_head = format!("PROMPT {nbytes}{words}");
                    if head != &want_head {
                        failures.push(format!("{name}: the header line is {head:?}, want {want_head:?}"));
                    }
                    let want_body = case.get("text").and_then(Value::as_str).unwrap_or("");
                    if body != want_body.as_bytes() {
                        failures.push(format!(
                            "{name}: the body is {} bytes, want {} (first difference at byte {})",
                            body.len(),
                            want_body.len(),
                            body.iter()
                                .zip(want_body.as_bytes())
                                .position(|(got, want)| got != want)
                                .unwrap_or_else(|| body.len().min(want_body.len()))
                        ));
                    }
                } else {
                    failures.push(format!(
                        "{name}: answered {} (want 200), body {}",
                        reply.status,
                        String::from_utf8_lossy(&reply.body)
                    ));
                }
            }
            400 => {
                if reply.status == 400 {
                    let ours: Value = serde_json::from_slice(&reply.body).unwrap_or(Value::Null);
                    let want = python.get("body").cloned().unwrap_or(Value::Null);
                    if ours != want {
                        failures.push(format!("{name}: the body is {ours}, want {want}"));
                    }
                } else {
                    failures.push(format!(
                        "{name}: answered {} (want 400), body {}; Python's body {}",
                        reply.status,
                        String::from_utf8_lossy(&reply.body),
                        python.get("body").map_or_else(|| "none".to_string(), Value::to_string)
                    ));
                }
            }
            other => failures.push(format!(
                "{name}: Python answered {other}, a status this test does not compare"
            )),
        }
    }
    rig.ended();
    assert!(
        failures.is_empty(),
        "every anthropic case answers as Python does, but:\n{}",
        failures.join("\n")
    );
}

/// The two Python-200 document cases that are the named TR2 gap: Python's handler expands the
/// `input_file` to its document text and page images and answers 200, but this port's translation
/// refuses an `input_file` carrying bytes/url with a 400 before a `GenRequest` is built (TR2's
/// `expand_documents`, `serve/api/documents.py` 52-70, is unported), so - unlike every other
/// Python-200 case - these two answer the refusal and add NO PROMPT. Each entry is a case name;
/// the test asserts the handler answers 200 for it, that this binary answers 400 with the
/// Responses `error` object, and that no PROMPT reaches the engine. These two are the only
/// exceptions; every other case is held to the handler answer.
const DOCUMENT_GAPS: [&str; 2] = [
    "responses-content-input-file-with-data",
    "responses-content-input-file-with-data-in-tool-output",
];

/// The `param` a document-gap case's 400 refusal names: the `input_file` part's position in the
/// request, exactly as `responses/request.rs`'s `record_unfreezable` records it - the message's
/// first content part, or the tool output's wrapped first part. Verified against
/// `responses_ld3_request.rs`'s `an_input_file_is_refused_in_a_message` and
/// `an_input_file_is_refused_in_a_function_call_output`, and the route answers a `ResponsesError`
/// through `error_body`, whose `param` is this.
fn document_gap_param(name: &str) -> &'static str {
    match name {
        "responses-content-input-file-with-data" => "input[0].content[0]",
        "responses-content-input-file-with-data-in-tool-output" => "input[1].output[0]",
        other => panic!("{other} is not a document gap in DOCUMENT_GAPS"),
    }
}

/// The two rendered `responses` cases that are a PRE-EXISTING horde-samplers gap, held here so the
/// loop does not fail on a divergence this slice cannot fix. Python's handler gates the horde
/// samplers behind the server's `--more-samplers` and answers a request that carries one above its
/// off value **400** by default (`tfs: start the server with --more-samplers on`); this port does
/// not gate them at all - `openai/request.rs`'s `sampling_of` carries no check for the horde list
/// (`tfs`, `xtc_probability`, ...), a documented follow-up - so it answers them **200** and renders
/// the case. Their handler answer is therefore not what this binary gives, and they are held to the
/// corpus render instead: 200 and the corpus's own PROMPT. Before that, the test proves the handler
/// answer really is the `--more-samplers` gate for the case's own sampler ([`sampling_gate`]), so
/// the list cannot silently hide a different refusal. `responses-more-samplers-off-is-not-refused`
/// (xtc_probability 0, the off value) is not one of these - both sides answer it 200. This is the
/// one exception beside `DOCUMENT_GAPS`, forced by a gap that predates this slice.
const MORE_SAMPLER_GAPS: [&str; 2] = ["responses-more-samplers-tfs", "responses-more-samplers-xtc-probability"];

/// The `--more-samplers` gate refusal Python's handler answers for one horde sampler above its off
/// value: the sampler's own key in the message and as the param, `invalid_request_error`, no code.
fn sampling_gate(sampler: &str) -> Value {
    json!({
        "error": {
            "code": Value::Null,
            "message": format!("{sampler}: start the server with --more-samplers on"),
            "param": sampler,
            "type": "invalid_request_error"
        }
    })
}

/// (d) Every `responses` corpus case through the REAL binary on pack A, against Python's own HTTP
/// answer for it - the route is open now (LD-R slice c1: the translation carries what the render
/// reads), so this drives all 134 cases, the rendered and the refused alike.
///
/// The goldens are two files, both read at run time. `render_corpus.json` (`tools/le4_fixtures.py`
/// over the REAL Python) carries each case's `request_wire` - the request exactly as Python received
/// it, which goes out BYTE FOR BYTE - and, for the cases it rendered, the PROMPT's `nbytes`,
/// `header_words` and `text`. `handler_answers.json` is slice b0's output: `tools/le4_handler_fixtures.py`
/// POSTed each `request_wire` to the REAL Python server (`serve.server --mock-engine`, basalt @
/// 0db0a4faa) and recorded the `status`, and the parsed `body` of every non-200.
///
/// ONE binary, all 134 cases out in file order, each answer read to its end before the next goes
/// out, and the number of PROMPTs the recording holds taken beside every reply: a case is compared
/// against the PROMPT(s) its OWN request added, so a case that sends none shifts nothing after it.
/// A case Python answered 200 must answer 200 here and send the PROMPT whose header line
/// `PROMPT <nbytes><header_words>` and body are the corpus's own; a case Python answered 400 must
/// answer 400 here with the same parsed JSON body. Two named exceptions are held to the corpus
/// render instead of the handler: the `DOCUMENT_GAPS` (Python answered them 200, but this binary
/// answers the 400 document refusal with no PROMPT) and the `MORE_SAMPLER_GAPS` (Python's handler
/// answered them 400 behind its `--more-samplers` gate, but this port does not gate the horde
/// samplers and answers 200). Every mismatch is collected with its case name and both sides, and
/// the test fails once at the end listing them all - never on the first.
#[test]
fn every_responses_corpus_case_answers_as_python_does() {
    let mut rig = Rig::new("responses_corpus_all", pack_a);
    let cases = all_route_cases("responses");
    let answers = handler_answers();
    let mut by_name: std::collections::HashMap<&str, &Value> = std::collections::HashMap::new();
    for answer in answers["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the handler answers carry their cases"))
    {
        if answer.get("route").and_then(Value::as_str) == Some("responses") {
            if let Some(name) = answer.get("name").and_then(Value::as_str) {
                by_name.insert(name, answer);
            }
        }
    }
    // Every case goes out in file order, each answer read to its end before the next is sent, and
    // beside every reply stands the number of PROMPTs the recording already held: a case's own
    // PROMPTs are the records its request added, so a case that sends none - refused here, or
    // rendered by Python and refused by this binary - shifts no case after it. The recording is
    // read through [`recording_of`], which waits for the tee to create it: the first mark stands
    // before any request, and the engine may not have written its first byte yet.
    let mut replies = Vec::with_capacity(cases.len());
    let mut marks: Vec<usize> = Vec::with_capacity(cases.len() + 1);
    for case in &cases {
        marks.push(prompt_bodies(&recording_of(&rig)).len());
        replies.push(rig.post("/v1/responses", &case_wire(case)));
    }
    let final_recording = recording_of(&rig);
    marks.push(prompt_bodies(&final_recording).len());
    let prompts = prompt_bodies(&final_recording);
    let mut failures: Vec<String> = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let name = case_name(case);
        let reply = &replies[index];
        let python = by_name
            .get(name.as_str())
            .unwrap_or_else(|| panic!("{name}: handler_answers carries a responses answer for it"));
        let python_status = python.get("status").and_then(Value::as_u64).unwrap_or(0);
        let added = &prompts[marks[index]..marks[index + 1]];
        if DOCUMENT_GAPS.contains(&name.as_str()) {
            // The named TR2 gap: Python's handler expands the document and answers 200, but this
            // binary refuses the `input_file` with a 400 before a `GenRequest` is built, so it
            // answers the refusal and sends no PROMPT.
            assert_eq!(
                python_status, 200,
                "{name}: DOCUMENT_GAPS lists a case the handler answers 200, but it answered {python_status}"
            );
            if reply.status == 400 {
                let ours: Value = serde_json::from_slice(&reply.body).unwrap_or(Value::Null);
                let error = &ours["error"];
                if error["message"] != "input_file content parts are not supported yet" {
                    failures.push(format!(
                        "{name}: the 400's message is {}, want the document refusal's",
                        error["message"]
                    ));
                }
                if error["type"] != "invalid_request_error" {
                    failures.push(format!(
                        "{name}: the 400's type is {}, want invalid_request_error",
                        error["type"]
                    ));
                }
                if error["code"] != "unsupported_parameter" {
                    failures.push(format!(
                        "{name}: the 400's code is {}, want unsupported_parameter",
                        error["code"]
                    ));
                }
                let want_param = document_gap_param(&name);
                if error["param"] != want_param {
                    failures.push(format!(
                        "{name}: the 400's param is {}, want {want_param}",
                        error["param"]
                    ));
                }
            } else {
                failures.push(format!(
                    "{name}: answered {} (want the 400 document refusal), body {}",
                    reply.status,
                    String::from_utf8_lossy(&reply.body)
                ));
            }
            if !added.is_empty() {
                failures.push(format!(
                    "{name}: the document refusal added {} PROMPT(s) to the recording, want none",
                    added.len()
                ));
            }
            continue;
        }
        // The horde-samplers gap: Python's handler answers these two 400 (its --more-samplers gate
        // refuses a horde sampler above its off value), but this port does not gate the horde
        // samplers and answers 200, rendering the case - so they are held to the corpus render,
        // not to the handler's 400. First the handler answer is proven to be exactly that sampler's
        // gate, so the list cannot silently hide a different refusal.
        let more_sampler = MORE_SAMPLER_GAPS.contains(&name.as_str());
        if more_sampler {
            let sampler = match name.as_str() {
                "responses-more-samplers-tfs" => "tfs",
                "responses-more-samplers-xtc-probability" => "xtc_probability",
                other => panic!("{other} is not in MORE_SAMPLER_GAPS"),
            };
            assert_eq!(
                python_status, 400,
                "{name}: MORE_SAMPLER_GAPS lists the --more-samplers gate, and the handler answered {python_status}"
            );
            let body = python.get("body").cloned().unwrap_or(Value::Null);
            assert_eq!(
                body,
                sampling_gate(sampler),
                "{name}: the handler's body is not the --more-samplers gate for {sampler}"
            );
        }
        let want_status = if more_sampler { 200 } else { python_status };
        match want_status {
            200 => {
                if reply.status == 200 {
                    if added.len() > 1 {
                        failures.push(format!(
                            "{name}: answered 200 and added {} PROMPTs to the recording, want one",
                            added.len()
                        ));
                    }
                    let Some((head, body)) = added.first() else {
                        failures.push(format!("{name}: answered 200 but no PROMPT reached the engine"));
                        continue;
                    };
                    let nbytes = case.get("nbytes").and_then(Value::as_u64).unwrap_or(0);
                    let words = case.get("header_words").and_then(Value::as_str).unwrap_or("");
                    let want_head = format!("PROMPT {nbytes}{words}");
                    if head != &want_head {
                        failures.push(format!("{name}: the header line is {head:?}, want {want_head:?}"));
                    }
                    let want_body = case.get("text").and_then(Value::as_str).unwrap_or("");
                    if body != want_body.as_bytes() {
                        failures.push(format!(
                            "{name}: the body is {} bytes, want {} (first difference at byte {})",
                            body.len(),
                            want_body.len(),
                            body.iter()
                                .zip(want_body.as_bytes())
                                .position(|(got, want)| got != want)
                                .unwrap_or_else(|| body.len().min(want_body.len()))
                        ));
                    }
                } else {
                    failures.push(format!(
                        "{name}: answered {} (want 200), body {}",
                        reply.status,
                        String::from_utf8_lossy(&reply.body)
                    ));
                }
            }
            400 => {
                if reply.status == 400 {
                    let ours: Value = serde_json::from_slice(&reply.body).unwrap_or(Value::Null);
                    let want = python.get("body").cloned().unwrap_or(Value::Null);
                    if ours != want {
                        failures.push(format!("{name}: the body is {ours}, want {want}"));
                    }
                    // A case this binary refuses must not have reached the engine: no PROMPT.
                    if !added.is_empty() {
                        failures.push(format!(
                            "{name}: the refused case added {} PROMPT(s) to the recording, want none",
                            added.len()
                        ));
                    }
                } else {
                    failures.push(format!(
                        "{name}: answered {} (want 400), body {}; Python's body {}",
                        reply.status,
                        String::from_utf8_lossy(&reply.body),
                        python.get("body").map_or_else(|| "none".to_string(), Value::to_string)
                    ));
                }
            }
            other => failures.push(format!(
                "{name}: Python answered {other}, a status this test does not compare"
            )),
        }
    }
    rig.ended();
    assert!(
        failures.is_empty(),
        "every responses case answers as Python does, but:\n{}",
        failures.join("\n")
    );
}

/// A corpus case of `route` and `name` that Python REFUSED: the case carrying
/// `refused` (Python's own words for the raise) and the `request_wire` that
/// earned it.
fn refused_case(route: &str, name: &str) -> Value {
    let corpus = corpus();
    let cases = corpus["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("the corpus carries its cases: {corpus}"));
    cases
        .iter()
        .find(|case| {
            case.get("route").and_then(Value::as_str) == Some(route)
                && case.get("name").and_then(Value::as_str) == Some(name)
                && case.get("refused").is_some()
        })
        .cloned()
        .unwrap_or_else(|| panic!("the corpus carries the refused {route} case {name}"))
}

/// (a)'s refused case: `openai-preserve_reasoning_not_a_bool` - Python's
/// `preserve_kwargs` (serve/frontend.py 155-161, 743) raises on a
/// `chat_template_kwargs.preserve_reasoning` that is not a bool, so the case
/// is a **400** `invalid_request_error` whose `message` is the corpus's own
/// `refused` text word for word, and NO PROMPT reaches the engine: the refusal
/// stands before the render, on every pack. The reply shape mirrors (b)'s -
/// collected JSON, not chunked - as `chat.rs`'s 400 checks do.
#[test]
fn a_non_bool_preserve_reasoning_is_refused_400_with_pythons_words() {
    let case = refused_case("openai", "openai-preserve_reasoning_not_a_bool");
    let name = case_name(&case);
    let refused = case
        .get("refused")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{name}: the case carries its refused words"));
    let mut rig = Rig::new("preserve_refused", pack_a);
    let reply = rig.chat(&case_wire(&case));
    assert_eq!(
        reply.status,
        400,
        "{name}: the refusal is 400, body {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(
        reply.content_type, "application/json",
        "{name}: the refusal is JSON, got {:?}",
        reply.content_type
    );
    assert!(
        !reply.chunked,
        "{name}: the refusal is a collected answer, not a stream"
    );
    let body: Value =
        serde_json::from_slice(&reply.body).unwrap_or_else(|err| panic!("{name}: the refusal body is JSON: {err}"));
    assert_eq!(body["error"]["type"], "invalid_request_error", "{name}: {body}");
    assert_eq!(
        body["error"]["message"], refused,
        "{name}: the 400's message is the corpus's refused words"
    );
    let bytes = recording_of(&rig);
    assert!(
        !bytes.windows(b"PROMPT".len()).any(|window| window == b"PROMPT"),
        "{name}: the recording holds NO PROMPT: {}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        runs(&bytes).is_empty(),
        "{name}: NO run line went to the engine: {:?}",
        commands(&bytes)
    );
    rig.ended();
}

/// (a)'s second refused case: `openai-effort_int` - Python's `effort_kwargs`
/// (serve/frontend.py 122-123) hands the dialect an `int` for a digit run of 1
/// to 100, and the Qwen4 dialect refuses the `int` (serve/models/qwen4.py
/// 131-132), so the case is a **400** `invalid_request_error` whose `message`
/// is the corpus's own `refused` text word for word - the render's `effort_level`
/// (`qwen4_effort_hook`, crates/flowtilla-engine/src/basalt/render.rs) parses the digit
/// run back to an `int` so its `Err` is Python's words - and NO PROMPT reaches
/// the engine: the refusal stands at the render's effort seam, on every pack.
/// The reply shape mirrors the preserve refusal's - collected JSON, not chunked.
#[test]
fn an_int_reasoning_effort_is_refused_400_with_pythons_words() {
    let case = refused_case("openai", "openai-effort_int");
    let name = case_name(&case);
    let refused = case
        .get("refused")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{name}: the case carries its refused words"));
    let mut rig = Rig::new("effort_int_refused", pack_a);
    let reply = rig.chat(&case_wire(&case));
    assert_eq!(
        reply.status,
        400,
        "{name}: the refusal is 400, body {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(
        reply.content_type, "application/json",
        "{name}: the refusal is JSON, got {:?}",
        reply.content_type
    );
    assert!(
        !reply.chunked,
        "{name}: the refusal is a collected answer, not a stream"
    );
    let body: Value =
        serde_json::from_slice(&reply.body).unwrap_or_else(|err| panic!("{name}: the refusal body is JSON: {err}"));
    assert_eq!(body["error"]["type"], "invalid_request_error", "{name}: {body}");
    assert_eq!(
        body["error"]["message"], refused,
        "{name}: the 400's message is the corpus's refused words"
    );
    let bytes = recording_of(&rig);
    assert!(
        !bytes.windows(b"PROMPT".len()).any(|window| window == b"PROMPT"),
        "{name}: the recording holds NO PROMPT: {}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        runs(&bytes).is_empty(),
        "{name}: NO run line went to the engine: {:?}",
        commands(&bytes)
    );
    rig.ended();
}

/// The effort values Python's `effort_kwargs` refuses (serve/frontend.py 115-127), every one a **400**
/// `invalid_request_error` whose `message` is the corpus's own `refused` text - the value's repr for
/// a value outside the table (`"0"`, `101`, `"101"`, `"+5"`), the dialect's int words for a digit run
/// of 1 to 100 after `strip()` (`" 50 "`, `"007"`, `100`) - with NO PROMPT and NO run line for the
/// whole run: one binary, every case in file order. A number 0 and `"  HIGH "` are not refusals:
/// (a)'s loop proves they render.
#[test]
fn every_refused_effort_value_is_a_400_with_pythons_words() {
    const NAMES: [&str; 7] = [
        "openai-effort_zero_string",
        "openai-effort_101_number",
        "openai-effort_101_string",
        "openai-effort_100_number",
        "openai-effort_padded_digits",
        "openai-effort_leading_zeros",
        "openai-effort_plus_sign",
    ];
    let mut rig = Rig::new("effort_refused_all", pack_a);
    let mut failures = Vec::new();
    for name in NAMES {
        let case = refused_case("openai", name);
        let refused = case
            .get("refused")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{name}: the case carries its refused words"))
            .to_string();
        let reply = rig.chat(&case_wire(&case));
        let body: Value = serde_json::from_slice(&reply.body).unwrap_or(Value::Null);
        if reply.status != 400
            || body["error"]["type"] != "invalid_request_error"
            || body["error"]["message"] != refused
        {
            failures.push(format!(
                "{name}: answered {} with {}, want 400 and {refused:?}",
                reply.status,
                String::from_utf8_lossy(&reply.body)
            ));
        }
    }
    let bytes = recording_of(&rig);
    assert!(
        !bytes.windows(b"PROMPT".len()).any(|window| window == b"PROMPT"),
        "no refused effort value reaches the engine as a PROMPT: {}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        runs(&bytes).is_empty(),
        "NO run line went to the engine: {:?}",
        commands(&bytes)
    );
    rig.ended();
    assert!(
        failures.is_empty(),
        "every refused effort value answers Python's 400:\n{}",
        failures.join("\n")
    );
}

/// The port race of 2026-12-11 (lane B/C's `logs/failed/efstack-p0.log` line 384: the sibling
/// harness `basalt_s_binary`'s `slots_show_the_settled_cap_from_the_live_context` failed once with
/// flowtilla exiting 2 and `port 32923 is in use (--port 32923)`): `Boot::start` takes a candidate
/// by binding `127.0.0.1:0`, reading the port and DROPPING the listener, and only then spawns the
/// binary on it, so another test's process can take the port in between. This test holds a
/// `TcpListener` on a port for the whole test and hands [`Boot::start_on`] the taken port as its
/// FIRST candidate, so the first attempt is refused (`port <taken> is in use`) and the helper must
/// hand back the second candidate. `boot_port_race.rs` pins the helper itself
/// (`the_taken_first_port_is_retried_and_the_child_serves_on_the_second` and friends).
#[test]
fn a_boot_whose_first_candidate_port_is_taken_retries_on_the_next() {
    let taken_listener = TcpListener::bind("127.0.0.1:0").expect("a port to take");
    let taken = taken_listener.local_addr().expect("the bound address").port();
    let dir = scratch("port_retry");
    let model = pack_a(&dir);
    let mut boot = Boot::start_on(&dir, &model, std::iter::once(taken).chain(boot_port::fresh_ports()));
    wait_health(&mut boot, BOOT_WAIT);
    assert_ne!(
        boot.port,
        taken,
        "the first candidate {taken} was held by this test's listener until the assert, so the \
         boot must have retried on the next one: {}",
        boot.tails()
    );
}

/// (F2)'s gate: a chat whose messages carry a `document` part stays unrendered
/// until OpenAI document parts are ported (expand_documents, serve/frontend.py
/// 220-226): `chat_request` answers `render_ok: false` for it, the session's
/// `spec_of` refuses the message list, and the route answers the same **501**
/// (b)'s body - with NO PROMPT and NO run line, as before this slice's gate.
#[test]
fn a_document_part_chat_stays_refused_501_with_no_prompt() {
    let body = json!({
        "model": ALIAS,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is in it?"},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "aGk="}}]}],
    });
    let raw = serde_json::to_vec(&body).expect("the body serializes");
    let mut rig = Rig::new("document_part_refusal", pack_a);
    let reply = rig.chat(&raw);
    assert_eq!(
        reply.status,
        501,
        "the document part's chat refusal is 501, body {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(
        reply.content_type, "application/json",
        "the refusal is JSON, got {:?}",
        reply.content_type
    );
    assert!(!reply.chunked, "the refusal is a collected answer, not a stream");
    assert_eq!(
        String::from_utf8_lossy(&reply.body),
        r#"{"error": {"type": "server_error", "message": "generate from a message list is unsupported by this engine"}}"#,
        "the refusal body, pinned from one read"
    );
    let bytes = recording_of(&rig);
    assert!(
        !bytes.windows(b"PROMPT".len()).any(|window| window == b"PROMPT"),
        "the recording holds NO PROMPT: {}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        runs(&bytes).is_empty(),
        "NO run line went to the engine: {:?}",
        commands(&bytes)
    );
    rig.ended();
}

/// [`assert_nothing_sent`] over the empty recording: the refusal tests' normal case, where the tee
/// never even created `stdin.bin` and the recording reads as empty.
#[test]
fn nothing_sent_accepts_an_absent_or_empty_recording() {
    assert_nothing_sent("x", b"");
}

/// [`assert_nothing_sent`] over a recording holding a `PROMPT`: the assertion that a refused
/// request sent nothing must FAIL on a prompt that did arrive.
#[test]
fn nothing_sent_refuses_a_recorded_prompt() {
    let bytes = b"PROMPT 5 plain=0:5\nhello".to_vec();
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_nothing_sent("x", &bytes);
    }));
    assert!(
        caught.is_err(),
        "a recording holding a PROMPT must fail assert_nothing_sent"
    );
}

/// [`assert_nothing_sent`] over recordings holding run lines (a `GEN` head and a `BGEN` head): the
/// assertion that a refused request sent nothing must FAIL on a run line that did arrive.
#[test]
fn nothing_sent_refuses_a_recorded_run_line() {
    for bytes in [b"GEN 4 #1\n".to_vec(), b"BGEN 0 4 #1\n".to_vec()] {
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_nothing_sent("x", &bytes);
        }));
        assert!(
            caught.is_err(),
            "a recording holding a run line must fail assert_nothing_sent"
        );
    }
}

/// [`recording_if_any`]: a scratch dir with no `stdin.bin` reads as the empty recording (the tee
/// never created it), and one holding `abc` reads as `abc`.
#[test]
fn recording_if_any_reads_a_missing_file_as_empty_and_a_present_one_as_is() {
    let dir = scratch("recording_if_any");
    assert!(
        recording_if_any(&dir).is_empty(),
        "an absent stdin.bin is the empty recording"
    );
    fs::write(dir.join("stdin.bin"), b"abc").expect("the scratch dir writes its recording");
    assert_eq!(recording_if_any(&dir), b"abc".to_vec());
}
