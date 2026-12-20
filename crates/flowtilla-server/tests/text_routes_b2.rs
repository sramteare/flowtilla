//! B2: the four text routes over the REAL `flowtilla` binary with the production
//! [`ModelText`](flowtilla_server::model_text::ModelText) port wired at start-up:
//! `POST /tokenize`, `/detokenize`, `/apply-template` and
//! `/v1/messages/count_tokens` answer 200 with Python parity on every model.
//!
//! The goldens are `crates/flowtilla-server/tests/data/text_routes_b2/*.json`,
//! written by `tools/text_routes_fixtures.py` running the REAL Python
//! (basalt @ 0db0a4faa): each case's `request` is posted to the route and the
//! `status` + `body` compared with what the reference's own handler answers
//! (`serve/handler.py` 1555-1589 `_tokenize`, `_detokenize`, `_apply_template`
//! and `_count_tokens`, over the real `svc.tok`, `svc.render_text` and
//! `svc.encode_prompt`). Nothing here is invented: the fixture pack's file
//! carries the tiny qwen4 tokenizer the repo commits at `tests/data/lc5b_tok/`
//! under the Qwen4 dialect with the server's default effort `low`
//! (`--reasoning-effort low`, so the apply-template and count_tokens goldens
//! pin the ChatDefaults wiring), and one file per real family (`qwen4`,
//! `qwen38`, `deepseek41`) carries the answers of the pack the trial gate
//! exports through `FLOWTILLA_QWEN4_PACK` / `FLOWTILLA_QWEN38_PACK` /
//! `FLOWTILLA_DEEPSEEK41_PACK`.
//!
//! The harness is `tests/basalt_qwen_chat_binary.rs`'s - the `Rig`/`Boot`
//! start-up, the hand-written HTTP/1.1 (no HTTP client crate), the conformance
//! fake under the raw-byte tee - with TWO differences: the model file is a
//! written PACK (the minimal pack writer of that file, copied), and the child
//! boots with `HOME` under the worktree's `logs/tmp` (the `pk2_pack_boot`
//! guard): the Basalt cache dir is `$HOME/.cache/basalt` (`main.rs`'
//! `basalt_cache_dir`, PK2), so the real `$HOME` is never written here.
//!
//! The rules of the run are the S binary tests': no `/tmp` (every file lives
//! under `logs/tmp/text_routes_b2`), free ports from binding `127.0.0.1:0`,
//! every wait bounded, a signal only ever to this test's own process tree, and
//! no `/dev/null` (both streams go to log files in the scratch dir).
//!
//! The real-pack tests and the multi-model wiring test skip with a printed note
//! when their environment variable is unset (the integrator's gate sets it);
//! the fixture tests always run.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/proc_guard.rs"]
mod proc_guard;

use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use flowtilla_engine::basalt::pack::{self, Pack};
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::{json, Value};

/// The whole test's budget, from the start of the boot: one deadline under nextest's 120 s
/// termination (`.config/nextest.toml`: 4 periods of 30 s) - the start-up, the health wait and
/// every request stand under it, and the `Boot`'s drop always runs.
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
/// The alias every golden request names (`tools/text_routes_fixtures.py`'s `MODEL`): the
/// fixture rig's config aliases its model so, so the requests go out unedited.
const ALIAS: &str = "m";
/// The fake's slots: the script's `--max-running`, so it advertises `text_prompt=1`.
const SLOTS: i64 = 2;
/// The header window of a pack: the first 64 KiB hold the header and the section index
/// (`basalt @ 0db0a4faa, tools/model_file.py` 27 `HEADER_BYTES`; the pack writer of
/// `tests/basalt_qwen_chat_binary.rs`).
const HEADER_BYTES: usize = 65536;
/// The four tokenizer sections a pack's kit reads (`serve/server.py` 354-366), in the order
/// `pack_info` reads them, and the meta and template sections beside them.
const TOKENIZER_SECTIONS: [&str; 4] = [
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer/token_type.json",
    "tokenizer/tokenizer.json",
];
const META_SECTION: &str = "meta";
const TEMPLATE_SECTION: &str = "tokenizer/chat_template.jinja";

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/text_routes_b2")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The `HOME` one test boots with: a fresh dir under the test's own scratch dir.
///
/// The HARD RULE (the `pk2_pack_boot` guard, integrator 2026-12-10): a test never creates,
/// writes or removes anything in the real `$HOME/.cache/basalt`, and the Basalt cache dir IS
/// `$HOME/.cache/basalt` (`main.rs`'s `basalt_cache_dir`, PK2). This helper panics before
/// booting unless the `HOME` it hands back is under the worktree's `logs/tmp` and is not the
/// process's own `HOME`. The caller passes it through the child's env - never
/// `std::env::set_var`.
fn safe_home(dir: &Path) -> PathBuf {
    let home = dir.join("home");
    fs::create_dir_all(&home).expect("the HOME dir creates under the scratch dir");
    let canonical = home.canonicalize().expect("the HOME canonicalizes");
    let tmp = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
    let tmp = tmp.canonicalize().expect("logs/tmp canonicalizes");
    assert!(
        canonical.starts_with(&tmp),
        "the HOME {} must sit under the worktree's logs/tmp {}",
        canonical.display(),
        tmp.display()
    );
    let own = std::env::var("HOME").unwrap_or_default();
    assert!(
        canonical != Path::new(&own),
        "the HOME must not be the process's own HOME ({own})"
    );
    home
}

/// A free loopback port, as `tool_gate.rs` 142-145 takes it.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    listener.local_addr().expect("the bound address").port()
}

/// The raw-byte tee of `crates/flowtilla-engine/tests/basalt_la4/tee_engine.py`, which records
/// every stdin byte it relays and starts `conformance/fake-engine/fake_batch.py` on the rest.
fn tee() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/basalt_la4/tee_engine.py")
}

/// The tiny qwen4 tokenizer files the repo commits (`tests/data/lc5b_tok/`): the fixture
/// pack's four sections, read at run time (never copied into the pack dir by hand).
fn tiny_tokenizer_files() -> Vec<(&'static str, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok");
    TOKENIZER_SECTIONS
        .iter()
        .map(|section| {
            let file = section.trim_start_matches("tokenizer/");
            let path = dir.join(file);
            (
                *section,
                fs::read(&path).unwrap_or_else(|err| panic!("the tokenizer file {} reads: {err}", path.display())),
            )
        })
        .collect()
}

/// Write the pack at `path`: the 64-byte header `<8sIIQ40s`, the 128-byte index entries inside the
/// first 64 KiB, the sections right after, every digest the real sha256 (the minimal pack writer
/// of `tests/basalt_qwen_chat_binary.rs`, copied; `basalt @ 0db0a4faa, tools/model_file.py`
/// 21-32, 277-321).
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
    fs::write(path, &out).expect("the pack writes");
}

/// The meta section of the fixture pack: arch `qwen4exp` with the Qwen4 chat protocol, so
/// `dialect_for` answers the Qwen4 dialect exactly as the golden's service was built
/// (`tools/text_routes_fixtures.py`'s `Qwen4()`), and the kit's marks check passes on the tiny
/// tokenizer (its four marked tags are control tokens). The name is a placeholder: the pack
/// lives under `logs/tmp` and names no model.
fn fixture_meta() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "name": "fixture",
        "gguf_kv": {"general.architecture": "qwen4exp", "tokenizer.chat_protocol": "qwen4"},
    }))
    .expect("the meta is JSON")
}

/// The fixture pack at `dir/<name>`: the fixture meta and the tiny qwen4 tokenizer's four
/// sections. Answers the pack's path.
fn fixture_pack(dir: &Path) -> PathBuf {
    let path = dir.join("model.fixture.basalt");
    let meta = fixture_meta();
    let tokenizer = tiny_tokenizer_files();
    let mut secs: Vec<(&str, &[u8])> = Vec::with_capacity(5);
    secs.push((META_SECTION, &meta));
    secs.extend(tokenizer.iter().map(|(name, bytes)| (*name, bytes.as_slice())));
    write_pack(&path, &secs);
    path
}

/// The real pack's sections, read from the pack at `source`: the meta, the four tokenizer
/// sections and the chat template when the pack has one. The pack is NEVER copied into the
/// repo - only its sections travel into the written pack under `logs/tmp`.
fn real_sections(source: &Path) -> Vec<(&'static str, Vec<u8>)> {
    let pack = Pack::open(source).unwrap_or_else(|err| panic!("the pack {} opens: {err}", source.display()));
    let mut out = vec![(
        META_SECTION,
        pack.read(META_SECTION)
            .unwrap_or_else(|err| panic!("the pack's {META_SECTION} reads: {err}")),
    )];
    for section in TOKENIZER_SECTIONS {
        out.push((
            section,
            pack.read(section)
                .unwrap_or_else(|err| panic!("the pack's {section} reads: {err}")),
        ));
    }
    if pack.section(TEMPLATE_SECTION).is_some() {
        out.push((
            TEMPLATE_SECTION,
            pack.read(TEMPLATE_SECTION)
                .unwrap_or_else(|err| panic!("the pack's {TEMPLATE_SECTION} reads: {err}")),
        ));
    }
    out
}

/// The sha256 hex of one section's bytes, as the golden header records it.
fn sha256_hex(data: &[u8]) -> String {
    let digest = pack::sha256(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The golden file at `tests/data/text_routes_b2/<name>`.
fn golden(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/text_routes_b2")
        .join(name);
    let raw = fs::read(&path).unwrap_or_else(|err| panic!("the golden {} reads: {err}", path.display()));
    serde_json::from_slice(&raw).unwrap_or_else(|err| panic!("the golden {} is JSON: {err}", path.display()))
}

/// The engine binary of one test: the tee around the fake with the recording the tee requires
/// (`--record`; the text routes never read it, but the fake must really start - a model is
/// registered at its `READY`, and the multi-model config has no single-model fallback to lean
/// on).
fn engine_bin(dir: &Path) -> String {
    let rec = dir.join("stdin.bin");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nexec python3 \"{tee}\" --record \"{rec}\" --max-running {slots} --ready {ctx}\n",
        tee = tee().display(),
        rec = rec.display(),
        slots = SLOTS,
        ctx = CTX,
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// One model entry of the `--config`: its pack, its alias, the context and (for the fixture
/// model) the server's default reasoning effort the golden's service carries.
struct Model {
    pack: PathBuf,
    alias: String,
    /// The model's `--reasoning-effort` default, `None` for none (the template's own).
    effort: Option<String>,
    /// The model's `--vision` mode, `None` for the config's own default.
    vision: Option<String>,
}

impl Model {
    /// A model entry: its pack and alias, no default effort, no vision word.
    fn new(pack: PathBuf, alias: &str) -> Self {
        Self {
            pack,
            alias: alias.to_string(),
            effort: None,
            vision: None,
        }
    }

    /// The entry with the server's default reasoning effort.
    fn effort(mut self, effort: &str) -> Self {
        self.effort = Some(effort.to_string());
        self
    }

    /// The entry with the model's `--vision` mode.
    fn vision(mut self, vision: &str) -> Self {
        self.vision = Some(vision.to_string());
        self
    }
}

/// The v2 `--config` of one test: its models, each an entry with no `"backend"` (Basalt), its
/// model file the written PACK, `"ready"` the context - neither a server nor a model option, so
/// it becomes the engine word `--ready`. `--tokenizer` is gone: PK2a reads the tokenizer off the
/// pack.
fn write_config(dir: &Path, models: &[Model]) -> PathBuf {
    let rows: Vec<Value> = models
        .iter()
        .map(|model| {
            let mut row = json!({
                "model": model.pack.display().to_string(),
                "alias": model.alias,
                "ready": CTX,
            });
            let object = row.as_object_mut().expect("the row is an object");
            if let Some(effort) = &model.effort {
                object.insert("reasoning-effort".to_string(), json!(effort));
            }
            if let Some(vision) = &model.vision {
                object.insert("vision".to_string(), json!(vision));
            }
            row
        })
        .collect();
    let config = json!({"version": 2, "server": {}, "engine": {}, "models": rows});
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
    /// Spawn the built `flowtilla` on a free loopback port over this test's config and engine
    /// script, with `HOME` under the scratch dir (the Basalt cache dir is `$HOME/.cache/basalt`,
    /// PK2) and both streams redirected into files in the scratch dir (no `/dev/null`).
    fn start(dir: &Path, config: &Path) -> Self {
        // Before the spawn: every process the server starts, and every orphan of one, stays in
        // this test's own tree for `Drop`'s `end_tree`.
        become_subreaper();
        let home = safe_home(dir);
        let port = free_port();
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let out = fs::File::create(&out_log).expect("the stdout log opens");
        let err = fs::File::create(&err_log).expect("the stderr log opens");
        let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
            .arg("--config")
            .arg(config)
            .arg("--engine-bin")
            .arg(engine_bin(dir))
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .current_dir(dir)
            .env("HOME", &home)
            .env("RUST_LOG", "info")
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .spawn()
            .expect("the flowtilla binary spawns");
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
        body: Vec::new(),
    }
}

/// One answer of the binary: its status line's code and its body bytes (de-chunked when the
/// answer arrived chunked).
struct Reply {
    status: u16,
    body: Vec<u8>,
}

/// The body of a `Transfer-Encoding: chunked` answer taken apart: every chunk's hex length line,
/// its bytes and the final `0` chunk out, so the frames read whole.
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
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: b2-text-routes\r\nAccept: */*\r\n\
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

/// One booted binary, the fixture every test below starts from.
struct Rig {
    boot: Boot,
    deadline: Instant,
}

impl Rig {
    /// The scratch dir of one test, the pack(s) `setup` writes into it (the dir is made first,
    /// so `setup` writes into it and answers the models whose packs live there), the config of
    /// those models, and the binary booted over it.
    fn new(name: &str, setup: impl FnOnce(&Path) -> Vec<Model>) -> Self {
        // The budget's deadline stands BEFORE the boot (review round 1's LOW): it covers the
        // start-up, the health wait and every request, as [`TEST_BUDGET`]'s doc says - a slow
        // boot eats into the requests' budget, never the other way round.
        let deadline = Instant::now() + TEST_BUDGET;
        let dir = scratch(name);
        let models = setup(&dir);
        let config = write_config(&dir, &models);
        let mut boot = Boot::start(&dir, &config);
        // The health wait stands under what is left of the budget, [`BOOT_WAIT`] at most.
        let health_wait = deadline.saturating_duration_since(Instant::now()).min(BOOT_WAIT);
        wait_health(&mut boot, health_wait);
        Self { boot, deadline }
    }

    /// `POST` to `path` with this JSON body, read to its end.
    fn post(&self, path: &str, body: &Value) -> Reply {
        let bytes = serde_json::to_vec(body).expect("the body is JSON");
        let req = wire("POST", path, &bytes);
        exchange(self.boot.port, &req, self.deadline)
    }

    /// The end of one test: our own SIGTERM to the binary, the wait for its exit, and then no
    /// live process left in this test's own tree - no orphan tee, no orphan fake.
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

/// Replay one golden section: every case's `request` goes out as the body of `POST <path>`, and
/// the `status` + parsed `body` are compared with the golden's - the answer the reference's own
/// handler gives it (`serve/handler.py` 1555-1589).
fn replay(rig: &Rig, section: &str, path: &str, cases: &[Value]) {
    assert!(!cases.is_empty(), "the golden's {section} section holds cases");
    for case in cases {
        let name = case["name"].as_str().expect("the case has a name");
        let request = case.get("request").expect("the case has a request");
        let want_status = u16::try_from(case["status"].as_u64().expect("the case has a status")).expect("a status");
        let reply = rig.post(path, request);
        assert_eq!(
            reply.status,
            want_status,
            "{section}/{name}: the status is the golden's {:?} (body: {})",
            want_status,
            String::from_utf8_lossy(&reply.body)
        );
        // Every status' body is compared, not only the 200's: the 400's message is the
        // handler's own text (`serve/handler.py` 1571 for the detokenize vocabulary 400,
        // 863-867's `invalid_request_error` shape), and a route that rewords it fails here.
        let got: Value = serde_json::from_slice(&reply.body)
            .unwrap_or_else(|err| panic!("{section}/{name}: the body is JSON: {err}"));
        assert_eq!(
            got, case["body"],
            "{section}/{name}: the body is the golden's (the Python's own answer, status {want_status})"
        );
    }
}

/// The fixture rig: the tiny qwen4 pack under the alias every golden request names, with the
/// server's default reasoning effort `low` the golden's service carries (`--reasoning-effort
/// low`: the apply-template and count_tokens goldens pin the ChatDefaults wiring).
fn fixture_rig(name: &str) -> Rig {
    Rig::new(name, |dir| vec![Model::new(fixture_pack(dir), ALIAS).effort("low")])
}

// The four text routes over the fixture pack: every case of the golden's section, in order.

/// `POST /tokenize`: parse_special true and false on a control-token text
/// (`serve/handler.py` 1555-1562: `svc.tok.encode(content, parse_special=parse)`).
#[test]
fn the_tokenize_route_answers_every_fixture_case() {
    let corpus = golden("fixture_pack.json");
    let mut rig = fixture_rig("tokenize");
    replay(
        &rig,
        "tokenize",
        "/tokenize",
        corpus["tokenize"].as_array().expect("the section"),
    );
    rig.ended();
}

/// `POST /detokenize`: the round-trips, the empty list, and the id the vocabulary has no token
/// for - the 400 "tokens: an id outside the model's vocabulary" (`serve/handler.py`
/// 1564-1572).
#[test]
fn the_detokenize_route_answers_every_fixture_case() {
    let corpus = golden("fixture_pack.json");
    let mut rig = fixture_rig("detokenize");
    replay(
        &rig,
        "detokenize",
        "/detokenize",
        corpus["detokenize"].as_array().expect("the section"),
    );
    rig.ended();
}

/// `POST /apply-template`: a plain message and the rest, rendered with the SERVER's default
/// effort (`--reasoning-effort low`, the golden's service): a request that names no effort
/// renders with the default, so the prompt says `Reasoning effort is set to low.` - the
/// ChatDefaults wiring (`serve/handler.py` 1574-1581, `serve/service.py` 1397-1405).
#[test]
fn the_apply_template_route_answers_every_fixture_case() {
    let corpus = golden("fixture_pack.json");
    let mut rig = fixture_rig("apply_template");
    replay(
        &rig,
        "apply_template",
        "/apply-template",
        corpus["apply_template"].as_array().expect("the section"),
    );
    rig.ended();
}

/// `POST /v1/messages/count_tokens`: the simple body and the control-token text that exercises
/// the plain spans and the segment cuts - `len(svc.encode_prompt(...))`, NOT a flat tokenize of
/// the prompt (`serve/handler.py` 1584-1589, `serve/service.py` 1407-1417).
#[test]
fn the_count_tokens_route_answers_every_fixture_case() {
    let corpus = golden("fixture_pack.json");
    let mut rig = fixture_rig("count_tokens");
    replay(
        &rig,
        "count_tokens",
        "/v1/messages/count_tokens",
        corpus["count_tokens"].as_array().expect("the section"),
    );
    rig.ended();
}

/// The production wiring over a config with MORE THAN ONE model including a vision one: every
/// checked model's port is wired, so every model's `/tokenize` answers 200 - never the
/// port-less 503. The second model is the Qwen3.8 vision pack, read from `FLOWTILLA_QWEN38_VISION_PACK`
/// and aliased `qwen3.8-vision`; the test skips with a printed note when the variable is unset
/// (the integrator's gate sets it).
#[test]
fn the_wiring_serves_a_multi_model_config_including_vision() {
    let Some(vision) = std::env::var_os("FLOWTILLA_QWEN38_VISION_PACK") else {
        println!("skipped: FLOWTILLA_QWEN38_VISION_PACK unset");
        return;
    };
    let vision = PathBuf::from(vision);
    let mut rig = Rig::new("multi_model", |dir| {
        let fixture = fixture_pack(dir);
        // The vision pack's own sections travel into a written pack beside the fixture's: the
        // model file is a pack like any other, and the check builds its kit off the sections.
        let sections = real_sections(&vision);
        let vision_path = dir.join("model.qwen38-vision.basalt");
        let borrowed: Vec<(&str, &[u8])> = sections.iter().map(|(name, bytes)| (*name, bytes.as_slice())).collect();
        write_pack(&vision_path, &borrowed);
        vec![
            Model::new(fixture, ALIAS).effort("low"),
            // The vision pack's sidecar: the mode the live config launches it with. The fake
            // engine reads no vision word; the check and the wiring are what this proves.
            Model::new(vision_path, "qwen3.8-vision").vision("dynamic"),
        ]
    });
    // Both models are checked and registered: every model's `/tokenize` answers 200 with the
    // wired port's tokens - the fixture model's against the golden's own case, the vision
    // model's proving the second port is wired too (no 503, ids for "hello").
    let corpus = golden("fixture_pack.json");
    let hello = corpus["tokenize"]
        .as_array()
        .expect("the section")
        .iter()
        .find(|case| case["name"] == "hello_default")
        .expect("the hello case");
    let reply = rig.post("/tokenize", &hello["request"]);
    assert_eq!(
        reply.status,
        200,
        "/tokenize on the fixture model: {} (want 200)",
        String::from_utf8_lossy(&reply.body)
    );
    let got: Value = serde_json::from_slice(&reply.body).expect("the body is JSON");
    assert_eq!(
        got, hello["body"],
        "/tokenize on the fixture model: the golden's tokens"
    );
    let reply = rig.post("/tokenize", &json!({"model": "qwen3.8-vision", "content": "hello"}));
    assert_eq!(
        reply.status,
        200,
        "/tokenize on the vision model: {} (want 200 - the port is wired, never the 503)",
        String::from_utf8_lossy(&reply.body)
    );
    let got: Value = serde_json::from_slice(&reply.body).expect("the body is JSON");
    assert!(
        got["tokens"].as_array().is_some_and(|tokens| !tokens.is_empty()),
        "/tokenize on the vision model: the wired port's tokens: {got}"
    );
    rig.ended();
}

/// One real family's pack, read from its env var, written beside the test and replayed against
/// the family's golden: the sections' sha256s are checked against the golden header first, so a
/// pack that is not the one the golden was captured from fails loudly instead of comparing
/// answers of another model. The test skips with a printed note when the variable is unset.
fn real_pack_test(env_var: &str, family: &str, golden_name: &str) {
    let Some(pack) = std::env::var_os(env_var) else {
        println!("skipped: {env_var} unset");
        return;
    };
    let source = PathBuf::from(pack);
    let corpus = golden(golden_name);
    // The golden's provenance: the four tokenizer sections and the template's sha256.
    let want_hashes = corpus["header"]["tokenizer_sha256"]
        .as_object()
        .unwrap_or_else(|| panic!("the golden's header hashes the tokenizer sections"));
    let want_template = corpus["header"]["template_sha256"].as_str();
    let sections = real_sections(&source);
    // The golden's provenance, checked before the boot: the four tokenizer sections and the
    // template the pack carries are the very ones the golden was captured from, so a pack that
    // is not the golden's fails loudly here instead of comparing another model's answers.
    // The header keys the hashes by section BASE NAME (`merges.txt`, the generator's
    // `os.path.basename` of the section), so each of the four sections is looked up under its
    // own base name - and a missing key fails naming it: a check that can silently skip is no
    // check at all (review round 1's MEDIUM: the lookup under the full section name never
    // matched, so every hash comparison was dead).
    for section in TOKENIZER_SECTIONS {
        let file = section.strip_prefix("tokenizer/").unwrap_or(section);
        let want = want_hashes.get(file).and_then(Value::as_str).unwrap_or_else(|| {
            panic!("the golden's header holds no {file} hash: the golden and this test disagree on the section names")
        });
        let (_, bytes) = sections
            .iter()
            .find(|(name, _)| *name == section)
            .unwrap_or_else(|| panic!("the pack has no {section} section"));
        assert_eq!(
            sha256_hex(bytes),
            want,
            "the pack's {section} is not the section the golden was captured from"
        );
    }
    // The template check stands down for the deepseek41 dialect ALONE: its render ignores the
    // pack's own template by design (serve/models/deepseek41.py 260-261;
    // basalt_kit::render_of's DeepSeek41 arm renders with deepseek41::render_model and never
    // reads the template), so its golden pins no template hash and a pack whose template differs
    // from the recorded one's still answers the same (trial gate round 2: the gate's pack carries
    // a template the recorded pack's does not, the four tokenizer hashes identical). The golden
    // must still pin NO hash for this dialect - one that does would silently tie the golden to the
    // very pack it was recorded from. Every other family keeps the full check, both directions.
    let dialect = corpus["header"]["dialect"]
        .as_str()
        .unwrap_or_else(|| panic!("the golden's header names its dialect"));
    if dialect == "deepseek41" {
        assert!(
            want_template.is_none(),
            "the deepseek41 golden must pin no template hash: its render ignores the pack's template"
        );
    } else {
        match want_template {
            Some(want) => {
                let (_, template) = sections
                    .iter()
                    .find(|(name, _)| *name == TEMPLATE_SECTION)
                    .unwrap_or_else(|| panic!("the golden names a template but the pack has no {TEMPLATE_SECTION}"));
                assert_eq!(sha256_hex(template), want, "the pack's template is not the golden's");
            }
            // The golden was captured from a pack WITHOUT a template: one carrying one is a
            // different pack, and the written pack would carry a section the golden never saw.
            None => assert!(
                !sections.iter().any(|(name, _)| *name == TEMPLATE_SECTION),
                "the golden was captured from a template-less pack, but the pack at {} carries a {TEMPLATE_SECTION}",
                source.display()
            ),
        }
    }
    let mut rig = Rig::new(family, move |dir| {
        let path = dir.join("model.basalt");
        let borrowed: Vec<(&str, &[u8])> = sections.iter().map(|(name, bytes)| (*name, bytes.as_slice())).collect();
        write_pack(&path, &borrowed);
        vec![Model::new(path, ALIAS)]
    });
    for section in ["tokenize", "detokenize", "apply_template", "count_tokens"] {
        let path = match section {
            "tokenize" => "/tokenize",
            "detokenize" => "/detokenize",
            "apply_template" => "/apply-template",
            _ => "/v1/messages/count_tokens",
        };
        replay(&rig, section, path, corpus[section].as_array().expect("the section"));
    }
    rig.ended();
}

/// The real Qwen4 family's pack (`FLOWTILLA_QWEN4_PACK`): the segment encoder's plain spans and
/// cuts over the real tokenizer (`tools/text_routes_fixtures.py --family qwen4`).
#[test]
fn the_qwen4_real_pack_answers_its_golden() {
    real_pack_test("FLOWTILLA_QWEN4_PACK", "qwen4", "qwen4.json");
}

/// The real Qwen3.8 family's pack (`FLOWTILLA_QWEN38_PACK`): the Qwen dialect's Jinja template
/// over the real tokenizer and the pack's own template (`--family qwen38`).
#[test]
fn the_qwen38_real_pack_answers_its_golden() {
    real_pack_test("FLOWTILLA_QWEN38_PACK", "qwen38", "qwen38.json");
}

/// The real DeepSeek-V4.1 family's pack (`FLOWTILLA_DEEPSEEK41_PACK`): the `DeepseekTemplate`
/// render over the real tokenizer (`--family deepseek41`).
#[test]
fn the_deepseek41_real_pack_answers_its_golden() {
    real_pack_test("FLOWTILLA_DEEPSEEK41_PACK", "deepseek41", "deepseek41.json");
}
