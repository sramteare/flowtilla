//! Qwen3.8 step 3: the C2a2 harness below, over a Qwen3.8-shaped pack. A `/v1/chat/completions`
//! request goes through the REAL `flowtilla` binary, whose Basalt model is built by `chat_kit_of` and
//! `render_of` (the pack's dialect, `basalt @ 0db0a4faa serve/server.py` 494-498), and reaches the
//! engine as the PROMPT Python's real Service text path renders for it: the golden is
//! `tests/data/basalt_qwen/render_corpus.json` of `tools/qwen_render_fixtures.py`. The pack carries the
//! REAL Qwen3.8 chat template and the REAL tokenizer sections (the render marks the tokenizer's control
//! literals), read from the pack named by `FLOWTILLA_QWEN38_PACK`; every test skips with a note when
//! that variable is unset (the integrator's gate sets it).
//!
//! The C2a2 doc, which this file adapts:
//!
//! C2a2: a `/v1/chat/completions` request through the REAL `flowtilla` binary reaches the Basalt
//! engine as the PROMPT the real Python renders for it - the golden corpus of `tools/le4_fixtures.py`
//! (basalt @ 0db0a4faa) over the wire the engine actually reads.
//!
//! The harness is `tests/basalt_s_binary.rs`'s - the `Rig`/`Boot` start-up, the hand-written
//! HTTP/1.1, the raw-byte tee around the conformance fake - with ONE difference: the model file is
//! a written PACK (the minimal pack writer of `tests/basalt_c2_render_of.rs`, copied), because the
//! chat render is the pack's (`render_of` reads the pack's arch, protocol and template and hands
//! `ServedBasalt` the Qwen4 render, the Qwen Jinja render over the pack's own template, or nothing).
//! The Qwen3.8 pack is arch `qwen4exp`, no protocol, with the pack's real chat template - so the binary
//! builds the Qwen kit and attaches the Jinja render, and a chat request becomes the text path's
//! PROMPT; pack B is the plain Qwen shape - arch `qwen4exp`, no protocol, NO template section - so
//! (a rust_differs: Python falls back to a bundled template this port does not have) it gets no render
//! and its message lists stay refused.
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
//! `openai` does - and since LD-R slice a its translation carries a non-empty `reasoning_content`
//! of ANY role down to the render (`serve/frontend.py` 690-695), so (a) drives every rendered
//! `openai` case but the one KNOWN_GAP below, and (e) drives the reasoning witness itself.
//! `anthropic` does too (LD-R slice b: each text block its own part, the `developer` role as the
//! system turn it is, a turn's thinking joined into its `reasoning_content`, the unnamed blocks
//! dropped), so (c) drives every rendered `anthropic` case but the `ANTHROPIC_HANDLER_REFUSALS`
//! below. `responses` does too since LD-R slice c1: the translation carries what the render reads,
//! so (d) drives every rendered `responses` case but the `RESPONSES_HANDLER_REFUSALS` and the
//! `RESPONSES_DOCUMENT_GAPS` below. Of `RESPONSES_HANDLER_REFUSALS`, 8 are refused 400 before the
//! engine by this port too, and the 2 `--more-samplers` cases are Python handler 400 - the
//! pre-existing horde-sampler gate gap (LC5) - that this port answers 200, which the C2 test holds to
//! the corpus render. Lane D's LD-R item opens the routes one by one; `GenRequest::render_ok` is the
//! switch each test below reads.
//!
//! The `openai` route's cases name `"model": "basalt"`; the Anthropic ones carry no `model` key at all
//! and most Responses ones carry none either (three do, and it is `basalt`), so every case goes out
//! unedited over the rig's single model, which the config aliases `basalt`.
//!
//! The rules of the run are the S binary tests': no `/tmp` (every file lives under
//! `logs/tmp/basalt_qwen_chat_binary`), free ports from binding `127.0.0.1:0`, every wait bounded, a
//! signal only ever to this test's own process tree, and no HTTP client crate (`reqwest` is banned
//! here): the requests are hand-written HTTP/1.1 on a `TcpStream`, as `tool_gate.rs` does. The
//! engine is the conformance fake under the raw-byte tee (`--record`), at `--max-running 2` so it
//! advertises `text_prompt=1` (`fake_batch.py:77-80`), over the REAL Qwen3.8 tokenizer sections the
//! packs themselves carry: PK2a builds the kit off the pack's own `tokenizer/*` sections, so
//! `main.rs` no longer reads `--tokenizer` for a Basalt model.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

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
        .join("../../logs/tmp/basalt_qwen_chat_binary")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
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

/// The REAL Qwen3.8 pack's four `tokenizer/*` sections, read from the pack named by
/// `FLOWTILLA_QWEN38_PACK`: the Qwen render marks the tokenizer's control literals, so the tiny test
/// tokenizer would give other marks, and PK2a builds the kit off the pack's OWN `tokenizer/*`
/// sections (`main.rs` no longer reads `--tokenizer` for a Basalt model), so every pack this file
/// writes carries them. The four sections the kit reads (`serve/server.py` 351-366), in the order
/// `pack_info` reads them.
fn real_tokenizer_sections() -> Vec<(&'static str, Vec<u8>)> {
    let pack = pack::Pack::open(&qwen38_pack().expect("the pack path is set")).unwrap();
    [
        "tokenizer/vocab.json",
        "tokenizer/merges.txt",
        "tokenizer/token_type.json",
        "tokenizer/tokenizer.json",
    ]
    .iter()
    .map(|section| (*section, pack.read(section).unwrap()))
    .collect()
}

/// The Qwen3.8 pack the run reads (`FLOWTILLA_QWEN38_PACK`), `None` when the variable is unset.
fn qwen38_pack() -> Option<PathBuf> {
    std::env::var_os("FLOWTILLA_QWEN38_PACK").map(PathBuf::from)
}

/// One rendered `openai` case is NOT driven by (a)'s loop, held by another item and named here,
/// so a case that starts to pass or fail for another reason is seen:
/// - `openai-default-low-no-effort` is the plain request rendered by a service whose DEFAULT reasoning
///   effort is `low` (`serve/service.py`, the `--reasoning-effort` server setting); this rig's config
///   names no default effort, so the plain request renders with none and its prompt differs from the
///   golden. The other five `default-*` cases are byte-identical, request and prompt, to cases driven
///   below.
const KNOWN_GAPS: [&str; 1] = ["openai-default-low-no-effort"];

/// The RENDERED `anthropic` cases (c)'s loop does NOT drive, each held by the reason named here,
/// so a case that starts to pass or fail for another reason is seen. Every one is a case Python's
/// own handler answers **400** BEFORE the render reaches the engine - a bad budget, a bad
/// `output_config.format`, a bad `stop`/`stop_sequences`, a sampling value out of range,
/// `logprobs`, `mirostat` - while the corpus still records the render `prepare` made for it: the
/// fixture generator marks a case `refused` only where `prepare` itself refused, so a case the
/// handler refuses AFTER `prepare` rendered it carries a render all the same. Our translation
/// answers the same 400 with the same body - slice b0's `handler_answers.json` pins Python's
/// handler for every one of them, and the Qwen4 corpus test of `tests/basalt_c2_chat_binary.rs`
/// compares them one by one - so there is no PROMPT to compare: driving one through a 2xx loop
/// would assert the render reached the engine, which neither Python's handler nor this port's ever
/// sends. The 19 are named here, held by name rather than position; (c) drives the 148 rendered
/// cases but these.
const ANTHROPIC_HANDLER_REFUSALS: [&str; 19] = [
    "anthropic-a_bad_budget_is_a_400",
    "anthropic-a_bad_format_before_a_bad_stop",
    "anthropic-a_bad_stop_after_a_good_everything",
    "anthropic-format_a_ref_that_is_not_local",
    "anthropic-format_a_schema_that_is_missing",
    "anthropic-format_a_schema_that_is_not_an_object_root",
    "anthropic-format_a_type_that_is_not_json_schema",
    "anthropic-format_not_an_object",
    "anthropic-logprobs_a_string",
    "anthropic-mirostat_is_refused",
    "anthropic-stop_a_list_with_a_number",
    "anthropic-stop_a_number",
    "anthropic-stop_sequences_a_list_with_a_number",
    "anthropic-stop_sequences_a_string",
    "anthropic-stop_too_many",
    "anthropic-temperature_out_of_range",
    "anthropic-top_logprobs_out_of_range",
    "anthropic-top_logprobs_without_logprobs",
    "anthropic-top_p_out_of_range",
];

/// The RENDERED `responses` cases (d)'s loop does NOT drive, each held by the reason named here,
/// so a case that starts to pass or fail for another reason is seen. Every one is a case Python's
/// own handler answers **400** BEFORE the render reaches the engine, while the corpus still records
/// the render `prepare` made for it - but the list is two groups, not one. **Eight** of them (a bad
/// `logprobs`/`top_logprobs`, a bad sampling value, a bad reasoning budget, a bad `stop`, a bad
/// `text.format`) this port's translation refuses **400** before the engine too, with the same body
/// (slice b0's `handler_answers.json` pins Python's handler for every one, and the Qwen4 corpus
/// test of `tests/basalt_c2_chat_binary.rs` compares them one by one) - so there is no PROMPT to
/// compare. The **two** `--more-samplers` cases are the exception: Python's handler refuses them 400
/// behind the server's `--more-samplers` gate - the pre-existing horde-sampler gap (LC5) - but this
/// port does not gate the horde samplers and answers them **200**, and the C2 test
/// (`MORE_SAMPLER_GAPS`) holds them to the corpus render. The Qwen3.8 loop skips all 10 because
/// Python's handler refuses every one: the 8 send no PROMPT, this port refusing them too, and the 2
/// are not 2xx on the handler's side. The 10 are named here, sorted and held by name rather than
/// position; the test asserts each is a rendered `responses` case the handler answers 400, and (d)
/// drives the rendered cases but these and the two document gaps.
const RESPONSES_HANDLER_REFUSALS: [&str; 10] = [
    "responses-logprobs-top-not-whole",
    "responses-logprobs-top-out-of-range",
    "responses-more-samplers-tfs",
    "responses-more-samplers-xtc-probability",
    "responses-reasoning-budget-bad",
    "responses-sampling-bad",
    "responses-stop-bad",
    "responses-text-format-bad-type",
    "responses-text-format-format-not-object",
    "responses-text-format-not-object",
];

/// The two Python-200 document cases (d)'s loop does NOT drive: the named TR2 gap. Python's handler
/// expands the `input_file` to its document text and page images and answers 200, but this port's
/// translation refuses an `input_file` carrying bytes/url with a 400 before a `GenRequest` is built
/// (TR2's `expand_documents`, `serve/api/documents.py` 52-70, is unported), so these two answer the
/// refusal and send no PROMPT. The C2 test of `tests/basalt_c2_chat_binary.rs` holds them to that
/// 400 refusal; (d) skips them here, because a 2xx loop would assert the render reached the engine,
/// which it never does.
const RESPONSES_DOCUMENT_GAPS: [&str; 2] = [
    "responses-content-input-file-with-data",
    "responses-content-input-file-with-data-in-tool-output",
];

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

/// The Qwen3.8 pack: arch `qwen4exp`, NO chat protocol, the REAL four `tokenizer/*` sections and the
/// REAL `tokenizer/chat_template.jinja` section of the pack named by `FLOWTILLA_QWEN38_PACK` - the
/// Qwen dialect with its own template (`serve/server.py` 494-498), so the binary builds the Qwen kit
/// off the pack's tokenizer and attaches the Jinja render.
fn pack_qwen38(dir: &Path) -> PathBuf {
    let path = dir.join("model.qwen38.basalt");
    let meta = meta_json(json!({ "general.architecture": "qwen4exp" }));
    let template = pack::Pack::open(&qwen38_pack().expect("the pack path is set"))
        .unwrap()
        .read("tokenizer/chat_template.jinja")
        .unwrap();
    let tokenizer = real_tokenizer_sections();
    let mut secs: Vec<(&str, &[u8])> = Vec::with_capacity(6);
    secs.push(("meta", &meta));
    secs.extend(tokenizer.iter().map(|(name, bytes)| (*name, bytes.as_slice())));
    secs.push(("tokenizer/chat_template.jinja", template.as_slice()));
    write_pack(&path, &secs);
    path
}

/// Pack B, the plain Qwen shape: arch `qwen4exp`, no protocol, NO template - the Qwen dialect
/// (`tests/basalt_c2_render_of.rs`'s test (c) shape): no render, so its message lists stay
/// refused. The four REAL tokenizer sections ride along - PK2a builds the kit off the pack's own
/// `tokenizer/*` sections, and without them the start-up would refuse the pack for its tokenizer
/// instead of the model reaching the refusal this test is about.
fn pack_b(dir: &Path) -> PathBuf {
    let path = dir.join("model.qwen.basalt");
    let meta = meta_json(json!({ "general.architecture": "qwen4exp" }));
    let tokenizer = real_tokenizer_sections();
    let mut secs: Vec<(&str, &[u8])> = Vec::with_capacity(5);
    secs.push(("meta", &meta));
    secs.extend(tokenizer.iter().map(|(name, bytes)| (*name, bytes.as_slice())));
    write_pack(&path, &secs);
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
/// model option, so it becomes the engine word `--ready`. `--tokenizer` is gone: PK2a reads the
/// tokenizer off the pack, so the packs carry the four real sections and no server option names a
/// dir any more.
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
    /// the written pack at `model`) and engine script, with `XDG_CACHE_HOME` and `RUST_LOG` set and
    /// both streams redirected into files in the scratch dir.
    fn start(dir: &Path, model: &Path) -> Self {
        // Before the spawn: every process the server starts, and every orphan of one, stays in
        // this test's own tree for `Drop`'s `end_tree`.
        become_subreaper();
        let config = write_config(dir, model);
        let bin = engine_bin(dir);
        let port = free_port();
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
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
            .env("XDG_CACHE_HOME", &cache)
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
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/data/basalt_qwen/render_corpus.json");
    let raw = fs::read(&path).unwrap_or_else(|err| panic!("the corpus at {} reads: {err}", path.display()));
    serde_json::from_slice(&raw).expect("the corpus is JSON")
}

/// Python's own HTTP answers (`crates/flowtilla-engine/tests/data/basalt_le4/handler_answers.json`,
/// written by `tools/le4_handler_fixtures.py` POSTing each case's `request_wire` to the REAL Python
/// server - `serve.server --mock-engine` - at basalt @ 0db0a4faa): every case's `status`, and the
/// parsed `body` of every non-200. The `responses` cases carry the same `request_wire`s in both
/// corpora and the handler's request checks are model-independent, so the le4 answers are the
/// goldens for the Qwen3.8 corpus's `responses` cases too; (d) reads them to prove each
/// `RESPONSES_HANDLER_REFUSALS` case is one the handler answers 400.
fn handler_answers() -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/data/basalt_le4/handler_answers.json");
    let raw = fs::read(&path).unwrap_or_else(|err| panic!("the handler answers at {} read: {err}", path.display()));
    serde_json::from_slice(&raw).expect("the handler answers are JSON")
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

/// (a)'s and (c)'s loop: ONE binary on the Qwen3.8 pack, then every RENDERED case of `route` but
/// `skip` - its `request_wire` BYTE FOR BYTE as the body of `POST {path}`, never parsed, never
/// re-serialized, its `"model"` (when it carries one) already the rig's alias - each answer read to
/// its end before the next goes out; and only then the recording is read ONCE, so the i-th PROMPT is
/// the i-th case's: its header line `PROMPT <nbytes><header_words>` (serve/engine/process.py
/// 1889-1891) and its `text` (= `body + tail`) as UTF-8 bytes, both the REAL Python's goldens. A
/// case that answers non-2xx, or sends no PROMPT, is a failure named with the case and its response
/// body; none is skipped. `skip` names the cases another test drives on its own or holds - (a) and
/// (e) between them drive every rendered `openai` case but `default-low-no-effort`, and (c) drives
/// every rendered `anthropic` case but `ANTHROPIC_HANDLER_REFUSALS`, and none is driven twice.
/// Returns every failure line in case order - empty is a pass.
fn drive_route(route: &str, path: &str, scratch: &str, skip: &[&str], want: usize) -> Vec<String> {
    let mut rig = Rig::new(scratch, pack_qwen38);
    let cases: Vec<Value> = route_cases(route)
        .into_iter()
        .filter(|case| !skip.contains(&case_name(case).as_str()))
        .collect();
    assert_eq!(
        cases.len(),
        want,
        "the corpus carries the {want} rendered {route} cases besides {skip:?}, which another test owns or a known gap holds"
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

/// (a) Every `openai` corpus case but the named KNOWN_GAPS through the real binary on
/// the Qwen3.8 pack: the case's `request_wire` goes out BYTE FOR BYTE as the body of `POST /v1/chat/completions`,
/// never parsed and never re-serialized, its `"model"` the rig's alias already, and the i-th PROMPT of
/// the recording - read ONCE, after every case went out - is the i-th case's own. A case that answers
/// non-200 or sends no PROMPT fails with its name and the response body. The skipped cases are the
/// KNOWN_GAPS above; (e) drives the reasoning witness itself, and `default-low-no-effort` waits for
/// a rig that names a default effort.
#[test]
fn every_openai_corpus_case_reaches_the_engine_as_pythons_prompt() {
    if qwen38_pack().is_none() {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    }
    let all = route_cases("openai");
    for gap in KNOWN_GAPS {
        assert!(
            all.iter().any(|case| case_name(case) == gap),
            "the corpus carries the known-gap case {gap}"
        );
    }
    let want = all.len() - KNOWN_GAPS.len();
    assert!(want > 25, "the corpus carries its rendered openai cases, got {want}");
    let failures = drive_route("openai", "/v1/chat/completions", "corpus_all_cases", &KNOWN_GAPS, want);
    assert!(
        failures.is_empty(),
        "every openai case reaches the engine as Python's PROMPT, but:\n{}",
        failures.join("\n")
    );
}

/// (b) The plain Qwen pack (pack B: arch `qwen4exp`, no protocol, NO template section) gets NO render
/// (`render_of` answers `None` for a Qwen pack without its own template), so its message lists stay
/// refused:
/// the `openai-roles_user_only` request is answered with the binary's refusal - a **501**
/// `application/json`, not chunked, the body below pinned from one read - and the recording holds
/// NO PROMPT and NO run line. The refusal is `spec_of`'s `EngineError::Unsupported("generate from
/// a message list")` (`routes/turn.rs`'s `engine_error`: the one variant with no error object,
/// answered 501 with the server's own kind and the engine's own words), not a Python-shaped 400 -
/// Python falls back to a bundled template for such a pack (rust_differs: a plan row vendors it).
#[test]
fn a_plain_qwen_pack_refuses_chat_and_sends_nothing() {
    if qwen38_pack().is_none() {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    }
    let mut rig = Rig::new("plain_qwen_refusal", pack_b);
    let case = route_cases("openai")
        .into_iter()
        .find(|case| case.get("name").and_then(Value::as_str) == Some("openai-roles_user_only"))
        .expect("the corpus carries openai-roles_user_only");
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
    let bytes = rig.recording();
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

/// (c) Every RENDERED `anthropic` corpus case but the named handler refusals through the real
/// binary on the Qwen3.8 pack - the route is open now (LD-R slice b: the translation carries the
/// parts, the `developer` role, the joined thinking and the silent file drop that Python's render
/// reads), exactly as (a) drives the `openai` route: the case's `request_wire` goes out BYTE FOR
/// BYTE as the body of `POST /v1/messages`, never parsed and never re-serialized, and the i-th
/// PROMPT of the recording - read ONCE, after every case went out - is the i-th case's own, its
/// header line `PROMPT <nbytes><header_words>` and its `text` body both the REAL Python's goldens
/// over the Qwen3.8 template. The corpus's 200 `anthropic` cases carry 148 renders; the 52 Python's
/// Qwen3.8 service refused in `prepare` - the no-vision media, the late `developer` turn the Qwen3.8
/// template refuses, and the malformed role, message, content, tool, `tool_choice`, `max_tokens` and
/// effort requests - never became a PROMPT and are not driven here, and the
/// `ANTHROPIC_HANDLER_REFUSALS` above are rendered by
/// `prepare` but refused by the handler before the engine - neither Python's handler nor this
/// port's ever sends their render, so no loop drives them. A case that answers non-2xx or sends no
/// PROMPT fails with its name and the response body.
#[test]
fn every_anthropic_corpus_case_reaches_the_engine_as_pythons_prompt() {
    if qwen38_pack().is_none() {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    }
    let all = route_cases("anthropic");
    for gap in ANTHROPIC_HANDLER_REFUSALS {
        assert!(
            all.iter().any(|case| case_name(case) == gap),
            "the corpus carries the rendered anthropic case {gap}"
        );
    }
    let want = all.len() - ANTHROPIC_HANDLER_REFUSALS.len();
    assert!(
        want > 100,
        "the corpus carries its rendered anthropic cases, got {want}"
    );
    let failures = drive_route(
        "anthropic",
        "/v1/messages",
        "anthropic_corpus_all",
        &ANTHROPIC_HANDLER_REFUSALS,
        want,
    );
    assert!(
        failures.is_empty(),
        "every anthropic case reaches the engine as Python's PROMPT, but:\n{}",
        failures.join("\n")
    );
}

/// (d) Every RENDERED `responses` corpus case but the named handler refusals and document gaps
/// through the real binary on the Qwen3.8 pack - the route is open now (LD-R slice c1: the
/// translation carries what the render reads), exactly as (a) drives the `openai` route: the case's
/// `request_wire` goes out BYTE FOR BYTE as the body of `POST /v1/responses`, never parsed and
/// never re-serialized, and the i-th PROMPT of the recording - read ONCE, after every case went
/// out - is the i-th case's own, its header line `PROMPT <nbytes><header_words>` and its `text`
/// body both the REAL Python's goldens over the Qwen3.8 template. The corpus's 134 `responses`
/// cases carry 75 renders; the 59 Python refused in `prepare` never became a PROMPT and are not
/// driven here. Python's handler sends no render to the engine for any of the 10
/// `RESPONSES_HANDLER_REFUSALS`; this port refuses the 8 before the engine too, answers the 2
/// more-samplers cases 200 (C2 holds them to the corpus render), and refuses the two
/// `RESPONSES_DOCUMENT_GAPS` - the TR2 document gap - 400, so the Qwen3.8 2xx loop drives none of
/// the 12. Any rendered responses case Python's handler answers 200 must reach the engine with
/// Python's Qwen3.8 PROMPT, unless it is one of the two document gaps.
#[test]
fn every_responses_corpus_case_reaches_the_engine_as_pythons_prompt() {
    if qwen38_pack().is_none() {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    }
    let all = route_cases("responses");
    for gap in RESPONSES_HANDLER_REFUSALS {
        assert!(
            all.iter().any(|case| case_name(case) == gap),
            "the corpus carries the rendered responses case {gap}"
        );
    }
    for gap in RESPONSES_DOCUMENT_GAPS {
        assert!(
            all.iter().any(|case| case_name(case) == gap),
            "the corpus carries the rendered responses case {gap}"
        );
    }
    // Every RESPONSES_HANDLER_REFUSALS is a case Python's handler answers 400 before the engine,
    // and the list is the count found in the corpus and the handler answers.
    assert_eq!(
        RESPONSES_HANDLER_REFUSALS.len(),
        10,
        "the handler refusals found in the two files number 10"
    );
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
    for gap in RESPONSES_HANDLER_REFUSALS {
        let answer = by_name
            .get(gap)
            .unwrap_or_else(|| panic!("{gap}: handler_answers carries a responses answer for it"));
        assert_eq!(
            answer.get("status").and_then(Value::as_u64).unwrap_or(0),
            400,
            "{gap}: RESPONSES_HANDLER_REFUSALS lists a case the handler answers 400"
        );
    }
    let skips: Vec<&str> = RESPONSES_HANDLER_REFUSALS
        .iter()
        .chain(RESPONSES_DOCUMENT_GAPS.iter())
        .copied()
        .collect();
    let want = all.len() - skips.len();
    assert!(want > 50, "the corpus carries its rendered responses cases, got {want}");
    let failures = drive_route("responses", "/v1/responses", "responses_corpus_all", &skips, want);
    assert!(
        failures.is_empty(),
        "every responses case reaches the engine as Python's PROMPT, but:\n{}",
        failures.join("\n")
    );
}

/// (e) The route that IS otherwise open, after LD-R slice a: the port's `OpenAI` translation now
/// carries a non-empty `reasoning_content` of ANY role down to the render (`serve/frontend.py`
/// 690-695) - the prior-reasoning refusal this test pinned before the rebase is gone - so
/// `openai-reasoning_preserve_absent`, the assistant turn's prior reasoning Python's render reads,
/// goes out BYTE FOR BYTE as the body of `POST /v1/chat/completions` and reaches the engine as
/// PYTHON'S OWN PROMPT: a 2xx, and the recording's one PROMPT is the corpus's own head and `text`
/// body. (a) drives the family's `reasoning_preserve_true` and `reasoning_preserve_false` - for
/// the latter the Jinja arm passes `preserve_thinking: false` to the template, which then renders
/// an assistant turn before the last query WITHOUT its think block - and both reach the engine as
/// Python's PROMPT like this witness.
#[test]
fn a_reasoning_preserve_chat_reaches_the_engine_as_pythons_prompt() {
    if qwen38_pack().is_none() {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    }
    let mut rig = Rig::new("gate_openai_reasoning", pack_qwen38);
    let case = route_cases("openai")
        .into_iter()
        .find(|case| case_name(case) == "openai-reasoning_preserve_absent")
        .expect("the corpus carries the rendered openai-reasoning_preserve_absent");
    let name = case_name(&case);
    let reply = rig.chat(&case_wire(&case));
    assert!(
        (200..300).contains(&reply.status),
        "{name}: the case answers 2xx, body {}",
        String::from_utf8_lossy(&reply.body)
    );
    let prompts = prompt_bodies(&rig.recording());
    assert_eq!(prompts.len(), 1, "{name}: exactly one PROMPT reached the engine");
    let (head, body) = &prompts[0];
    let nbytes = case
        .get("nbytes")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{name}: the case carries its nbytes"));
    let words = case
        .get("header_words")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{name}: the case carries its header_words"));
    let want_head = format!("PROMPT {nbytes}{words}");
    assert_eq!(head, &want_head, "{name}: the PROMPT's header line is Python's own");
    let want_body = case
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{name}: the case carries its text"));
    assert_eq!(
        body.as_slice(),
        want_body.as_bytes(),
        "{name}: the PROMPT's body bytes are Python's own"
    );
    rig.ended();
}
