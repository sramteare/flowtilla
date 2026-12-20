#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code)]
//! The DeepSeek-V4.1 end-to-end witness (lane E): the REAL `flowtilla` binary
//! on a synthetic `deepseek41` pack over the fake engine - a chat request is
//! NOT refused, its GENT body is Python's render byte for byte (the
//! `lane-e/ds41-render-a` corpus), the fake's answer comes back through
//! `PK3b`'s `DeepseekParser` shaping, and `/props` answers the served DeepSeek
//! render's caps under `chat_template_caps`.
//!
//! The rig is `basalt_qwen_chat_binary.rs`'s: a scratch pack, a wrapper
//! engine script around the raw-byte tee (`crates/flowtilla-engine/tests/
//! basalt_la4/tee_engine.py`, which records every stdin byte and runs
//! `conformance/fake-engine/fake_batch.py`), and hand-written HTTP.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use flowtilla_engine::basalt::pack;

#[path = "support/proc_guard.rs"]
mod proc_guard;

use proc_guard::{become_subreaper, end_tree, REAP_WAIT};
use serde_json::{json, Value};

const TEST_BUDGET: Duration = Duration::from_secs(100);
const BOOT_WAIT: Duration = Duration::from_secs(45);
const READ_WAIT: Duration = Duration::from_secs(30);
const CTX: i64 = 4096;
const ALIAS: &str = "basalt";
const SLOTS: i64 = 2;
const HEADER_BYTES: usize = 65_536;

/// The render corpus of `lane-e/ds41-render-a`, read across the crates (the
/// tests run with the package root as the working directory).
const CORPUS: &str = "../flowtilla-engine/tests/data/basalt_deepseek41/render_corpus.json";

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_ds41_chat_binary")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    listener.local_addr().expect("the bound address").port()
}

/// The raw-byte tee of `crates/flowtilla-engine/tests/basalt_la4/tee_engine.py`, which records
/// every stdin byte it relays and starts `conformance/fake-engine/fake_batch.py` on the rest.
fn tee() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/basalt_la4/tee_engine.py")
}

fn meta_json(gguf_kv: Value) -> Vec<u8> {
    let mut meta = serde_json::Map::new();
    meta.insert("gguf_kv".to_string(), gguf_kv);
    serde_json::to_vec(&Value::Object(meta)).unwrap()
}

/// The synthetic pack writer of `basalt_qwen_chat_binary.rs` (the minimal pack
/// writer of `tests/basalt_c2_render_of.rs`; basalt @ 0db0a4faa,
/// `tools/model_file.py` 21-32, 277-321).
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

/// The synthetic DeepSeek-V4.1 pack: arch `deepseek41` (the `DeepSeek41`
/// dialect by arch, `PK3a`), the tiny qwen tokenizer files of the boot tests
/// under the `joyai-llm` pre (the pack `PK3b`'s synthetic boot writes), and no
/// template section - `DeepSeek41.template` ignores the pack's source
/// (serve/models/deepseek41.py 260-261).
fn ds41_pack(dir: &Path) -> PathBuf {
    let path = dir.join("model.ds41.basalt");
    let meta = meta_json(json!({ "general.architecture": "deepseek41" }));
    let tok = |name: &str| {
        fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/lc5b_tok")
                .join(name),
        )
        .unwrap_or_else(|why| panic!("the tokenizer file {name} reads: {why}"))
    };
    let merges = tok("merges.txt");
    // The EOS control token the tiny set lacks - the trap
    // `basalt_s_binary.rs`'s `write_deepseek_pack` documents: without the
    // DeepSeek EOS (`<｜end▁of▁sentence｜>`, MF2's `STOP_TEXTS`) as a type-3
    // control at id 262, the dialect's stop text encodes byte-wise through the
    // byte alphabet - ids 60, 100, 101, 110, 111... - and those single bytes
    // stop any reply carrying an `o`, an `e` or a `d`: the fake's `ok, done.`
    // dies at its first token and the parser never sees it. The real pack
    // carries the encoder's EOS as this one control token.
    let mut vocab: Value = serde_json::from_slice(&tok("vocab.json")).expect("the vocab is JSON");
    vocab.as_object_mut().expect("the vocab is an object").insert(
        flowtilla_families::deepseek41::dialect::STOP_TEXTS[0].to_string(),
        json!(262),
    );
    let vocab = serde_json::to_vec(&vocab).expect("the extended vocab is JSON");
    let mut types: Vec<i64> = serde_json::from_slice(&tok("token_type.json")).expect("the token types are JSON");
    assert_eq!(types.len(), 262, "the tiny vocab ends where the EOS control starts");
    types.push(3);
    let token_type = serde_json::to_vec(&types).expect("the extended token types are JSON");
    let tokenizer_json = serde_json::to_vec(&json!({ "pre": "joyai-llm" })).unwrap();
    // A Jinja section that would render nonsense if the render read it: the
    // DeepSeek render ignores the pack's template (serve/models/deepseek41.py
    // 260-261), and the GENT text assertion below proves it.
    let template = b"{% for m in messages %}PACK_TEMPLATE_IGNORED:{{ m.role }}{% endfor %}".to_vec();
    let secs: Vec<(&str, &[u8])> = vec![
        ("meta", &meta),
        ("tokenizer/vocab.json", &vocab),
        ("tokenizer/merges.txt", &merges),
        ("tokenizer/token_type.json", &token_type),
        ("tokenizer/tokenizer.json", &tokenizer_json),
        ("tokenizer/chat_template.jinja", &template),
    ];
    write_pack(&path, &secs);
    path
}

/// The engine binary of one test: the wrapper script of
/// `basalt_qwen_chat_binary.rs` - the tee around the fake, recording stdin.
fn engine_bin(dir: &Path) -> String {
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let argv_log = dir.join("engine.argv");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" \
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

fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` as `basalt_qwen_chat_binary.rs` does.
    fn start(dir: &Path, model: &Path) -> Self {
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

fn no_answer() -> Reply {
    Reply {
        status: 0,
        content_type: String::new(),
        chunked: false,
        body: Vec::new(),
    }
}

struct Reply {
    status: u16,
    content_type: String,
    chunked: bool,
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

fn payload_of(answer: &[u8]) -> Vec<u8> {
    match answer.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => answer[n + 4..].to_vec(),
        None => Vec::new(),
    }
}

fn wire(method: &str, path: &str, body: &[u8]) -> Vec<u8> {
    let length = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: ds41-chat-binary\r\nAccept: */*\r\n\
         {length}Connection: close\r\n\r\n"
    );
    let mut req = head.into_bytes();
    req.extend_from_slice(body);
    req
}

fn exchange(port: u16, req: &[u8], deadline: Instant) -> Reply {
    let left = || {
        let bound = deadline.saturating_duration_since(Instant::now()).min(READ_WAIT);
        (bound >= Duration::from_millis(1)).then_some(bound)
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Some(bound) = left() else { return no_answer() };
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        return no_answer();
    };
    let Some(bound) = left() else { return no_answer() };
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

fn recording(dir: &Path) -> Vec<u8> {
    fs::read(dir.join("stdin.bin")).expect("the tee recorded the engine's stdin")
}

/// The first PROMPT of the recording: its header line and the `nbytes` body
/// bytes that follow it (Python hands the engine `PROMPT <nbytes><words>` and
/// then the text, serve/engine/process.py 1889-1891).
fn first_prompt(bytes: &[u8]) -> Option<(String, Vec<u8>)> {
    let at = bytes.windows(b"PROMPT ".len()).position(|w| w == b"PROMPT ")?;
    let break_at = at + bytes[at..].iter().position(|b| *b == b'\n')?;
    let head = String::from_utf8_lossy(&bytes[at..break_at]).into_owned();
    let nbytes: usize = head.split_whitespace().nth(1)?.parse().ok()?;
    let start = break_at + 1;
    Some((head, bytes[start..start + nbytes].to_vec()))
}

/// The done-when, end to end: the synthetic `DeepSeek41` pack boots, `/props`
/// answers the served DeepSeek render's caps (Python's `caps`,
/// deepseek41.py 241-242), and the corpus's first simple `openai` case - its
/// wire with the rig's alias as the model - is NOT refused: its GENT body is
/// Python's render byte for byte, a GEN run went to the engine, and the fake's
/// answer (`ok, done.`, `fake_batch.py`'s reply) comes back through `PK3b`'s
/// `DeepseekParser` shaping. The route is the `OpenAI` one: the gate (C)
/// (`GenRequest::render_ok`, lane D's LD-R) - the Anthropic route renders now
/// (slice b) and the Responses route too (slice c1), so the only `OpenAI` message
/// list still refused is one carrying a document part.
#[allow(clippy::too_many_lines)]
#[test]
fn a_deepseek41_chat_reaches_the_engine_as_pythons_prompt_and_props_answers_the_caps() {
    let dir = scratch("ds41_chat");
    let model = ds41_pack(&dir);
    let mut boot = Boot::start(&dir, &model);
    wait_health(&mut boot, BOOT_WAIT);
    let deadline = Instant::now() + TEST_BUDGET;

    // /props: the caps of the served DeepSeek render.
    let props = exchange(boot.port, &wire("GET", "/props", &[]), deadline);
    let props_body = String::from_utf8_lossy(&props.body).into_owned();
    assert_eq!(props.status, 200, "GET /props answered {}: {props_body}", props.status);
    let props: Value = serde_json::from_str(&props_body).expect("/props answers JSON");
    assert_eq!(
        props["chat_template_caps"],
        json!({
            "supports_tool_calls": true,
            "supports_parallel_tool_calls": true,
            "supports_reasoning_effort": true,
            "supports_system_role": true,
            "supports_preserve_reasoning": true
        }),
        "/props chat_template_caps is Python's DeepSeek caps (deepseek41.py 241-242): {props_body}"
    );

    // The corpus case's wire, the rig's alias as the model.
    let corpus: Value = serde_json::from_str(
        &fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(CORPUS))
            .unwrap_or_else(|e| panic!("read the corpus: {e}")),
    )
    .expect("the corpus parses");
    let case = corpus
        .get("cases")
        .and_then(Value::as_array)
        .expect("the corpus carries cases")
        .iter()
        .filter(|case| case["route"].as_str() == Some("openai") && case.get("refused").is_none())
        .find(|case| {
            let Some(msgs) = case["request"]["messages"].as_array() else {
                return false;
            };
            msgs.len() == 1
                && msgs[0]["role"].as_str() == Some("user")
                && msgs[0]["content"].as_str().is_some()
                && case["request"].get("tools").is_none()
                && case["request"].get("tool_choice").is_none()
                && case["request"].get("reasoning_effort").is_none()
                && case["request"].get("chat_template_kwargs").is_none()
                && case["request"].get("enable_thinking").is_none()
                && case["request"].get("thinking").is_none()
                && case["request"].get("thinking_budget_tokens").is_none()
                && case["request"].get("reasoning_budget_tokens").is_none()
        })
        .expect("the corpus carries a simple openai case");
    let mut body: Value =
        serde_json::from_str(case["request_wire"].as_str().expect("the case carries a wire")).expect("the wire parses");
    body.as_object_mut()
        .expect("the wire is an object")
        .insert("model".to_string(), json!(ALIAS));

    let reply = exchange(
        boot.port,
        &wire(
            "POST",
            "/v1/chat/completions",
            &serde_json::to_vec(&body).expect("the body serializes"),
        ),
        deadline,
    );
    assert_eq!(
        reply.status,
        200,
        "the DeepSeek chat request is not refused (the body: {})",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(
        reply.content_type,
        "application/json",
        "the answer is the collected JSON: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        !reply.chunked,
        "the answer is collected, not a stream: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let answer: Value = serde_json::from_slice(&reply.body).expect("the answer is the collected chat.completion");
    let message = &answer["choices"][0]["message"];
    // The parser's ACTUAL output, pinned: the fake's reply is `ok, done.` +
    // the id-257 control (`fake_batch.py` 79-83), which this pack's vocab
    // reads as `<|endoftext|>`; with the EOS control in the pack the shaper
    // consumes no stop before the reply's end, so `DeepseekParser` (PK3b's
    // kit, thinking on: the Reasoning state) sees the whole reply and the
    // route answers it as the thinking text. The presence check this replaces
    // passed on a shaped "\n" while the stop-id collision kept the parser
    // from ever seeing the reply.
    assert_eq!(
        message["reasoning_content"].as_str(),
        Some("ok, done.<|endoftext|>"),
        "the parser's actual output: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        message["content"].is_null(),
        "a thinking request's answer stays in the reasoning: {}",
        String::from_utf8_lossy(&reply.body)
    );
    // finish_reason: the fake ends every generation with id 257, which is NOT
    // DeepSeek's EOS stop (262), so the shaper consumes no stop id and the
    // route answers "length" though max_new was nowhere near reached - a
    // fixture artifact the real pack's model (which emits EOS) never has.
    assert_eq!(
        answer["choices"][0]["finish_reason"].as_str(),
        Some("length"),
        "the fixture's finish_reason: {}",
        String::from_utf8_lossy(&reply.body)
    );

    // The GENT the engine got: Python's render, byte for byte.
    let bytes = recording(&dir);
    let (head, prompt) = first_prompt(&bytes).expect("the recording holds the PROMPT");
    let want_head = format!(
        "PROMPT {}{}",
        case["nbytes"].as_u64().expect("the case carries nbytes"),
        case["header_words"].as_str().expect("the case carries header_words")
    );
    assert_eq!(head, want_head, "the PROMPT header of the DeepSeek chat");
    // The engine gets `text = body + tail` (serve/engine/process.py
    // 1889-1891): assert the whole text - the body alone would pass a
    // tail-carrying case by happenstance.
    assert_eq!(
        prompt,
        case["text"].as_str().expect("the case carries text").as_bytes(),
        "the GENT text (body + tail) is Python's render, byte for byte"
    );
    assert!(
        String::from_utf8_lossy(&bytes)
            .lines()
            .any(|line| line.starts_with("GEN")),
        "a GEN run went to the engine: {}",
        String::from_utf8_lossy(&bytes)
    );
}
