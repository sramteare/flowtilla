//! S-r2: a `/v1/completions` request through the REAL `flowtilla` binary - its HTTP route, the
//! Basalt backend, the stdin wire - to the conformance fake engine, and back.
//!
//! The binary is booted the way `tests/tool_gate.rs` boots it (`Boot::start`: a free loopback
//! port, `XDG_CACHE_HOME` and `RUST_LOG` set, both streams into the scratch dir, the test process
//! a child subreaper so its `Drop` ends exactly this test's tree). The one thing the boot tests
//! never did is a BASALT model: `--config` carries one entry with no `"backend"` (which is
//! `BackendKind::Basalt`, `crates/flowtilla-config/src/profile.rs` 66-72), and the binary needs
//! `--engine-bin BIN` on its command line, because the config file refuses `server.engine-bin`
//! (`crates/flowtilla-server/src/main.rs` 1039-1043). BIN is a scratch-dir shell script that runs
//! `crates/flowtilla-engine/tests/basalt_la4/tee_engine.py --record <scratch>/stdin.bin
//! --hold-gen <scratch>/hold`, the RAW-BYTE tee, around `conformance/fake-engine/fake_batch.py`;
//! the line-based `tests/data/basalt/tee_engine.py` deadlocks here, a text prompt's PROMPT body
//! carries no trailing newline (`serve/engine/process.py` 1877-1878) and that tee relays stdin
//! line by line.
//!
//! The script appends `--max-running 2 --ready <CTX>` behind the binary's own words, so the fake
//! advertises `text_prompt=1 batch_slots=2` (`fake_batch.py:77-80`: `fit` defaults to the slot
//! count, and `text_prompt=1` needs `fit >= 2`) and answers `READY <CTX>`. `--hold-gen
//! <scratch>/hold` rides along for the tee alone - the tee strips the word, and the file exists only
//! in test (e), where it holds the generate line back until the `/slots` read is done. The script
//! also writes the argv it was handed to `<scratch>/engine.argv`, which is how the run reports which
//! config word reaches the engine: `--max-running` cannot come from the file at all (`MODEL_OPTIONS`,
//! `crates/flowtilla-config/src/schema.rs` 25-51, puts it in a model's ROUTER flags, and
//! `LaunchSpec::flags` never reach a Basalt engine's argv - `crates/flowtilla-engine/src/basalt/
//! argv.rs` 202-231 builds `[engine_bin, "--serve"] + engine_words`), while `"ready"` is neither a
//! server nor a model option and so becomes the engine word `--ready`.
//!
//! The fake counts a text prompt as its UTF-8 byte length (`fake_batch.py` 36-47) and answers
//! `READY <ctx>`; CTX below is that context and `n` a prompt's byte length, and EVERY expected
//! number in this file is computed from those two, never copied from a run.
//!
//! The rules of the run are the boot tests': no `/tmp` and no `/dev/null` (every file lives under
//! `logs/tmp/basalt_s_binary`), free ports from binding `127.0.0.1:0`, every wait bounded, a
//! signal only ever to this test's own process tree, and no HTTP client crate (`reqwest` is
//! banned here): the requests are hand-written HTTP/1.1 on a `TcpStream`, as `tool_gate.rs` does.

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

use flowtilla_engine::basalt::pack::sha256;
use flowtilla_engine::basalt::session::text_prompt::{overflow_error_text, room_error_text};
use flowtilla_engine::shaping::CTX_SLACK;
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::{json, Value};

/// The whole test's budget, from the boot to the end of its teardown: one deadline under
/// nextest's 120 s termination (`.config/nextest.toml`: 4 periods of 30 s), so the `Boot`'s drop
/// always runs.
const TEST_BUDGET: Duration = Duration::from_secs(100);
/// The bound of the start-up wait: the eager load launches the fake and waits for its `READY`.
const BOOT_WAIT: Duration = Duration::from_secs(45);
/// The bound of waiting for the model to SERVE after `/health` first answers 200.
/// `/health` answers 200 the moment the model is registered (`starting_health`
/// 503s only while registration runs), with `loaded`/`loading` riding in the
/// body - so a first launch that has failed with its retry still in flight is
/// past `/health` but not yet serving. The completion is polled inside this
/// bound until the retried engine answers.
const SERVE_WAIT: Duration = Duration::from_secs(30);
/// The bound of the server's exit after our own SIGTERM, part of the teardown's reserve.
const STOP_WAIT: Duration = Duration::from_secs(20);
/// The grace the stopped binary's engine tree may take to leave this test's tree.
const TREE_GRACE: Duration = Duration::from_secs(10);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(30);
/// The context the fake advertises (`--ready`): every expected cap is computed from it.
const CTX: i64 = 4096;
/// The model's alias, the id `/v1/models` lists and a request names.
const ALIAS: &str = "fake";
/// The fake's slots: the script's `--max-running`, so it advertises `text_prompt=1`.
const SLOTS: i64 = 2;

/// Request (a)'s prompt: 3000 ASCII bytes, so the fake's prompt read (`fake_batch.py` 198-201,
/// one 32-token chunk per `STEP / 2` = 10 ms) keeps the run alive about a second. Test (e) uses the
/// same prompt but leans on no pace at all: the tee's `--hold-gen` holds its generate line back
/// until the read is done. `n` is its UTF-8 byte length.
fn prompt_a() -> String {
    "flowtilla ".repeat(300)
}

/// (d)'s prompt: one byte past what the context leaves, so `ctx - CTX_SLACK - n` is below 1 and
/// the settle refuses with `room_error` instead of clipping.
fn prompt_d() -> String {
    let no_room = usize::try_from(CTX - CTX_SLACK + 1).unwrap_or(0);
    "x".repeat(no_room.max(1))
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`, no `/dev/null`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_s_binary")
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
/// pack `tests/data/lc5b_tok/` (the pattern `lc5b_basalt_kit.rs` uses). PK2
/// reads the tokenizer off the pack, so the test's model file is a REAL
/// minimal pack built from these files (`main.rs` 1628-1655: the pack opens
/// at boot, `--tokenizer` is no longer read for a Basalt model).
fn tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok")
}

/// The engine binary of one test: a scratch-dir script that logs the argv the binary handed it,
/// then runs the tee around the fake with the two words the file cannot carry and a
/// `--hold-gen <dir>/hold` gate the tee strips for itself: while that file EXISTS the tee holds a
/// generate line back from the child and from the recording (test (e); no other test creates it,
/// so for them the flag is inert and the bytes travel as before).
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

/// [`engine_bin`]'s script with the fake's own words parameterized: the slot count the fake
/// advertises (`--max-running`) and the tokens one batch window carries (`--multi`). The P2d test
/// needs THREE slots - the engine's slot choice gives a prompt the slot a finished request left
/// holding a conversation only when no slot holds nothing (`board.rs` 253-278's `best`: the
/// longest held prefix, the best shared head, then the slot that holds NOTHING, oldest use
/// first) - so the request that replaces the ended one lands on the empty third slot rather than
/// the freed first, and the router's own sticky slot (the lowest free index, `schedule.rs`
/// 1249-1281) disagrees with the engine's row; and ONE token per window, so the two long
/// requests stream for about a second each (`fake_batch.py` 20, 113). Every other test keeps
/// [`engine_bin`]'s two slots and the fake's default window.
fn engine_bin_over(dir: &Path, slots: i64, multi: i64) -> String {
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let argv_log = dir.join("engine.argv");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" \
         --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx} --multi {multi}\n",
        argv = argv_log.display(),
        tee = tee().display(),
        rec = rec.display(),
        hold = hold.display(),
        slots = slots,
        ctx = CTX,
        multi = multi,
    );
    fs::write(&bin, script).expect("the wrapper script writes into the scratch dir");
    fs::set_permissions(&bin, fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

/// [`engine_bin`]'s wrapper that FAILS ONCE - B6's server-level witness. The
/// FIRST launch creates a marker in the scratch dir and exits before it prints
/// anything: output closed with no `READY`, the `HandshakeFail::Died` shape the
/// start-up race saw. Every LATER launch finds the marker and runs the tee around
/// the fake exactly as [`engine_bin`] does, so the retry reaches READY. The eager
/// load's first launch dies, the router retries under a fresh generation, and -
/// with the failed start having settled the child's end - the retry claims the
/// backend instead of being refused "already starting".
fn failonce_engine_bin(dir: &Path) -> String {
    let marker = dir.join("launched");
    let rec = dir.join("stdin.bin");
    let hold = dir.join("hold");
    let argv_log = dir.join("engine.argv");
    let bin = dir.join("run_engine.sh");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nif [ ! -f \"{marker}\" ]; then\n  touch \"{marker}\"\n  exit 1\nfi\n\
         printf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" \
         --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx}\n",
        marker = marker.display(),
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

/// The v2 `--config` of one test: one Basalt model (an entry with no `"backend"` is Basalt) over
/// the real minimal pack `write_model_pack` writes to `packs/fake.basalt` (relative to the boot's
/// working dir; the fake ENGINE never reads it, the binary's start-up does), and `"ready"` the
/// context - neither a server nor a model option, so it becomes the engine word `--ready`.
/// `--tokenizer` is gone: PK2 reads the tokenizer off the pack (`main.rs` 1650: it is no longer
/// read for a Basalt model).
fn write_config(dir: &Path) -> PathBuf {
    write_model_pack(dir);
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "models": [{
            "model": "packs/fake.basalt",
            "alias": ALIAS,
            "ready": CTX,
        }],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The v2 `--config` of the never-loaded test: the same ONE Basalt model over the real minimal
/// pack `write_model_pack` writes, configured `--max-context 8192` and with no `"ready"` word,
/// under `"server": {"lazy": true}` - the word that keeps the eager first load (`main.rs` 360-369)
/// from running. The model is registered and shown like any other (`/health` answers 200 on it),
/// and no engine is ever spawned for it. `--tokenizer` is gone: PK2 reads the tokenizer off the
/// pack (`main.rs` 1650).
fn write_lazy_config(dir: &Path) -> PathBuf {
    write_model_pack(dir);
    let config = json!({
        "version": 2,
        "server": {"lazy": true},
        "engine": {},
        "models": [{
            "model": "packs/fake.basalt",
            "alias": ALIAS,
            "max-context": 8192,
        }],
    });
    let path = dir.join("config-lazy.json");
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
    /// script, with `HOME` (the pack's cache dir lands under it, never under the real `$HOME`),
    /// `XDG_CACHE_HOME` and `RUST_LOG` set and both streams redirected into files in the scratch
    /// dir.
    fn start(dir: &Path) -> Self {
        Self::start_on(dir, boot_port::fresh_ports())
    }

    /// [`Boot::start`] over the candidate ports of `ports`: the port race of 2026-12-11 (the flake
    /// this retry exists for) - a free port is taken by binding `127.0.0.1:0`, reading the port
    /// and DROPPING the listener, and only then the child is spawned on it, so another test's
    /// process can take the port in between and the binary refuses with
    /// `port <N> is in use (--port <N>)`; [`boot_port::spawn_on_fresh_port`] retries a candidate
    /// whose child exits saying its port is taken. `boot_port_race.rs` pins the helper itself.
    fn start_on(dir: &Path, ports: impl Iterator<Item = u16>) -> Self {
        Self::over_on(dir, &write_config(dir), ports)
    }

    /// The same spawn over a config the caller wrote itself: the subreaper, the engine script, the
    /// port, the logs and the `Drop` are [`Boot::start`]'s, and only the `--config` differs. A test
    /// needs it for the one word that keeps the eager first load (`main.rs` 360-369) from running,
    /// so a model stays configured and unloaded: `"server": {"lazy": true}`.
    fn over(dir: &Path, config: &Path) -> Self {
        Self::over_on(dir, config, boot_port::fresh_ports())
    }

    /// [`Boot::over`] over the candidate ports of `ports`: [`Boot::start_on`]'s retry, over the caller's config.
    fn over_on(dir: &Path, config: &Path, ports: impl Iterator<Item = u16>) -> Self {
        Self::over_engine_on(dir, config, &engine_bin(dir), ports)
    }

    /// [`Boot::over`]'s spawn over an engine binary the caller built itself ([`engine_bin_over`]):
    /// the subreaper, the port, the logs and the `Drop` are the same, and only the engine's words
    /// differ.
    fn over_engine(dir: &Path, config: &Path, engine: &str) -> Self {
        Self::over_engine_on(dir, config, engine, boot_port::fresh_ports())
    }

    /// [`Boot::over_engine`] over the candidate ports of `ports`: [`Boot::start_on`]'s retry.
    fn over_engine_on(dir: &Path, config: &Path, engine: &str, ports: impl Iterator<Item = u16>) -> Self {
        // Before the spawn: every process the server starts, and every orphan of one, stays in
        // this test's own tree for `Drop`'s `end_tree`.
        become_subreaper();
        let bin = engine.to_string();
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
                    .arg(config)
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
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: s-r2-basalt-binary\r\nAccept: */*\r\n\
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

/// One request on a raw socket the test KEEPS: the same bytes [`wire`] builds, written to a
/// fresh connect and left open - no answer is read, and the test ends the request itself by
/// closing the socket (`shutdown(Both)` then drop): the client disconnect that cancels the turn
/// (`session_run_watch.rs`'s `cancel.set()` then `close()`). Bounded like [`exchange`]: a refused
/// connect or a deadline already passed is a panic with the rig's own words, never a hang.
fn raw_request(port: u16, req: &[u8], deadline: Instant) -> TcpStream {
    let left = || {
        let bound = deadline.saturating_duration_since(Instant::now()).min(READ_WAIT);
        (bound >= Duration::from_millis(1)).then_some(bound)
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Some(bound) = left() else {
        panic!("the rig's deadline passed before the raw request connected");
    };
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        panic!("the raw request connects to {addr}: the port says no");
    };
    let Some(bound) = left() else {
        panic!("the rig's deadline passed before the raw request wrote");
    };
    socket
        .set_write_timeout(Some(bound))
        .expect("the raw socket sets its write bound");
    socket.write_all(req).expect("the raw request writes");
    socket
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

/// Every `PROMPT <n>` head of the recording with the `n` body bytes that follow it, in order.
fn prompt_bodies(bytes: &[u8]) -> Vec<(usize, Vec<u8>)> {
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(at) = bytes[i..].windows(b"PROMPT ".len()).position(|w| w == b"PROMPT ") {
        let at = i + at;
        let mut j = at + b"PROMPT ".len();
        let mut digits = String::new();
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            digits.push(char::from(bytes[j]));
            j += 1;
        }
        if digits.is_empty() || j >= bytes.len() || bytes[j] != b'\n' {
            i = at + 1;
            continue;
        }
        let Ok(n) = digits.parse::<usize>() else {
            i = at + 1;
            continue;
        };
        let end = (j + 1 + n).min(bytes.len());
        out.push((n, bytes[j + 1..end].to_vec()));
        i = end;
    }
    out
}

/// The recording with every `PROMPT <n>` head and its `n` body bytes taken out, split into lines:
/// what is left holds the engine's command lines. A PROMPT body carries no trailing newline (the
/// wire's byte trap, `serve/engine/process.py` 1877-1878), so the body merges with the next
/// command written after it - the recording of a held prompt reads
/// `STATS\nPROMPT 2\nabPMATCH 1\nGEN 54 #1\n` - and the heads cannot be read off line starts.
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

/// The run lines of a recording (the `GEN`/`GENI`/`BGEN`/`BGENI`/`SGEN`/`SGENI` heads), in order:
/// the heads `fake_batch.py` 160 answers, a held prompt's run being `GEN <cap> #<handle>` on a
/// one-request engine and `BGEN <slot> <cap> ...` beside others.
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

/// The cap of one run line: the word after the head, or after the slot for the slot heads
/// (`GEN <cap>...`, `SGEN <slot> <cap>...`, `BGEN <slot> <cap>...`; wire.rs 747-819).
fn cap_of(line: &str) -> i64 {
    let mut words = line.split_whitespace();
    let head = words.next().unwrap_or("");
    if matches!(head, "SGEN" | "SGENI" | "BGEN" | "BGENI") {
        words.next();
    }
    words
        .next()
        .and_then(|word| word.parse().ok())
        .unwrap_or_else(|| panic!("the run line carries a cap: {line:?}"))
}

/// `GET /slots`'s rows, or an empty list.
fn slot_rows(boot: &Boot, deadline: Instant) -> Vec<Value> {
    let reply = exchange(boot.port, &wire("GET", "/slots", &[]), deadline);
    serde_json::from_slice::<Value>(&reply.body)
        .ok()
        .and_then(|body| body.as_array().cloned())
        .unwrap_or_default()
}

/// Poll `GET /slots` until one read shows a running row carrying `want` - its
/// `prompt_tokens` is the engine's count of a prompt of that many bytes and it
/// `is_processing` - and answer the row's id. Bounded by `deadline`: a read that
/// never shows the row is a failure with the binary's log tails, never a hang.
fn running_row_id(boot: &Boot, deadline: Instant, want: u64) -> u64 {
    loop {
        for row in slot_rows(boot, deadline) {
            if row["is_processing"] == Value::Bool(true) && row["prompt_tokens"].as_u64() == Some(want) {
                return row["id"].as_u64().unwrap_or(u64::MAX);
            }
        }
        assert!(
            Instant::now() < deadline,
            "/slots never showed a running row carrying the engine's count {want}: {}",
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Poll `GET /slots` until ONE read shows both a running row carrying `want` and a running row
/// carrying `other` - a row carries a prompt when its `prompt_tokens` is the engine's count of a
/// prompt of that many bytes and it `is_processing` - and answer that read's rows with the two
/// rows' ids. Bounded by `deadline`: a read that never shows both is a failure with the binary's
/// log tails, never a hang. A NON-EMPTY read that no longer shows `want` running is a failure at
/// once, not at the deadline: `want` has ended without `other` ever standing beside it, no later
/// read can show both, and the setup is lost. An EMPTY read is a failed exchange or a body that is
/// not an array, not a verdict, and is read again; a timed-out engine-table read is placed by the
/// no-owner branch and is NON-empty, with `want` seated, busy and carrying its turn.
fn rows_of_two_runners(boot: &Boot, deadline: Instant, want: u64, other: u64) -> (Vec<Value>, u64, u64) {
    loop {
        let rows = slot_rows(boot, deadline);
        let carrier = |n: u64| {
            rows.iter()
                .find(|row| row["is_processing"] == Value::Bool(true) && row["prompt_tokens"].as_u64() == Some(n))
                .and_then(|row| row["id"].as_u64())
        };
        if let (Some(want_id), Some(other_id)) = (carrier(want), carrier(other)) {
            return (rows, want_id, other_id);
        }
        assert!(
            rows.is_empty() || carrier(want).is_some(),
            "setup lost: R1 ended before R2 was seen alongside it (the row carrying {want} is gone): {rows:?}"
        );
        assert!(
            Instant::now() < deadline,
            "/slots never showed two running rows carrying the engine's counts {want} and {other}: {}",
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The slots of a recording's `BGEN <slot> ...` lines, in order: the engine's own words for the
/// slots it placed its requests in (`wire.rs` 795-811), the ground truth the `/slots` rows are
/// measured against - the rows answer what the engine's stdin was told, not the other way round.
fn bgen_slots(bytes: &[u8]) -> Vec<u64> {
    runs(bytes)
        .into_iter()
        .filter(|line| line.starts_with("BGEN "))
        .filter_map(|line| line.split_whitespace().nth(1).and_then(|word| word.parse().ok()))
        .collect()
}

/// One request thread's answer status, waited for until `deadline`: the thread ended before it
/// answered is a failure, and the deadline passing is said with the binary's log tails.
fn answered(rx: &std::sync::mpsc::Receiver<u16>, deadline: Instant, boot: &Boot) -> u16 {
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(status) => return status,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("the request's thread ended before it answered")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => assert!(
                Instant::now() < deadline,
                "the request never answered: {}",
                boot.tails()
            ),
        }
    }
}

/// One booted binary and its scratch dir, the fixture every test below starts from.
struct Rig {
    dir: PathBuf,
    boot: Boot,
    deadline: Instant,
}

impl Rig {
    fn new(name: &str) -> Self {
        let dir = scratch(name);
        let mut boot = Boot::start(&dir);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            dir,
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    /// [`Rig::new`]'s fixture over the fake with a slot count and a window size of its own
    /// ([`engine_bin_over`]): the same scratch dir, boot and health wait, and only the engine's
    /// words differ.
    fn with_fake(name: &str, slots: i64, multi: i64) -> Self {
        let dir = scratch(name);
        let engine = engine_bin_over(&dir, slots, multi);
        let config = write_config(&dir);
        let mut boot = Boot::over_engine(&dir, &config, &engine);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            dir,
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    /// `POST /v1/completions` with this JSON body.
    fn completions(&self, body: &Value) -> Reply {
        let req = wire(
            "POST",
            "/v1/completions",
            serde_json::to_vec(body).expect("the body is JSON").as_slice(),
        );
        exchange(self.boot.port, &req, self.deadline)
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

/// (a) A prompt with no `max_tokens`: the request travels the route, the Basalt backend and the
/// stdin wire to the fake, and comes back 200 with a completion. The recording holds
/// `PROMPT <len(P)>` followed by exactly P, and the first generate line carries the cap the
/// settle left, `ctx - CTX_SLACK - n` (serve/handler.py 1414-1422, serve/prompt.py 100-111).
#[test]
fn a_prompt_with_no_max_tokens_reaches_the_engine_with_the_clamped_cap() {
    let mut rig = Rig::new("unset_cap");
    let prompt = prompt_a();
    let n = i64::try_from(prompt.len()).expect("the prompt's byte length fits");
    let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt.clone()}));
    assert_eq!(
        reply.status,
        200,
        "the completion answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let body: Value = serde_json::from_slice(&reply.body).expect("the completion is JSON");
    let text = body["choices"][0]["text"].as_str().unwrap_or_default().to_string();
    assert!(!text.is_empty(), "a completion comes back: {body}");
    let bytes = rig.recording();
    let held = prompt_bodies(&bytes);
    assert_eq!(held.len(), 1, "ONE held prompt went to the engine: {held:?}");
    assert_eq!(held[0].0, prompt.len(), "the PROMPT head names the body's byte length");
    assert_eq!(
        held[0].1,
        prompt.as_bytes(),
        "the body is exactly the prompt, nothing added"
    );
    let lines = runs(&bytes);
    assert_eq!(lines.len(), 1, "ONE run over the held prompt: {lines:?}");
    assert_eq!(
        cap_of(&lines[0]),
        CTX - CTX_SLACK - n,
        "the run's cap is ctx - 8 - n, the settle's clamp of the unset cap"
    );
    rig.ended();
}

/// (b) The same with a `max_tokens` above the room: Python's overflow refusal, as a 400 JSON
/// before any completion (serve/prompt.py 22-29 through serve/handler.py 863-867). The recording
/// holds the PROMPT for it and NO generate line.
#[test]
fn an_over_long_max_tokens_is_refused_with_pythons_overflow_body() {
    let mut rig = Rig::new("overflow");
    let prompt = prompt_a();
    let n = i64::try_from(prompt.len()).expect("the prompt's byte length fits");
    let over = CTX - CTX_SLACK - n + 1;
    let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt.clone(), "max_tokens": over}));
    assert_eq!(
        reply.status,
        400,
        "the refusal is the request's fault: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        reply.content_type.starts_with("application/json"),
        "the refusal is JSON, got {:?}",
        reply.content_type
    );
    let body: Value = serde_json::from_slice(&reply.body).expect("the refusal is JSON");
    let expected = json!({"error": {"type": "invalid_request_error", "message": overflow_error_text(n, over, CTX)}});
    assert_eq!(body, expected, "the body is Python's, key for key");
    let bytes = rig.recording();
    let held = prompt_bodies(&bytes);
    assert_eq!(
        held.len(),
        1,
        "the PROMPT went out before the count refused it: {held:?}"
    );
    assert_eq!(held[0].1, prompt.as_bytes(), "the body is exactly the prompt");
    assert!(
        runs(&bytes).is_empty(),
        "NO generate line for a refused prompt: {:?}",
        commands(&bytes)
    );
    rig.ended();
}

/// (c) The same with `"stream": true`, and HERE THE BINARY MATCHES PYTHON: the refusal goes out
/// INSIDE the stream, not as a 400 JSON.
///
/// Python opens the SSE stream before the count does. `_completions`
/// (`basalt @ 0db0a4faa, serve/handler.py` 1460-1461 area) calls `self._sse()` first and reads the
/// run after it, and calls no `primed`; the count's refusal is then a `ValueError` that reaches the
/// 400 handler (`serve/handler.py` 863-867), but `_json` in that same class sees the stream is
/// already open (`if self.sse_open: return self._stream_error(obj)`) and hands the object to
/// `_stream_error`, which - for a path that is neither `/v1/messages` nor `/v1/responses` - writes
/// one `data: {"error": ...}` frame and then `data: [DONE]`. The answer is therefore a **200** with
/// `Content-Type: text/event-stream`: a single frame carrying
/// `{"error": {"type": "invalid_request_error", "message": ...}}`, then `data: [DONE]`.
/// (`routes/util.rs` 421-423's override of the format's `primed` to `false` is that same fact.)
///
/// The refusal's own words and type are Python's too: the frame carries exactly
/// `overflow_error_text(n, M, ctx)`, the same body (b) answers, and the recording holds the
/// PROMPT for it with NO generate line, as in (b).
#[test]
fn a_streamed_over_long_max_tokens_answers_the_refusal_inside_the_stream() {
    let mut rig = Rig::new("overflow_stream");
    let prompt = prompt_a();
    let n = i64::try_from(prompt.len()).expect("the prompt's byte length fits");
    let over = CTX - CTX_SLACK - n + 1;
    let reply = rig.completions(&json!({
        "model": ALIAS, "prompt": prompt, "max_tokens": over, "stream": true,
    }));
    assert_eq!(
        reply.status,
        200,
        "Python opens the SSE stream before the count, so the refusal rides the stream: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        reply.content_type.starts_with("text/event-stream"),
        "the refusal rides the stream, got {:?}",
        reply.content_type
    );
    assert!(reply.chunked, "a streamed answer arrives chunked");
    let frames = sse_frames(&reply.body);
    assert_eq!(frames.len(), 1, "ONE error frame and the terminator: {:?}", reply.body);
    assert_eq!(
        frames[0],
        json!({"error": {"type": "invalid_request_error", "message": overflow_error_text(n, over, CTX)}}),
        "the frame carries Python's refusal, key for key"
    );
    assert!(
        String::from_utf8_lossy(&reply.body).contains("data: [DONE]"),
        "the stream ends on Python's terminator: {:?}",
        reply.body
    );
    let bytes = rig.recording();
    let held = prompt_bodies(&bytes);
    assert_eq!(
        held.len(),
        1,
        "the PROMPT went out before the count refused it: {held:?}"
    );
    assert!(
        runs(&bytes).is_empty(),
        "NO generate line for a refused prompt: {:?}",
        commands(&bytes)
    );
    rig.ended();
}

/// (d) A prompt so long that the context leaves no room at all, with no `max_tokens`: Python's
/// `room_error` refusal, as a 400 (serve/prompt.py 100-111, the clip's `room < 1` arm).
#[test]
fn a_prompt_with_no_room_is_refused_with_pythons_room_body() {
    let mut rig = Rig::new("no_room");
    let prompt = prompt_d();
    let n = i64::try_from(prompt.len()).expect("the prompt's byte length fits");
    assert!(
        CTX - CTX_SLACK - n < 1,
        "the prompt leaves no room: ctx - 8 - n = {}",
        CTX - CTX_SLACK - n
    );
    let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt}));
    assert_eq!(
        reply.status,
        400,
        "the refusal is the request's fault: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let body: Value = serde_json::from_slice(&reply.body).expect("the refusal is JSON");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": room_error_text(n, CTX)}}),
        "the body is Python's room_error, key for key"
    );
    rig.ended();
}

/// The JSON of the `data: {..}` frames of an SSE body, in order; the terminator is not a frame.
fn sse_frames(body: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(body)
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .collect()
}

/// (e) `/slots` while request (a) stands shows the request's SETTLED cap, `ctx - CTX_SLACK - n`.
/// Python's `slot_table` (`basalt @ 0db0a4faa, serve/service.py` 1095-1180, `st["max_tokens"]` 1855)
/// shows that figure: the one `PromptText.settle` leaves once the engine counted the prompt
/// (`serve/prompt.py` 100-111, called at `serve/engine/process.py` 1432, shown by
/// `serve/service.py` 1946-1965).
///
/// ENGINE-FACTS P2c closed the binary's half of it: `start_generation` reads the replica's LIVE
/// engine facts ONCE (`crates/flowtilla-server/src/routes/turn.rs`,
/// `shared.cfg.engine_facts.live(replica)`) and takes the context from them - `engine.max_context`,
/// then `known_ctx` (`basalt @ 0db0a4faa serve/service.py` 1492-1498) - so an unset cap is
/// `ctx - CTX_SLACK` (1499-1501) and the `Counted` clip fits it to the room the engine's count
/// leaves (1502). The fake answers `READY <CTX>` (`engine_bin`'s `--ready <CTX>`), so the figure
/// this row shows is `CTX - CTX_SLACK - n`: the engine's own context, not a configured one.
///
/// The CAP ON THE WIRE was right all along - test (a) reads `ctx - 8 - n` off the engine's stdin -
/// because the engine resolves it off its own `READY` context (`session_run_steps.rs` 518-545), not
/// off the router's facts; what the live facts add is the figure `/slots` reports. The row's
/// `prompt_tokens` IS the engine's count, which is how the read knows the count arrived and the
/// request still stands. This test is ENGINE-FACTS P2c's real-binary witness.
///
/// The read is GATED, not raced: the tee runs with `--hold-gen <scratch>/hold` ([`engine_bin`]) and
/// this test creates that file BEFORE it sends the request. The binary writes `PROMPT <n>` + body,
/// the fake answers the count and the server stores it in the row, and the next thing the binary
/// would write - the generate line - is held by the tee while the file exists, so the request stands
/// with its count in the row for as long as the hold lasts (the tee polls every 10 ms and gives up
/// after 30 s). The test therefore polls `/slots` for that row, bounded by the rig's deadline,
/// asserts it, sleeps 200 ms and checks the recording holds the PROMPT and NO generate line - the
/// hold is real - and only then removes the file and requires the request's 200.
///
/// The lane B/C ENGINE-FACTS work that reaches it: H2 wired the facts table, P1 published the
/// engine's READY facts, P2b reads them on `/slots`'s own rows and P2c reads them here, on the
/// turn's cap.
#[test]
fn slots_show_the_settled_cap_from_the_live_context() {
    let mut rig = Rig::new("slots_cap");
    let prompt = prompt_a();
    let n = prompt.len();
    let settled = CTX - CTX_SLACK - i64::try_from(n).expect("the prompt's byte length fits");
    let body = json!({"model": ALIAS, "prompt": prompt});
    let hold = rig.dir.join("hold");
    fs::write(&hold, b"").expect("the hold file is created before the request goes out");
    let (tx, rx) = std::sync::mpsc::channel();
    let port = rig.boot.port;
    let deadline = rig.deadline;
    let payload = serde_json::to_vec(&body).expect("the body is JSON");
    std::thread::spawn(move || {
        let reply = exchange(port, &wire("POST", "/v1/completions", &payload), deadline);
        let _ = tx.send(reply.status);
    });
    let want = u64::try_from(n).expect("the prompt's byte length fits");
    let mut seen: Option<Value> = None;
    while seen.is_none() {
        if let Ok(status) = rx.try_recv() {
            panic!("the request answered {status} before /slots ever showed the engine's count");
        }
        for row in slot_rows(&rig.boot, deadline) {
            if row["prompt_tokens"].as_u64() == Some(want) {
                seen = Some(row);
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "/slots never showed a row carrying the engine's count of the prompt: {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let row = seen.expect("a /slots row carried the engine's count of the prompt");
    assert_eq!(
        row["is_processing"],
        Value::Bool(true),
        "the request still stood while it was read: {row:?}"
    );
    assert_eq!(
        row["prompt_tokens"].as_i64(),
        Some(i64::try_from(n).expect("the prompt's byte length fits")),
        "the row carries the engine's count of the prompt: {row:?}"
    );
    // Python's `st["max_tokens"]` (`basalt @ 0db0a4faa serve/service.py` 1855) is the settled cap
    // `ctx - CTX_SLACK - n`, and the row shows it: the context is the engine's own READY figure.
    assert_eq!(
        row["max_tokens"],
        json!(settled),
        "the row shows the settled cap {settled} = ctx - CTX_SLACK - n, off the engine's live context: {row:?}"
    );
    // The hold is real: 200 ms into it the engine's stdin still holds the PROMPT and no generate
    // line, so the request above stands for the row's sake and not for the fake's pace.
    std::thread::sleep(Duration::from_millis(200));
    let bytes = rig.recording();
    let prompts = prompt_bodies(&bytes);
    assert_eq!(prompts.len(), 1, "ONE held prompt went to the engine: {prompts:?}");
    assert!(
        runs(&bytes).is_empty(),
        "the hold stands, so NO generate line reached the engine: {:?}",
        commands(&bytes)
    );
    fs::remove_file(&hold).expect("the hold file goes away and releases the generate line");
    let status = loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(status) => break status,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                panic!("the request's thread ended before it answered, hold released or not")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => assert!(
                Instant::now() < deadline,
                "the request never answered once the hold was released: {}",
                rig.boot.tails()
            ),
        }
    };
    assert_eq!(status, 200, "the request answers 200 once the hold is released");
    rig.ended();
}

/// The port race of 2026-12-11 (lane B/C's `logs/failed/efstack-p0.log` line 384: this file's
/// `slots_show_the_settled_cap_from_the_live_context` failed once with flowtilla exiting 2 and
/// `port 32923 is in use (--port 32923)`): `Boot::start` takes a candidate by binding
/// `127.0.0.1:0`, reading the port and DROPPING the listener, and only then spawns the binary on
/// it, so another test's process can take the port in between. This test holds a `TcpListener` on
/// a port for the whole test and hands [`Boot::start_on`] the taken port as its FIRST candidate,
/// so the first attempt is refused (`port <taken> is in use`) and the helper must hand back the
/// second candidate. `boot_port_race.rs` pins the helper itself
/// (`the_taken_first_port_is_retried_and_the_child_serves_on_the_second` and friends).
#[test]
fn a_boot_whose_first_candidate_port_is_taken_retries_on_the_next() {
    let taken_listener = TcpListener::bind("127.0.0.1:0").expect("a port to take");
    let taken = taken_listener.local_addr().expect("the bound address").port();
    let dir = scratch("port_retry");
    let mut boot = Boot::start_on(&dir, std::iter::once(taken).chain(boot_port::fresh_ports()));
    wait_health(&mut boot, BOOT_WAIT);
    assert_ne!(
        boot.port,
        taken,
        "the first candidate {taken} was held by this test's listener until the assert, so the \
         boot must have retried on the next one: {}",
        boot.tails()
    );
}

/// ENGINE-FACTS P2b: `GET /slots` reads each replica's LIVE engine facts, ONE read per replica.
///
/// Python (`basalt @ 0db0a4faa serve/service.py`): `total = int(getattr(self.engine, "batch", 0)
/// or 0)` (1080) and `return {"total": max(1, total), ...}` (1086), and `slot_table` takes that
/// `total` as its row count (1101) - so the row count is `max(1, batch)`; and every row's `n_ctx`
/// is `self.engine.max_context` (1148), 0 between a restart's spawn and its READY.
///
/// The fake answers `INFO ... batch_slots=2` and `READY <CTX>` (`engine_bin`'s `--max-running 2
/// --ready <CTX>`), so a LOADED model answers TWO rows, each `n_ctx` = CTX: the count is the
/// engine's batch and not the 1 a read with no facts answers, and the context is the engine's and
/// not the row's own. The wait is for the load itself (`/health`'s `loaded`, `serve/service.py`
/// 290) and not only for the start-up 503 to lift: the facts land at the engine's READY, and a
/// read before it would answer the seed's `batch` of 0 - one row.
#[test]
fn slots_rows_follow_the_engines_live_facts() {
    let mut rig = Rig::new("slots_live_facts");
    let deadline = rig.deadline;
    loop {
        let health = exchange(rig.boot.port, &wire("GET", "/health", &[]), deadline);
        if health.status == 200 {
            let body: Value = serde_json::from_slice(&health.body).expect("the health answer is JSON");
            if body["loaded"].as_bool() == Some(true) {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the model never loaded, so its engine's facts never landed: {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let rows = slot_rows(&rig.boot, deadline);
    let batch = usize::try_from(SLOTS).expect("the fake's slots fit a usize");
    assert_eq!(
        rows.len(),
        batch,
        "the row count is the engine's batch, max(1, batch): {rows:?} {}",
        rig.boot.tails()
    );
    for row in &rows {
        assert_eq!(
            row["n_ctx"],
            json!(CTX),
            "every row's n_ctx is the engine's max_context: {row:?} {}",
            rig.boot.tails()
        );
    }
    rig.ended();
}

/// ENGINE-FACTS P2b: a Basalt model that is configured but NEVER loaded answers NO slot rows -
/// the empty JSON array, not one row built from the configured context.
///
/// Golden, the real reference (`basalt @ 0db0a4faa`, a lazy never-loaded service): the `/slots`
/// ROUTE answers `[]` with and without `--max-context`, because `serve/handler.py`'s `_slots`
/// gates every branch on liveness - 909-911 a named model that is not loaded is `[]`, 920-923
/// `shown.slot_table()[0] if loaded else []`, 924-928 only loaded residents and replicas - even
/// though `Service.slot_table()` on its own would build one row with `n_ctx` 8192 (or 0). The
/// facts watch reading `(8192, 0, 0)` of a configured never-started engine is already proved by
/// the engine test T6 (`crates/flowtilla-engine/tests/basalt_engine_facts_p1.rs`); this test pins
/// that `/slots` does NOT show it.
///
/// The boot is [`Boot::start`]'s over [`write_lazy_config`]: `"server": {"lazy": true}` keeps the
/// eager first load (`main.rs` 360-369) from running, so the model is registered and shown while
/// no engine is ever spawned for it.
#[test]
fn a_never_loaded_model_answers_no_slot_rows() {
    let dir = scratch("never_loaded");
    let config = write_lazy_config(&dir);
    let boot = Boot::over(&dir, &config);
    let mut rig = Rig {
        dir,
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    wait_health(&mut rig.boot, BOOT_WAIT);
    let health = exchange(rig.boot.port, &wire("GET", "/health", &[]), rig.deadline);
    let body: Value = serde_json::from_slice(&health.body).expect("the health answer is JSON");
    assert_eq!(
        body["loaded"],
        Value::Bool(false),
        "the lazy model is registered and not loaded, or this proves nothing: {body} {}",
        rig.boot.tails()
    );
    let reply = exchange(rig.boot.port, &wire("GET", "/slots", &[]), rig.deadline);
    assert_eq!(
        reply.status,
        200,
        "the route answers 200 for a model it shows: {}",
        rig.boot.tails()
    );
    let rows: Value = serde_json::from_slice(&reply.body).expect("the answer is JSON");
    assert_eq!(
        rows,
        json!([]),
        "a configured but never-loaded model answers no slot rows: {}",
        rig.boot.tails()
    );
    rig.ended();
}

/// ENGINE-FACTS P3: `/props` answers the production table's static facts for a
/// booted, LOADED Basalt model, with the replica's live chain over them.
///
/// The live facts still serve the turn (`start_generation` reads
/// `engine_facts.live(replica)` once, for the context, the unset cap and
/// `total`); `/props` reads `engine_facts.of_model` - and since ENGINE-FACTS
/// P3 the production table (`checked_books`, `crates/flowtilla-server/src/main.rs`)
/// fills it per booked model with the static facts every one of whose fields
/// has a cited source: the engine's name, the model file's own path (the
/// engine's `--model` argument byte for byte, `argv.rs`' `model_args`), the
/// configured `--max-context` under the live `max_context or known_ctx` chain
/// (basalt @ 0db0a4faa serve/service.py 120-121), the booked sampling map, the
/// launch vision, `models_autoload` for Basalt's restartable engine. The
/// replica's live chain overlays `n_ctx`, `total_slots` and `batch` at read
/// time (serve/service.py 1080, 1086). This is the shape off the REAL binary
/// with the model booted and LOADED - the no-facts shape this test's P2c
/// predecessor pinned was the plant's answer while the static part was still
/// `None`; the fill is what P3 landed.
#[test]
fn props_answers_the_static_facts_of_a_loaded_model() {
    let mut rig = Rig::new("props_static_facts");
    let deadline = rig.deadline;
    loop {
        let health = exchange(rig.boot.port, &wire("GET", "/health", &[]), deadline);
        if health.status == 200 {
            let body: Value = serde_json::from_slice(&health.body).expect("the health answer is JSON");
            if body["loaded"].as_bool() == Some(true) {
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the model never loaded, so its engine's live facts never landed: {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
    let reply = exchange(rig.boot.port, &wire("GET", "/props", &[]), deadline);
    assert_eq!(
        reply.status,
        200,
        "GET /props answers 200 for a model the binary shows: {}",
        rig.boot.tails()
    );
    let body: Value = serde_json::from_slice(&reply.body).expect("the props answer is JSON");
    assert_eq!(body["model_alias"], ALIAS, "/props: {body} {}", rig.boot.tails());
    assert_eq!(body["is_sleeping"], false, "/props: {body} {}", rig.boot.tails());
    // The model file's own path - the engine's `--model` argument byte for
    // byte (the config names `packs/fake.basalt` against the boot's dir; both
    // sides compare as the same existing file's canonical path, the server's
    // own reading carrying no `..` segments).
    let pack = rig.dir.join("packs/fake.basalt");
    let given = body["model_path"]
        .as_str()
        .unwrap_or_else(|| panic!("/props carries no model_path: {body}"));
    assert_eq!(
        Path::new(given).canonicalize().ok(),
        pack.canonicalize().ok(),
        "/props' model_path {given:?} is not the pack's own path: {body} {}",
        rig.boot.tails()
    );
    // The live chain over the configured figure: READY's word, the fake's
    // `--ready <CTX>`.
    assert_eq!(
        body["default_generation_settings"]["n_ctx"],
        json!(CTX),
        "/props' n_ctx is the READY context: {body} {}",
        rig.boot.tails()
    );
    // The live batch: the fake advertises `batch_slots=2` (`--max-running 2`),
    // so `total_slots` is `max(1, batch)` = 2.
    assert_eq!(
        body["total_slots"],
        json!(2),
        "/props' total_slots: {body} {}",
        rig.boot.tails()
    );
    // The Qwen4 render's template source (Python's `svc.template.source`,
    // serve/models/qwen4.py 27).
    assert_eq!(
        body["chat_template"],
        json!("qwen4 encoder (serve/models/qwen4_encoding.py)"),
        "/props' chat_template: {body} {}",
        rig.boot.tails()
    );
    assert_eq!(
        body["models_autoload"],
        json!(true),
        "/props' models_autoload: {body} {}",
        rig.boot.tails()
    );
    assert_eq!(
        body["modalities"],
        json!({"vision": false, "video": false}),
        "/props' modalities: {body} {}",
        rig.boot.tails()
    );
    // No BUILD.json beside the scratch engine script: no version, no
    // `build_info` (process.py 330-333's seed reads `None`).
    assert!(
        body.get("build_info").is_none(),
        "/props carries no build_info without a BUILD.json: {body} {}",
        rig.boot.tails()
    );
    rig.ended();
}

/// ENGINE-FACTS P2d: a `/slots` row carries the request the ENGINE named as its owner, not the
/// one the arrival order would put there.
///
/// [`place_live`] seats the replica's live turns over the rows two ways
/// (`crates/flowtilla-server/src/routes/status.rs` 1029-1114): by the engine's own owners where
/// its table names them (Python's `if owners:`, basalt @ 0db0a4faa `serve/service.py`
/// 1104-1113), and by the router's own placement - the oldest first, each on its OWN sticky slot
/// or the lowest free index (1114-1123) - when no row names an owner. One running request cannot
/// tell the two apart: the oldest IS the only one. This test builds the setup where the two
/// answers DIFFER, through the real binary:
///
/// - The engine runs THREE slots ([`engine_bin_over`]): R1 takes slot 0 and R2 slot 1 - the
///   engine's choice for two empty slots (`board.rs` 253-278's `best`: nothing held, nothing
///   used, the first slot) - and the first `/slots` read shows them on rows 0 and 1, the
///   engine's table naming each.
/// - The ends are EVENT-DRIVEN, with the long prompts' prefill as the clock: the fake's prompt
///   read sleeps 10 ms per 32 prompt bytes INSIDE its single main loop (`fake_batch.py`
///   197-220), so R1's 3000-byte prompt keeps its row running about a second and R2's
///   3890-byte prompt about 1.2 - seconds, not the three 20 ms windows a small cap left (the
///   flake this rewrite fixes: under load R2's row appeared after a capped R1 had ended, and no
///   read ever showed both). The three prompt lengths stay distinct: the row's `prompt_tokens`
///   tells the requests apart.
/// - R1 rides a raw `TcpStream` the test KEEPS ([`raw_request`]): no answer is read, and the test
///   ends the request itself - `shutdown(Both)` then drop, the client disconnect that cancels the
///   turn (`session_run_watch.rs`'s `cancel.set()` then `close()`) - ONLY after ONE read shows
///   R1's and R2's rows running together. Reaching that read is still a timing margin (R2's
///   request must reach the engine before R1's own reply runs out) and losing it fails loudly with
///   "setup lost"; it is never decided by a cap and a loaded scheduler. R1's row goes idle when the
///   engine's slot drops its owner, which can happen BEFORE the router's turn for R1 has ended, so
///   R3 is sent only once R1's finished request record is in `GET /metrics` (`requests`, the core's
///   per-model history): the router has then released R1's sticky slot 0, and R3's router slot
///   (the lowest free index, 0) differs from the engine's (2). Gating on the row alone could let R3
///   start while R1 still holds slot 0: R3 would get router slot 2 as well, the owner join and the
///   no-owner fallback would agree, and the test would prove nothing.
/// - R3 (67-byte prompt, cap unset) gets the slot that holds NOTHING - slot 2 - not the freed
///   slot 0, whose conversation R3 does not continue (`fake_batch.py` 87-95's PMATCH answers 0
///   for it; the fake's slot keeps the ended request's conversation, `fake_batch.py` 130, and the
///   engine's board holds it too, `batch_slot.rs` 244-252). The router's own start report gives
///   R3 the LOWEST free index - 0, R2 holding 1 (`schedule.rs` 1249-1281, Python's `_slot_of`).
/// - The owner join answers R3 on row 2 and R2 on row 1; the no-owner fallback would seat R3 (the
///   newer) on its sticky 0 - R1's former row - and keep R2 on 1. The two answers differ on
///   R3's row, and the test reads the engine's own words off the stdin recording
///   (`BGEN <slot> ...`, `wire.rs` 795-811) to tell which is which: R3's row is the slot the
///   engine wrote, R2 keeps its own row index, and R1's former row 0 stands idle. With the
///   owners ignored the test fails on R3's row.
///
/// The waits are the harness's: the rows are polled off `GET /slots` within the rig's deadline,
/// and the recording is read only once its three BGEN lines are all there. ONE read never
/// decides the placement (review L2): a read whose engine-table read timed out (`status.rs`'s
/// `SLOTS_READ_WAIT`, 2 s) is placed by the no-owner branch, so the test keeps reading until ONE
/// read shows R2 running on its BGEN slot, R3 running on its BGEN slot and R1's freed row idle,
/// failing only at the deadline with the last rows printed.
///
/// Two preconditions guard the setup, and each panics at once rather than passing without it.
/// PRECONDITION A: the read that first shows both runners shows BOTH processing - re-checked
/// right before R1 is cancelled, since [`rows_of_two_runners`] returns only on such a read - and
/// R2 is still processing in the read where R1's row goes idle ("setup lost: R2 ended before R1
/// was cancelled"). PRECONDITION B (review P): the read that seats R3 still shows R2 processing
/// ("setup lost: R2 ended before R3 was seated"). The margins of both joins are printed, one
/// line each, for the stress runs.
#[test]
fn slots_rows_follow_the_engines_owners_not_the_arrival_order() {
    let mut rig = Rig::with_fake("slots_owner_join", 3, 1);
    let deadline = rig.deadline;
    let port = rig.boot.port;
    // The three prompts: every one a different byte length, so the engine's count - the row's
    // `prompt_tokens` - tells them apart, and the `LONGREPLY` word makes the fake answer them
    // with its long reply (54 tokens and the stop, `fake_batch.py` 78-84) rather than the 9-token
    // `ok, done.`. The lengths are the clock: the fake's prompt read sleeps 10 ms per 32 prompt
    // bytes inside its single main loop (`fake_batch.py` 197-201), so R1's 3000-byte prompt keeps
    // its row running about a second and R2's 3890-byte prompt about 1.2 - the ends below are
    // events on that clock, never a cap racing a loaded scheduler.
    let p1 = format!("LONGREPLY{}", "a".repeat(2991));
    let p2 = format!("LONGREPLY{}", "b".repeat(3881));
    let p3 = format!("LONGREPLY{}", "c".repeat(58));
    let (n1, n2, n3) = (
        u64::try_from(p1.len()).expect("the byte length fits"),
        u64::try_from(p2.len()).expect("the byte length fits"),
        u64::try_from(p3.len()).expect("the byte length fits"),
    );
    // R1 goes first on a raw socket the test KEEPS - no answer is read, the test ends the request
    // itself below - and stands until its row shows: the engine's table names it, and the row is
    // the slot the engine gave R1.
    let payload = serde_json::to_vec(&json!({"model": ALIAS, "prompt": p1})).expect("the body is JSON");
    let stream = raw_request(port, &wire("POST", "/v1/completions", &payload), deadline);
    let row1 = running_row_id(&rig.boot, deadline, n1);
    // R2 follows while R1 still runs: the second empty slot, and its own row beside R1's. The
    // clock of margin (a) starts as the request goes out.
    let (tx2, rx2) = std::sync::mpsc::channel();
    let payload = serde_json::to_vec(&json!({"model": ALIAS, "prompt": p2})).expect("the body is JSON");
    let r2_sent = Instant::now();
    std::thread::spawn(move || {
        let reply = exchange(port, &wire("POST", "/v1/completions", &payload), deadline);
        let _ = tx2.send(reply.status);
    });
    let (first, row1_first, row2) = rows_of_two_runners(&rig.boot, deadline, n1, n2);
    assert_eq!(
        first.len(),
        3,
        "the engine's batch is three slots, so three rows: {first:?}"
    );
    assert_eq!(row1_first, row1, "R1's row is the one the first read showed: {first:?}");
    // PRECONDITION A, first half: `rows_of_two_runners` returns only on a read that shows R1 and R2
    // both running, and fails at once with "setup lost: R1 ended before R2 was seen alongside it"
    // the moment a non-empty read no longer shows R1, so there is nothing left to re-check here.
    eprintln!(
        "owner-join margin R1/R2: both seen {:?} after R2 was sent (R1 was still running), R1 then \
         cancelled by the test",
        r2_sent.elapsed()
    );
    // R1 ends BY THE TEST, now that its overlap with R2 holds by construction: the client
    // disconnect cancels the turn (`shutdown(Both)` then drop; the cancel's release ends the turn
    // when the engine frees the slot), so R1's slot and sticky slot are both free when R3 is
    // sent. R1's own answer is never read - it is cancelled.
    let cancelled = Instant::now();
    stream
        .shutdown(std::net::Shutdown::Both)
        .expect("R1's socket shuts down");
    drop(stream);
    // R1's row goes idle when the owner join finds no live turn on it. PRECONDITION A, second
    // half: the read where the row goes idle must still show R2 processing - were it not, the
    // setup is lost (R2 ended before R1 was cancelled) and the test says so at once.
    loop {
        let read = slot_rows(&rig.boot, deadline);
        let freed_idle = read
            .iter()
            .any(|row| row["id"].as_u64() == Some(row1) && row["is_processing"] == Value::Bool(false));
        if freed_idle {
            let r2_runs = read.iter().any(|row| {
                row["id"].as_u64() == Some(row2)
                    && row["is_processing"] == Value::Bool(true)
                    && row["prompt_tokens"].as_u64() == Some(n2)
            });
            assert!(r2_runs, "setup lost: R2 ended before R1 was cancelled: {read:?}");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "/slots never showed R1's former row {} idle after the test cancelled R1: {}",
            row1,
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    // R3 is sent only once R1's TURN has ended in the router, not merely once its row idled: the
    // core's history (`GET /metrics`, `requests`: one finished record per ended turn) then holds
    // R1's record, so R1's sticky slot 0 is free and R3's router slot (the lowest free index) is 0
    // while the engine's is 2. The record that opens the gate must be R1's, not R2's: the
    // records carry only turn and replica ids, so a read taken AFTER the record is seen must still
    // show R2 running (R2's engine row idles before its record exists); see the check below.
    let metrics_wait = Instant::now();
    loop {
        let reply = exchange(rig.boot.port, &wire("GET", "/metrics", &[]), deadline);
        let finished = serde_json::from_slice::<Value>(&reply.body)
            .ok()
            .and_then(|body| body["requests"].as_array().map(Vec::len))
            .unwrap_or(0);
        if finished >= 1 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "/metrics never listed R1's finished request after the test cancelled it: {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    // Identity of the record: were it R2's (R2 ended first), R1 could still hold its router slot,
    // R3 would take router slot 2 = the engine's, and the join and the fallback would agree. R2's
    // row idles before its record exists, so R2 still running in a non-empty read taken now
    // proves the record is R1's. An empty read is a failed exchange and is read again.
    let after_gate = loop {
        let read = slot_rows(&rig.boot, deadline);
        if !read.is_empty() {
            break read;
        }
        assert!(
            Instant::now() < deadline,
            "/slots never answered after R1's record was seen: {}",
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    };
    let r2_alive = after_gate.iter().any(|row| {
        row["id"].as_u64() == Some(row2)
            && row["is_processing"] == Value::Bool(true)
            && row["prompt_tokens"].as_u64() == Some(n2)
    });
    assert!(
        r2_alive,
        "setup lost: R2 ended before the /metrics record was seen, so the record may be R2's and R1 \
         may still hold its router slot: {after_gate:?}"
    );
    eprintln!(
        "owner-join gate: R1's finished record seen {:?} after the cancel, {:?} after its row idled",
        cancelled.elapsed(),
        metrics_wait.elapsed()
    );
    // R3 arrives into the freed engine: the engine gives it the empty slot, the router's start
    // report gives it the lowest free index.
    let (tx3, rx3) = std::sync::mpsc::channel();
    let payload = serde_json::to_vec(&json!({"model": ALIAS, "prompt": p3})).expect("the body is JSON");
    std::thread::spawn(move || {
        let reply = exchange(port, &wire("POST", "/v1/completions", &payload), deadline);
        let _ = tx3.send(reply.status);
    });
    // The engine's own words: the three BGEN lines and the slots they name, in order.
    let mut slots = bgen_slots(&rig.recording());
    while slots.len() < 3 {
        assert!(
            Instant::now() < deadline,
            "the recording never held three BGEN lines: {:?}",
            commands(&rig.recording())
        );
        std::thread::sleep(Duration::from_millis(5));
        slots = bgen_slots(&rig.recording());
    }
    assert_eq!(
        slots,
        vec![0_u64, 1, 2],
        "the engine placed R1 and R2 on the first two slots and R3 on the empty third, not on \
         the freed first: {slots:?}"
    );
    // Review L2: ONE read never decides - a read whose engine-table read timed out (status.rs's
    // SLOTS_READ_WAIT) is placed by the no-owner branch - so the placement is believed only when
    // one read shows it whole: R3 running on the engine's slot, R2 still running on its own, R1's
    // freed row idle. PRECONDITION B: the read that seats R3 must still show R2 processing, or
    // the setup is lost (R2 ended before R3 was seated) and the test says so at once.
    let second;
    let seated_at;
    let seated_margin;
    loop {
        let read = slot_rows(&rig.boot, deadline);
        let seated = read.iter().any(|row| {
            row["id"].as_u64() == Some(slots[2])
                && row["is_processing"] == Value::Bool(true)
                && row["prompt_tokens"].as_u64() == Some(n3)
        });
        if seated {
            let r2_runs = read.iter().any(|row| {
                row["id"].as_u64() == Some(slots[1])
                    && row["is_processing"] == Value::Bool(true)
                    && row["prompt_tokens"].as_u64() == Some(n2)
            });
            assert!(r2_runs, "setup lost: R2 ended before R3 was seated: {read:?}");
            let freed_idle = read
                .iter()
                .any(|row| row["id"].as_u64() == Some(slots[0]) && row["is_processing"] == Value::Bool(false));
            if freed_idle {
                second = read;
                seated_at = Instant::now();
                seated_margin = cancelled.elapsed();
                break;
            }
        }
        assert!(
            Instant::now() < deadline,
            "/slots never showed the owner join's placement - R3 running on the engine's slot \
             {}, R2 still running on the engine's slot {}, R1's freed row {} idle - within the \
             rig's deadline; the last read stands: {read:?} {}",
            slots[2],
            slots[1],
            slots[0],
            rig.boot.tails()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let carrier = |n: u64| {
        second
            .iter()
            .find(|row| row["is_processing"] == Value::Bool(true) && row["prompt_tokens"].as_u64() == Some(n))
            .and_then(|row| row["id"].as_u64())
            .unwrap_or(u64::MAX)
    };
    let row3 = carrier(n3);
    let row2_again = carrier(n2);
    assert_eq!(
        row1, slots[0],
        "the row /slots showed for R1 while it ran is the engine's slot: {second:?}"
    );
    assert_eq!(row2, slots[1], "R2's row is the engine's slot: {second:?}");
    assert_eq!(
        row3, slots[2],
        "R3's row is the slot the engine wrote its BGEN on - the owner join's answer, not the \
         freed row the no-owner branch would seat it on: {second:?}"
    );
    assert_eq!(
        row2_again, row2,
        "R2 keeps its own row index while R3 takes the engine's row: {second:?}"
    );
    // R1's former row stands idle: the engine released it with R1, and no live turn owns it.
    let freed = second
        .iter()
        .find(|row| row["id"].as_u64() == Some(row1))
        .unwrap_or_else(|| panic!("R1's former row {row1} is gone from /slots: {second:?}"));
    assert_eq!(
        freed["is_processing"],
        Value::Bool(false),
        "R1's former row is idle once R1 ended: {freed:?}"
    );
    assert_eq!(
        freed["prompt_tokens"],
        json!(0),
        "R1's former row carries no turn: {freed:?}"
    );
    // R2 and R3 answered: their long replies ran out and the route answered each. R1's own
    // answer is never read - it is cancelled. Margin (b): R2's end is its answer's arrival,
    // measured after the assertions that need the seating read.
    assert_eq!(
        answered(&rx2, deadline, &rig.boot),
        200,
        "R2 answered 200 once its reply ran out"
    );
    let r2_answered = Instant::now();
    assert_eq!(
        answered(&rx3, deadline, &rig.boot),
        200,
        "R3 answered 200 once its reply ran out"
    );
    eprintln!(
        "owner-join margin R2/R3: R3 seated {:?} after R1 was cancelled; R2 answered {:?} after \
         R3 was seated",
        seated_margin,
        r2_answered - seated_at
    );
    rig.ended();
}

/// The v2 `--config` of one of the ENGINE-FACTS P3a-2b tests: the same ONE
/// Basalt model as [`write_config`] - the real minimal pack [`write_model_pack`]
/// writes to `packs/fake.basalt` - with the model's own `"vision"` word -
/// `schema.rs`'s `option_words` renders it as the entry's `--vision MODE` word,
/// and `main.rs`'s `vision_of` reads it off the merged settings (`off`: no
/// vision; `cpu`: a sidecar encoder; `dynamic`: the engine encodes) - and an
/// optional `"server": {"lazy": true}`, the word that keeps the eager first
/// load (`main.rs` 360-369) from running, as [`write_lazy_config`] does.
/// `vision` `None` leaves the key out: the model's vision stays the default,
/// off. The model is registered and shown like any other, and - eager - loads
/// at start-up as [`write_config`]'s does. `--tokenizer` is gone: PK2 reads the
/// tokenizer off the pack (`main.rs` 1650).
fn write_vision_config(dir: &Path, vision: Option<&str>, lazy: bool) -> PathBuf {
    write_model_pack(dir);
    let mut entry = json!({
        "model": "packs/fake.basalt",
        "alias": ALIAS,
        "ready": CTX,
    });
    if let Some(word) = vision {
        entry["vision"] = json!(word);
    }
    let mut server = json!({});
    if lazy {
        server["lazy"] = json!(true);
    }
    let config = json!({
        "version": 2,
        "server": server,
        "engine": {},
        "models": [entry],
    });
    let path = dir.join("config-vision.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The four no-vision goldens' request bodies, BYTE for BYTE what the REAL
/// Python handler was asked (`basalt @ 0db0a4faa`, a `--mock-engine` service
/// started WITHOUT `--vision`), POST `/v1/messages`: none carries a `"model"`
/// key, and a single-model server resolves an unnamed request to its one model
/// (`serve/handler.py` 806-810), as this file's one-model configs do. G1 is an
/// image in a user message; G2 an image in `system`; G3 a video in `system`;
/// G4 a video in a `tool_result`.
const G1_REQUEST: &str = r#"{"messages": [{"content": [{"text": "what is this?", "type": "text"}, {"source": {"data": "AA==", "media_type": "image/jpeg", "type": "base64"}, "type": "image"}], "role": "user"}]}"#;
const G2_REQUEST: &str = r#"{"messages": [{"content": "u", "role": "user"}], "system": [{"text": "x-anthropic-billing-header: cc_version=2.1.170.bf4; cc_entrypoint=sdk-cli; cch=b145e;", "type": "text"}, {"source": {"data": "AA==", "media_type": "image/png", "type": "base64"}, "type": "image"}]}"#;
const G3_REQUEST: &str = r#"{"messages": [{"content": "u", "role": "user"}], "system": [{"text": "s", "type": "text"}, {"source": "v", "type": "video"}]}"#;
const G4_REQUEST: &str = r#"{"messages": [{"content": [{"content": [{"source": "v", "type": "video"}], "tool_use_id": "t1", "type": "tool_result"}], "role": "user"}]}"#;

/// The golden 400 bodies, the real Python's own words: the images body
/// (`_refuse_images`, `serve/service.py` 1507-1508 `self.vision is None`) for
/// G1 and G2, the videos body (`_check_videos`' same refusal) for G3 and G4.
const G1_IMAGES: &str = r#"{"error": {"message": "this server was started without image input (--vision), so it cannot read images", "type": "invalid_request_error"}}"#;
const G3_VIDEOS: &str = r#"{"error": {"message": "this server was started without image input (--vision), so it cannot read videos", "type": "invalid_request_error"}}"#;

/// The raw body of one of the goldens' answers, with the byte-for-byte note the
/// test owes its report: the JSON equality is the check that stands. The goldens
/// are the fixture file's text, whose JSON is KEY-SORTED (`message` before
/// `type`); the real Python writes `json.dumps(obj, ensure_ascii=False)` with no
/// `sort_keys` (basalt @ 0db0a4faa `serve/handler.py` 439) over
/// `{"error": {"type": ..., "message": ...}}` (862, 866), `type` first, as this
/// route's `err_body` does. So the raw text is EXPECTED to differ from the golden
/// in key order only, and is printed, never asserted.
fn assert_golden_body(name: &str, reply: &Reply, golden: &str, tails: &str) {
    assert_eq!(
        reply.status, 400,
        "{name}: the no-vision model answers the golden's 400, not {}: {tails}",
        reply.status
    );
    let body: Value = serde_json::from_slice(&reply.body)
        .unwrap_or_else(|error| panic!("{name}: the 400 body is JSON ({error}): {tails}"));
    let want: Value = serde_json::from_str(golden).expect("the golden body is JSON");
    assert_eq!(body, want, "{name}: the 400 body is Python's own: {tails}");
    let raw = String::from_utf8_lossy(&reply.body).into_owned();
    if raw == golden {
        eprintln!("{name}: the raw body equals the golden's text byte for byte");
    } else {
        eprintln!(
            "{name}: the raw body is not the key-sorted golden's text byte for byte (expected: Python writes \
             `type` first, as this route does): {raw}"
        );
    }
}

/// ENGINE-FACTS P3a-2b: a model without vision answers the real Python's
/// no-vision 400s, in Python's ORDER.
///
/// The goldens are the REAL Python handler's (`basalt @ 0db0a4faa`, a
/// `--mock-engine` service started WITHOUT `--vision`), POST `/v1/messages`,
/// the request bodies byte for byte what Python was asked. The ORDER is the
/// point: the no-vision refusal (`serve/service.py` 1507-1508, `self.vision is
/// None`) comes BEFORE the system-image (G2) and tool-result-video (G4)
/// refusals - G2 answers the images body, NOT "a system prompt cannot hold an
/// image", and G4 the videos body, NOT "a tool result cannot hold a video".
///
/// The model is the default (Off) - the config carries no `"vision"` word -
/// booted EAGER as [`Rig::new`] does, so its vision fact is `Some(false)` from
/// the start-up fill (`checked_books`, `basalt_launch_vision != Vision::Off`)
/// and the route's media check reads it through `EngineFacts::vision`.
#[test]
fn a_model_without_vision_answers_pythons_no_vision_400s_in_pythons_order() {
    let dir = scratch("no_vision_400s");
    let config = write_vision_config(&dir, None, false);
    let boot = Boot::over(&dir, &config);
    let mut rig = Rig {
        dir,
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    wait_health(&mut rig.boot, BOOT_WAIT);
    let goldens = [
        ("G1", G1_REQUEST, G1_IMAGES),
        ("G2", G2_REQUEST, G1_IMAGES),
        ("G3", G3_REQUEST, G3_VIDEOS),
        ("G4", G4_REQUEST, G3_VIDEOS),
    ];
    for (name, request, golden) in goldens {
        let reply = exchange(
            rig.boot.port,
            &wire("POST", "/v1/messages", request.as_bytes()),
            rig.deadline,
        );
        assert_golden_body(name, &reply, golden, &rig.boot.tails());
    }
    rig.ended();
}

/// ENGINE-FACTS P3a-2b: the lazy single-model sidecar - dropped - answers the
/// no-vision 400.
///
/// Python drops a sidecar's vision under lazy loading of a SINGLE model
/// (`serve/server.py` 441-442 `if a.lazy and not multi:
/// drop_sidecar_vision(cfg)`; `serve/server.py` 369-375), so the `"cpu"`
/// model's vision fact is `Some(false)` even though the config named a
/// sidecar (`checked_books` fills it after the drop, `lazy_vision`), and the
/// route's media check refuses G1 with the images body. The request may load
/// the lazy model first (the fake engine starts); the answer is still the 400.
#[test]
fn a_lazy_single_model_sidecar_answers_the_no_vision_400() {
    let dir = scratch("lazy_sidecar_400");
    let config = write_vision_config(&dir, Some("cpu"), true);
    let boot = Boot::over(&dir, &config);
    let mut rig = Rig {
        dir,
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    wait_health(&mut rig.boot, BOOT_WAIT);
    let reply = exchange(
        rig.boot.port,
        &wire("POST", "/v1/messages", G1_REQUEST.as_bytes()),
        rig.deadline,
    );
    assert_golden_body("G1", &reply, G1_IMAGES, &rig.boot.tails());
    rig.ended();
}

/// ENGINE-FACTS P3a-2b: the `dynamic` model's check passes - the route answers
/// whatever it answers, NEVER the no-vision 400.
///
/// `"vision": "dynamic"` is Python's `self.vision is not None` (`EngineVision`,
/// `serve/server.py` 438-453): `checked_books` fills `Some(true)`, so the
/// route's media check skips its refusal and the request reaches the engine.
/// The test asserts what it owes the route - no "started without image input"
/// in the body - AND that the request really got past the check: `MV1b` slice
/// 6's media path now runs it (the request carries an image part, the Qwen4
/// pack's render earns `render_ok`), reads the 1-byte source and its normalize
/// refuses it - `the image could not be read: not a format this server decodes`
/// is the 400 Python's `prepare` raises its `ValueError` as (serve/service.py
/// 1506-1513, `vision.py` 361-362's unidentified refusal) - so a refusal BEFORE
/// the check (a failed load, a 404, a busy model) cannot pass. Before slice 6
/// the same request answered the engine's 500 "generate from a message list is
/// unsupported by this engine" (`spec_of`'s refusal of every media list); the
/// media branch replaced it.
#[test]
fn a_vision_dynamic_model_does_not_answer_the_no_vision_400() {
    let dir = scratch("dynamic_vision");
    let config = write_vision_config(&dir, Some("dynamic"), false);
    let boot = Boot::over(&dir, &config);
    let mut rig = Rig {
        dir,
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    wait_health(&mut rig.boot, BOOT_WAIT);
    let reply = exchange(
        rig.boot.port,
        &wire("POST", "/v1/messages", G1_REQUEST.as_bytes()),
        rig.deadline,
    );
    let raw = String::from_utf8_lossy(&reply.body).into_owned();
    assert!(
        !raw.contains("started without image input"),
        "the dynamic model's check passes, but the route answered the no-vision 400 \
         (status {}): {raw} {}",
        reply.status,
        rig.boot.tails()
    );
    assert_eq!(
        reply.status,
        400,
        "the dynamic model's check passed and the request reached the engine's media path, \
         whose read refused the 1-byte source: {raw} {}",
        rig.boot.tails()
    );
    assert!(
        raw.contains("the image could not be read: not a format this server decodes"),
        "the 400 is the media path's own refusal of the unreadable source, not one before \
         the check: {raw} {}",
        rig.boot.tails()
    );
    eprintln!(
        "the dynamic model's answer to G1: status {}, body {}",
        reply.status, raw
    );
    rig.ended();
}

/// The DeepSeek41 pack of [`a_deepseek41_pack_boots_and_generates_through_the_fake`]
/// (`PK3b`): the meta names the `deepseek41` architecture and NO chat
/// protocol (`dialect_for` reads the architecture first,
/// `crates/flowtilla-engine/src/basalt/pack/dialect.rs` 71-72), and the
/// `tokenizer/*` sections are the tiny qwen4 files of `tests/data/lc5b_tok/`
/// with a `tokenizer.json` naming the DeepSeek `pre` (`"joyai-llm"`, the pre
/// the real DeepSeek-V4.1 pack carries; `tools/tokenizer.py` 47-53,
/// `Bpe::from_parts` covers it since MF2b).
///
/// The vocab and token type carry ONE addition the tiny set does not: the
/// DeepSeek `EOS` text (`<｜end▁of▁sentence｜>`, MF2's `STOP_TEXTS`) as a
/// type-3 control at id 262, exactly as the real pack carries it as the
/// encoder's control token. Without it the dialect's stop text would encode
/// byte-wise through the tiny vocab's byte alphabet - ids 60, 101, 111... -
/// and those single bytes would stop any reply carrying an `o` or an `e`,
/// a collision the real pack's one-id control never has. The fake ENGINE
/// never reads the pack; the binary's start-up does (`main.rs`'s Basalt arm
/// builds the `flowtilla_families::deepseek41::engines::basalt::shape_model` kit off it).
fn write_deepseek_pack(dir: &Path) {
    const EOS_ID: usize = 262;
    let meta = serde_json::to_vec(&json!({
        "name": ALIAS,
        "gguf_kv": {
            "general.architecture": "deepseek41",
        },
    }))
    .unwrap_or_else(|err| panic!("the meta is valid JSON: {err}"));
    let tok_dir = tokenizer();
    let read = |name: &str| {
        fs::read(tok_dir.join(name)).unwrap_or_else(|err| panic!("the tokenizer file {name} reads: {err}"))
    };
    let eos = flowtilla_families::deepseek41::dialect::STOP_TEXTS[0];
    let mut vocab: Value = serde_json::from_slice(&read("vocab.json")).expect("the vocab.json is JSON");
    vocab
        .as_object_mut()
        .expect("the vocab is a JSON object")
        .insert(eos.to_string(), json!(EOS_ID));
    let vocab = serde_json::to_vec(&vocab).expect("the extended vocab is JSON");
    let mut types: Vec<i64> = serde_json::from_slice(&read("token_type.json")).expect("the token_type.json is JSON");
    assert_eq!(types.len(), EOS_ID, "the tiny vocab ends where the EOS control starts");
    types.push(3);
    let token_type = serde_json::to_vec(&types).expect("the extended token types are JSON");
    let tokenizer_json = serde_json::to_vec(&json!({"pre": "joyai-llm"})).expect("the DeepSeek tokenizer.json is JSON");
    let secs = [
        Sec {
            name: "meta",
            data: &meta,
            digest: None,
        },
        Sec {
            name: "tokenizer/vocab.json",
            data: &vocab,
            digest: None,
        },
        Sec {
            name: "tokenizer/merges.txt",
            data: &read("merges.txt"),
            digest: None,
        },
        Sec {
            name: "tokenizer/token_type.json",
            data: &token_type,
            digest: None,
        },
        Sec {
            name: "tokenizer/tokenizer.json",
            data: &tokenizer_json,
            digest: None,
        },
    ];
    let packs = dir.join("packs");
    fs::create_dir_all(&packs).expect("the packs dir creates");
    write_pack(&packs.join("ds41.basalt"), &Head::default(), &secs);
}

/// The v2 `--config` of the DeepSeek41 generate test: one Basalt model over
/// [`write_deepseek_pack`]'s pack, `"ready"` the context exactly as
/// [`write_config`]'s is (an engine word, neither a server nor a model
/// option).
fn write_deepseek_config(dir: &Path) -> PathBuf {
    write_deepseek_pack(dir);
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "models": [{
            "model": "packs/ds41.basalt",
            "alias": ALIAS,
            "ready": CTX,
        }],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// (PK3b) A `deepseek41` pack boots as DeepSeek41 AND generates through the
/// fake - the plan row's done-when. The start-up log names the DeepSeek41
/// dialect for the model (the kit built, no refusal and no half-boot); a
/// `/v1/completions` text prompt reaches the engine as its `PROMPT` body and
/// comes back 200 through the DeepSeek kit's shaping - the `DeepseekParser`
/// reading the fake's reply, the dialect's `EOS` stop ids its only stops -
/// and the engine's stdin recording carries the prompt's bytes and a
/// generate run. The rig is [`Rig::new`]'s with [`write_deepseek_config`]'s
/// pack in place of the qwen4 one.
#[test]
fn a_deepseek41_pack_boots_and_generates_through_the_fake() {
    let dir = scratch("ds41_gen");
    let config = write_deepseek_config(&dir);
    let mut boot = Boot::over(&dir, &config);
    wait_health(&mut boot, BOOT_WAIT);
    let deadline = Instant::now() + TEST_BUDGET;
    let prompt = prompt_a();
    let reply = exchange(
        boot.port,
        &wire(
            "POST",
            "/v1/completions",
            serde_json::to_vec(&json!({"model": ALIAS, "prompt": prompt.clone()}))
                .expect("the body is JSON")
                .as_slice(),
        ),
        deadline,
    );
    assert_eq!(
        reply.status,
        200,
        "the completion answers 200: {}",
        String::from_utf8_lossy(&reply.body)
    );
    let body: Value = serde_json::from_slice(&reply.body).expect("the completion is JSON");
    let text = body["choices"][0]["text"].as_str().unwrap_or_default().to_string();
    assert!(
        text.contains("ok"),
        "the fake's reply comes back through the DeepSeek kit: {body}"
    );
    let tails = boot.tails();
    assert!(
        tails.contains("model fake: dialect deepseek41,"),
        "the start-up log names the DeepSeek41 dialect for the model: {tails}"
    );
    let bytes = recording(&dir);
    let held = prompt_bodies(&bytes);
    assert_eq!(held.len(), 1, "ONE held prompt went to the engine: {held:?}");
    assert_eq!(held[0].0, prompt.len(), "the PROMPT head names the body's byte length");
    assert_eq!(
        held[0].1,
        prompt.as_bytes(),
        "the PROMPT body is the prompt's bytes, encoded by the pack's tokenizer"
    );
    let runs = runs(&bytes);
    assert!(
        runs.iter().any(|line| line.starts_with("GEN")),
        "a generate run went to the engine: {runs:?}"
    );
}

/// B6 (the start-up race) on the server, on the Basalt backend the live router
/// uses: a fake engine that fails its FIRST launch (it exits before READY) and
/// succeeds on the retry leaves the server UP. The eager load launches the
/// engine, the first launch exits without answering - the `HandshakeFail::Died`
/// shape - the router retries under a fresh generation, and because the failed
/// start settled the child's end the retry claims the backend (instead of being
/// refused `EngineError::Start("already starting")`), reaches READY, and the
/// server serves. Before the fix the first failure was fatal: the retry's claim
/// met the still-`Forked` state and was refused, the model's row read `failed`,
/// and the server stopped with exit 1. As the DeepSeek test above, this one leans
/// on [`Boot`]'s `Drop` to end the tree.
#[test]
fn a_first_basalt_launch_that_fails_once_is_retried_and_the_server_comes_up() {
    let dir = scratch("b6_basalt_failonce");
    let engine = failonce_engine_bin(&dir);
    let config = write_config(&dir);
    let mut boot = Boot::over_engine(&dir, &config, &engine);
    // The server comes up despite the failed first launch: `wait_health` fails
    // loudly, with the log tails, if the binary exits first. It answers 200 once
    // the model is REGISTERED, though - and here the first launch has failed with
    // its retry still in flight - so the load is not done yet.
    wait_health(&mut boot, BOOT_WAIT);
    // B6's witness, read-only: `/health`'s `loaded` figure turns true when the
    // model's row reaches Loaded - the retried engine answered READY. Polling a
    // COMPLETION instead would not witness this race: a request to a failed model
    // is answered "the next request restarts it", so the lazy restart masks the
    // very collision under test (such a test passed with the fix reverted). The
    // health read starts nothing, so a model whose retry was refused "already
    // starting" never loads and this runs out [`SERVE_WAIT`], named with its logs.
    let serve_deadline = Instant::now() + SERVE_WAIT;
    loop {
        let reply = exchange(boot.port, &wire("GET", "/health", &[]), serve_deadline);
        let loaded = match serde_json::from_slice::<Value>(&reply.body) {
            Ok(body) => body.get("loaded").and_then(Value::as_bool).unwrap_or(false),
            Err(_) => false,
        };
        if loaded {
            break;
        }
        assert!(
            Instant::now() < serve_deadline,
            "the model never loaded after the failed first launch (its retry was refused, or the load gave up): {}",
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    // The fail-once engine's first launch really ran (and failed): the marker it
    // leaves stands. Asserted here, after `loaded`, because a loaded model means
    // the retried engine reached READY - which required the first launch to have
    // run and failed.
    assert!(
        dir.join("launched").exists(),
        "the fail-once engine's first launch ran (and marked): {}",
        boot.tails()
    );
}

/// `GET /metrics` as JSON (an unreadable answer is `Null`).
fn metrics_of(boot: &Boot, deadline: Instant) -> Value {
    let reply = exchange(boot.port, &wire("GET", "/metrics", &[]), deadline);
    serde_json::from_slice(&reply.body).unwrap_or(Value::Null)
}

/// Wait until `/metrics` `totals.requests` reads `want`, at most [`SETTLE_WAIT`] (and never past
/// `deadline`); the last READABLE body comes back either way, so a wrong count names itself.
fn metrics_at(boot: &Boot, deadline: Instant, want: u64) -> Value {
    let until = deadline.min(Instant::now() + SETTLE_WAIT);
    let mut last = Value::Null;
    loop {
        let body = metrics_of(boot, deadline);
        if !body.is_null() {
            last = body;
        }
        if last["totals"]["requests"].as_u64() == Some(want) || Instant::now() >= until {
            return last;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// How long [`metrics_at`] waits for the accounting to settle: one small file write per request.
const SETTLE_WAIT: Duration = Duration::from_secs(10);

/// The history row ids `/metrics` lists, sorted.
fn row_ids(body: &Value) -> Vec<String> {
    let mut ids: Vec<String> = body["requests"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row["id"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    ids.sort();
    ids
}

/// (t) The totals' `requests` and the history row ids continue across a restart: Python v0.10.0's
/// `ServiceCore.load_totals` (serve/service_core.py) sets `requests_done` from the saved file and
/// `serve/service_finish.py` numbers each finished request `r_{requests_done:04d}`. N completions,
/// our SIGTERM, a second boot over the SAME config (so the same `config.totals.json`), M more:
/// `/metrics` `totals.requests` and the file's `requests` are N+M, and the second boot's rows are
/// `r_0003`..`r_0005`. Without the start-up seed the second boot counted from 1 and wrote M.
#[test]
fn the_request_count_and_row_ids_continue_across_a_restart() {
    const N: u64 = 2;
    const M: u64 = 3;
    let mut rig = Rig::new("totals_restart");
    for _ in 0..N {
        let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt_a()}));
        assert_eq!(
            reply.status,
            200,
            "a first-boot completion answers 200: {}",
            rig.boot.tails()
        );
    }
    let first = metrics_at(&rig.boot, rig.deadline, N);
    assert_eq!(
        first["totals"]["requests"].as_u64(),
        Some(N),
        "the first boot counts N: {first}"
    );
    rig.ended();
    let dir = rig.dir.clone();
    drop(rig);

    let config = dir.join("config.json");
    let mut boot = Boot::over(&dir, &config);
    wait_health(&mut boot, BOOT_WAIT);
    let mut rig = Rig {
        dir: dir.clone(),
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    for _ in 0..M {
        let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt_a()}));
        assert_eq!(
            reply.status,
            200,
            "a second-boot completion answers 200: {}",
            rig.boot.tails()
        );
    }
    let second = metrics_at(&rig.boot, rig.deadline, N + M);
    assert_eq!(
        second["totals"]["requests"].as_u64(),
        Some(N + M),
        "the count continues across the restart (N+M, not M): {}",
        second["totals"]
    );
    assert_eq!(
        row_ids(&second),
        vec!["r_0003".to_string(), "r_0004".to_string(), "r_0005".to_string()],
        "the second boot's rows are numbered on from the first boot's"
    );
    let saved: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("config.totals.json")).expect("the totals file reads"))
            .expect("the totals file is JSON");
    assert_eq!(
        saved["requests"].as_u64(),
        Some(N + M),
        "the file's requests is N+M: {saved}"
    );
    rig.ended();
}

/// (u) The server option `totals-file` names the file the totals go to (basalt v0.10.0's
/// `--totals-file`, server scope, taken verbatim): a config whose `server` block names
/// `<scratch>/keep/lifetime.json` writes THAT file after one completion, and not the default
/// `config.totals.json` next to the config. The directory is made first: neither Python's
/// `totals_write_file` nor Rust's creates it.
#[test]
fn the_totals_file_option_names_the_file_written() {
    let dir = scratch("totals_file_option");
    let keep = dir.join("keep");
    fs::create_dir_all(&keep).expect("the keep dir creates");
    let named = keep.join("lifetime.json");
    let config = write_config(&dir);
    let mut obj: Value =
        serde_json::from_str(&fs::read_to_string(&config).expect("the config reads")).expect("the config is JSON");
    obj["server"]["totals-file"] = json!(named.to_string_lossy());
    fs::write(&config, serde_json::to_string_pretty(&obj).expect("the config is JSON")).expect("the config writes");
    let mut boot = Boot::over(&dir, &config);
    wait_health(&mut boot, BOOT_WAIT);
    let mut rig = Rig {
        dir: dir.clone(),
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt_a()}));
    assert_eq!(reply.status, 200, "the completion answers 200: {}", rig.boot.tails());
    let body = metrics_at(&rig.boot, rig.deadline, 1);
    assert_eq!(
        body["totals"]["requests"].as_u64(),
        Some(1),
        "one request counted: {}",
        body["totals"]
    );
    let saved: Value = serde_json::from_str(&fs::read_to_string(&named).expect("the named totals file reads"))
        .expect("the named totals file is JSON");
    assert_eq!(
        saved["requests"].as_u64(),
        Some(1),
        "the named file holds the request: {saved}"
    );
    assert!(
        !dir.join("config.totals.json").exists(),
        "the default totals file next to the config is not written when totals-file names one"
    );
    rig.ended();
}

/// (v) The server switch `totals-reset` (basalt v0.10.0's `--totals-reset`): at start-up the saved
/// `config.totals.json` moves to `config.totals.prev.json` and the counts start fresh, so a saved
/// file of 7 requests and one completion give `totals.requests` 1, not 8; the `.prev.json` keeps
/// the 7, and `config.totals.json` holds the fresh 1.
#[test]
fn the_totals_reset_switch_starts_the_counts_fresh() {
    let dir = scratch("totals_reset_switch");
    let config = write_config(&dir);
    let saved = json!({"since": 1_765_411_200, "requests": 7, "prompt": 1000, "reused": 10,
                       "written": 50, "prompt_ms": 1.5, "decode_ms": 2.5});
    fs::write(dir.join("config.totals.json"), saved.to_string()).expect("the saved totals file writes");
    let mut obj: Value =
        serde_json::from_str(&fs::read_to_string(&config).expect("the config reads")).expect("the config is JSON");
    obj["server"]["totals-reset"] = json!(true);
    fs::write(&config, serde_json::to_string_pretty(&obj).expect("the config is JSON")).expect("the config writes");
    let mut boot = Boot::over(&dir, &config);
    wait_health(&mut boot, BOOT_WAIT);
    let mut rig = Rig {
        dir: dir.clone(),
        boot,
        deadline: Instant::now() + TEST_BUDGET,
    };
    let reply = rig.completions(&json!({"model": ALIAS, "prompt": prompt_a()}));
    assert_eq!(reply.status, 200, "the completion answers 200: {}", rig.boot.tails());
    let body = metrics_at(&rig.boot, rig.deadline, 1);
    assert_eq!(
        body["totals"]["requests"].as_u64(),
        Some(1),
        "the reset started the count fresh (1, not 8): {}",
        body["totals"]
    );
    let prev: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("config.totals.prev.json")).expect("the .prev.json reads"))
            .expect("the .prev.json is JSON");
    assert_eq!(
        prev["requests"].as_u64(),
        Some(7),
        "the .prev.json keeps the saved 7: {prev}"
    );
    let fresh: Value =
        serde_json::from_str(&fs::read_to_string(dir.join("config.totals.json")).expect("the fresh totals file reads"))
            .expect("the fresh totals file is JSON");
    assert_eq!(
        fresh["requests"].as_u64(),
        Some(1),
        "the fresh file holds the one request: {fresh}"
    );
    rig.ended();
}
