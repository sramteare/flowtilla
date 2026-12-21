#[path = "boot_port.rs"]
mod boot_port;
#[path = "proc_guard.rs"]
pub(crate) mod proc_guard;

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use flowtilla_engine::basalt::pack::sha256;
use serde_json::json;

pub const TEST_BUDGET: Duration = Duration::from_secs(100);
pub const BOOT_WAIT: Duration = Duration::from_secs(45);
pub const STOP_WAIT: Duration = Duration::from_secs(20);
pub const READ_WAIT: Duration = Duration::from_secs(30);
pub const CTX: i64 = 65536;
pub const ALIAS: &str = "fake";
pub const SLOTS: i64 = 2;

/// Create a fresh scratch directory under the worktree's `logs/` tree.
///
/// # Panics
///
/// Panics when the directory cannot be created.
#[must_use]
pub fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/graceful_stop_bin")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn tee() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../flowtilla-engine/tests/basalt_la4/tee_engine.py")
}

fn quit_delay_engine() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/graceful_stop/quit_delay_engine.py")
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
    let script = if extra.iter().any(|word| word == "--quit-delay") {
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{wrapper}\" \"$@\" --max-running {slots} --ready {ctx} {extras}\n",
            argv = argv_log.display(),
            wrapper = quit_delay_engine().display(),
            slots = SLOTS,
            ctx = CTX,
            extras = extras,
        )
    } else {
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"--list-flags\" ]; then printf '%s\\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi\nprintf '%s\\n' \"$@\" > \"{argv}\"\nexec python3 \"{tee}\" --record \"{rec}\" --hold-gen \"{hold}\" \"$@\" --max-running {slots} --ready {ctx} {extras}\n",
            argv = argv_log.display(),
            tee = tee().display(),
            rec = rec.display(),
            hold = hold.display(),
            slots = SLOTS,
            ctx = CTX,
            extras = extras,
        )
    };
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

pub struct Boot {
    pub child: Child,
    pub port: u16,
    pub out_log: PathBuf,
    pub err_log: PathBuf,
}

impl Boot {
    /// Start the fake-engine server on loopback.
    ///
    /// # Panics
    ///
    /// Panics when the scratch files or child process cannot be started.
    #[must_use]
    pub fn start(dir: &Path, engine_extra: &[String], cli_extra: &[String]) -> Self {
        Self::start_on_host(dir, engine_extra, cli_extra, "127.0.0.1")
    }

    /// Start the fake-engine server on `host`.
    ///
    /// # Panics
    ///
    /// Panics when the scratch files or child process cannot be started.
    #[must_use]
    pub fn start_on_host(dir: &Path, engine_extra: &[String], cli_extra: &[String], host: &str) -> Self {
        proc_guard::become_subreaper();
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
                    .arg(host)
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

    #[must_use]
    pub fn tails(&self) -> String {
        format!(
            "stdout tail:\n{}\nstderr tail:\n{}",
            tail(&self.out_log),
            tail(&self.err_log)
        )
    }
}

impl Drop for Boot {
    fn drop(&mut self) {
        proc_guard::end_tree(proc_guard::REAP_WAIT);
        let _ = self.child.try_wait();
    }
}
