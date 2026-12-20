//! `PK2` boot-test support: the synthetic pack writer (copied from
//! `crates/flowtilla-engine/tests/basalt_pk1_pack/support.rs` `write_pack`,
//! the layout of basalt @ 0db0a4faa `tools/model_file.py` 21-32), the
//! `logs/tmp/pk2` scratch dirs and the `HOME` guard (the test never touches
//! the real `$HOME/.cache/basalt`), the tiny qwen4 tokenizer files the packs
//! carry, the real-holder process of `PK1b`'s live-folder check, and the
//! `flowtilla` child rig.

use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use flowtilla_engine::basalt::pack::sha256;

/// The worktree root: `crates/flowtilla-server` two levels up.
pub fn worktree_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap_or_else(|why| panic!("the worktree root canonicalizes: {why}"))
}

/// A scratch dir of one test under `logs/tmp/pk2/<name>` (no `/tmp`; `logs/`
/// is git-ignored), emptied first.
pub fn scratch(name: &str) -> PathBuf {
    let dir = worktree_root().join("logs/tmp/pk2").join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the scratch dir creates under logs/tmp: {why}"));
    dir
}

/// The `HOME` one test boots with: a fresh dir under `logs/tmp/pk2/<name>/home`.
///
/// The HARD RULE (integrator, 2026-12-10): a test never creates, writes or
/// removes anything in the real `$HOME/.cache/basalt`. This helper PANICS before
/// booting unless the `HOME` it hands back is under the worktree's `logs/tmp`
/// and is not the process's own `HOME`. The caller passes it through the
/// child's env - never `std::env::set_var`.
pub fn safe_home(name: &str) -> PathBuf {
    // No `scratch` here: the test's own `scratch(name)` already wiped the
    // tree, and wiping it again would delete the packs written into it.
    let home = worktree_root().join("logs/tmp/pk2").join(name).join("home");
    fs::create_dir_all(&home).unwrap_or_else(|why| panic!("the HOME dir creates: {why}"));
    let canonical = home
        .canonicalize()
        .unwrap_or_else(|why| panic!("the HOME canonicalizes: {why}"));
    let tmp = worktree_root().join("logs/tmp");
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

/// A decoy `XDG_CACHE_HOME`: PK2 reads `HOME`, never XDG, so the cache folder
/// must land under the decoy's neighbour, never inside it.
pub fn xdg_decoy(name: &str) -> PathBuf {
    let dir = worktree_root().join("logs/tmp/pk2").join(name).join("xdg-decoy");
    fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the XDG decoy creates: {why}"));
    dir
}

/// One section to write: its name, its bytes, and the digest its index entry
/// stores (`None`: the real sha256 of the bytes).
pub struct Sec<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub digest: Option<[u8; 32]>,
}

/// The header fields a pack writer takes; everything else stays valid.
pub struct Head {
    pub magic: [u8; 8],
    pub version: u32,
    /// `None`: the number of sections written.
    pub n: Option<u32>,
    /// `None`: what the sections need.
    pub file_bytes: Option<u64>,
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
pub const HEADER_BYTES: usize = 65536;

/// Write the pack at `path`: the header, the index inside the first 64 KiB,
/// the sections right after - the layout Python's `ModelWriter` writes and
/// `ModelFile` reads (basalt @ 0db0a4faa `tools/model_file.py` 21-32,
/// 277-321), copied from the `PK1a` support.
pub fn write_pack(path: &Path, head: &Head, secs: &[Sec]) {
    let mut entries = Vec::new();
    let mut offset = HEADER_BYTES as u64;
    let mut body = Vec::new();
    for s in secs {
        let digest = s.digest.unwrap_or_else(|| sha256(s.data));
        entries.push((s.name, offset, s.data.len() as u64, digest));
        body.extend_from_slice(s.data);
        offset += s.data.len() as u64;
    }
    let n = head.n.unwrap_or_else(|| u32::try_from(entries.len()).unwrap());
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

/// The meta section a synthetic pack carries: `name` when given, plus the
/// `gguf_kv` the test bends (copied from the `PK1a` support).
pub fn meta_json(name: Option<&str>, gguf_kv: Value) -> Vec<u8> {
    let mut meta = serde_json::Map::new();
    if let Some(name) = name {
        meta.insert("name".to_string(), Value::String(name.to_string()));
    }
    meta.insert("gguf_kv".to_string(), gguf_kv);
    serde_json::to_vec(&Value::Object(meta)).unwrap()
}

/// A template that writes thinking off with newlines (Qwen3.5's): not Qwen4's.
pub const QWEN35_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think>\n</think>{% endif %}";

/// A small Muse Glimmer chat template (P5): any template that compiles is the
/// pack's own as far as the dialect and `render_of` are concerned (basalt @
/// v0.10.0, `serve/models/museglimmer.py` 274-275).
pub const GLIMMER_TEMPLATE: &str =
    "{{ bos_token }}{% for message in messages %}{{ message.role }}: {{ message.content }}{% endfor %}";

/// The tiny qwen4 tokenizer files (`tests/data/lc5b_tok/`, the byte alphabet
/// at ids 0..255 plus the six type-3 controls, one merge): the packs the boot
/// tests write carry them as their `tokenizer/*` sections.
pub fn tok_file(name: &str) -> Vec<u8> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/lc5b_tok")
        .join(name);
    fs::read(&path).unwrap_or_else(|why| panic!("the tokenizer file {} reads: {why}", path.display()))
}

/// The `tokenizer.json` naming `pre` (the pack's pre-tokenizer,
/// `basalt @ 0db0a4faa serve/server.py` 365).
pub fn tokenizer_json_with(pre: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({"pre": pre})).unwrap()
}

/// The cache folder name of one meta section: the first 16 hex of the sha256
/// the index STORES for it (basalt @ 0db0a4faa `serve/engine/modelfile.py`
/// 26-32 `cache_dir`; the writer stores the real digest, so the test's own
/// hash of the same bytes is the folder's name).
pub fn cache_dir_name_of(meta: &[u8]) -> String {
    hex(&sha256(meta))[..16].to_owned()
}

/// The lower-case hex of `bytes`, Python's `bytes.hex()`.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

/// The bound of one `flowtilla` child's whole run: the book is instant, the
/// eager load of a `/nowhere` engine answers at once, and a test that outlives
/// this fails instead of hanging.
const BOOT_WAIT: Duration = Duration::from_secs(60);

/// One started `flowtilla` child: its `HOME` and `XDG_CACHE_HOME`, its stderr
/// in a file, and a guard that ends it if the test ends first.
pub struct Boot {
    child: Child,
    err_log: PathBuf,
}

impl Boot {
    /// Start the binary over `config` with `HOME` = `home` and
    /// `XDG_CACHE_HOME` = `decoy` (the decoy proves XDG is not read), the
    /// engine binary `/nowhere/basalt` (a refused or a failed eager load,
    /// never a real engine), and stderr in `<dir>/flowtilla.err.log`. The
    /// port is `0`: the OS assigns it - these tests never query HTTP, and a
    /// guessed-free port would race the other boot tests for it.
    pub fn start(dir: &Path, config: &Path, home: &Path, decoy: &Path) -> Self {
        let err_log = dir.join("flowtilla.err.log");
        let err = fs::File::create(&err_log).unwrap_or_else(|why| panic!("the stderr log opens: {why}"));
        let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
            .arg("--config")
            .arg(config)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg("0")
            .arg("--engine-bin")
            .arg("/nowhere/basalt")
            .current_dir(dir)
            .env("HOME", home)
            .env("XDG_CACHE_HOME", decoy)
            .env("RUST_LOG", "info")
            .stdout(Stdio::null())
            .stderr(Stdio::from(err))
            .spawn()
            .unwrap_or_else(|why| panic!("the flowtilla binary spawns: {why}"));
        Self { child, err_log }
    }

    /// Wait (bounded) for the child to exit and answer its code and the whole
    /// stderr. A child still alive at the bound is killed and the wait fails
    /// by name.
    pub fn wait(mut self) -> (Option<i32>, String) {
        let until = Instant::now() + BOOT_WAIT;
        loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break (status.code(), self.read_err()),
                Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(50)),
                Ok(None) => {
                    let _ = Command::new("kill").args(["-9", &self.child.id().to_string()]).status();
                    panic!("the flowtilla child outlived the {} s bound", BOOT_WAIT.as_secs());
                }
                Err(why) => panic!("the flowtilla child is waited for: {why}"),
            }
        }
    }

    fn read_err(&mut self) -> String {
        let mut text = String::new();
        let mut file = fs::File::open(&self.err_log).unwrap_or_else(|why| panic!("the stderr log opens: {why}"));
        file.read_to_string(&mut text)
            .unwrap_or_else(|why| panic!("the stderr log reads: {why}"));
        text
    }
}

/// The fifo the holder's stdin is: created here, so [`spawn_holder`] can hand
/// it to the holder (the `PK1b` rig).
pub fn holder_fifo(root: &Path) -> PathBuf {
    let fifo = root.join("holder.stdin");
    let status = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap_or_else(|why| panic!("mkfifo runs: {why}"));
    assert!(status.success(), "mkfifo creates the holder's stdin fifo");
    fifo
}

/// A real holder of `conv` that is NOT a descendant of the `flowtilla` child
/// under test: an outer `sh` starts `sh -c 'read x' pk2-holder
/// --conversation-cache-dir "$0" <fifo & echo $!` in the background, echoes
/// the holder's pid and exits at once, so the holder reparents (copied from
/// `crates/flowtilla-engine/tests/basalt_pk1b_live_folder.rs`). Returns the
/// holder's pid and the fifo handle that keeps it blocked; the caller guards
/// both (kill by the exact pid, never by name).
pub fn spawn_holder(conv: &Path, fifo: &Path) -> (u32, std::fs::File) {
    let stdin = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(fifo)
        .unwrap_or_else(|why| panic!("the holder's stdin fifo opens: {why}"));
    let script = format!(
        "sh -c 'read x' pk2-holder --conversation-cache-dir \"$0\" <{} & echo $!",
        fifo.display()
    );
    let mut outer = Command::new("sh")
        .arg("-c")
        .arg(script)
        .arg(conv)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap_or_else(|why| panic!("the outer shell spawns: {why}"));
    let mut echoed = String::new();
    std::io::BufReader::new(
        outer
            .stdout
            .take()
            .unwrap_or_else(|| panic!("the outer shell has a stdout")),
    )
    .read_line(&mut echoed)
    .unwrap_or_else(|why| panic!("the echoed pid reads: {why}"));
    outer
        .wait()
        .unwrap_or_else(|why| panic!("the outer shell is reaped: {why}"));
    let pid: u32 = echoed
        .trim()
        .parse()
        .unwrap_or_else(|why| panic!("the holder's pid parses from {echoed:?}: {why}"));
    let conv_s = conv.display().to_string();
    let until = Instant::now() + Duration::from_secs(10);
    while !holder_ready(pid, &conv_s) {
        assert!(
            Instant::now() < until,
            "the holder pid {pid} never carries the flag and the folder"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    (pid, stdin)
}

/// True once `<proc>/<pid>/cmdline` carries `--conversation-cache-dir` whose
/// next word is `conv` - the shape `flag_value` reads.
pub fn holder_ready(pid: u32, conv: &str) -> bool {
    let Ok(raw) = fs::read(Path::new("/proc").join(pid.to_string()).join("cmdline")) else {
        return false;
    };
    let words: Vec<&str> = raw
        .split(|byte| *byte == 0)
        .filter_map(|word| std::str::from_utf8(word).ok())
        .collect();
    words
        .windows(2)
        .any(|pair| pair[0] == "--conversation-cache-dir" && pair[1] == conv)
}

/// The drop guard every real holder gets: an assertion failing below still
/// ends the holder on unwind, and the kill names the exact pid - never a
/// name, never pkill - and only while that pid is still the process it was
/// (copied from the `PK1b` rig; the identity check reads `/proc/<pid>/stat`'s
/// start time through the engine crate's own `tree::identity`).
pub struct HolderGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
    // Held, never read: dropping it would end the holder's `read` on its own,
    // before the kill has happened.
    _stdin: Option<std::fs::File>,
}

impl HolderGuard {
    pub fn new(pid: u32, stdin: Option<std::fs::File>) -> Self {
        Self {
            pid,
            identity: flowtilla_engine::process::tree::identity(pid),
            _stdin: stdin,
        }
    }
}

impl Drop for HolderGuard {
    fn drop(&mut self) {
        if self
            .identity
            .is_some_and(|id| flowtilla_engine::process::tree::identity(self.pid) == Some(id))
        {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}
