//! Support for the `PK1a` pack tests: the synthetic pack writer (the layout of basalt @
//! 0db0a4faa `tools/model_file.py` 21-32: a 64-byte header `<8sIIQ40s`, the index of
//! `<64sQQ32s16s` entries inside the first 64 KiB, the sections after it), the temp dir the
//! tests write into, and the golden `tests/data/basalt_pk1/packs.json` the pack-gated parity
//! tests compare against.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::Value;

use flowtilla_engine::basalt::pack::{dialect_for, pack_info, sha256, Pack};

/// A minimal pack every test starts from: a meta section and the tokenizer vocabulary.
pub fn base_secs(meta: &[u8]) -> Vec<Sec<'_>> {
    vec![
        Sec {
            name: "meta",
            data: meta,
            digest: None,
        },
        Sec {
            name: "tokenizer/vocab.json",
            data: b"{}",
            digest: None,
        },
    ]
}

/// The meta with an empty `gguf_kv`, the least a pack can carry.
pub fn plain_meta() -> Vec<u8> {
    meta_json(None, serde_json::json!({}))
}

/// The `PackError` text of `Pack::open` on the pack at `path`.
pub fn open_text(path: &Path) -> String {
    match Pack::open(path) {
        Ok(_) => panic!("{} opened, a refusal was expected", path.display()),
        Err(err) => err.to_string(),
    }
}

/// The `PackError` text of `pack_info` on the pack at `path`.
pub fn info_text(path: &Path) -> String {
    match pack_info(&Pack::open(path).unwrap(), None) {
        Ok(_) => panic!("pack_info on {} succeeded, a refusal was expected", path.display()),
        Err(err) => err.to_string(),
    }
}

/// The `PackError` text of `dialect_for`.
pub fn dialect_text(arch: Option<&str>, template: Option<&str>, protocol: Option<&str>) -> String {
    match dialect_for(arch, template, protocol) {
        Ok(kind) => panic!("dialect_for answered {kind:?}, a refusal was expected"),
        Err(err) => err.to_string(),
    }
}

/// A template that writes thinking off as `<think></think>` (Qwen4's) and anything else when
/// thinking is on: what `is_qwen4_template` (basalt @ 0db0a4faa `serve/models/qwen4.py`
/// 136-142) recognises.
pub const QWEN4_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think></think>{% endif %}";

/// A template that writes thinking off with newlines (Qwen3.5's): not Qwen4's.
pub const QWEN35_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think>\n</think>{% endif %}";

/// The header window of a pack: the first 64 KiB hold the header and the section index
/// (basalt @ 0db0a4faa `tools/model_file.py` 27 `HEADER_BYTES`).
pub const HEADER_BYTES: usize = 65536;

/// One section to write: its name, its bytes, and the digest its index entry stores (`None`:
/// the real sha256 of the bytes).
pub struct Sec<'a> {
    pub name: &'a str,
    pub data: &'a [u8],
    pub digest: Option<[u8; 32]>,
}

/// The header fields a refusal test bends; everything else stays valid.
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

/// Write the pack at `path`: the header, the index inside the first 64 KiB, the sections right
/// after - the layout Python's `ModelWriter` writes and `ModelFile` reads
/// (basalt @ 0db0a4faa `tools/model_file.py` 21-32, 277-321).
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
    fs::write(path, &out).unwrap();
}

/// The meta section a synthetic pack carries: `name` when given, plus the `gguf_kv` the test
/// bends.
pub fn meta_json(name: Option<&str>, gguf_kv: Value) -> Vec<u8> {
    let mut meta = serde_json::Map::new();
    if let Some(name) = name {
        meta.insert("name".to_string(), Value::String(name.to_string()));
    }
    meta.insert("gguf_kv".to_string(), gguf_kv);
    serde_json::to_vec(&Value::Object(meta)).unwrap()
}

/// A fresh directory under the system temp dir for one test's packs; the test removes it.
pub fn temp_subdir(tag: &str) -> PathBuf {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "flowtilla-pk1a-{}-{}-{}",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::SeqCst),
        tag
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The entries of `dir`, sorted, as one string - the listing condition 1 compares.
pub fn list_dir(dir: &Path) -> String {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names.join("\n")
}

/// The golden `tests/data/basalt_pk1/packs.json`, generated by
/// `$BASALT_REF/.venv/bin/python -I tools/pk1_fixtures.py --pack PATH...`.
pub fn fixtures() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/basalt_pk1/packs.json");
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

/// The lower-case hex of `bytes`, Python's `bytes.hex()`.
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}
