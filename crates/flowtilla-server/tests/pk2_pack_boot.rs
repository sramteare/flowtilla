#![allow(clippy::unwrap_used, clippy::expect_used)]
//! `PK2`: the Basalt models take tokenizer, dialect and cache dir from the
//! pack (plan row PK2; `docs/plan.md`).
//!
//! Each test writes a small synthetic pack at run time into
//! `logs/tmp/pk2/<test>/` (never a committed binary), boots the real
//! `flowtilla` binary over it with `HOME` under `logs/tmp/pk2` (the helper
//! panics unless that `HOME` is under the worktree's `logs/tmp` and is not
//! the process's own - the real `$HOME/.cache/basalt` is never touched), and
//! reads the start-up refusals or log lines off the child's stderr. The
//! Python the rules cite: `cache_root() = Path.home()/".cache"/"basalt"` and
//! `cache_dir = cache_root/<meta sha256 hex[:16]>` (`basalt @ 0db0a4faa,
//! serve/engine/modelfile.py` 26-32), `tokenizer missing: <names>`
//! (`serve/server.py` 428-431), `template = files["chat_template.jinja"]`
//! else the bundled one and `dialect_for(arch, template, chat_protocol)`
//! (`serve/server.py` 495-498).

#[path = "pk2_pack_boot/support.rs"]
mod support;

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use support::{Head, Sec};

/// What one synthetic pack carries: the meta's name and `gguf_kv`, the
/// `tokenizer.json` `pre`, the `chat_template.jinja` text, and the tokenizer
/// sections to OMIT from the tiny qwen4 set (`tests/data/lc5b_tok/`).
struct PackSpec<'a> {
    meta_name: Option<&'a str>,
    arch: Option<&'a str>,
    protocol: Option<&'a str>,
    template: Option<&'a str>,
    pre: Option<&'a str>,
    skip: &'a [&'a str],
    /// Further `gguf_kv` entries the test bends (P5: the Muse Glimmer encoder's
    /// `museglimmer.vision.block_count`, which the in-engine vision check reads).
    kv: &'a [(&'a str, Value)],
}

impl Default for PackSpec<'_> {
    fn default() -> Self {
        Self {
            meta_name: Some("synthetic"),
            arch: None,
            protocol: None,
            template: None,
            pre: Some("qwen4"),
            skip: &[],
            kv: &[],
        }
    }
}

/// Write one synthetic pack at `dir/<name>`: the meta section, the tiny
/// qwen4 tokenizer files (`tests/data/lc5b_tok/`) minus `spec.skip`, the
/// `tokenizer.json` naming `spec.pre` (absent when `None`), and the
/// `chat_template.jinja` when `spec.template` is given. Answers the pack's
/// path and the meta section's bytes (the cache folder name is the first 16
/// hex of the sha256 the index stores for them).
fn write_pack_at(dir: &Path, name: &str, spec: &PackSpec) -> (PathBuf, Vec<u8>) {
    let meta = support::meta_json(spec.meta_name, gguf_kv(spec));
    let vocab = support::tok_file("vocab.json");
    let merges = support::tok_file("merges.txt");
    let token_type = support::tok_file("token_type.json");
    let tokenizer_json = spec.pre.map(support::tokenizer_json_with);
    let template = spec.template.map(str::to_owned);
    let mut secs: Vec<Sec> = vec![Sec {
        name: "meta",
        data: &meta,
        digest: None,
    }];
    if !spec.skip.contains(&"vocab.json") {
        secs.push(Sec {
            name: "tokenizer/vocab.json",
            data: &vocab,
            digest: None,
        });
    }
    if !spec.skip.contains(&"merges.txt") {
        secs.push(Sec {
            name: "tokenizer/merges.txt",
            data: &merges,
            digest: None,
        });
    }
    if !spec.skip.contains(&"token_type.json") {
        secs.push(Sec {
            name: "tokenizer/token_type.json",
            data: &token_type,
            digest: None,
        });
    }
    if let Some(bytes) = &tokenizer_json {
        secs.push(Sec {
            name: "tokenizer/tokenizer.json",
            data: bytes,
            digest: None,
        });
    }
    if let Some(text) = &template {
        secs.push(Sec {
            name: "tokenizer/chat_template.jinja",
            data: text.as_bytes(),
            digest: None,
        });
    }
    let path = dir.join(name);
    support::write_pack(&path, &Head::default(), &secs);
    (path, meta)
}

/// The meta's `gguf_kv`: the architecture and the chat protocol the spec
/// names (the keys `pack_info` reads, `basalt @ 0db0a4faa,
/// serve/engine/modelfile.py` 108-110).
fn gguf_kv(spec: &PackSpec) -> Value {
    let mut kv = serde_json::Map::new();
    if let Some(arch) = spec.arch {
        kv.insert("general.architecture".to_string(), json!(arch));
    }
    if let Some(protocol) = spec.protocol {
        kv.insert("tokenizer.chat_protocol".to_string(), json!(protocol));
    }
    for (key, value) in spec.kv {
        kv.insert((*key).to_string(), value.clone());
    }
    Value::Object(kv)
}

/// One boot: the config over `pack` (the model's entry carries `alias` and
/// `extra`), the child started with `HOME` under `logs/tmp/pk2/<tag>` and an
/// `XDG_CACHE_HOME` decoy beside it, waited out. Answers the `HOME`, the exit
/// code and the whole stderr.
fn boot(tag: &str, pack: &Path, alias: &str, extra: Value) -> (PathBuf, Option<i32>, String) {
    let dir = worktree_logs_tmp().join("pk2").join(tag);
    assert!(dir.is_dir(), "the test's scratch dir {} exists first", dir.display());
    let home = support::safe_home(tag);
    let decoy = support::xdg_decoy(tag);
    let mut entry = serde_json::Map::new();
    entry.insert("model".to_string(), json!(pack.display().to_string()));
    entry.insert("backend".to_string(), json!("basalt"));
    entry.insert("alias".to_string(), json!(alias));
    if let Value::Object(map) = extra {
        for (key, value) in map {
            entry.insert(key, value);
        }
    }
    let config = dir.join("config.json");
    std::fs::write(&config, json!({"models": [Value::Object(entry)]}).to_string())
        .unwrap_or_else(|why| panic!("the config writes: {why}"));
    let (code, err) = support::Boot::start(&dir, &config, &home, &decoy).wait();
    (home, code, err)
}

/// The worktree's `logs/tmp`, where every pack, HOME and decoy lives.
fn worktree_logs_tmp() -> PathBuf {
    support::worktree_root().join("logs/tmp")
}

/// The cache folder Python names for one pack: `<HOME>/.cache/basalt/` + the
/// first 16 hex of the meta section's stored sha256 (`basalt @ 0db0a4faa,
/// serve/engine/modelfile.py` 26-32).
fn cache_folder(home: &Path, meta: &[u8]) -> PathBuf {
    home.join(".cache")
        .join("basalt")
        .join(support::cache_dir_name_of(meta))
}

/// The golden `crates/flowtilla-engine/tests/data/basalt_pk1/packs.json`
/// entry of one pack's base name.
fn packs_json_entry(base: &str) -> Value {
    let path = support::worktree_root().join("crates/flowtilla-engine/tests/data/basalt_pk1/packs.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|why| panic!("the packs.json reads: {why}"));
    let value: Value = serde_json::from_str(&text).unwrap_or_else(|why| panic!("the packs.json parses: {why}"));
    match value["packs"].get(base) {
        Some(entry) if !entry.is_null() => entry.clone(),
        _ => panic!("packs.json names no pack `{base}`"),
    }
}

/// A synthetic qwen4-protocol pack (arch `qwen4exp`, protocol `qwen4`,
/// `pre` qwen4) boots as Qwen4: the start-up log names the Qwen4 dialect for
/// the model, and the model's cache folder exists.
#[test]
fn a_qwen4_protocol_pack_boots_as_qwen4() {
    let dir = support::scratch("q4-boot");
    let spec = PackSpec {
        arch: Some("qwen4exp"),
        protocol: Some("qwen4"),
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "q4.basalt", &spec);
    let (home, _code, err) = boot("q4-boot", &pack, "q4", json!({}));
    assert!(
        err.contains("model q4: dialect qwen4,"),
        "the start-up log names the Qwen4 dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// A synthetic qwen35moe pack WITHOUT a qwen4 template (its template is
/// Qwen3.5's, which `is_qwen4_template` refuses) boots as Qwen: the start-up
/// log names the Qwen dialect for the model, and the model's cache folder
/// exists.
#[test]
fn a_qwen35moe_pack_without_a_qwen4_template_boots_as_qwen() {
    let dir = support::scratch("q35-boot");
    let spec = PackSpec {
        arch: Some("qwen35moe"),
        template: Some(support::QWEN35_TEMPLATE),
        pre: Some("qwen35"),
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "q35.basalt", &spec);
    let (home, _code, err) = boot("q35-boot", &pack, "q35", json!({}));
    assert!(
        err.contains("model q35: dialect qwen,"),
        "the start-up log names the Qwen dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// The cache folder is Python's rule and nothing else: `<HOME>/.cache/basalt/`
/// joined with the pack's `cache_dir_name` (the first 16 hex of the meta's
/// stored sha256), created and never removed - and `XDG_CACHE_HOME` is NOT
/// read (the decoy holds no `basalt` folder), nor is the old flowtilla-only
/// nesting (`<root>/flowtilla/basalt/...`) used any more.
#[test]
fn the_cache_folder_is_home_cache_basalt_and_the_packs_name_and_exists_after_boot() {
    let dir = support::scratch("cache-folder");
    let (pack, meta) = write_pack_at(
        &dir,
        "cf.basalt",
        &PackSpec {
            arch: Some("qwen4exp"),
            protocol: Some("qwen4"),
            ..PackSpec::default()
        },
    );
    let (home, _code, err) = boot("cache-folder", &pack, "cf", json!({}));
    let decoy = worktree_logs_tmp().join("pk2").join("cache-folder").join("xdg-decoy");
    let want = cache_folder(&home, &meta);
    assert!(want.is_dir(), "the cache folder {} exists after boot", want.display());
    assert_eq!(
        support::cache_dir_name_of(&meta).len(),
        16,
        "the folder name is the first 16 hex of the meta's sha256"
    );
    assert!(
        want.starts_with(home.join(".cache").join("basalt")),
        "the folder sits directly under HOME/.cache/basalt: {}",
        want.display()
    );
    assert!(
        !decoy.join("basalt").exists(),
        "XDG_CACHE_HOME is not read: the decoy {} holds no basalt folder",
        decoy.display()
    );
    assert!(
        !home.join(".cache").join("flowtilla").exists(),
        "the flowtilla-only nesting is gone: {}",
        home.join(".cache").join("flowtilla").display()
    );
    assert!(err.contains("model cf: dialect qwen4,"), "the pack booted: {err}");
}

/// A pack without `tokenizer/vocab.json` is refused at the start-up book,
/// naming the model: `pack_info` refuses a pack without the vocabulary with
/// Python's text (`serve/engine/modelfile.py` 66-67), and the Basalt arm
/// names the model and the error.
#[test]
fn a_pack_without_tokenizer_vocab_json_is_refused_naming_the_model() {
    let dir = support::scratch("no-vocab");
    let spec = PackSpec {
        skip: &["vocab.json"],
        ..PackSpec::default()
    };
    let (pack, _meta) = write_pack_at(&dir, "nv.basalt", &spec);
    let (_home, code, err) = boot("no-vocab", &pack, "nv", json!({}));
    assert_eq!(code, Some(2), "the refused start exits with the refusal code: {err}");
    assert!(err.contains("model nv"), "the refusal names the model: {err}");
    assert!(
        err.contains("no tokenizer sections"),
        "the refusal carries the pack error's words: {err}"
    );
}

/// A pack missing `merges.txt` is refused naming the model, with Python's
/// `tokenizer missing: <names>` (`serve/server.py` 428-431: the missing
/// `TOKENIZER_NEEDED` sections joined by ", ").
#[test]
fn a_pack_missing_merges_txt_is_refused_naming_the_model() {
    let dir = support::scratch("no-merges");
    let spec = PackSpec {
        skip: &["merges.txt"],
        ..PackSpec::default()
    };
    let (pack, _meta) = write_pack_at(&dir, "nm.basalt", &spec);
    let (_home, code, err) = boot("no-merges", &pack, "nm", json!({}));
    assert_eq!(code, Some(2), "the refused start exits with the refusal code: {err}");
    assert!(err.contains("model nm"), "the refusal names the model: {err}");
    assert!(
        err.contains("tokenizer missing: merges.txt"),
        "the refusal carries Python's missing-sections text: {err}"
    );
}

/// A pack of arch `inkling2` is refused naming the model, with the
/// `PackError`'s text: Python has a dialect for `inkling2` but this build
/// has not ported it yet (`serve/models/__init__.py::dialect_for`).
#[test]
fn a_pack_of_an_unported_architecture_is_refused_naming_the_model() {
    let dir = support::scratch("inkling2");
    let spec = PackSpec {
        arch: Some("inkling2"),
        ..PackSpec::default()
    };
    let (pack, _meta) = write_pack_at(&dir, "inkling2.basalt", &spec);
    let (_home, code, err) = boot("inkling2", &pack, "inkling2", json!({}));
    assert_eq!(code, Some(2), "the refused start exits with the refusal code: {err}");
    assert!(err.contains("model inkling2"), "the refusal names the model: {err}");
    assert!(
        err.contains("architecture 'inkling2' is not ported yet"),
        "the refusal carries the PackError's words: {err}"
    );
}

/// A synthetic `ernie55` pack boots as `ernie55` (the ERNIE 5.5 Flash
/// family): the start-up log names the `ernie55` dialect for the model,
/// the model's cache folder exists and the chat render builds off the
/// dialect's own renderer - the shaping kit builds off the pack's
/// tokenizer sections, so nothing is half-booted.
#[test]
fn a_ernie55_pack_boots_as_ernie55() {
    let dir = support::scratch("e55-boot");
    let spec = PackSpec {
        arch: Some("ernie55"),
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "e55.basalt", &spec);
    let (home, _code, err) = boot("e55-boot", &pack, "e55", json!({}));
    assert!(
        err.contains("model e55: dialect ernie55,"),
        "the start-up log names the ernie55 dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// A minimal Gemma 4-style template: the thinking switch over the messages,
/// enough for the render to compile at start-up (the boot test never renders).
const GEMMA4_TEMPLATE: &str = "{% if enable_thinking %}<|think|>{% else %}<|channel>thought\n<channel|>{% endif %}\n\
     {% for message in messages %}{{ message.role }}: {{ message.content }}\n{% endfor %}";

/// A synthetic `gemma4` pack boots as `Gemma4` (P4, the first of the plan's
/// "other model families"): the start-up log names the `Gemma4` dialect for
/// the model, the model's cache folder exists and the chat render builds off
/// the pack's own template - the shaping kit builds off the pack's tokenizer
/// sections, so nothing is half-booted. (A real `gemma4` pack's `pre` is the
/// Python's `SentencePiece` path, `tools/tokenizer.py` 88, which the tokenizer
/// port refuses until that path lands; the synthetic pack rides the tiny
/// qwen4 tokenizer the other boots use.)
#[test]
fn a_gemma4_pack_boots_as_gemma4() {
    let dir = support::scratch("g4-boot");
    let spec = PackSpec {
        arch: Some("gemma4"),
        template: Some(GEMMA4_TEMPLATE),
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "g4.basalt", &spec);
    let (home, _code, err) = boot("g4-boot", &pack, "g4", json!({}));
    assert!(
        err.contains("model g4: dialect gemma4,"),
        "the start-up log names the Gemma4 dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// A synthetic `deepseek41` pack boots as `DeepSeek41` (`PK3b`, plan row):
/// the start-up log names the `DeepSeek41` dialect for the model, and the
/// model's cache folder exists - the shaping kit builds off the pack's
/// tokenizer sections, so nothing is half-booted and `PK3a`'s refusal is
/// gone.
#[test]
fn a_deepseek41_pack_boots_as_deepseek41() {
    let dir = support::scratch("ds41-boot");
    let spec = PackSpec {
        arch: Some("deepseek41"),
        pre: Some("joyai-llm"),
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "ds41.basalt", &spec);
    let (home, _code, err) = boot("ds41-boot", &pack, "ds41", json!({}));
    assert!(
        err.contains("model ds41: dialect deepseek41,"),
        "the start-up log names the DeepSeek41 dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// A synthetic `museglimmer` pack (arch `museglimmer`, `pre` `museglimmer`, a
/// small chat template) boots as `MuseGlimmer`: the start-up log names the
/// `MuseGlimmer` dialect for the model and the model's cache folder exists -
/// the shaping kit builds off the pack's tokenizer sections, so nothing is
/// half-booted.
#[test]
fn a_museglimmer_pack_boots_as_museglimmer() {
    let dir = support::scratch("mg-boot");
    let spec = PackSpec {
        arch: Some("museglimmer"),
        pre: Some("museglimmer"),
        template: Some(support::GLIMMER_TEMPLATE),
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "mg.basalt", &spec);
    let (home, _code, err) = boot("mg-boot", &pack, "mg", json!({}));
    assert!(
        err.contains("model mg: dialect museglimmer,"),
        "the start-up log names the MuseGlimmer dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// The Muse Glimmer dialect encodes images IN the engine (basalt @ v0.10.0
/// `serve/engine/modelfile.py` 125-131), so a sidecar mode is refused at the
/// start-up book with Python's text, naming the model: `--vision cpu` cannot
/// encode in the engine.
#[test]
fn a_museglimmer_pack_with_a_sidecar_vision_is_refused_naming_the_mode() {
    let dir = support::scratch("mg-cpu");
    let spec = PackSpec {
        arch: Some("museglimmer"),
        pre: Some("museglimmer"),
        template: Some(support::GLIMMER_TEMPLATE),
        ..PackSpec::default()
    };
    let (pack, _meta) = write_pack_at(&dir, "mg.basalt", &spec);
    let (_home, code, err) = boot("mg-cpu", &pack, "mg", json!({"vision": "cpu"}));
    assert_eq!(code, Some(2), "the refused start exits with the refusal code: {err}");
    assert!(err.contains("model mg"), "the refusal names the model: {err}");
    assert!(
        err.contains("this model's images are encoded in the engine: --vision dynamic, not cpu"),
        "the refusal carries Python's words naming the mode: {err}"
    );
}

/// `--vision dynamic` on a Muse Glimmer pack whose `gguf_kv` holds no
/// `museglimmer.vision.block_count`: the file carries no image encoder, and the
/// start is refused with Python's text (`serve/engine/modelfile.py` 128-130).
#[test]
fn a_museglimmer_pack_with_dynamic_vision_and_no_encoder_is_refused() {
    let dir = support::scratch("mg-noencoder");
    let spec = PackSpec {
        arch: Some("museglimmer"),
        pre: Some("museglimmer"),
        template: Some(support::GLIMMER_TEMPLATE),
        ..PackSpec::default()
    };
    let (pack, _meta) = write_pack_at(&dir, "mg.basalt", &spec);
    let (_home, code, err) = boot("mg-noencoder", &pack, "mg", json!({"vision": "dynamic"}));
    assert_eq!(code, Some(2), "the refused start exits with the refusal code: {err}");
    assert!(err.contains("model mg"), "the refusal names the model: {err}");
    assert!(
        err.contains("this model file has no image encoder; drop --vision"),
        "the refusal carries Python's words: {err}"
    );
}

/// The same pack WITH the encoder's block count in `gguf_kv`
/// (`museglimmer.vision.block_count`) boots on `--vision dynamic`: the engine
/// holds the tower, so the check passes and the model launches.
#[test]
fn a_museglimmer_pack_with_dynamic_vision_and_the_encoder_key_boots() {
    let dir = support::scratch("mg-encoder");
    let spec = PackSpec {
        arch: Some("museglimmer"),
        pre: Some("museglimmer"),
        template: Some(support::GLIMMER_TEMPLATE),
        kv: &[("museglimmer.vision.block_count", json!(50))],
        ..PackSpec::default()
    };
    let (pack, meta) = write_pack_at(&dir, "mg.basalt", &spec);
    let (home, _code, err) = boot("mg-encoder", &pack, "mg", json!({"vision": "dynamic"}));
    assert!(
        err.contains("model mg: dialect museglimmer,"),
        "the start-up log names the MuseGlimmer dialect for the model: {err}"
    );
    assert!(
        cache_folder(&home, &meta).is_dir(),
        "the model's cache folder {} exists after boot",
        cache_folder(&home, &meta).display()
    );
}

/// With `FLOWTILLA_QWEN4_PACK` set to a real Qwen4 pack, that pack boots with
/// the dialect and the cache folder name `packs.json` names for its base name;
/// without the variable the test returns early printing why (the real packs
/// are never committed).
#[test]
fn the_qwen4_pack_env_boot_matches_the_packs_json() {
    let Some(pack) = env_pack("FLOWTILLA_QWEN4_PACK") else {
        eprintln!("pk2: FLOWTILLA_QWEN4_PACK is not set: the real Qwen4 pack boot skips");
        return;
    };
    let golden = packs_json_entry(&base_name(&pack));
    assert_eq!(golden["dialect"].as_str(), Some("Qwen4"), "the golden names Qwen4");
    boot_real_pack("q4-env", &pack, "q4e", &golden);
}

/// With `FLOWTILLA_QWEN38_PACK` set to a real Qwen3.8 pack, that pack boots
/// with the dialect and the cache folder name `packs.json` names for its base
/// name; without the variable the test returns early printing why.
#[test]
fn the_qwen38_pack_env_boot_matches_the_packs_json() {
    let Some(pack) = env_pack("FLOWTILLA_QWEN38_PACK") else {
        eprintln!("pk2: FLOWTILLA_QWEN38_PACK is not set: the real Qwen3.8 pack boot skips");
        return;
    };
    let golden = packs_json_entry(&base_name(&pack));
    assert_eq!(golden["dialect"].as_str(), Some("Qwen"), "the golden names Qwen");
    boot_real_pack("q38-env", &pack, "q38e", &golden);
}

/// With `FLOWTILLA_DEEPSEEK41_PACK` set to a real DeepSeek-V4.1 pack, that
/// pack boots as `DeepSeek41` (`PK3b`'s done-when) with the dialect and the
/// cache folder name `packs.json` names for its base name; without the
/// variable the test returns early printing why (the real packs are never
/// committed).
#[test]
fn the_deepseek41_pack_env_boot_matches_the_packs_json() {
    let Some(pack) = env_pack("FLOWTILLA_DEEPSEEK41_PACK") else {
        eprintln!("pk2: FLOWTILLA_DEEPSEEK41_PACK is not set: the real DeepSeek41 pack boot skips");
        return;
    };
    let golden = packs_json_entry(&base_name(&pack));
    assert_eq!(
        golden["dialect"].as_str(),
        Some("DeepSeek41"),
        "the golden names DeepSeek41"
    );
    boot_real_pack("ds41-env", &pack, "ds41e", &golden);
}

/// The shared body of the two env-gated boots: the dialect line names the
/// golden dialect and the cache folder is `<HOME>/.cache/basalt/` + the
/// golden `cache_dir_name`, and exists after boot.
fn boot_real_pack(tag: &str, pack: &Path, alias: &str, golden: &Value) {
    let _dir = support::scratch(tag);
    let (home, code, err) = boot(tag, pack, alias, json!({}));
    let dialect = match golden["dialect"]
        .as_str()
        .unwrap_or_else(|| panic!("the golden names a dialect"))
    {
        // `packs.json` names the dialect by its Python name; the start-up
        // log prints the registry family's `spec().name`.
        "DeepSeek41" => "deepseek41",
        "Qwen4" => "qwen4",
        "Qwen" => "qwen",
        other => panic!("the golden names an unexpected dialect {other}"),
    };
    let folder = golden["cache_dir_name"]
        .as_str()
        .unwrap_or_else(|| panic!("the golden names a cache_dir_name"));
    assert!(
        err.contains(&format!("model {alias}: dialect {dialect},")),
        "the start-up log names the golden dialect {dialect} for the model: {err}"
    );
    let want = home.join(".cache").join("basalt").join(folder);
    assert!(
        want.is_dir(),
        "the cache folder {} (the golden `{folder}`) exists after boot (exit {code:?}): {err}",
        want.display()
    );
}

/// The environment's pack path, `None` when unset or blank.
fn env_pack(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// The pack's base name, the key `packs.json` carries it under.
fn base_name(pack: &Path) -> String {
    pack.file_name().map_or_else(
        || panic!("the pack {} has a base name", pack.display()),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// A pack whose conversation folder (`<HOME>/.cache/basalt/<cache_dir_name>/conversations`,
/// the model's words carry `--conversation-cache-disk-mib 1`) is held by
/// another live process is refused by `PK1b`'s live-folder check
/// (`crates/flowtilla-engine/src/basalt/backend/folders.rs`
/// `refuse_live_folder`): the eager load fails with the check's text naming
/// the model's conversation folder, and the server stops with the failed-load
/// code instead of serving.
#[test]
fn a_conversation_folder_held_by_a_live_process_is_refused_naming_the_model() {
    let dir = support::scratch("live-folder");
    let (pack, meta) = write_pack_at(
        &dir,
        "lf.basalt",
        &PackSpec {
            arch: Some("qwen4exp"),
            protocol: Some("qwen4"),
            ..PackSpec::default()
        },
    );
    let home = support::safe_home("live-folder");
    let conv = cache_folder(&home, &meta).join("conversations");
    // The holder is up BEFORE the server boots, so the check meets a holder
    // that is already there; it names the very folder the model's words will
    // carry once `with_conversation_dir` adds it.
    let fifo = support::holder_fifo(&dir);
    let (pid, stdin) = support::spawn_holder(&conv, &fifo);
    eprintln!("pk2: the real holder pid {pid} holds {}", conv.display());
    let guard = support::HolderGuard::new(pid, Some(stdin));
    let (_home, _code, err) = boot("live-folder", &pack, "lf", json!({"conversation-cache-disk-mib": 1}));
    drop(guard);
    let refusal = err
        .lines()
        .find(|line| line.contains("the eager start-up load failed for model"))
        .unwrap_or_else(|| panic!("the live-folder check refused the start: {err}"));
    assert!(
        refusal.contains(&conv.display().to_string()),
        "the refusal line names the model's conversation folder {}: {refusal}",
        conv.display()
    );
    assert!(
        refusal.contains("model lf"),
        "the refusal line itself names the model: {refusal}"
    );
}
