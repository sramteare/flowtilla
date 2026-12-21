#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]
//! P4.7: the folder half of `serve/server.py::check_models` refuses a later
//! model alone when its replicas name a conversation folder already accepted
//! by an earlier model. The boot rig is `pk2_pack_boot/support.rs`; every
//! scratch path and HOME stays under the worktree's `logs/tmp`.

#[path = "pk2_pack_boot/support.rs"]
mod support;

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// Boot one config with the rig's synthetic HOME and engine binary.
fn boot_models(tag: &str, models: &Value) -> (PathBuf, Option<i32>, String) {
    boot_config(tag, &json!({"models": models}))
}

/// Boot a complete config, including engine words or profiles when a test needs them.
fn boot_config(tag: &str, config_value: &Value) -> (PathBuf, Option<i32>, String) {
    let dir = support::worktree_root().join("logs/tmp/pk2").join(tag);
    assert!(dir.is_dir(), "the test's scratch dir {} exists first", dir.display());
    let home = support::safe_home(tag);
    let decoy = support::xdg_decoy(tag);
    let config = dir.join("config.json");
    std::fs::write(&config, config_value.to_string()).unwrap_or_else(|why| panic!("the config writes: {why}"));
    let (code, err) = support::Boot::start(&dir, &config, &home, &decoy).wait();
    (home, code, err)
}

/// One Basalt config entry with the engine words in `extra`.
fn entry(pack: &Path, alias: &str, extra: Value) -> Value {
    let mut entry = serde_json::Map::new();
    entry.insert("model".to_string(), json!(pack.display().to_string()));
    entry.insert("backend".to_string(), json!("basalt"));
    entry.insert("alias".to_string(), json!(alias));
    if let Value::Object(map) = extra {
        for (key, value) in map {
            entry.insert(key, value);
        }
    }
    Value::Object(entry)
}

/// Write the tiny qwen4 pack used by the boot rig and return its path and meta.
fn write_pack_at(dir: &Path, name: &str) -> (PathBuf, Vec<u8>) {
    let meta = support::meta_json(
        Some("synthetic"),
        json!({"general.architecture": "qwen4exp", "tokenizer.chat_protocol": "qwen4"}),
    );
    let vocab = support::tok_file("vocab.json");
    let merges = support::tok_file("merges.txt");
    let token_type = support::tok_file("token_type.json");
    let tokenizer_json = support::tokenizer_json_with("qwen4");
    let secs = vec![
        support::Sec {
            name: "meta",
            data: &meta,
            digest: None,
        },
        support::Sec {
            name: "tokenizer/vocab.json",
            data: &vocab,
            digest: None,
        },
        support::Sec {
            name: "tokenizer/merges.txt",
            data: &merges,
            digest: None,
        },
        support::Sec {
            name: "tokenizer/token_type.json",
            data: &token_type,
            digest: None,
        },
        support::Sec {
            name: "tokenizer/tokenizer.json",
            data: &tokenizer_json,
            digest: None,
        },
    ];
    let path = dir.join(name);
    support::write_pack(&path, &support::Head::default(), &secs);
    (path, meta)
}

/// The complete `[server]` refusal line for one model, without tracing's prefix.
fn server_refusal<'a>(err: &'a str, model: &str) -> &'a str {
    let marker = format!("[server] error: model '{model}':");
    err.lines()
        .find_map(|line| line.find(&marker).map(|at| &line[at..]))
        .unwrap_or_else(|| panic!("the refusal for model {model} is present: {err}"))
}

/// Python: `serve/tests/test_router_startup.py::test_two_entries_cannot_share_a_name_or_a_conversation_folder`.
#[test]
fn two_models_sharing_a_conversation_folder_refuse_the_later_one() {
    let dir = support::scratch("clash-explicit");
    let (pack_a, _meta_a) = write_pack_at(&dir, "a.basalt");
    let (pack_b, _meta_b) = write_pack_at(&dir, "b.basalt");
    let shared = dir.join("shared");
    let words = json!({"conversation-cache-disk-mib": 100, "conversation-cache-dir": shared.display().to_string()});
    let models = json!([entry(&pack_a, "A", words.clone()), entry(&pack_b, "B", words)]);
    let (_home, _code, err) = boot_models("clash-explicit", &models);
    let expected = format!(
        "--config: B and A share the conversation folder {}: give each its own",
        shared.display()
    );
    assert_eq!(
        server_refusal(&err, "B"),
        format!("[server] error: model 'B': {expected}")
    );
    assert!(
        !err.contains("[server] error: model 'A':"),
        "the first model is not refused: {err}"
    );
}

/// Python: `serve/engine/modelfile.py::with_conversation_dir` supplies the
/// default folder when a disk budget is present and no folder is named.
#[test]
fn two_models_of_one_pack_clash_on_the_default_conversation_folder() {
    let dir = support::scratch("clash-default");
    let (pack, meta) = write_pack_at(&dir, "same.basalt");
    let models = json!([
        entry(&pack, "A", json!({"conversation-cache-disk-mib": 1})),
        entry(&pack, "B", json!({"conversation-cache-disk-mib": 1})),
    ]);
    let (home, _code, err) = boot_models("clash-default", &models);
    let default = home
        .join(".cache")
        .join("basalt")
        .join(support::cache_dir_name_of(&meta))
        .join("conversations");
    let expected = format!(
        "--config: B and A share the conversation folder {}: give each its own",
        default.display()
    );
    assert_eq!(
        server_refusal(&err, "B"),
        format!("[server] error: model 'B': {expected}")
    );
}

/// Python: `serve/server.py::check_models` ignores a folder when the disk-tier
/// string rule is false, so a zero budget never clashes.
#[test]
fn a_zero_disk_budget_never_clashes_on_a_shared_folder() {
    let dir = support::scratch("clash-zero");
    let (pack_a, _meta_a) = write_pack_at(&dir, "a.basalt");
    let (pack_b, _meta_b) = write_pack_at(&dir, "b.basalt");
    let shared = dir.join("shared");
    let words = json!({"conversation-cache-disk-mib": 0, "conversation-cache-dir": shared.display().to_string()});
    let models = json!([entry(&pack_a, "A", words.clone()), entry(&pack_b, "B", words)]);
    let (_home, _code, err) = boot_models("clash-zero", &models);
    assert!(
        !err.contains("share the conversation folder"),
        "a zero budget names no disk tier: {err}"
    );
    assert!(
        !err.contains("[server] error: model '"),
        "neither model is refused for the folder: {err}"
    );
}

/// The live-folder guard uses the same `folders::disk_tier` rule as
/// `serve/server.py::check_models`: a held folder with a zero budget is not
/// refused before the rig's expected eager-load failure.
#[test]
fn a_held_folder_with_a_zero_budget_is_not_refused() {
    let dir = support::scratch("held-zero");
    let (pack, _meta) = write_pack_at(&dir, "lf.basalt");
    let conv = dir.join("conv");
    let fifo = support::holder_fifo(&dir);
    let (pid, stdin) = support::spawn_holder(&conv, &fifo);
    eprintln!("p47: the real holder pid {pid} holds {}", conv.display());
    let guard = support::HolderGuard::new(pid, Some(stdin));
    let models = json!([entry(
        &pack,
        "lf",
        json!({"conversation-cache-disk-mib": 0, "conversation-cache-dir": conv.display().to_string()})
    )]);
    let (_home, _code, err) = boot_models("held-zero", &models);
    drop(guard);
    assert!(
        !err.contains("is in use by process"),
        "a zero budget names no disk tier: {err}"
    );
    assert!(
        err.contains("the eager start-up load failed for model lf"),
        "the start reaches the rig's eager-load failure: {err}"
    );
}

/// A generic adapter has no Basalt spawn, so its engine words do not claim a
/// conversation folder before a later Basalt model is checked.
#[test]
fn a_generic_model_first_does_not_claim_the_conversation_folder() {
    let dir = support::scratch("clash-generic-first");
    let (pack_b, _meta_b) = write_pack_at(&dir, "b.basalt");
    std::fs::write(dir.join("generic.gguf"), b"generic").unwrap();
    let shared = dir.join("shared");
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {
            "conversation-cache-disk-mib": 100,
            "conversation-cache-dir": shared.display().to_string()
        },
        "profiles": [{
            "name": "nowhere-child",
            "argv": ["/nowhere/child"],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"}
        }],
        "models": [
            {"model": "generic.gguf", "alias": "G", "backend": "openai_child", "profile": "nowhere-child"},
            entry(&pack_b, "B", json!({}))
        ]
    });
    let (_home, _code, err) = boot_config("clash-generic-first", &config);
    assert!(
        !err.contains("share the conversation folder"),
        "a generic model without a Basalt spawn must not hold the folder: {err}"
    );
}

/// A pool renders one launch per card, including its conversation-folder suffix.
#[test]
fn a_pool_claims_each_card_folder_and_refuses_the_later_model() {
    let dir = support::scratch("clash-pool-replicas");
    let (pack_a, _meta_a) = write_pack_at(&dir, "a.basalt");
    let (pack_b, _meta_b) = write_pack_at(&dir, "b.basalt");
    let shared = dir.join("shared");
    let later = shared.join("gpu-1");
    let models = json!([
        entry(
            &pack_a,
            "A",
            json!({
                "gpu": "0,1",
                "gpu-mode": "pool",
                "conversation-cache-disk-mib": 100,
                "conversation-cache-dir": shared.display().to_string()
            })
        ),
        entry(
            &pack_b,
            "B",
            json!({
                "conversation-cache-disk-mib": 100,
                "conversation-cache-dir": later.display().to_string()
            })
        )
    ]);
    let (_home, _code, err) = boot_models("clash-pool-replicas", &models);
    let expected = format!(
        "--config: B and A share the conversation folder {}: give each its own",
        later.display()
    );
    assert_eq!(
        server_refusal(&err, "B"),
        format!("[server] error: model 'B': {expected}")
    );
}

/// Placements are alternative launch plans for one model, not competing models.
#[test]
fn placements_sharing_one_folder_do_not_refuse_the_model() {
    let dir = support::scratch("clash-placements");
    let (pack, _meta) = write_pack_at(&dir, "p.basalt");
    let shared = dir.join("shared");
    let config = json!({
        "server": {"co-resident": true},
        "models": [
            entry(&pack, "B", json!({})),
            entry(&pack, "P", json!({
                "placements": [{"gpu": "0"}, {"gpu": "1"}],
                "conversation-cache-disk-mib": 100,
                "conversation-cache-dir": shared.display().to_string()
            }))
        ]
    });
    let (_home, _code, err) = boot_config("clash-placements", &config);
    assert!(
        err.contains("the eager start-up load failed for model B"),
        "the plain first model reaches the rig's expected eager-load failure: {err}"
    );
    assert!(
        !err.contains("share the conversation folder"),
        "two placements of one model do not compete for the folder: {err}"
    );
}
