//! The settings and engine-word tests of the `PK1a` pack suite (split out of
//! `tests/basalt_pk1_pack.rs` to keep it under the 400-line bound): the `PackInfo` the pack
//! carries - cache dir name, tokenizer sections, model name, sampling, chat protocol - and
//! `with_conversation_dir`, against basalt @ 0db0a4faa `serve/engine/modelfile.py` 26-69 and
//! 95-118.

use std::fs;
use std::path::Path;

use serde_json::json;

use super::support::{base_secs, info_text, meta_json, plain_meta, temp_subdir, write_pack, Head, Sec};
use flowtilla_engine::basalt::pack::{cache_dir, pack_info, with_conversation_dir, Pack};

#[test]
fn cache_dir_name_is_the_stored_digest_prefix_even_when_the_bytes_differ() {
    let dir = temp_subdir("cachedir");
    let path = dir.join("stored.basalt");
    // Python reads the digest STORED in the index, not one it computes
    // (basalt @ 0db0a4faa `serve/engine/modelfile.py` 26-32).
    let meta = plain_meta();
    write_pack(
        &path,
        &Head::default(),
        &[
            Sec {
                name: "meta",
                data: &meta,
                digest: Some([0xABu8; 32]),
            },
            Sec {
                name: "tokenizer/vocab.json",
                data: b"{}",
                digest: None,
            },
        ],
    );
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    assert_eq!(info.cache_dir_name, "abababababababab");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn cache_dir_is_the_root_joined_with_the_stored_prefix() {
    let dir = temp_subdir("join");
    let path = dir.join("valid.basalt");
    write_pack(&path, &Head::default(), &base_secs(&plain_meta()));
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    let root = dir.join("cache-root");
    assert_eq!(cache_dir(&root, &info), root.join(&info.cache_dir_name));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn pack_info_refuses_a_pack_without_tokenizer_vocab() {
    let dir = temp_subdir("novocab");
    let path = dir.join("novocab.basalt");
    let meta = plain_meta();
    write_pack(
        &path,
        &Head::default(),
        &[
            Sec {
                name: "meta",
                data: &meta,
                digest: None,
            },
            Sec {
                name: "tokenizer/merges.txt",
                data: b"m",
                digest: None,
            },
        ],
    );
    assert_eq!(info_text(&path), format!("{}: no tokenizer sections", path.display()));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn optional_tokenizer_sections_are_skipped() {
    let dir = temp_subdir("optional");
    let path = dir.join("optional.basalt");
    let meta = plain_meta();
    write_pack(
        &path,
        &Head::default(),
        &[
            Sec {
                name: "meta",
                data: &meta,
                digest: None,
            },
            Sec {
                name: "tokenizer/vocab.json",
                data: b"{}",
                digest: None,
            },
            Sec {
                name: "tokenizer/merges.txt",
                data: b"m",
                digest: None,
            },
        ],
    );
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    let names: Vec<&str> = info.tokenizer.keys().map(String::as_str).collect();
    assert_eq!(names, ["merges.txt", "vocab.json"]);
    assert_eq!(info.tokenizer["vocab.json"], b"{}".to_vec());
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn model_name_is_the_alias_when_given() {
    let dir = temp_subdir("alias");
    let path = dir.join("alias.basalt");
    write_pack(
        &path,
        &Head::default(),
        &base_secs(&meta_json(Some("Real Name"), json!({}))),
    );
    let info = pack_info(&Pack::open(&path).unwrap(), Some("My Alias")).unwrap();
    assert_eq!(info.model_name, "My Alias");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn model_name_is_basalt_without_a_name_or_alias() {
    let dir = temp_subdir("fallback");
    let no_name = dir.join("no-name.basalt");
    write_pack(&no_name, &Head::default(), &base_secs(&plain_meta()));
    assert_eq!(
        pack_info(&Pack::open(&no_name).unwrap(), None).unwrap().model_name,
        "basalt"
    );
    // An empty name falls through, as Python's `or` does
    // (basalt @ 0db0a4faa `serve/engine/modelfile.py` 95-118).
    let empty_name = dir.join("empty-name.basalt");
    write_pack(
        &empty_name,
        &Head::default(),
        &base_secs(&meta_json(Some(""), json!({}))),
    );
    assert_eq!(
        pack_info(&Pack::open(&empty_name).unwrap(), None).unwrap().model_name,
        "basalt"
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sampling_shortens_the_float32_and_keeps_the_ints() {
    let dir = temp_subdir("sampling");
    let path = dir.join("sampling.basalt");
    let kv = json!({"general.sampling.temp": 0.949_999_988_079_071_f64,
                    "general.sampling.top_p": 0.9_f64,
                    "general.sampling.top_k": 40});
    write_pack(&path, &Head::default(), &base_secs(&meta_json(None, kv)));
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    let sampling = serde_json::Value::Object(info.sampling.clone());
    assert_eq!(sampling, json!({"temperature": 0.95, "top_p": 0.9, "top_k": 40}));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn protocol_from_the_pre_tokenizer() {
    let dir = temp_subdir("protocol");
    let path = dir.join("protocol.basalt");
    let kv = json!({"tokenizer.ggml.pre": "qwen4"});
    write_pack(&path, &Head::default(), &base_secs(&meta_json(None, kv)));
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    assert_eq!(info.chat_protocol.as_deref(), Some("qwen4"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn protocol_key_wins_over_the_pre_tokenizer() {
    let dir = temp_subdir("keywins");
    let path = dir.join("keywins.basalt");
    let kv = json!({"tokenizer.chat_protocol": "openai", "tokenizer.ggml.pre": "qwen4"});
    write_pack(&path, &Head::default(), &base_secs(&meta_json(None, kv)));
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    assert_eq!(info.chat_protocol.as_deref(), Some("openai"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn conversation_dir_is_added_when_the_budget_is_above_zero() {
    let cdir = Path::new("/cache/model");
    let words = vec![
        "--model".to_string(),
        "m.basalt".to_string(),
        "--conversation-cache-disk-mib".to_string(),
        "512".to_string(),
    ];
    assert_eq!(
        with_conversation_dir(words, cdir),
        [
            "--model",
            "m.basalt",
            "--conversation-cache-disk-mib",
            "512",
            "--conversation-cache-dir",
            "/cache/model/conversations"
        ]
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<String>>()
    );
}

#[test]
fn conversation_dir_is_not_added_when_a_dir_is_named() {
    let words = vec![
        "--conversation-cache-disk-mib".to_string(),
        "512".to_string(),
        "--conversation-cache-dir".to_string(),
        "/elsewhere".to_string(),
    ];
    assert_eq!(with_conversation_dir(words.clone(), Path::new("/cache/model")), words);
}

#[test]
fn conversation_dir_is_not_added_when_the_budget_is_zero() {
    let words = vec!["--conversation-cache-disk-mib".to_string(), "0".to_string()];
    assert_eq!(with_conversation_dir(words.clone(), Path::new("/cache/model")), words);
}

#[test]
fn the_last_conversation_budget_word_wins() {
    // The engine's parser lets a later flag win (basalt @ 0db0a4faa `serve/engine/flags.py`
    // 5-13 `flag_index`), so the last `--conversation-cache-disk-mib` is the budget.
    let zero_last = vec![
        "--conversation-cache-disk-mib".to_string(),
        "512".to_string(),
        "--conversation-cache-disk-mib".to_string(),
        "0".to_string(),
    ];
    assert_eq!(
        with_conversation_dir(zero_last.clone(), Path::new("/cache/model")),
        zero_last
    );
    let big_last = vec![
        "--conversation-cache-disk-mib".to_string(),
        "0".to_string(),
        "--conversation-cache-disk-mib".to_string(),
        "512".to_string(),
    ];
    assert_eq!(
        with_conversation_dir(big_last, Path::new("/cache/model")),
        vec![
            "--conversation-cache-disk-mib",
            "0",
            "--conversation-cache-disk-mib",
            "512",
            "--conversation-cache-dir",
            "/cache/model/conversations"
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<String>>()
    );
}

/// An empty `tokenizer.chat_protocol` falls through to the pre-tokenizer, as Python's `or` does
/// (basalt @ 0db0a4faa `serve/models/__init__.py` 15: `kv.get(KEY) or PROTOCOL_PRETOKENIZERS.get(...)`).
#[test]
fn an_empty_protocol_key_falls_through_to_the_pre_tokenizer() {
    let dir = temp_subdir("emptykey");
    let path = dir.join("emptykey.basalt");
    let kv = json!({"tokenizer.chat_protocol": "", "tokenizer.ggml.pre": "qwen4"});
    write_pack(&path, &Head::default(), &base_secs(&meta_json(None, kv)));
    let info = pack_info(&Pack::open(&path).unwrap(), None).unwrap();
    assert_eq!(info.chat_protocol.as_deref(), Some("qwen4"));
    fs::remove_dir_all(&dir).unwrap();
}

/// A meta section whose index entry claims more than the 256 MiB cap is refused before anything
/// is read or allocated. The pack is a valid one whose meta size is rewritten in the index (the
/// first entry: header 64 bytes, then `name[64] offset u64 size u64`, basalt @ 0db0a4faa
/// `tools/model_file.py` 28-29) and whose file is grown sparsely so the bounds checks pass.
#[test]
fn a_meta_section_over_the_cap_is_refused() {
    let dir = temp_subdir("bigmeta");
    let path = dir.join("bigmeta.basalt");
    write_pack(&path, &Head::default(), &base_secs(&plain_meta()));
    let size: u64 = (256 << 20) + 1;
    let total = 65536 + size + 64;
    let mut bytes = fs::read(&path).unwrap();
    bytes[16..24].copy_from_slice(&total.to_le_bytes());
    bytes[64 + 72..64 + 80].copy_from_slice(&size.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(total)
        .unwrap();
    let text = info_text(&path);
    assert!(
        text.contains("section 'meta' is 268435457 bytes, over the 268435456"),
        "the cap refuses the meta section: {text}"
    );
    fs::remove_dir_all(&dir).unwrap();
}
