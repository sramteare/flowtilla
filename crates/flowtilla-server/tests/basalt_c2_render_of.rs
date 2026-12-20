#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]
//! C2a1: `qwen4_render_of` builds the chat render for a Qwen4 pack only, the
//! way Python picks the dialect per model from the pack (`basalt @ 0db0a4faa,
//! serve/server.py` 494-498): the pack's `chat_template.jinja` when it has one
//! - the bundled template is not a Qwen4 one, so a pack without the section
//!   decides exactly as if `template` were `None` - then
//!   `dialect_for(arch, template, chat_protocol)`.
//!
//! The packs are written under `logs/tmp/basalt_c2_render_of` (no `/tmp`;
//! `logs/` is git-ignored) by a minimal copy of the writer of
//! `crates/flowtilla-engine/tests/basalt_pk1_pack/support.rs` - that file's
//! `temp_subdir` writes under the system temp dir and its other helpers stay
//! dead in this test, so only `write_pack`'s layout, `meta_json` and
//! `QWEN4_TEMPLATE` are carried here. The tokenizer is the tiny qwen4 dir the
//! S binary tests use (`tests/data/lc5b_tok`), loaded the way `qwen4_shape_model`
//! loads it.
//!
//! P5 adds the two `MuseGlimmer` cases (f) and (g) through `render_of` - the
//! by-dialect picker `basalt_backend` uses - next to these `qwen4_render_of`
//! ones: a `museglimmer` pack with a template gets the `MuseGlimmer` render over
//! that template, and one without gets no render.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use flowtilla_engine::basalt::pack;
use flowtilla_engine::basalt::render::RenderTemplate;
use flowtilla_engine::shaping::AnswerRoom;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::parse::CALL_START;
use flowtilla_server::basalt_kit::{qwen4_render_of, qwen4_shape_model, render_of, KitSettings};
use serde_json::json;

/// The header window of a pack: the first 64 KiB hold the header and the
/// section index (`basalt @ 0db0a4faa, tools/model_file.py` 27
/// `HEADER_BYTES`; `support.rs`'s `HEADER_BYTES`).
const HEADER_BYTES: usize = 65536;

/// A template that writes thinking off as `<think></think>` (Qwen4's): what
/// `is_qwen4_template` (`basalt @ 0db0a4faa, serve/models/qwen4.py` 136-142)
/// recognises (`support.rs`'s `QWEN4_TEMPLATE`).
const QWEN4_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think></think>{% endif %}";

/// A small Muse Glimmer chat template: any template that compiles is the pack's
/// own as far as `render_of` is concerned (basalt @ v0.10.0,
/// `serve/models/museglimmer.py` 274-275 compiles the pack's source).
const GLIMMER_TEMPLATE: &str =
    "{{ bos_token }}{% for message in messages %}{{ message.role }}: {{ message.content }}{% endfor %}";

/// The scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored), the pattern `basalt_s_binary.rs`'s `scratch` uses.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_c2_render_of")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The tiny qwen4 tokenizer dir the kit and the S binary tests use
/// (`tests/data/lc5b_tok`, the pattern `basalt_s_binary.rs`'s `tokenizer` uses).
fn tokenizer_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lc5b_tok")
}

/// The kit's unit settings (`lc5b_basalt_kit.rs`'s `settings`).
fn kit_settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
    }
}

/// The tokenizer sections keyed by file name, the shape `PackInfo.tokenizer`
/// carries (`basalt_kit::qwen4_shape_model` takes `&BTreeMap<String, Vec<u8>>`).
/// Built from the files of `tokenizer_dir()`.
fn tokenizer_sections() -> BTreeMap<String, Vec<u8>> {
    const SECTIONS: [&str; 4] = ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"];
    let dir = tokenizer_dir();
    let mut map = BTreeMap::new();
    for name in SECTIONS {
        let bytes = fs::read(dir.join(name)).expect("the tokenizer dir holds the section");
        map.insert((*name).to_string(), bytes);
    }
    map
}

/// The kit's leaked tokenizer: `qwen4_shape_model` leaks the `Bpe` once by
/// design, and `qwen4_render_of` takes the same `&'static Bpe` the binary's
/// `basalt_backend` hands it.
fn kit_tok() -> &'static Bpe {
    qwen4_shape_model(&tokenizer_sections(), kit_settings())
        .expect("the tiny qwen4 pack builds a kit")
        .tok
}

/// The meta section with the `gguf_kv` the test bends (`support.rs`'s
/// `meta_json`, minus the optional `name`).
fn meta_json(gguf_kv: serde_json::Value) -> Vec<u8> {
    let mut meta = serde_json::Map::new();
    meta.insert("gguf_kv".to_string(), gguf_kv);
    serde_json::to_vec(&serde_json::Value::Object(meta)).unwrap()
}

/// Write the pack at `path`: the 64-byte header `<8sIIQ40s`, the 128-byte
/// index entries inside the first 64 KiB, the sections right after, every
/// digest the real sha256 (`support.rs`'s `write_pack` with its default
/// `Head`; `basalt @ 0db0a4faa, tools/model_file.py` 21-32, 277-321).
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

/// (a) The Qwen4 pack with a template: arch `qwen4exp`, protocol `qwen4`, a
/// `tokenizer/chat_template.jinja` section - the render is Qwen4's, with
/// `minimal_off` true, `no_think_lead` empty, and the forced opening of
/// `serve/models/qwen.py` 38-39.
#[test]
fn a_qwen4_pack_with_a_template_gets_the_qwen4_render() {
    let dir = scratch("qwen4_with_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({
        "general.architecture": "qwen4exp",
        "tokenizer.chat_protocol": "qwen4",
    }));
    write_pack(
        &path,
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", b"{}"),
            ("tokenizer/chat_template.jinja", QWEN4_TEMPLATE.as_bytes()),
        ],
    );
    let render = qwen4_render_of(&path, kit_tok()).expect("the qwen4 pack gets a render");
    assert!(render.minimal_off, "minimal_off true (serve/models/__init__.py 38)");
    assert!(
        render.no_think_lead.is_empty(),
        "no_think_lead empty (serve/models/qwen.py 38-39)"
    );
    assert_eq!(
        (render.forced_opening)(Some("f")),
        format!("{CALL_START}\n<function=f>\n"),
        "the named tool's opening (serve/models/qwen.py 38-39)"
    );
    assert_eq!(
        (render.forced_opening)(None),
        format!("{CALL_START}\n"),
        "the unnamed opening (serve/models/qwen.py 38-39)"
    );
}

/// (b) The live MXFP8 shape: arch `qwen4exp`, protocol `qwen4`, NO template
/// section - the bundled template is not a Qwen4 one, so the pack decides as
/// if `template` were `None` and the protocol alone picks Qwen4
/// (`serve/server.py` 494-498).
#[test]
fn a_qwen4_pack_without_a_template_still_gets_the_render() {
    let dir = scratch("qwen4_no_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({
        "general.architecture": "qwen4exp",
        "tokenizer.chat_protocol": "qwen4",
    }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        qwen4_render_of(&path, kit_tok()).is_some(),
        "the protocol alone picks Qwen4 (serve/server.py 495-498)"
    );
}

/// (c) arch `qwen4exp`, no protocol, no template: the Qwen dialect - the live
/// Qwen3.8 case - gets no render.
#[test]
fn a_qwen_arch_pack_without_the_protocol_gets_no_render() {
    let dir = scratch("qwen_no_protocol");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "qwen4exp" }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        qwen4_render_of(&path, kit_tok()).is_none(),
        "the Qwen dialect gets no render (dialect_for answers Qwen)"
    );
}

/// (d) arch `ernie55`: known but not ported (`serve/models/__init__.py`
/// 89-107) - no render. (A ported-but-other dialect, `gemma4` included, also
/// gets no render here: `qwen4_render_of` answers the Qwen4 one only.)
#[test]
fn an_unported_arch_pack_gets_no_render() {
    let dir = scratch("ernie55_unported");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "ernie55" }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        qwen4_render_of(&path, kit_tok()).is_none(),
        "the unported arch gets no render (dialect_for refuses it)"
    );
}

/// (e) An empty file: not a pack, `Pack::open` refuses - no render.
#[test]
fn an_empty_file_gets_no_render() {
    let dir = scratch("empty_file");
    let path = dir.join("model.basalt");
    fs::write(&path, b"").unwrap();
    assert!(
        qwen4_render_of(&path, kit_tok()).is_none(),
        "an empty file is not a pack"
    );
}

/// (f) arch `museglimmer` with a template: `render_of` answers the Muse Glimmer
/// render over the pack's OWN template (basalt @ v0.10.0,
/// `serve/models/museglimmer.py` 274-275: `MuseGlimmer.template(source)` hands
/// back the pack's template behind `_Renderer`), the [`RenderTemplate::MuseGlimmer`]
/// variant carrying that very source.
#[test]
fn a_museglimmer_pack_gets_the_museglimmer_render() {
    let dir = scratch("museglimmer_with_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "museglimmer" }));
    write_pack(
        &path,
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", b"{}"),
            ("tokenizer/chat_template.jinja", GLIMMER_TEMPLATE.as_bytes()),
        ],
    );
    let render = render_of(&path, kit_tok()).expect("the museglimmer pack gets a render");
    // `let else`, not a `match` with a wildcard arm: the workspace denies
    // `clippy::wildcard_enum_match_arm` (root `Cargo.toml`), so the other kinds
    // are not spelled out here.
    let RenderTemplate::MuseGlimmer(template) = &render.template else {
        panic!("the render is the Glimmer kind");
    };
    assert_eq!(
        template.source(),
        GLIMMER_TEMPLATE,
        "the render carries the pack's own template (`_Renderer.source = source`)"
    );
}

/// (g) The same pack WITHOUT the template section: no render at all - Python's
/// `MuseGlimmer.template(source)` compiles the pack's own template, so a pack
/// without one has no source to compile, exactly as the Qwen arm
/// (`serve/server.py` 496-497).
#[test]
fn a_museglimmer_pack_without_a_template_gets_no_render() {
    let dir = scratch("museglimmer_no_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "museglimmer" }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        render_of(&path, kit_tok()).is_none(),
        "a template-less museglimmer pack gets no render"
    );
}
