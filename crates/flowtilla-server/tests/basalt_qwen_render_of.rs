#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]
//! Qwen3.8 step 2b-1 (lane E): `render_of` builds the chat render by the
//! pack's dialect, as Python picks it (`basalt @ 0db0a4faa, serve/server.py`
//! 494-498): the pack's `chat_template.jinja` when it has one, then
//! `dialect_for(arch, template, chat_protocol)`; Qwen4 keeps the Qwen4
//! render, the Qwen dialect gets the Jinja render over the pack's own
//! template, the `Gemma4` dialect gets its `_Renderer` render over the pack's
//! own template (P4), and a template-less Qwen or Gemma pack stays refused
//! (this port has no copy of the bundled template - the `rust_differs` in
//! `render_of`).
//!
//! The packs are written under `logs/tmp/basalt_qwen_render_of` (no `/tmp`;
//! `logs/` is git-ignored) by the minimal writer of
//! `tests/basalt_c2_render_of.rs` (itself a copy of
//! `crates/flowtilla-engine/tests/basalt_pk1_pack/support.rs`'s `write_pack`
//! layout, `meta_json` and `QWEN4_TEMPLATE`); the real pack's four tokenizer
//! sections go to the kit's `BTreeMap<String, Vec<u8>>` of sections (the
//! way `lc5b_basalt_kit.rs`'s `files` builds them; PK2 builds the kits off
//! this map, never off a dir). The tokenizer of the small packs is the tiny
//! qwen4 dir the kit and the S binary tests use (`tests/data/lc5b_tok`),
//! loaded the way `flowtilla_families::qwen4::engines::basalt::shape_model` loads it.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use flowtilla_engine::basalt::pack;
use flowtilla_engine::shaping::AnswerRoom;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::parse::CALL_START;
use flowtilla_server::basalt_kit::{render_of, KitSettings};
use serde_json::{json, Value};

/// The header window of a pack: the first 64 KiB hold the header and the
/// section index (`basalt @ 0db0a4faa, tools/model_file.py` 27
/// `HEADER_BYTES`; `support.rs`'s `HEADER_BYTES`).
const HEADER_BYTES: usize = 65536;

/// A template that writes thinking off as `<think></think>` (Qwen4's): what
/// `is_qwen4_template` (`basalt @ 0db0a4faa, serve/models/qwen4.py` 136-142)
/// recognises (`support.rs`'s `QWEN4_TEMPLATE`).
const QWEN4_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think></think>{% endif %}";

/// A template that is NOT a Qwen4 one: a plain message loop the Qwen
/// dialect's Jinja render takes (`basalt @ 0db0a4faa, serve/models/qwen.py`
/// `Qwen.template` = `frontend.ChatTemplate`).
const QWEN_TEMPLATE: &str = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}";

/// A minimal Gemma 4-style template: the thinking switch over a message loop,
/// what the `Gemma4` dialect's `_Renderer` compiles (`basalt @ 0db0a4faa,
/// serve/models/gemma4.py` 366-368, 416-417).
const GEMMA4_TEMPLATE: &str =
    "{% if enable_thinking %}<|think|>{% else %}<|channel>thought\n<channel|>{% endif %}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}";

/// The scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored), the pattern `basalt_s_binary.rs`'s `scratch` uses.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_qwen_render_of")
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

/// The dir's tokenizer files as the pack's `tokenizer/*` sections: name ->
/// bytes, the absent ones skipped (the way `tokenizer_files` skips them,
/// `basalt @ 0db0a4faa, serve/engine/modelfile.py` 66-69); the `files` of
/// `lc5b_basalt_kit.rs`, the map PK2's kits are built off.
fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        let path = dir.join(name);
        if let Ok(bytes) = fs::read(&path) {
            map.insert(name.to_string(), bytes);
        }
    }
    map
}

/// The kit's unit settings (`lc5b_basalt_kit.rs`'s `settings`).
fn kit_settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

/// The kit's leaked tokenizer: `flowtilla_families::qwen4::engines::basalt::shape_model` leaks the `Bpe` once by
/// design, and `render_of` takes the same `&'static Bpe` the binary's
/// `basalt_backend` hands it.
fn kit_tok() -> &'static Bpe {
    flowtilla_families::qwen4::engines::basalt::shape_model(&files(&tokenizer_dir()), kit_settings())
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

/// The pack's four tokenizer sections (`FLOWTILLA_QWEN38_PACK`) as the kit's
/// `BTreeMap<String, Vec<u8>>` of sections, the same sections the Python
/// reads from the pack (`serve/server.py` 351-366).
fn pack_tokenizer(pack_path: &Path) -> BTreeMap<String, Vec<u8>> {
    let pack = pack::Pack::open(pack_path).unwrap();
    let section = |name: &str| {
        String::from_utf8(pack.read(name).unwrap()).unwrap_or_else(|e| panic!("section {name} is not UTF-8: {e}"))
    };
    let mut map = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        map.insert(name.to_string(), section(&format!("tokenizer/{name}")).into_bytes());
    }
    map
}

/// One tag set of the Python-made literals corpus: the `[tag, mark]` pairs,
/// each mark one char (`literals_mark.rs`'s `tag_set`).
fn tag_set(corpus: &Value, name: &str) -> Vec<(String, char)> {
    let pairs = corpus["tag_sets"][name]
        .as_array()
        .unwrap_or_else(|| panic!("tag set {name} missing"));
    pairs
        .iter()
        .map(|pair| {
            let tag = pair[0].as_str().unwrap().to_string();
            let mark = pair[1].as_str().unwrap();
            let mut chars = mark.chars();
            let mark = chars.next().unwrap_or_else(|| panic!("mark {mark:?} is empty"));
            assert!(chars.next().is_none(), "mark {mark:?} is not one char");
            (tag, mark)
        })
        .collect()
}

/// (a) The Qwen pack with a template: arch `qwen4exp`, no protocol, a
/// `tokenizer/chat_template.jinja` section that is NOT a Qwen4 one - the
/// render is the Qwen dialect's Jinja one, with the base dialect's values
/// (`basalt @ 0db0a4faa, serve/models/__init__.py` 24-57) and the think tags
/// of Python's `LITERAL_TAGS` (`serve/frontend.py` 258) marked with Python's
/// marks.
#[test]
fn a_qwen_pack_with_a_template_gets_the_jinja_render() {
    let dir = scratch("qwen_with_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "qwen4exp" }));
    write_pack(
        &path,
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", b"{}"),
            ("tokenizer/chat_template.jinja", QWEN_TEMPLATE.as_bytes()),
        ],
    );
    let render = render_of(&path, kit_tok()).expect("the qwen pack gets a render");
    assert!(
        render.renderer.joins_text() && render.renderer.source() == QWEN_TEMPLATE,
        "the pack's own template compiles to the Jinja render (serve/models/qwen.py `Qwen.template`)"
    );
    assert!(
        render.no_think_lead.is_empty(),
        "no_think_lead empty (serve/models/__init__.py 26)"
    );
    assert!(render.minimal_off, "minimal_off true (serve/models/__init__.py 38)");
    assert!(!render.fit_max_tokens, "fit_max_tokens false: Python's default");
    assert_eq!(
        (render.effort_level)("high"),
        Ok("xhigh".to_string()),
        "high maps to xhigh (serve/models/__init__.py 53-57)"
    );
    assert_eq!(
        (render.effort_level)("max"),
        Ok("xhigh".to_string()),
        "max maps to xhigh (serve/models/__init__.py 53-57)"
    );
    assert_eq!(
        (render.effort_level)("low"),
        Ok("low".to_string()),
        "low is unchanged (serve/models/__init__.py 53-57)"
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
    assert!(
        !render.literal_tags.is_empty(),
        "the literal tags are non-empty (serve/service.py 181)"
    );
    // `flowtilla_models::dialect_base::literal_tags` sorts longest-first
    // (`serve/frontend.py` 271-275), so the think tags sit at the END of the
    // list; the pair check is the order-free one of the brief.
    assert!(
        render.literal_tags.contains(&("<think>".to_string(), '\u{F0E01}')),
        "<think> carries Python's mark (serve/frontend.py 258)"
    );
    assert!(
        render.literal_tags.contains(&("</think>".to_string(), '\u{F0E02}')),
        "</think> carries Python's mark (serve/frontend.py 258)"
    );
}

/// (b) The Qwen pack without a template: arch `qwen4exp`, no protocol, NO
/// template section - `rust_differs`: Python falls back to the bundled
/// `serve/chat_template.jinja` (server.py 496-497), this port has no copy,
/// so the pack gets no render.
#[test]
fn a_qwen_pack_without_a_template_gets_no_render() {
    let dir = scratch("qwen_no_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "qwen4exp" }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        render_of(&path, kit_tok()).is_none(),
        "the template-less Qwen pack is refused (render_of's rust_differs)"
    );
}

/// (c) The Qwen4 pack: arch `qwen4exp`, protocol `qwen4`, the Qwen4 template
/// section - the render stays the Qwen4 one, with no literal tags (the Qwen4
/// template never reads them).
#[test]
fn a_qwen4_pack_keeps_the_qwen4_render() {
    let dir = scratch("qwen4_keeps");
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
    let render = render_of(&path, kit_tok()).expect("the qwen4 pack gets a render");
    assert!(
        !render.renderer.joins_text() && render.renderer.source() == "qwen4 encoder (serve/models/qwen4_encoding.py)",
        "Qwen4 keeps the segment encoder's render (serve/server.py 494-498)"
    );
    assert!(
        render.literal_tags.is_empty(),
        "the Qwen4 template never reads the literal tags"
    );
}

/// (d) arch `nope`: unknown; `serve/models/__init__.py::dialect_for` raises
/// `ValueError(f"no dialect for architecture {arch!r}")` - no render. (e) An empty
/// file: not a pack, `Pack::open` refuses - no render.
#[test]
fn an_unknown_arch_pack_and_an_empty_file_get_no_render() {
    let dir = scratch("nope_unknown_and_empty");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "nope" }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        render_of(&path, kit_tok()).is_none(),
        "the unknown arch gets no render (dialect_for refuses it)"
    );
    let empty = dir.join("empty.basalt");
    fs::write(&empty, b"").unwrap();
    assert!(render_of(&empty, kit_tok()).is_none(), "an empty file is not a pack");
}

/// (f) The Gemma 4 pack (P4): arch `gemma4`, a `tokenizer/chat_template.jinja`
/// section - the render is the `Gemma4` one over the pack's own template
/// (`serve/models/gemma4.py` 416-417: `template` hands back a `_Renderer`
/// over the source), with the dialect's values: the identity `effort_level`
/// (401-404, a numeric level is its `ValueError`), the `forced_opening` of
/// 427-428, the own-token-aware literal tags (422-425) and the `caps` of
/// 398-399.
#[test]
fn a_gemma4_pack_gets_the_gemma4_render() {
    let dir = scratch("gemma4_with_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "gemma4" }));
    write_pack(
        &path,
        &[
            ("meta", &meta),
            ("tokenizer/vocab.json", b"{}"),
            ("tokenizer/chat_template.jinja", GEMMA4_TEMPLATE.as_bytes()),
        ],
    );
    let render = render_of(&path, kit_tok()).expect("the gemma4 pack gets a render");
    assert!(
        render.renderer.joins_text() && render.renderer.source() == GEMMA4_TEMPLATE,
        "the pack's own template compiles to the Gemma4 render (serve/models/gemma4.py 416-417)"
    );
    assert!(
        render.no_think_lead.is_empty(),
        "no_think_lead empty (serve/models/__init__.py 26)"
    );
    assert!(render.minimal_off, "minimal_off true (serve/models/__init__.py 38)");
    assert!(!render.fit_max_tokens, "fit_max_tokens false: Python's default");
    assert_eq!(
        (render.effort_level)("high"),
        Ok("high".to_string()),
        "every level thinks: the identity (serve/models/gemma4.py 401-404)"
    );
    assert!(
        (render.effort_level)("5").is_err(),
        "a numeric level is the dialect's ValueError (serve/models/gemma4.py 401-404)"
    );
    assert_eq!(
        (render.forced_opening)(Some("f")),
        "<|tool_call>call:f{".to_string(),
        "the named tool's opening (serve/models/gemma4.py 427-428)"
    );
    assert_eq!(
        (render.forced_opening)(None),
        "<|tool_call>call:".to_string(),
        "the unnamed opening (serve/models/gemma4.py 427-428)"
    );
    // The own-token-aware literal tags (serve/models/gemma4.py 422-425): the
    // frontend's think tags keep Python's marks, the dialect's own tokens carry
    // the MARK0 marks.
    assert!(
        render.literal_tags.contains(&("<think>".to_string(), '\u{F0E01}')),
        "<think> carries Python's mark (serve/frontend.py 258)"
    );
    assert!(
        render
            .literal_tags
            .contains(&("<|channel>".to_string(), char::from_u32(0xF2500 + 6).unwrap())),
        "<|channel> carries the dialect's own mark (serve/models/gemma4.py 34-36)"
    );
    // The caps as /props' chat_template_caps (serve/models/gemma4.py 398-399).
    assert_eq!(render.caps["supports_tool_calls"], json!(true));
    assert_eq!(render.caps["supports_parallel_tool_calls"], json!(true));
    assert_eq!(render.caps["supports_reasoning_effort"], json!(false));
    assert_eq!(render.caps["supports_system_role"], json!(true));
    assert_eq!(render.caps["supports_preserve_reasoning"], json!(true));
}

/// (g) The Gemma 4 pack without a template: `rust_differs` - Python falls back
/// to the bundled `serve/chat_template.jinja` (`serve/server.py` 496-497),
/// this port has no copy, so the pack gets no render (as the Qwen family's
/// template-less pack does).
#[test]
fn a_gemma4_pack_without_a_template_gets_no_render() {
    let dir = scratch("gemma4_no_template");
    let path = dir.join("model.basalt");
    let meta = meta_json(json!({ "general.architecture": "gemma4" }));
    write_pack(&path, &[("meta", &meta), ("tokenizer/vocab.json", b"{}")]);
    assert!(
        render_of(&path, kit_tok()).is_none(),
        "the template-less Gemma pack is refused (render_of's rust_differs)"
    );
}

/// The real Qwen3.8 pack (`FLOWTILLA_QWEN38_PACK`): the Jinja render over
/// the pack's own template, and the literal tags equal to the Python-made
/// corpus's `tag_sets.qwen38` (`serve/service.py` 181). Skips with a note
/// when `FLOWTILLA_QWEN38_PACK` is unset.
#[test]
fn the_real_qwen38_pack_gets_the_jinja_render_with_pythons_tags() {
    let Some(pack_path) = std::env::var_os("FLOWTILLA_QWEN38_PACK").map(PathBuf::from) else {
        println!("skipped: FLOWTILLA_QWEN38_PACK unset");
        return;
    };
    let tok = flowtilla_families::qwen::engines::basalt::shape_model(&pack_tokenizer(&pack_path), kit_settings())
        .unwrap()
        .tok;
    let render = render_of(Path::new(&pack_path), tok).expect("the real pack gets a render");
    let pack_template = String::from_utf8(
        pack::Pack::open(&pack_path)
            .expect("the real pack opens")
            .read("tokenizer/chat_template.jinja")
            .expect("the real pack carries its template"),
    )
    .expect("the pack's template is UTF-8");
    assert!(
        render.renderer.joins_text() && render.renderer.source() == pack_template,
        "the pack's own template compiles to the Jinja render"
    );
    let corpus_path = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-models/tests/data/literals/literals_corpus.json"
    ));
    let corpus: Value = serde_json::from_str(&fs::read_to_string(&corpus_path).unwrap()).unwrap();
    let want = tag_set(&corpus, "qwen38");
    assert_eq!(
        render.literal_tags, want,
        "the literal tags equal Python's tag set for the qwen38 pack"
    );
}
