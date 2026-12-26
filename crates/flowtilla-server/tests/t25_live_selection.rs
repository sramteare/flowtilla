//! T2.5 step A: pin today's model selection. For each live pack whose env
//! var is set, `select_and_build` is run the way `basalt_backend` runs it
//! and every answer it records is compared with
//! `tests/data/t25_live_selection.json` (keyed `deepseek41`, `glimmer`,
//! `qwen4`). A pack whose var is unset is skipped with a printed line, as
//! `tests/text_routes_b2.rs` does. `FLOWTILLA_T25_WRITE=1` rewrites the
//! golden (merging over an existing one, so a partial run keeps the other
//! packs' entries) instead of comparing.
//!
//! The settings are `main.rs`'s `kit_settings` for an entry with
//! `reasoning-effort high`, built by hand: `kit_settings` reads only
//! `--thinking-loop-tokens` (default 256), `--reasoning-budget-tokens`
//! and `--answer-room` (default `auto`), and `reasoning-effort` sets none
//! of those, so that is exactly `KitSettings { thinking_loop_tokens: 256,
//! reasoning_budget_tokens: None, answer_room: Auto }`.
//!
//! The vision entries record what `select_and_build` itself answers for
//! each vision word (`Some("dynamic")`, `Some("off")`, `None`): it runs
//! the Muse Glimmer vision check only for Glimmer, so the other packs
//! record a pass for every word. `vision_check_without_encoder` repeats
//! those words on a rebuilt `PackInfo` whose `gguf_kv` has the Glimmer
//! encoder key removed, so Glimmer's refusal for `dynamic` is pinned
//! even though the real packs carry the key.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use flowtilla_engine::basalt::pack::{pack_info, Pack, PackInfo};
use flowtilla_engine::basalt::render::RenderModel;
use flowtilla_engine::shaping::AnswerRoom;
use flowtilla_server::basalt_kit::{select_and_build, KitSettings};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

/// (golden key, env var) for the three live packs, in golden order.
const PACKS: [(&str, &str); 3] = [
    ("deepseek41", "FLOWTILLA_T25_DEEPSEEK41_PACK"),
    ("glimmer", "FLOWTILLA_T25_GLIMMER_PACK"),
    ("qwen4", "FLOWTILLA_T25_QWEN4_PACK"),
];

/// `main.rs`'s `kit_settings` for an entry with `reasoning-effort high`
/// (see the module doc: that word sets none of the three fields read).
fn settings_high() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 256,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

/// A `Result` as `{"ok": value}` / `{"err": text}`.
fn recorded<T: serde::Serialize>(result: Result<T, String>) -> Value {
    match result {
        Ok(value) => json!({"ok": value}),
        Err(text) => json!({"err": text}),
    }
}

/// A unit `Result` as `{"ok": true}` / `{"err": text}`.
fn recorded_ok(result: Result<(), String>) -> Value {
    match result {
        Ok(()) => json!({"ok": true}),
        Err(text) => json!({"err": text}),
    }
}

/// The SHA-256 hex of `bytes` (the `sha2` crate, a dev-dependency here).
fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn record_render_basics(entry: &mut Map<String, Value>, render: &RenderModel) {
    let source = render.renderer.source();
    entry.insert("has_render".to_string(), json!(true));
    entry.insert("caps".to_string(), Value::Object(render.caps.clone()));
    entry.insert("source_len".to_string(), json!(source.len()));
    entry.insert("source_sha256".to_string(), json!(sha256_hex(source.as_bytes())));
    entry.insert("joins_text".to_string(), json!(render.renderer.joins_text()));
}

fn record_render_media(entry: &mut Map<String, Value>, render: &RenderModel) {
    let media = render.renderer.media();
    entry.insert(
        "media".to_string(),
        json!({
            "image_pad": media.image_pad,
            "image_start": media.image_start,
            "video_pad": media.video_pad,
            "video_marker": media.video_marker,
            "video_max_tokens": media.video_max_tokens,
            "image_wrap": match media.image_wrap {
                Some((start, end)) => json!([start, end]),
                None => Value::Null,
            },
            "video_text": (media.video_text)(&[0.5, 2.0], 3),
        }),
    );
}

fn record_render_effort(entry: &mut Map<String, Value>, render: &RenderModel) {
    entry.insert(
        "forced_opening_f".to_string(),
        json!((render.forced_opening)(Some("f"))),
    );
    entry.insert("forced_opening_none".to_string(), json!((render.forced_opening)(None)));
    let mut efforts = Map::new();
    for level in ["high", "low", "minimal", "medium", "max"] {
        efforts.insert(level.to_string(), recorded((render.effort_level)(level)));
    }
    entry.insert("effort_level".to_string(), Value::Object(efforts));
    entry.insert("minimal_off".to_string(), json!(render.minimal_off));
    entry.insert("no_think_lead".to_string(), json!(render.no_think_lead));
}

fn record_render_literal_tags(entry: &mut Map<String, Value>, render: &RenderModel) {
    entry.insert("literal_tags_count".to_string(), json!(render.literal_tags.len()));
    entry.insert(
        "literal_tags".to_string(),
        json!(render
            .literal_tags
            .iter()
            .map(|(text, mark)| json!([text, mark.to_string()]))
            .collect::<Vec<Value>>()),
    );
}

fn record_no_render(entry: &mut Map<String, Value>) {
    entry.insert("has_render".to_string(), json!(false));
    for field in [
        "caps",
        "source_len",
        "source_sha256",
        "joins_text",
        "media",
        "forced_opening_f",
        "forced_opening_none",
        "effort_level",
        "minimal_off",
        "no_think_lead",
        "literal_tags_count",
        "literal_tags",
        "fit_max_tokens",
    ] {
        entry.insert(field.to_string(), Value::Null);
    }
}

fn record_vision_check(info: &PackInfo) -> Map<String, Value> {
    let mut vision = Map::new();
    vision.insert(
        "dynamic".to_string(),
        recorded_ok(select_and_build(info, settings_high(), Some("dynamic")).map(|_| ())),
    );
    vision.insert(
        "off".to_string(),
        recorded_ok(select_and_build(info, settings_high(), Some("off")).map(|_| ())),
    );
    vision.insert(
        "none".to_string(),
        recorded_ok(select_and_build(info, settings_high(), None).map(|_| ())),
    );
    vision
}

fn record_vision_check_without_encoder(path: &Path, pack: &Pack) -> Result<Map<String, Value>, String> {
    // `PackInfo` is not `Clone`, so rebuild it the way above and change
    // only `meta`: drop the Glimmer encoder key where `gguf_kv` holds it.
    let mut info_without_encoder =
        pack_info(pack, None).map_err(|err| format!("the pack {} reads: {err}", path.display()))?;
    if let Some(kv) = info_without_encoder
        .meta
        .get_mut("gguf_kv")
        .and_then(Value::as_object_mut)
    {
        kv.remove(flowtilla_families::museglimmer::dialect::VISION_LAYERS_KEY);
    }
    let mut without_encoder = Map::new();
    without_encoder.insert(
        "dynamic".to_string(),
        recorded_ok(select_and_build(&info_without_encoder, settings_high(), Some("dynamic")).map(|_| ())),
    );
    without_encoder.insert(
        "off".to_string(),
        recorded_ok(select_and_build(&info_without_encoder, settings_high(), Some("off")).map(|_| ())),
    );
    without_encoder.insert(
        "none".to_string(),
        recorded_ok(select_and_build(&info_without_encoder, settings_high(), None).map(|_| ())),
    );
    Ok(without_encoder)
}

/// Record one pack's selection. No pack path is written into the record.
fn record_pack(path: &Path) -> Result<Value, String> {
    let pack = Pack::open(path).map_err(|err| format!("the pack {} opens: {err}", path.display()))?;
    let info = pack_info(&pack, None).map_err(|err| format!("the pack {} reads: {err}", path.display()))?;
    let selection = select_and_build(&info, settings_high(), Some("dynamic"))
        .map_err(|err| format!("the pack {} selects: {err}", path.display()))?;
    let mut entry = Map::new();
    entry.insert("dialect_name".to_string(), json!(selection.dialect_name));
    entry.insert("reads_video".to_string(), json!(selection.reads_video));
    if let Some(render) = &selection.render {
        record_render_basics(&mut entry, render);
        record_render_media(&mut entry, render);
        record_render_effort(&mut entry, render);
        record_render_literal_tags(&mut entry, render);
        entry.insert("fit_max_tokens".to_string(), json!(render.fit_max_tokens));
    } else {
        record_no_render(&mut entry);
    }
    entry.insert("vision_check".to_string(), Value::Object(record_vision_check(&info)));
    entry.insert(
        "vision_check_without_encoder".to_string(),
        Value::Object(record_vision_check_without_encoder(path, &pack)?),
    );
    Ok(Value::Object(entry))
}

fn golden_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/t25_live_selection.json")
}

/// `(re)write` the golden from the recorded packs, merging over an
/// existing golden so a partial run keeps the other packs' entries.
fn write_golden(recorded_packs: &BTreeMap<String, Value>) -> Result<(), String> {
    let path = golden_path();
    let mut merged: BTreeMap<String, Value> = match fs::read(&path) {
        Ok(raw) => {
            serde_json::from_slice(&raw).map_err(|err| format!("the golden {} is JSON: {err}", path.display()))?
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
        Err(err) => return Err(format!("the golden {} reads: {err}", path.display())),
    };
    merged.extend(recorded_packs.iter().map(|(key, value)| (key.clone(), value.clone())));
    let text = serde_json::to_string_pretty(&merged).map_err(|err| format!("the golden serializes: {err}"))?;
    fs::write(&path, format!("{text}\n")).map_err(|err| format!("the golden {} writes: {err}", path.display()))?;
    Ok(())
}

#[test]
fn t25_live_selection_pins_todays_answers() -> Result<(), String> {
    let mut recorded_packs: BTreeMap<String, Value> = BTreeMap::new();
    for (key, env_var) in PACKS {
        let Some(pack) = std::env::var_os(env_var) else {
            println!("skipped: {env_var} unset");
            continue;
        };
        println!("recorded: {key} from {env_var}");
        let value = record_pack(Path::new(&pack))?;
        recorded_packs.insert(key.to_string(), value);
    }
    if recorded_packs.is_empty() {
        println!("skipped: no T2.5 pack env var is set");
        return Ok(());
    }
    if std::env::var_os("FLOWTILLA_T25_WRITE").is_some_and(|value| value == "1") {
        return write_golden(&recorded_packs);
    }
    let path = golden_path();
    let raw = fs::read(&path).map_err(|err| format!("the golden {} reads: {err}", path.display()))?;
    let golden: Value =
        serde_json::from_slice(&raw).map_err(|err| format!("the golden {} is JSON: {err}", path.display()))?;
    let Some(golden) = golden.as_object() else {
        return Err(format!("the golden {} is not an object", path.display()));
    };
    for (key, got) in &recorded_packs {
        let Some(want) = golden.get(key) else {
            return Err(format!("the golden {} holds no {key} entry", path.display()));
        };
        assert_eq!(got, want, "the T2.5 selection for {key} is not the pinned golden");
    }
    Ok(())
}
