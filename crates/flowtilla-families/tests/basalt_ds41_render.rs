#![allow(clippy::unwrap_used, clippy::expect_used)]
#![allow(dead_code)]
//! The DeepSeek-V4.1 render goldens (lane E): the corpus of
//! `lane-e/ds41-render-a` 4bdd579 (`tools/deepseek41_render_fixtures.py` over
//! the Python reference) replayed through the production `DeepSeek41` render
//! arm (`flowtilla_families::deepseek41::engines::basalt`).
//!
//! The corpus records what Python's `Service.prepare` text path does with each
//! route request (basalt @ 0db0a4faa, serve/service.py 1472-1505). The replay
//! below is a SUBSET, not the full 385 cases: it builds the `GenRequest` a
//! route's translation lands on for the cases one user text turn carries
//! whole, and counts every other case - the converter's skips, the refused
//! cases (Python refuses them in the route's translation, before the render),
//! the `no_effort_no_switch` gap class, and the literal-marked cases whose
//! plain spans need the real pack's control literals. The counts print per
//! run and `checked` is pinned. The ids and the literal plain spans are the
//! real-pack test's (`the_real_pack_matches_the_corpus_ids_and_plain_spans`,
//! gated on `FLOWTILLA_DEEPSEEK41_PACK`): the stand-in byte-per-char tokenizer
//! would only re-prove the encode path.

use flowtilla_engine::basalt::render::render;
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role};
use flowtilla_families::deepseek41::engines::basalt as deepseek41;
use flowtilla_families::deepseek41::engines::basalt as ds41_basalt;
use flowtilla_models::bpe::Bpe;
use serde_json::{json, Value};

#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

use render_models::fake_bpe;

/// The corpus, relative to this crate's directory (the tests run with the
/// package root as the working directory).
const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../flowtilla-engine/tests/data/basalt_deepseek41/render_corpus.json"
);

/// The stand-in engine's context the fixtures used (the smallest that keeps
/// `prepare` on the text path: serve/service.py 1522, 1492-1496).
const MAX_CONTEXT: u32 = 262_144;

/// The cases the replay does not drive, by name suffix (the
/// `basalt_qwen_chat_binary.rs` `KNOWN_GAPS` pattern): the `no_effort_no_switch`
/// class is the plain request rendered by a service whose DEFAULT reasoning
/// effort the corpus names per case (`--reasoning-effort`, serve/service.py);
/// this replay builds the `GenRequest` directly, and the server's default effort
/// is the API's to fill (the engine seam's word: `RenderModel.effort_level`'s
/// doc), so the plain request renders with the encoder's own default here and
/// differs from the golden by design.
const KNOWN_GAP_SUFFIX: &str = "no_effort_no_switch";

/// Every case of the corpus, in the file's order.
fn corpus_cases() -> Vec<Value> {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let corpus: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    corpus
        .get("cases")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS}: no cases"))
}

/// The case's request as the one-user-turn `GenRequest` its translation lands
/// on, or `None` when the case carries more than that turn: a system field,
/// tools, a Responses `reasoning` object, template kwargs, a budget word this
/// replay does not carry, several messages, a non-text or non-user turn, a
/// `tool_choice` that forces a call, or an effort spelling the frontend
/// normalizes before the seam.
#[allow(clippy::too_many_lines)]
fn request_from(case: &Value) -> Option<GenRequest> {
    let request = case.get("request")?.as_object()?;
    for key in [
        "system",
        "tools",
        "reasoning",
        "chat_template_kwargs",
        "input",
        "instructions",
        "prompt",
        "thinking_budget_tokens",
        "reasoning_budget_tokens",
    ] {
        if request.contains_key(key) {
            return None;
        }
    }
    let messages = request.get("messages")?.as_array()?;
    if messages.len() != 1 {
        return None;
    }
    let msg = &messages[0];
    if msg.get("role")?.as_str()? != "user" {
        return None;
    }
    let content = msg.get("content")?.as_str()?;
    match request.get("tool_choice") {
        None => {}
        Some(v) if v.is_null() => {}
        Some(v) if v.as_str().is_some_and(|s| s == "auto" || s == "none") => {}
        _ => return None,
    }
    let mut thinking = true;
    let mut effort = match request.get("reasoning_effort") {
        None => None,
        Some(v) => Some(v.as_str()?.to_string()),
    };
    // Anthropic's output_config effort (the frontend EFFORT spellings): the
    // off words turn thinking off without a level; xhigh and maximum are the
    // frontend's max; the rest ride as the request's own.
    let output_effort = request
        .get("output_config")
        .and_then(|config| config.get("effort"))
        .and_then(|v| {
            v.as_str()
                .map(str::to_string)
                .or_else(|| v.as_i64().map(|n| n.to_string()))
        });
    if effort.is_none() {
        match output_effort.as_deref() {
            Some("none" | "off" | "disabled" | "false" | "no_think") => thinking = false,
            Some("xhigh" | "maximum") => effort = Some("max".to_string()),
            Some(other) => effort = Some(other.to_string()),
            None => {}
        }
    }
    // The levels the dialect's EFFORTS and the encoder take as they are; a
    // frontend spelling (xhigh, maximum, none, ...) never reaches this seam.
    if let Some(e) = &effort {
        let admitted = matches!(e.as_str(), "low" | "medium" | "high" | "max" | "minimal")
            || (e.bytes().all(|b| b.is_ascii_digit()) && e.parse::<i64>().is_ok_and(|n| (1..=100).contains(&n)));
        if !admitted {
            return None;
        }
    }
    if let Some(thinking_req) = request.get("thinking") {
        match thinking_req.get("type").and_then(Value::as_str) {
            Some("enabled") => {}
            Some("disabled") => thinking = false,
            _ => return None,
        }
        // Anthropic's budget_tokens as a level (frontend.py budget_effort):
        // up to 2048 low, up to 8192 medium, else high.
        if effort.is_none() {
            effort = thinking_req.get("budget_tokens").and_then(Value::as_i64).map(|budget| {
                if budget <= 2048 {
                    "low"
                } else if budget <= 8192 {
                    "medium"
                } else {
                    "high"
                }
                .to_string()
            });
        }
    }
    if request.get("enable_thinking").and_then(Value::as_bool) == Some(false) {
        thinking = false;
    }
    // The max-tokens word each route reads (the handler's
    // `_checked_max_tokens`): openai max_completion_tokens over max_tokens,
    // anthropic max_tokens alone, responses max_output_tokens.
    let route = case.get("route").and_then(Value::as_str).unwrap_or_default();
    let max_keys: &[&str] = match route {
        "openai" => &["max_completion_tokens", "max_tokens"],
        "anthropic" => &["max_tokens"],
        "responses" => &["max_output_tokens"],
        _ => &[],
    };
    let max_new = max_keys
        .iter()
        .find_map(|key| request.get(*key))
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0);
    let mut req = GenRequest::new(
        Prompt::Messages(vec![ChatMessage::new(
            Role::User,
            vec![ContentPart::Text(content.to_string())],
        )]),
        max_new,
    );
    req.reasoning = ReasoningSpec {
        thinking,
        effort,
        ..ReasoningSpec::default()
    };
    Some(req)
}

/// The replayable subset: every case whose request is one user text turn
/// renders to the corpus' body, tail, text, plain spans, cuts, clip and
/// settled `max_new`.
#[test]
fn render_matches_the_deepseek41_render_corpus() {
    let cases = corpus_cases();
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let model = ds41_basalt::render_model(tok);
    let mut checked = 0usize;
    let mut skipped = 0usize;
    let mut refused = 0usize;
    let mut plain_skipped = 0usize;
    let mut gaps = 0usize;
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        if case.get("refused").is_some() {
            refused += 1;
            continue;
        }
        if name.ends_with(KNOWN_GAP_SUFFIX) {
            gaps += 1;
            continue;
        }
        let Some(req) = request_from(case) else {
            skipped += 1;
            continue;
        };
        let (prompt, max_new) =
            render(&model, &req, MAX_CONTEXT).unwrap_or_else(|e| panic!("{name}: render refused: {e}"));
        assert_eq!(
            prompt.body,
            case["body"].as_str().unwrap_or_default(),
            "{name}: body differs from the corpus"
        );
        assert_eq!(
            prompt.tail,
            case["tail"].as_str().unwrap_or_default(),
            "{name}: tail differs from the corpus"
        );
        let mut text = prompt.body.clone();
        text.push_str(&prompt.tail);
        assert_eq!(
            text,
            case["text"].as_str().unwrap_or_default(),
            "{name}: text differs from the corpus"
        );
        // The stand-in tokenizer's control literals are not the pack's: a
        // case whose Python render marked literals carries plain spans this
        // replay cannot reproduce - its body still has to match (the marks
        // never survive the render), so the spans are counted and left to the
        // pack-gated ids test.
        if case["plain"].as_array().is_some_and(|plain| !plain.is_empty()) {
            plain_skipped += 1;
        } else {
            assert!(
                prompt.plain.is_empty(),
                "{name}: the stand-in marked literals Python left plain"
            );
            assert!(prompt.cuts.is_empty(), "{name}: the DeepSeek render has no cuts");
        }
        assert_eq!(
            prompt.clip,
            case["clip"].as_bool().unwrap_or(false),
            "{name}: clip differs from the corpus"
        );
        assert_eq!(
            u64::from(max_new),
            case["max_new"].as_u64().unwrap_or(u64::MAX),
            "{name}: the settled max_new differs from the corpus"
        );
        checked += 1;
    }
    println!(
        "render_matches_the_deepseek41_render_corpus: checked {checked}, plain_skipped {plain_skipped}, gaps {gaps}, skipped {skipped}, refused {refused}, of {}",
        cases.len()
    );
    assert_eq!(
        checked, 76,
        "the convertible subset is pinned at 76 of the 385; a filter that drops or adds one is a regression"
    );
}

/// The real pack's parity: with `FLOWTILLA_DEEPSEEK41_PACK` set to the real
/// DeepSeek-V4.1 pack, the same convertible subset replays over the pack's
/// OWN tokenizer - the ids are `PromptText.ids()`'s as the corpus recorded
/// them, and the plain spans include the literal-marked cases (the pack's
/// control literals are the ones Python marked with). Without the variable
/// the test returns early printing why (the real packs are never committed).
#[test]
fn the_real_pack_matches_the_corpus_ids_and_plain_spans() {
    let Some(raw) = std::env::var_os("FLOWTILLA_DEEPSEEK41_PACK") else {
        println!("skipped: FLOWTILLA_DEEPSEEK41_PACK is not set");
        return;
    };
    let pack_path = std::path::PathBuf::from(&raw);
    assert!(
        pack_path.is_file(),
        "FLOWTILLA_DEEPSEEK41_PACK names no file: {}",
        pack_path.display()
    );
    let keys = ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"];
    let mut parts: [Option<String>; 4] = [None, None, None, None];
    for (slot, key) in parts.iter_mut().zip(keys) {
        let section = section_of(&pack_path, &format!("tokenizer/{key}"))
            .unwrap_or_else(|e| panic!("the pack's section {key}: {e}"));
        *slot = Some(String::from_utf8(section).unwrap_or_else(|e| panic!("section {key} is not UTF-8: {e}")));
    }
    let (Some(vocab), Some(merges), Some(types), Some(tokenizer_json)) =
        (parts[0].clone(), parts[1].clone(), parts[2].clone(), parts[3].clone())
    else {
        panic!("the pack's tokenizer sections are missing");
    };
    let value: Value = serde_json::from_str(&tokenizer_json).expect("tokenizer.json parses");
    let pre = value.get("pre").and_then(Value::as_str).unwrap_or("qwen35");
    let bpe = Bpe::from_parts(&vocab, &merges, &types, pre).expect("the pack's tokenizer builds");
    let tok: &'static Bpe = Box::leak(Box::new(bpe));
    let model = ds41_basalt::render_model(tok);

    let cases = corpus_cases();
    let mut checked = 0usize;
    for case in &cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        if case.get("refused").is_some() || name.ends_with(KNOWN_GAP_SUFFIX) {
            continue;
        }
        let Some(req) = request_from(case) else { continue };
        let (prompt, max_new) =
            render(&model, &req, MAX_CONTEXT).unwrap_or_else(|e| panic!("{name}: render refused: {e}"));
        assert_eq!(
            prompt.body,
            case["body"].as_str().unwrap_or_default(),
            "{name}: body differs from the corpus"
        );
        assert_eq!(
            prompt.tail,
            case["tail"].as_str().unwrap_or_default(),
            "{name}: tail differs from the corpus"
        );
        let mut text = prompt.body.clone();
        text.push_str(&prompt.tail);
        assert_eq!(
            text,
            case["text"].as_str().unwrap_or_default(),
            "{name}: text differs from the corpus"
        );
        let want_plain: Vec<(usize, usize)> = case["plain"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no plain"))
            .iter()
            .map(|pair| {
                let p = pair.as_array().unwrap();
                (
                    usize::try_from(p[0].as_u64().unwrap()).unwrap(),
                    usize::try_from(p[1].as_u64().unwrap()).unwrap(),
                )
            })
            .collect();
        assert_eq!(prompt.plain, want_plain, "{name}: plain spans differ from the corpus");
        let want_cuts: Vec<usize> = case["cuts"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no cuts"))
            .iter()
            .map(|c| usize::try_from(c.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(prompt.cuts, want_cuts, "{name}: cuts differ from the corpus");
        assert_eq!(
            prompt.clip,
            case["clip"].as_bool().unwrap_or(false),
            "{name}: clip differs from the corpus"
        );
        assert_eq!(
            u64::from(max_new),
            case["max_new"].as_u64().unwrap_or(u64::MAX),
            "{name}: the settled max_new differs from the corpus"
        );
        let want_ids: Vec<u32> = case["ids"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no ids"))
            .iter()
            .map(|id| id.as_u64().and_then(|n| u32::try_from(n).ok()).unwrap_or_default())
            .collect();
        assert_eq!(&*prompt.ids, want_ids.as_slice(), "{name}: ids differ from the corpus");
        checked += 1;
    }
    println!("the_real_pack_matches_the_corpus_ids_and_plain_spans: checked {checked}");
    assert!(checked >= 1, "the real pack replays at least one case");
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("a u32 slice"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("a u64 slice"))
}

/// The `BASALTMF` v2 index entry of one section, read by seek (copied from
/// `data/basalt_le4/render_helpers.rs` 193-227, the qwen4 reader of
/// `FLOWTILLA_QWEN4_PACK`).
fn section_of(pack_path: &std::path::Path, want: &str) -> Result<Vec<u8>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(pack_path).map_err(|e| format!("open {}: {e}", pack_path.display()))?;
    let mut head = [0u8; 64];
    file.read_exact(&mut head)
        .map_err(|e| format!("header of {}: {e}", pack_path.display()))?;
    if &head[0..8] != b"BASALTMF" {
        return Err(format!("{}: not a BASALTMF file", pack_path.display()));
    }
    let version = u32_at(&head, 8);
    if version != 2 {
        return Err(format!(
            "{}: BASALTMF version {version}, expected 2",
            pack_path.display()
        ));
    }
    let count = u32_at(&head, 12);
    let mut entry = [0u8; 128];
    for idx in 0..u64::from(count) {
        file.read_exact(&mut entry)
            .map_err(|e| format!("entry {idx} of {}: {e}", pack_path.display()))?;
        let name_end = entry[..64].iter().position(|&c| c == 0).unwrap_or(64);
        if &entry[..name_end] != want.as_bytes() {
            continue;
        }
        let offset = u64_at(&entry, 64);
        let size = usize::try_from(u64_at(&entry, 72)).map_err(|_| "section size too large")?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek {want}: {e}"))?;
        let mut data = vec![0u8; size];
        file.read_exact(&mut data).map_err(|e| format!("read {want}: {e}"))?;
        return Ok(data);
    }
    Err(format!("{}: no section {want}", pack_path.display()))
}

/// The effort hook is the identity for names and ints (deepseek41.py
/// 244-245), the digits ride the encoder's `int`, and the model carries the
/// dialect's values and caps.
#[test]
fn the_effort_hook_is_the_identity_and_the_model_carries_the_dialect_values() {
    let tok: &'static Bpe = Box::leak(Box::new(fake_bpe()));
    let model = ds41_basalt::render_model(tok);
    for level in ["low", "medium", "high", "max", "minimal", "none", "1", "50", "100", "x"] {
        assert_eq!(
            (model.effort_level)(level).expect("the identity never refuses"),
            level,
            "the effort hook is the identity"
        );
    }
    assert_eq!(
        deepseek41::effort_value("75"),
        json!(75),
        "a run of digits is the encoder's int"
    );
    assert_eq!(deepseek41::effort_value("high"), json!("high"), "a name stays a name");
    // The leading-zero edge: Python's `int("007")` is 7 too (the frontend's
    // `effort_kwargs`), so the rendered effort matches Python even though the
    // hook's TEXT is not a byte-identity for leading-zero digit strings; the
    // API's `effort_kind` normalizes before this seam, so production never
    // sees one.
    assert_eq!(
        deepseek41::effort_level("007").expect("the identity never refuses"),
        "7"
    );
    assert_eq!(deepseek41::effort_value("007"), json!(7));
    assert_eq!(
        model.no_think_lead,
        flowtilla_families::deepseek41::dialect::CALLS_GAP,
        "the no-think lead"
    );
    assert_eq!(
        (model.forced_opening)(Some("Bash")),
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Bash\">\n",
        "the forced opening (deepseek41.py 271-273)"
    );
    assert!(model.minimal_off, "the base minimal_effort = False");
    assert!(!model.fit_max_tokens, "Python's default");
    assert!(
        model
            .literal_tags
            .iter()
            .any(|(tag, mark)| tag == "｜DSML｜" && *mark == flowtilla_families::deepseek41::dialect::DSML_MARK),
        "the DSML token is the dialect's literal tag (deepseek41.py 267-269)"
    );
    assert_eq!(
        Value::Object(deepseek41::caps_json()),
        json!({
            "supports_tool_calls": true,
            "supports_parallel_tool_calls": true,
            "supports_reasoning_effort": true,
            "supports_system_role": true,
            "supports_preserve_reasoning": true
        }),
        "Python's DeepSeek caps (deepseek41.py 241-242)"
    );
}
