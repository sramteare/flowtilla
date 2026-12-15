//! `LE4b`'s test helpers, loaded by `tests/basalt_le4_render.rs` with `#[path]`
//! (the `tests/data/shaping_la7/*.rs` pattern): the encoding-corpus reader and
//! its `GenRequest` conversion, the pack tokenizer loader and the byte-per-char
//! stand-in tokenizer. Not a test binary on its own.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolCall, ToolSpec,
};
use flowtilla_models::bpe::Bpe;
use serde_json::Value;

/// The LA5 encoding corpus, relative to this crate's directory (the tests run
/// with the package root as the working directory).
const CORPUS: &str = "../flowtilla-models/tests/data/qwen4/encoding_corpus.jsonl";

/// Every case line of the corpus; the `{"header": ...}` line and blanks are
/// skipped (the reader of `crates/flowtilla-models/tests/qwen4_encoding.rs`).
pub fn corpus_cases() -> Vec<Value> {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let mut cases = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
        if value.get("header").is_none() {
            cases.push(value);
        }
    }
    cases
}

/// A corpus case as a `GenRequest`, or None when a `GenRequest` cannot carry
/// it whole: a refused case (no `prompt`), a model-side `add_generation_prompt`
/// of false (a template option, not a per-request word), a content part this
/// crate's `ContentPart` has no variant for (video), or a tool the `OpenAI`-dict
/// conversion cannot rebuild. An assistant turn's `reasoning_content` IS
/// carried (TR1: `ChatMessage` now has the field) and so is the request's
/// `preserve_thinking` (into `ReasoningSpec.preserve`), so every echoed-
/// reasoning case of the corpus replays through `render` like any other.
pub fn request_from_case(case: &Value) -> Option<GenRequest> {
    let messages = case.get("messages")?.as_array()?;
    if case.get("error").is_some() || case.get("prompt").is_none() {
        return None;
    }
    let kwargs = case.get("kwargs").cloned().unwrap_or(Value::Null);
    // `add_generation_prompt` is a model-side template option, not a per-request
    // word (basalt @ 0db0a4faa, serve/models/qwen4.py 35-36), so a false one is
    // not expressible as a `GenRequest`. `preserve_thinking` is per-request and
    // is carried below into `ReasoningSpec.preserve`.
    if kwargs.get("add_generation_prompt").and_then(Value::as_bool) == Some(false) {
        return None;
    }
    let mut msgs = Vec::with_capacity(messages.len());
    for m in messages {
        msgs.push(chat_message(m)?);
    }
    let tools = tool_specs(case.get("tools")?)?;
    // `enable_thinking`: false turns thinking off; null, true and absent leave
    // it on (the engine side maps an on request to no `enable_thinking` key).
    let thinking = kwargs.get("enable_thinking").is_none_or(|v| v.as_bool() != Some(false));
    // `preserve_thinking`: the request's word over the template's own default
    // (render.rs: `req.reasoning.preserve.or(base.preserve_thinking)`); false
    // clears every assistant turn's thinking before the last user, which
    // g05 and preserve_thinking_false pin.
    let preserve = kwargs.get("preserve_thinking").and_then(Value::as_bool);
    let effort = kwargs
        .get("reasoning_effort")
        .filter(|v| !v.is_null())
        .and_then(Value::as_str)
        .map(str::to_string);
    let mut req = GenRequest::new(Prompt::Messages(msgs), 64);
    // The gate (C): a corpus case is a complete translation, so a session that renders may render it.
    req.render_ok = true;
    req.tools = tools;
    req.reasoning = ReasoningSpec {
        effort,
        thinking,
        preserve,
        ..ReasoningSpec::default()
    };
    Some(req)
}

/// One corpus message as a `ChatMessage`. The corpus passes messages the
/// encoder reads whole; the field outside `ChatMessage`'s (`reasoning`, a
/// Responses object) makes a case uncarryable. An echoed `reasoning_content` -
/// TR1's field - rides through (`None` and absent stay `None`, `""` stays
/// `Some("")`, which the render drops as Python's `if rc:` does). The
/// `developer` role is the Anthropic route's own word, kept as sent
/// (basalt @ 0db0a4faa, serve/frontend.py 781-783), so it carries
/// [`Role::Developer`]; the Qwen4 encoder renders that as a system turn
/// (`serve/models/qwen4_encoding.py` 156-158), so the corpus prompt is
/// unchanged - `g03_developer` renders the same prompt it always did.
fn chat_message(m: &Value) -> Option<ChatMessage> {
    let obj = m.as_object()?;
    if obj.keys().any(|k| {
        !matches!(
            k.as_str(),
            "role" | "content" | "tool_calls" | "tool_call_id" | "name" | "reasoning_content"
        )
    }) {
        return None;
    }
    let role = match obj.get("role")?.as_str()? {
        "system" => Role::System,
        "developer" => Role::Developer,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        _ => return None,
    };
    let mut msg = ChatMessage::new(role, content_parts(obj.get("content")?)?);
    if let Some(calls) = obj.get("tool_calls") {
        let mut tool_calls = Vec::new();
        for c in calls.as_array()? {
            let co = c.as_object()?;
            let fn_ = co.get("function")?.as_object()?;
            tool_calls.push(ToolCall {
                id: co.get("id")?.as_str()?.to_string(),
                name: fn_.get("name")?.as_str()?.to_string(),
                arguments: fn_.get("arguments")?.as_str()?.to_string(),
            });
        }
        msg.tool_calls = tool_calls;
    }
    msg.tool_call_id = obj.get("tool_call_id").and_then(Value::as_str).map(str::to_string);
    msg.name = obj.get("name").and_then(Value::as_str).map(str::to_string);
    msg.reasoning_content = obj.get("reasoning_content").and_then(Value::as_str).map(str::to_string);
    Some(msg)
}

/// A message's content as parts: a string is one text part, a null is none, an
/// array takes its text and image parts (the `ContentPart` pair; a video part
/// has no variant here and refuses the case).
fn content_parts(content: &Value) -> Option<Vec<ContentPart>> {
    match content {
        Value::Null => Some(Vec::new()),
        Value::String(s) => Some(vec![ContentPart::Text(s.clone())]),
        Value::Array(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                let o = item.as_object()?;
                match o.get("type")?.as_str()? {
                    "text" => parts.push(ContentPart::Text(o.get("text")?.as_str()?.to_string())),
                    "image_url" => {
                        let url = o.get("image_url")?.as_object()?.get("url")?.as_str()?.to_string();
                        parts.push(ContentPart::Image { url });
                    }
                    _ => return None,
                }
            }
            Some(parts)
        }
        Value::Bool(_) | Value::Number(_) | Value::Object(_) => None,
    }
}

/// The corpus' tools as `ToolSpec`s: the `OpenAI` wrapper unwrapped, as every
/// route hands them to `prepare` (basalt @ 0db0a4faa, serve/frontend.py 713),
/// `parameters_json` the schema re-serialized.
fn tool_specs(tools: &Value) -> Option<Vec<ToolSpec>> {
    if tools.is_null() {
        return Some(Vec::new());
    }
    let mut specs = Vec::new();
    for t in tools.as_array()? {
        let o = t.as_object()?;
        if o.get("type")?.as_str()? != "function" {
            return None;
        }
        let fn_ = o.get("function")?.as_object()?;
        let parameters = fn_.get("parameters")?;
        if !parameters.is_object() {
            return None;
        }
        specs.push(ToolSpec {
            name: fn_.get("name")?.as_str()?.to_string(),
            description: match fn_.get("description") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                _ => return None,
            },
            parameters_json: serde_json::to_string(parameters).ok()?,
        });
    }
    Some(specs)
}

// ------------------------------------------------------------- the pack side

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("a u32 slice"))
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("a u64 slice"))
}

/// The `BASALTMF` v2 index entry of one section, read by seek (the reader of
/// `crates/flowtilla-models/tests/qwen4_encoding.rs` 174-208).
fn section_of(pack_path: &Path, want: &str) -> Result<Vec<u8>, String> {
    let mut file = File::open(pack_path).map_err(|e| format!("open {}: {e}", pack_path.display()))?;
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

/// The pack tokenizer of `FLOWTILLA_QWEN4_PACK`, or None (with the skip line
/// printed) when the variable is unset or names no file. The
/// `tokenizer_sha256` check of the models test needs `sha2`, which
/// `crates/flowtilla-engine/Cargo.toml` does not carry (`LE4b`'s report names
/// the missing dev-dependency); the sections are read and `Bpe::from_parts`
/// still refuses a corrupt pack.
pub fn pack_bpe_or_skip() -> Result<Option<Bpe>, String> {
    let Some(raw) = std::env::var_os("FLOWTILLA_QWEN4_PACK") else {
        println!("skipped: FLOWTILLA_QWEN4_PACK is not set");
        return Ok(None);
    };
    let pack_path = PathBuf::from(&raw);
    if !pack_path.is_file() {
        println!("skipped: FLOWTILLA_QWEN4_PACK names no file: {}", pack_path.display());
        return Ok(None);
    }
    let keys = ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"];
    let mut parts: [Option<String>; 4] = [None, None, None, None];
    for (slot, key) in parts.iter_mut().zip(keys) {
        let section = section_of(&pack_path, &format!("tokenizer/{key}"))?;
        *slot = Some(String::from_utf8(section).map_err(|e| format!("section {key} is not UTF-8: {e}"))?);
    }
    let (Some(vocab), Some(merges), Some(types), Some(tokenizer_json)) =
        (parts[0].clone(), parts[1].clone(), parts[2].clone(), parts[3].clone())
    else {
        return Err("pack sections missing".to_string());
    };
    let value: Value = serde_json::from_str(&tokenizer_json).map_err(|e| format!("tokenizer.json: {e}"))?;
    let pre = value.get("pre").and_then(Value::as_str).unwrap_or("qwen35");
    let bpe = Bpe::from_parts(&vocab, &merges, &types, pre).map_err(|e| format!("Bpe::from_parts: {e}"))?;
    Ok(Some(bpe))
}

/// A tiny `Bpe` for the non-pack ids test (`LE4b2` M5): "a", "b" and the merged
/// "ab" are all tokens, so the body/tail junction is observable - encoding the
/// body "a" and the tail "b" on their own gives two ids, while encoding the joined
/// "ab" gives one. No specials; the single merge line keeps `Bpe::from_parts`
/// happy (an empty merges file is a bad line there). The crate's
/// `byte_tok::ByteTokenizer` cannot serve instead: `render`'s tokenizer is a
/// `Bpe`, and a byte-per-byte tokenizer never merges the junction at all.
pub fn junction_bpe() -> Bpe {
    Bpe::from_parts(r#"{"a": 0, "b": 1, "ab": 2}"#, "a b", "[0, 0, 0]", "qwen4")
        .expect("the junction vocabulary is well-formed")
}
