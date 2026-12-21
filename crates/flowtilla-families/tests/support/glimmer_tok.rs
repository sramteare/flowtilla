use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub fn dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../flowtilla-server/tests/data")
        .join(name)
}

pub fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut map = BTreeMap::new();
    for name in ["vocab.json", "merges.txt", "token_type.json", "tokenizer.json"] {
        let path = dir.join(name);
        if let Ok(bytes) = std::fs::read(&path) {
            map.insert(name.to_string(), bytes);
        }
    }
    map
}

pub fn glimmer_sections() -> BTreeMap<String, Vec<u8>> {
    const EOT_ID: usize = 262;
    const END_ID: usize = 263;
    let mut sections = files(&dir("lc5b_tok"));
    sections.insert(
        "tokenizer.json".to_string(),
        serde_json::to_vec(&serde_json::json!({"pre": "museglimmer"}))
            .unwrap_or_else(|err| panic!("the tokenizer.json is JSON: {err}")),
    );
    let mut vocab: serde_json::Value = serde_json::from_slice(&sections["vocab.json"])
        .unwrap_or_else(|err| panic!("the tiny vocab.json is JSON: {err}"));
    let vocab_map = vocab
        .as_object_mut()
        .unwrap_or_else(|| panic!("the vocab is a JSON object"));
    vocab_map.insert(
        flowtilla_families::museglimmer::dialect::EOT.to_string(),
        serde_json::json!(EOT_ID),
    );
    vocab_map.insert(
        flowtilla_families::museglimmer::dialect::END_TEXT.to_string(),
        serde_json::json!(END_ID),
    );
    sections.insert(
        "vocab.json".to_string(),
        serde_json::to_vec(&vocab).unwrap_or_else(|err| panic!("the vocab is JSON: {err}")),
    );
    let mut types: Vec<i64> = serde_json::from_slice(&sections["token_type.json"])
        .unwrap_or_else(|err| panic!("the tiny token_type.json is JSON: {err}"));
    assert_eq!(types.len(), EOT_ID, "the tiny vocab ends where the two controls start");
    types.push(3);
    types.push(3);
    sections.insert(
        "token_type.json".to_string(),
        serde_json::to_vec(&types).unwrap_or_else(|err| panic!("the types are JSON: {err}")),
    );
    sections
}
