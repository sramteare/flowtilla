use std::collections::BTreeMap;

use flowtilla_engine::family::{Family, KitError, KitSettings};
use flowtilla_engine::shaping::{AnswerRoom, ShapeParser};
use flowtilla_families::hy4flash::active;
use flowtilla_families::hy4flash::dialect::{self, Tags};
use flowtilla_families::hy4flash::engines::basalt::HY4FLASH;
use flowtilla_models::parse::EventKind;
use serde_json::Value;

const RENDER_CORPUS: &str = include_str!("data/hy4flash/render_corpus.json");

fn settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

fn sections(template: Option<&str>) -> BTreeMap<String, Vec<u8>> {
    let mut sections = BTreeMap::new();
    sections.insert(
        "vocab.json".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/vocab.json").to_vec(),
    );
    sections.insert(
        "merges.txt".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/merges.txt").to_vec(),
    );
    sections.insert(
        "token_type.json".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/token_type.json").to_vec(),
    );
    sections.insert(
        "tokenizer.json".to_string(),
        include_bytes!("../../flowtilla-server/tests/data/lc5b_tok/tokenizer.json").to_vec(),
    );
    if let Some(template) = template {
        sections.insert("chat_template.jinja".to_string(), template.as_bytes().to_vec());
    }
    sections
}

fn corpus() -> Value {
    match serde_json::from_str(RENDER_CORPUS) {
        Ok(corpus) => corpus,
        Err(error) => panic!("the render corpus is valid JSON: {error}"),
    }
}

fn template<'a>(corpus: &'a Value, label: &str) -> &'a str {
    let Some(template) = corpus[label]["template"].as_str() else {
        panic!("the corpus carries the {label} template");
    };
    template
}

fn suffix(template: &str) -> String {
    match dialect::suffix_of(template) {
        Ok(suffix) => suffix,
        Err(error) => panic!("the pack template has a suffix: {error}"),
    }
}

fn refusal<T>(result: Result<T, KitError>, label: &str) -> KitError {
    match result {
        Ok(_) => panic!("{label} unexpectedly built a kit"),
        Err(error) => error,
    }
}

#[test]
fn kit_uses_one_suffix_for_tags_stops_and_parsers() {
    let corpus = corpus();
    let pack_template = template(&corpus, "pack");
    let pack = Tags::new(&suffix(pack_template));
    let kit = match HY4FLASH.shape_model(&sections(Some(pack_template)), settings()) {
        Ok(kit) => kit,
        Err(error) => panic!("the pack kit builds: {error}"),
    };
    assert_eq!(kit.dialect.texts.reasoning_close, pack.think_end);
    assert_eq!((kit.forced_opening)(Some("f")), format!("{}{}f", pack.calls, pack.call));

    let mut parser = (kit.parser)(true, None, true);
    let input = format!("why{}answer", pack.think_end);
    let mut events = ShapeParser::feed(&mut parser, &input, false);
    events.extend(ShapeParser::finish(&mut parser));
    let mut reasoning = String::new();
    let mut content = String::new();
    for event in events {
        if event.kind == EventKind::Reasoning {
            reasoning.push_str(&event.text);
        } else if event.kind == EventKind::Content {
            content.push_str(&event.text);
        }
    }
    assert_eq!(reasoning, "why");
    assert_eq!(content, "answer");

    let official = refusal(
        HY4FLASH.shape_model(&sections(Some(template(&corpus, "official"))), settings()),
        "the official template beside the pack",
    );
    assert!(
        official.to_string().contains("cannot be served beside one with"),
        "the official refusal names the active suffix: {official}"
    );
    let missing = refusal(
        HY4FLASH.shape_model(&sections(None), settings()),
        "the missing template",
    );
    assert!(
        missing.to_string().contains("cannot be served beside one with"),
        "the fallback refusal names the active suffix: {missing}"
    );
    assert_eq!(active(), pack);
}
