use std::path::PathBuf;

use flowtilla_engine::family::{Claim, Family};
use flowtilla_engine::shaping::{PState, ShapeParser};
use flowtilla_families::inkling2::dialect::{HEADER, TEXT, THINK, TOOL_JSON};
use flowtilla_families::inkling2::engines::basalt::{shape_dialect, INKLING2};
use flowtilla_families::inkling2::parser::Inkling2Parser;
use serde_json::{json, Value};

fn required<T>(value: Option<T>) -> T {
    value.unwrap_or_else(|| panic!("missing corpus value"))
}

fn dialect_corpus() -> Value {
    let path = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/inkling2/dialect_corpus.json"
    ));
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("read dialect corpus: {error}"));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse dialect corpus: {error}"))
}

fn state_after(tools: Option<&Value>, feeds: &[&str]) -> PState {
    let mut parser = Inkling2Parser::new(true, tools, true);
    for feed in feeds {
        ShapeParser::feed(&mut parser, feed, false);
    }
    ShapeParser::state(&parser)
}

#[test]
fn shape_dialect_carries_none_effort_and_the_spec() {
    let corpus = dialect_corpus();
    let dialect = &corpus["dialect"];
    let shaped = shape_dialect(Vec::new());
    assert_eq!(shaped.none_effort, required(dialect["none_effort"].as_bool()));
    assert_eq!(
        shaped.texts.thinks_in_blocks,
        required(dialect["thinks_in_blocks"].as_bool())
    );
    assert_eq!(shaped.texts.answer_lead, required(dialect["answer_lead"].as_str()));
    assert_eq!(
        shaped.texts.reasoning_close,
        required(dialect["reasoning_close"].as_str())
    );
    assert_eq!(shaped.reasoning_ban, required(dialect["reasoning_ban"].as_str()));
}

#[test]
fn family_claims_only_inkling2() {
    assert_eq!(INKLING2.claims(Some("inkling2"), None, None), Claim::Named);
    for arch in [Some("inkling"), Some("Inkling2"), None] {
        assert_eq!(INKLING2.claims(arch, None, None), Claim::No);
    }
}

#[test]
fn parser_state_maps_every_block_state() {
    let tools = json!([{"name": "f"}]);
    assert_eq!(state_after(Some(&tools), &[""]), PState::Between);
    assert_eq!(state_after(Some(&tools), &[HEADER]), PState::Between);
    assert_eq!(state_after(Some(&tools), &[HEADER, THINK, "a"]), PState::Reasoning);
    assert_eq!(state_after(Some(&tools), &[HEADER, TEXT, "a"]), PState::Content);
    assert_eq!(state_after(Some(&tools), &[HEADER, "f"]), PState::Header);
    assert_eq!(state_after(Some(&tools), &[HEADER, "f", TOOL_JSON, "{"]), PState::Call);
    assert_eq!(state_after(None, &[HEADER, "f", TOOL_JSON, "{"]), PState::LiteralCall);
}

#[test]
fn ends_in_a_quote_is_false() {
    let mut parser = Inkling2Parser::new(true, None, true);
    let input = format!("{HEADER}{TEXT}say \"");
    ShapeParser::feed(&mut parser, &input, false);
    assert!(!ShapeParser::ends_in_a_quote(&parser));
}
