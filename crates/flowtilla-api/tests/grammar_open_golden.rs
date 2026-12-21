use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_api::responses::request::responses_request;
use flowtilla_engine::generate::GenRequest;
use serde_json::Value;

fn case_name(case: &Value) -> &str {
    match case["name"].as_str() {
        Some(name) => name,
        None => panic!("the golden case has a name"),
    }
}

fn request_for(case: &Value) -> GenRequest {
    let name = case_name(case);
    let fields = case["request"]
        .as_object()
        .cloned()
        .unwrap_or_else(|| panic!("{name}: the request is an object"));
    let Some(grammar) = case["grammar_on"].as_bool() else {
        panic!("the golden case has grammar_on");
    };
    let defaults = ChatDefaults {
        grammar,
        ..ChatDefaults::default()
    };
    let Some(route) = case["route"].as_str() else {
        panic!("the golden case has a route");
    };
    match route {
        "chat" => match chat_request(&fields, None, &defaults, false) {
            Ok(request) => request,
            Err(error) => panic!("{name}: chat_request failed: {error}"),
        },
        "anthropic" => match messages_request(&fields, None, &defaults, false, true) {
            Ok(request) => request,
            Err(error) => panic!("{name}: messages_request failed: {error}"),
        },
        "responses" => match responses_request(&fields, None, &defaults, false) {
            Ok(ask) => ask.gen,
            Err(error) => panic!("{name}: responses_request failed: {error:?}"),
        },
        route => panic!("{name}: unknown route {route}"),
    }
}

#[test]
fn grammar_open_matches_the_golden() {
    let golden: Value = match serde_json::from_str(include_str!("data/grammar_open/cases.json")) {
        Ok(golden) => golden,
        Err(error) => panic!("the grammar_open golden is JSON: {error}"),
    };
    let Some(cases) = golden["cases"].as_array() else {
        panic!("the golden has cases");
    };
    for case in cases {
        let name = case_name(case);
        let request = request_for(case);
        let spec = &case["spec"];
        if spec.is_null() {
            assert!(request.grammar.is_none(), "{name}: expected no grammar");
            continue;
        }
        let text = request
            .grammar
            .as_deref()
            .unwrap_or_else(|| panic!("{name}: expected a grammar"));
        let grammar: Value =
            serde_json::from_str(text).unwrap_or_else(|error| panic!("{name}: the grammar is JSON: {error}"));
        assert_eq!(&grammar["kind"], &spec["kind"], "{name}: grammar kind differs");
        assert_eq!(&grammar["tools"], &spec["tools"], "{name}: grammar tools differ");
    }
}
