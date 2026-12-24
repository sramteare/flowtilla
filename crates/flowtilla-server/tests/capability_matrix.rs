//! The per-backend capability matrix for `/v1/chat/completions` request features.
//!
//! Each row is a real chat request; each column is Basalt or one built-in
//! generic OpenAI-child profile. A request goes through the API layer
//! (`chat_request`) first: its 400s (`n`, `mirostat`) hold for every backend.
//! The Basalt adapter has no capability gate, so the Basalt column asserts the
//! request the engine is handed (tools, format, grammar, the logprobs ask, ...);
//! the reply side of logprobs is proven on the real binary by
//! `tests/logprobs_fake_bin.rs`. A child column runs the adapter's gate
//! (`openai_child::caps::caps_refusal`) and, when it passes, asserts the body
//! `child_chat_body` forwards. A child reply carries no logprobs yet (a
//! follow-up): the matrix asserts only that the ask is forwarded.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_config::profile::{builtin, builtins, EngineProfile};
use flowtilla_engine::generate::{ContentPart, GenRequest, Prompt, ToolChoice};
use flowtilla_engine::openai_child::caps::caps_refusal;
use flowtilla_engine::openai_child::stream::child_chat_body;
use flowtilla_engine::outcome::EngineError;
use serde_json::{json, Value};

const COLUMNS: [&str; 5] = ["basalt", "llama_server", "vllm", "sglang", "maya"];
const N2_API_ERROR: &str = "n: only 1 choice per request, not 2";
const MIROSTAT_API_ERROR: &str = "mirostat: not supported (its state spans the reply, which the speculative windows cannot follow); use top_k/top_p/min_p or the horde list filters";

#[derive(Clone, Copy, Debug)]
enum Expect {
    Accept(&'static [&'static str]),
    AcceptWithout(&'static str),
    Gate(&'static str),
    Api,
}

use Expect::{Accept, AcceptWithout, Api, Gate};

struct Row {
    name: &'static str,
    body: Value,
    expect: [Expect; 5],
}

fn request_body(extra: Value) -> Value {
    let Value::Object(extra) = extra else {
        panic!("extra fields must be an object");
    };
    let mut body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}]
    });
    body.as_object_mut().expect("base body must be an object").extend(extra);
    body
}

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "look",
            "description": "d",
            "parameters": {"type": "object", "properties": {}}
        }
    }])
}

fn rows() -> Vec<Row> {
    let mut rows = tool_rows();
    rows.extend(format_rows());
    rows.extend(generation_rows());
    rows.extend(api_rows());
    rows
}

fn tool_rows() -> Vec<Row> {
    vec![
        Row {
            name: "tools_auto",
            body: request_body(json!({"tools": tools()})),
            expect: [
                Accept(&[]),
                Accept(&["tools"]),
                Gate("tools"),
                Accept(&["tools"]),
                Accept(&["tools"]),
            ],
        },
        Row {
            name: "tools_none",
            body: request_body(json!({"tools": tools(), "tool_choice": "none"})),
            expect: [
                Accept(&[]),
                AcceptWithout("tools"),
                AcceptWithout("tools"),
                AcceptWithout("tools"),
                AcceptWithout("tools"),
            ],
        },
    ]
}

fn format_rows() -> Vec<Row> {
    vec![
        Row {
            name: "json_schema",
            body: request_body(json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object"}}
                }
            })),
            expect: [
                Accept(&[]),
                Accept(&["response_format"]),
                Accept(&["response_format"]),
                Accept(&["response_format"]),
                Gate("response_format"),
            ],
        },
        Row {
            name: "json_object",
            body: request_body(json!({"response_format": {"type": "json_object"}})),
            expect: [
                Accept(&[]),
                Accept(&["response_format"]),
                Accept(&["response_format"]),
                Accept(&["response_format"]),
                Gate("response_format"),
            ],
        },
        Row {
            name: "grammar_schema",
            body: request_body(json!({
                "grammar_schema": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}}
                }
            })),
            expect: [
                Accept(&[]),
                Gate("grammar"),
                Gate("grammar"),
                Gate("grammar"),
                Gate("grammar"),
            ],
        },
        Row {
            name: "grammar_schema_and_format",
            body: request_body(json!({
                "grammar_schema": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}}
                },
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object"}}
                }
            })),
            expect: [
                Accept(&[]),
                Gate("grammar"),
                Gate("grammar"),
                Gate("grammar"),
                Gate("response_format"),
            ],
        },
        Row {
            name: "tools_and_format",
            body: request_body(json!({
                "tools": tools(),
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "x", "schema": {"type": "object"}}
                }
            })),
            expect: [
                Accept(&[]),
                Accept(&["tools", "response_format"]),
                Gate("tools"),
                Accept(&["tools", "response_format"]),
                Gate("response_format"),
            ],
        },
        Row {
            name: "gbnf",
            body: request_body(json!({"grammar": "root ::= \"yes\""})),
            expect: [
                Accept(&[]),
                Gate("grammar"),
                Gate("grammar"),
                Gate("grammar"),
                Gate("grammar"),
            ],
        },
    ]
}

fn generation_rows() -> Vec<Row> {
    vec![
        Row {
            name: "logprobs",
            body: request_body(json!({"logprobs": true, "top_logprobs": 2})),
            expect: [
                Accept(&[]),
                Accept(&["logprobs", "top_logprobs"]),
                Accept(&["logprobs", "top_logprobs"]),
                Accept(&["logprobs", "top_logprobs"]),
                Accept(&["logprobs", "top_logprobs"]),
            ],
        },
        Row {
            name: "image",
            body: request_body(json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                    ]
                }]
            })),
            expect: [
                Accept(&[]),
                Gate("image"),
                Accept(&["messages"]),
                Accept(&["messages"]),
                Accept(&["messages"]),
            ],
        },
        Row {
            name: "logit_bias",
            body: request_body(json!({"logit_bias": {"5": 1.5}})),
            expect: [
                Accept(&[]),
                Accept(&["logit_bias"]),
                Accept(&["logit_bias"]),
                Accept(&["logit_bias"]),
                Accept(&["logit_bias"]),
            ],
        },
        Row {
            name: "sampling",
            body: request_body(json!({"seed": 7, "top_k": 20, "stop": ["END"]})),
            expect: [
                Accept(&[]),
                Accept(&["seed", "stop", "top_k"]),
                Accept(&["seed", "stop", "top_k"]),
                Accept(&["seed", "stop", "top_k"]),
                Accept(&["seed", "stop", "top_k"]),
            ],
        },
    ]
}

fn api_rows() -> Vec<Row> {
    vec![
        Row {
            name: "n2",
            body: request_body(json!({"n": 2})),
            expect: [Api; 5],
        },
        Row {
            name: "mirostat",
            body: request_body(json!({"mirostat": 2})),
            expect: [Api; 5],
        },
    ]
}

fn gate_text(kind: &str, profile: &str) -> String {
    match kind {
        "tools" => format!("tools: the {profile} engine profile serving this model does not support tool calls"),
        "response_format" => format!(
            "response_format: the {profile} engine profile serving this model does not support structured output"
        ),
        "grammar" => format!(
            "grammar, grammar_schema: the {profile} engine profile serving this model takes no request grammar; use response_format"
        ),
        "image" => format!("image input: the {profile} engine profile serving this model does not take images"),
        _ => panic!("unknown gate kind"),
    }
}

fn expected_api_error(row: &str) -> &'static str {
    match row {
        "n2" => N2_API_ERROR,
        "mirostat" => MIROSTAT_API_ERROR,
        _ => panic!("not an API-layer row"),
    }
}

fn basalt_check(condition: bool, row: &str, message: impl Into<String>) -> Option<String> {
    if condition {
        None
    } else {
        Some(format!("{row}/basalt: {}", message.into()))
    }
}

fn one_look_tool(req: &GenRequest) -> bool {
    req.tools.len() == 1 && req.tools[0].name == "look"
}

fn tool_names(req: &GenRequest) -> Vec<&str> {
    req.tools.iter().map(|tool| tool.name.as_str()).collect()
}

fn image_urls(req: &GenRequest) -> Vec<&str> {
    let Prompt::Messages(messages) = &req.input else {
        return Vec::new();
    };
    messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|part| {
            if let ContentPart::Image { url, .. } = part {
                Some(url.as_str())
            } else {
                None
            }
        })
        .collect()
}

fn check_basalt_tools(row: &str, req: &GenRequest) -> Option<String> {
    match row {
        "tools_auto" => basalt_check(
            one_look_tool(req) && matches!(&req.tool_choice, ToolChoice::Auto),
            row,
            format!(
                "expected one tool named \"look\" and tool_choice Auto, got tools {:?} and tool_choice {:?}",
                tool_names(req),
                req.tool_choice
            ),
        ),
        "tools_none" => basalt_check(
            matches!(&req.tool_choice, ToolChoice::None),
            row,
            format!("expected tool_choice None, got {:?}", req.tool_choice),
        ),
        "tools_and_format" => basalt_check(
            one_look_tool(req) && req.response_format.is_some(),
            row,
            format!(
                "expected one tool and response_format Some, got tools {:?} and response_format {:?}",
                tool_names(req),
                req.response_format
            ),
        ),
        _ => panic!("not a Basalt tools row"),
    }
}

fn check_basalt_format(row: &str, req: &GenRequest) -> Option<String> {
    let grammar = req
        .grammar
        .as_deref()
        .and_then(|grammar| serde_json::from_str::<Value>(grammar).ok());
    let kind = grammar
        .as_ref()
        .and_then(|grammar| grammar.get("kind"))
        .and_then(Value::as_str);
    match row {
        "json_schema" => {
            let expected = json!({
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            });
            basalt_check(
                req.response_format.as_ref() == Some(&expected) && kind == Some("json_schema"),
                row,
                format!(
                    "expected response_format {expected:?} and grammar kind json_schema, got response_format {:?} and grammar kind {kind:?}",
                    req.response_format
                ),
            )
        }
        "json_object" => {
            let expected = json!({"type": "json_object"});
            basalt_check(
                req.response_format.as_ref() == Some(&expected) && kind == Some("json_object"),
                row,
                format!(
                    "expected response_format {expected:?} and grammar kind json_object, got response_format {:?} and grammar kind {kind:?}",
                    req.response_format
                ),
            )
        }
        "gbnf" => basalt_check(
            kind == Some("gbnf"),
            row,
            format!("expected grammar kind gbnf, got {kind:?}"),
        ),
        "grammar_schema" => basalt_check(
            kind == Some("json_schema") && req.response_format.is_none(),
            row,
            format!(
                "expected grammar kind json_schema and response_format None, got grammar kind {kind:?} and response_format {:?}",
                req.response_format
            ),
        ),
        "grammar_schema_and_format" => {
            let expected_schema = json!({
                "type": "object",
                "properties": {"a": {"type": "string"}}
            });
            let schema = grammar.as_ref().and_then(|grammar| grammar.get("schema"));
            basalt_check(
                kind == Some("json_schema")
                    && schema == Some(&expected_schema)
                    && req.response_format.is_some(),
                row,
                format!(
                    "expected grammar kind json_schema with schema {expected_schema:?} and response_format Some, got grammar {grammar:?} and response_format {:?}",
                    req.response_format
                ),
            )
        }
        _ => panic!("not a Basalt format row"),
    }
}

fn check_basalt_generation(row: &str, req: &GenRequest) -> Option<String> {
    match row {
        "logprobs" => {
            let expected = Some(2);
            basalt_check(
                req.logprobs == expected,
                row,
                format!("expected logprobs {expected:?}, got {:?}", req.logprobs),
            )
        }
        "image" => {
            let urls = image_urls(req);
            basalt_check(
                urls.contains(&"https://example.com/a.png"),
                row,
                format!("expected image url https://example.com/a.png, got {urls:?}"),
            )
        }
        "logit_bias" => {
            let expected: Vec<(u32, f64)> = vec![(5, 1.5)];
            basalt_check(
                req.sampling.logit_bias == expected,
                row,
                format!("expected logit_bias {expected:?}, got {:?}", req.sampling.logit_bias),
            )
        }
        "sampling" => {
            let expected_stop = vec!["END".to_string()];
            basalt_check(
                req.sampling.seed == Some(7)
                    && req.sampling.top_k == Some(20)
                    && req.stop.as_slice() == expected_stop.as_slice(),
                row,
                format!(
                    "expected seed Some(7), top_k Some(20), stop {expected_stop:?}, got seed {:?}, top_k {:?}, stop {:?}",
                    req.sampling.seed, req.sampling.top_k, req.stop
                ),
            )
        }
        _ => panic!("not a Basalt generation row"),
    }
}

fn check_basalt(row: &str, req: &GenRequest) -> Option<String> {
    match row {
        "tools_auto" | "tools_none" | "tools_and_format" => check_basalt_tools(row, req),
        "json_schema" | "json_object" | "gbnf" | "grammar_schema" | "grammar_schema_and_format" => {
            check_basalt_format(row, req)
        }
        "logprobs" | "image" | "logit_bias" | "sampling" => check_basalt_generation(row, req),
        _ => panic!("not a Basalt capability row"),
    }
}

fn check_child_accept(
    row_name: &str,
    column: &str,
    profile: &EngineProfile,
    req: &GenRequest,
    keys: &[&str],
    without: Option<&str>,
    mismatches: &mut Vec<String>,
) {
    match caps_refusal(profile, req) {
        Some(EngineError::Failed { status, message, .. }) => {
            mismatches.push(format!(
                "{row_name}/{column}: expected acceptance, got capability refusal status {status:?} message {message:?}"
            ));
            return;
        }
        Some(_) => {
            mismatches.push(format!(
                "{row_name}/{column}: expected acceptance, got a non-400 capability refusal"
            ));
            return;
        }
        None => {}
    }

    let Ok((path, body_json)) = child_chat_body("m", req) else {
        mismatches.push(format!("{row_name}/{column}: child_chat_body failed"));
        return;
    };
    if path != "/v1/chat/completions" {
        mismatches.push(format!("{row_name}/{column}: wrong child path {path:?}"));
    }
    let Ok(body) = serde_json::from_str::<Value>(&body_json) else {
        mismatches.push(format!("{row_name}/{column}: child body is not JSON"));
        return;
    };

    for key in keys {
        if body.get(*key).is_none() {
            mismatches.push(format!("{row_name}/{column}: missing forwarded key {key}"));
        }
    }
    if let Some(key) = without {
        if body.get(key).is_some() {
            mismatches.push(format!("{row_name}/{column}: unexpected forwarded key {key}"));
        }
    }

    if row_name == "json_schema" {
        let expected = json!({
            "type": "json_schema",
            "json_schema": {
                "schema": {"type": "object"},
                "name": "response"
            }
        });
        if body.get("response_format") != Some(&expected) {
            mismatches.push(format!(
                "{row_name}/{column}: expected forwarded response_format {expected:?}, got {:?}",
                body.get("response_format")
            ));
        }
    }

    if row_name == "image" {
        let has_image_url = body
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|messages| messages.first())
            .and_then(|message| message.get("content"))
            .and_then(Value::as_array)
            .is_some_and(|content| {
                content.iter().any(|part| {
                    part.get("image_url").is_some() || part.get("type").and_then(Value::as_str) == Some("image_url")
                })
            });
        if !has_image_url {
            mismatches.push(format!(
                "{row_name}/{column}: forwarded messages have no image_url part"
            ));
        }
    }
}

#[test]
fn capability_matrix() {
    let mut mismatches = Vec::new();
    for row in rows() {
        let fields = row.body.as_object().expect("row body must be an object");
        for (column_index, expect) in row.expect.iter().enumerate() {
            let column = COLUMNS[column_index];
            let api = chat_request(
                fields,
                None,
                &ChatDefaults {
                    grammar: true,
                    ..ChatDefaults::default()
                },
                true,
            );
            match api {
                Err(message) => match expect {
                    Api => {
                        let expected = expected_api_error(row.name);
                        if message != expected {
                            mismatches.push(format!(
                                "{}/{}: expected API 400 {expected:?}, got {message:?}",
                                row.name, column
                            ));
                        }
                    }
                    Accept(_) | AcceptWithout(_) | Gate(_) => mismatches.push(format!(
                        "{}/{}: expected {expect:?}, got API 400 {message:?}",
                        row.name, column
                    )),
                },
                Ok(req) => {
                    if column_index == 0 {
                        if let Api = expect {
                            mismatches.push(format!(
                                "{}/{}: expected API 400 {:?}, got accepted",
                                row.name,
                                column,
                                expected_api_error(row.name)
                            ));
                        } else if let Gate(_) = expect {
                            mismatches.push(format!(
                                "{}/{}: Basalt cannot have a capability-gate expectation",
                                row.name, column
                            ));
                        } else if let Some(mismatch) = check_basalt(row.name, &req) {
                            mismatches.push(mismatch);
                        }
                        continue;
                    }

                    let profile = builtin(column).expect("built-in profile");
                    match expect {
                        Api => mismatches.push(format!(
                            "{}/{}: expected API 400 {:?}, got accepted",
                            row.name,
                            column,
                            expected_api_error(row.name)
                        )),
                        Gate(kind) => {
                            let expected = gate_text(kind, &profile.name);
                            match caps_refusal(&profile, &req) {
                                Some(EngineError::Failed {
                                    status,
                                    kind: error_kind,
                                    message,
                                }) => {
                                    if status != Some(400)
                                        || error_kind != "invalid_request_error"
                                        || message != expected
                                    {
                                        mismatches.push(format!(
                                            "{}/{}: expected gate 400 {expected:?}, got status {status:?} kind {error_kind:?} message {message:?}",
                                            row.name, column
                                        ));
                                    }
                                }
                                Some(_) => mismatches.push(format!(
                                    "{}/{}: expected gate 400 {expected:?}, got another engine error",
                                    row.name, column
                                )),
                                None => mismatches.push(format!(
                                    "{}/{}: expected gate 400 {expected:?}, got acceptance",
                                    row.name, column
                                )),
                            }
                        }
                        Accept(keys) => {
                            check_child_accept(row.name, column, &profile, &req, keys, None, &mut mismatches);
                        }
                        AcceptWithout(key) => {
                            check_child_accept(row.name, column, &profile, &req, &[], Some(key), &mut mismatches);
                        }
                    }
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn every_builtin_profile_is_a_column() {
    let mut names: Vec<String> = builtins().into_iter().map(|profile| profile.name.clone()).collect();
    names.sort();
    let expected = vec![
        "llama_server".to_string(),
        "maya".to_string(),
        "sglang".to_string(),
        "vllm".to_string(),
    ];
    assert_eq!(names, expected);
}
