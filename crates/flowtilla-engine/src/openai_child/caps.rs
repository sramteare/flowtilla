//! The capability gate of the generic OpenAI-child adapter: a request needing
//! what the engine profile's `caps` say the engine lacks is refused with a 400
//! before anything reaches the engine (docs/plan.md §4). Flowtilla only: the
//! Python has one backend and no such gate.

use crate::generate::{ContentPart, GenRequest, Prompt, ToolChoice};
use crate::outcome::EngineError;
use flowtilla_config::profile::EngineProfile;
use serde_json::Value;

/// The 400 for `req` on `profile`, or `None` when the profile can serve it.
/// Checked in this order, the first that applies answering:
/// tools, `response_format`, a request grammar, logprobs, images, video.
#[must_use]
pub fn caps_refusal(profile: &EngineProfile, req: &GenRequest) -> Option<EngineError> {
    if !profile.caps.tools && !req.tools.is_empty() && !matches!(&req.tool_choice, ToolChoice::None) {
        return Some(failed(format!(
            "tools: the {} engine profile serving this model does not support tool calls",
            profile.name
        )));
    }

    if !profile.caps.grammar && req.response_format.is_some() {
        return Some(failed(format!(
            "response_format: the {} engine profile serving this model does not support structured output",
            profile.name
        )));
    }

    if has_request_grammar(req) {
        return Some(failed(format!(
            "grammar, grammar_schema: the {} engine profile serving this model takes no request grammar; use response_format",
            profile.name
        )));
    }

    if !profile.caps.logprobs && req.logprobs.is_some() {
        return Some(failed(format!(
            "logprobs: the {} engine profile serving this model does not return token logprobs",
            profile.name
        )));
    }

    if !profile.caps.vision && any_content_part(req, |part| matches!(part, ContentPart::Image { .. })) {
        return Some(failed(format!(
            "image input: the {} engine profile serving this model does not take images",
            profile.name
        )));
    }

    if !profile.caps.vision && any_content_part(req, |part| matches!(part, ContentPart::Video { .. })) {
        return Some(failed(format!(
            "video input: the {} engine profile serving this model does not take video",
            profile.name
        )));
    }

    None
}

fn failed(message: String) -> EngineError {
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message,
    }
}

/// Returns whether `req.grammar` is the request's own grammar. GBNF is always
/// own; JSON Schema is own unless `response_format` is a JSON Schema format
/// with the same nested schema. Other grammar kinds are not own.
fn has_request_grammar(req: &GenRequest) -> bool {
    let Some(grammar) = &req.grammar else {
        return false;
    };
    let Ok(Value::Object(grammar)) = serde_json::from_str::<Value>(grammar) else {
        return false;
    };
    let kind = grammar.get("kind").and_then(Value::as_str);
    if kind == Some("gbnf") {
        return true;
    }
    if kind != Some("json_schema") {
        return false;
    }
    let Some(format) = &req.response_format else {
        return true;
    };
    if format.get("type").and_then(Value::as_str) != Some("json_schema") {
        return true;
    }
    let Some(grammar_schema) = grammar.get("schema") else {
        return true;
    };
    format
        .get("json_schema")
        .and_then(|json_schema| json_schema.get("schema"))
        != Some(grammar_schema)
}

fn any_content_part(req: &GenRequest, predicate: impl Fn(&ContentPart) -> bool) -> bool {
    let Prompt::Messages(messages) = &req.input else {
        return false;
    };
    messages.iter().any(|message| message.content.iter().any(&predicate))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{ChatMessage, Role, ToolSpec};
    use crate::openai_child::stream::child_chat_body;
    use flowtilla_config::profile::{builtin, builtins};
    use serde_json::json;

    fn request(content: Vec<ContentPart>) -> GenRequest {
        GenRequest::new(
            Prompt::Messages(vec![ChatMessage {
                role: Role::User,
                content,
                tool_calls: Vec::new(),
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            }]),
            16,
        )
    }

    fn profile(name: &str) -> EngineProfile {
        match builtin(name) {
            Some(profile) => profile,
            None => panic!("built-in profile"),
        }
    }

    fn tool() -> ToolSpec {
        ToolSpec {
            name: "tool".to_string(),
            description: Some("tool".to_string()),
            parameters_json: "{}".to_string(),
        }
    }

    fn assert_refusal(profile: &EngineProfile, req: &GenRequest, expected: &str) {
        let Some(refusal) = caps_refusal(profile, req) else {
            panic!("request should be refused");
        };
        let EngineError::Failed { status, kind, message } = refusal else {
            panic!("unexpected engine error");
        };
        assert_eq!(status, Some(400));
        assert_eq!(kind, "invalid_request_error");
        assert_eq!(message, expected);
    }

    fn chat_body(req: &GenRequest) -> Value {
        let Ok((_, body)) = child_chat_body("m", req) else {
            panic!("chat body should build");
        };
        let Ok(body) = serde_json::from_str(&body) else {
            panic!("body should be JSON");
        };
        body
    }

    #[test]
    fn each_row_refuses_on_a_profile_without_the_cap() {
        let mut req = request(Vec::new());
        req.tools.push(tool());
        assert_refusal(
            &profile("vllm"),
            &req,
            "tools: the vllm engine profile serving this model does not support tool calls",
        );

        let mut req = request(Vec::new());
        req.response_format = Some(json!({"type": "json_object"}));
        assert_refusal(
            &profile("maya"),
            &req,
            "response_format: the maya engine profile serving this model does not support structured output",
        );

        let mut req = request(Vec::new());
        req.logprobs = Some(3);
        let mut profile_without_logprobs = profile("vllm");
        profile_without_logprobs.caps.logprobs = false;
        assert_refusal(
            &profile_without_logprobs,
            &req,
            "logprobs: the vllm engine profile serving this model does not return token logprobs",
        );

        assert_refusal(
            &profile("llama_server"),
            &request(vec![ContentPart::Image {
                url: "image".to_string(),
            }]),
            "image input: the llama_server engine profile serving this model does not take images",
        );
        assert_refusal(
            &profile("llama_server"),
            &request(vec![ContentPart::Video {
                url: "video".to_string(),
                fps: Some(json!(1)),
                max_frames: None,
            }]),
            "video input: the llama_server engine profile serving this model does not take video",
        );
    }

    #[test]
    fn a_request_grammar_is_refused_on_every_child_profile() {
        for profile in builtins() {
            let mut req = request(Vec::new());
            req.grammar = Some(r#"{"kind":"gbnf","bnf":"root ::= \"y\""}"#.to_string());
            assert_refusal(
                &profile,
                &req,
                &format!(
                    "grammar, grammar_schema: the {} engine profile serving this model takes no request grammar; use response_format",
                    profile.name
                ),
            );
        }

        let mut req = request(Vec::new());
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"schema": {}}
        }));
        req.grammar = Some(r#"{"kind":"json_schema","schema":{}}"#.to_string());
        assert!(caps_refusal(&profile("sglang"), &req).is_none());
    }

    #[test]
    fn a_grammar_schema_beside_a_different_response_format_is_refused() {
        let mut req = request(Vec::new());
        req.grammar = Some(r#"{"kind":"json_schema","schema":{"type":"string"}}"#.to_string());
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object"}}
        }));
        assert_refusal(
            &profile("sglang"),
            &req,
            "grammar, grammar_schema: the sglang engine profile serving this model takes no request grammar; use response_format",
        );
    }

    #[test]
    fn a_grammar_schema_beside_a_json_object_format_is_refused() {
        let mut req = request(Vec::new());
        req.grammar = Some(r#"{"kind":"json_schema","schema":{"type":"string"}}"#.to_string());
        req.response_format = Some(json!({"type": "json_object"}));
        assert_refusal(
            &profile("sglang"),
            &req,
            "grammar, grammar_schema: the sglang engine profile serving this model takes no request grammar; use response_format",
        );
    }

    #[test]
    fn tool_choice_none_needs_no_tool_cap() {
        let mut req = request(Vec::new());
        req.tools.push(tool());
        req.tool_choice = ToolChoice::None;
        assert!(caps_refusal(&profile("vllm"), &req).is_none());
    }

    #[test]
    fn a_capable_profile_takes_everything() {
        let mut req = request(vec![ContentPart::Image {
            url: "image".to_string(),
        }]);
        req.tools.push(tool());
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"schema": {}}
        }));
        req.grammar = Some(r#"{"kind":"json_schema","schema":{}}"#.to_string());
        req.logprobs = Some(3);
        assert!(caps_refusal(&profile("sglang"), &req).is_none());
    }

    #[test]
    fn the_first_failing_row_answers() {
        let mut req = request(Vec::new());
        req.response_format = Some(json!({"type": "json_object"}));
        req.grammar = Some(r#"{"kind":"gbnf","bnf":"root ::= \"y\""}"#.to_string());
        assert_refusal(
            &profile("maya"),
            &req,
            "response_format: the maya engine profile serving this model does not support structured output",
        );
    }

    #[test]
    fn response_format_is_forwarded_with_a_name() {
        let mut req = request(Vec::new());
        req.response_format = Some(json!({
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object"}}
        }));
        assert_eq!(
            chat_body(&req)["response_format"],
            json!({
                "type": "json_schema",
                "json_schema": {
                    "schema": {"type": "object"},
                    "name": "response"
                }
            })
        );

        req.response_format = Some(json!({"type": "json_object"}));
        assert_eq!(chat_body(&req)["response_format"], json!({"type": "json_object"}));

        req.response_format = None;
        assert!(chat_body(&req).get("response_format").is_none());
    }
}
