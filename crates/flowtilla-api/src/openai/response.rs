//! The answer coming back: the collected `chat.completion` body and the
//! finish-reason map (LC1, `docs/plan.md` §6).
//!
//! Python: `serve/api/openai.py` 173-220 `openai_collect` (the collected body)
//! and 52-55 `finish_reason`. The body here is that writer's text, key order
//! for key order.

use flowtilla_engine::generate::{FinishReason, Timings, Usage};

use crate::errors::py_string;

/// The answer's `id`: `chatcmpl-` plus 24 hex characters
/// (`serve/handler.py` 1051). The turn id stands in for the uuid - it is
/// never reused (`docs/design.md` §3.2), so the answer is as unique and as
/// stable across a retry as Python's.
///
/// `turn` is the router's turn number (`TurnId`'s own `u64`): the id shape
/// needs the number, not the router's type.
#[must_use]
pub fn completion_id(turn: u64) -> String {
    format!("chatcmpl-{turn:024x}")
}

/// The `OpenAI` `finish_reason`: `"length"` for the cap and the room,
/// `"tool_calls"` for a reply that ended on a whole tool call, `"stop"` for
/// everything else (`serve/api/openai.py` 52-55 and 150).
#[must_use]
pub fn openai_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Stop | FinishReason::Cancel | FinishReason::Error => "stop",
    }
}

/// The parts of a collected (non-streamed) answer, as [`completion_body`]
/// writes them. The route reads the engine's deltas into these - the text of
/// the answer and of its thinking, the tool calls merged by index, the finish
/// word, the counts and the timings the engine reported.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collected<'a> {
    /// The answer text, the content deltas joined.
    pub content: &'a str,
    /// The thinking text, the reasoning deltas joined.
    pub reasoning: &'a str,
    /// The tool calls as a JSON array fragment, or empty for none. Python
    /// merges the streamed calls by index and drops a call the output ended
    /// inside (`serve/api/openai.py` 195-197); the route hands the merged
    /// fragment here.
    pub tool_calls: &'a str,
    /// The finish word ([`openai_finish`]'s).
    pub finish: &'a str,
    /// The Python `logprobs_part` JSON text, after `finish_reason` when the
    /// request asked for logprobs (`serve/api/openai.py::openai_collect`).
    pub logprobs: Option<&'a str>,
    /// What the generation cost, the engine's `Done` counts.
    pub usage: Usage,
    /// How long it took, or None where the engine reported no timings (the
    /// body carries `timings` only then, as Python does: `serve/api/openai.py`
    /// 216-217).
    pub timings: Option<Timings>,
}

/// The `usage` object of an answer: the counts and the cached prompt tokens,
/// in the writer's order (`serve/api/openai.py` 152-155). Shared by the
/// collected body and the stream's finish and final chunks, so the shape lives
/// in one place.
#[must_use]
pub fn usage_json(usage: &Usage) -> String {
    let total = u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens);
    // `serve/api/openai.py` 154: `min(x.get("reused") or 0, len(ids))` - the
    // cache serves at most the prompt, so a cached count above it is clamped.
    let cached = usage.cached_tokens.min(usage.prompt_tokens);
    format!(
        "{{\"prompt_tokens\": {}, \"completion_tokens\": {}, \"total_tokens\": {total}, \"prompt_tokens_details\": {{\"cached_tokens\": {}}}}}",
        usage.prompt_tokens, usage.completion_tokens, cached,
    )
}

/// The whole answer of a request that is not streamed
/// (`serve/api/openai.py` 173-219 `openai_collect`): the tokens joined, the
/// last chunk's finish reason, and the counts.
///
/// The key order is the writer's - `id`, `object`, `created`, `model`,
/// `choices`, `usage`, then `timings` when the engine reported any - and
/// within a choice `index`, `message`, `finish_reason`, with a message of
/// `role`, `content`, `reasoning_content` and `tool_calls` as the answer holds
/// them. An empty content is a null, and an empty reasoning or no tool calls
/// are left out, each as Python does (`serve/api/openai.py` 190-199).
#[must_use]
pub fn completion_body(id: &str, model: &str, created: u64, answer: &Collected) -> String {
    // Python: `"".join(content) or None` - an empty reply is a null content,
    // not an empty string.
    let content = if answer.content.is_empty() {
        "null".to_string()
    } else {
        py_string(answer.content)
    };
    // The message: role and content, then the thinking and the calls when the
    // answer holds them - all inside the one object, closed last.
    let mut message = format!("{{\"role\": {}, \"content\": {content}", py_string("assistant"));
    if !answer.reasoning.is_empty() {
        message.push_str(", \"reasoning_content\": ");
        message.push_str(&py_string(answer.reasoning));
    }
    if !answer.tool_calls.is_empty() {
        message.push_str(", \"tool_calls\": ");
        message.push_str(answer.tool_calls);
    }
    message.push('}');
    let mut choice = format!(
        "{{\"index\": 0, \"message\": {message}, \"finish_reason\": {}",
        py_string(answer.finish)
    );
    if let Some(logprobs) = answer.logprobs {
        choice.push_str(", \"logprobs\": ");
        choice.push_str(logprobs);
    }
    choice.push('}');
    let usage = usage_json(&answer.usage);
    // The whole body, left open: `timings` rides before the closing brace, as
    // Python adds it last (`serve/api/openai.py` 216-217).
    let mut body = format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {created}, \"model\": {}, \"choices\": [{choice}], \"usage\": {usage}",
        py_string(id),
        py_string("chat.completion"),
        py_string(model),
    );
    // `timings` only where the engine reported any; the shape is the engine's
    // own two figures.
    if let Some(timings) = answer.timings {
        let fragment = format!(
            ", \"timings\": {{\"prompt_ms\": {}, \"generate_ms\": {}}}",
            timings.prompt_ms, timings.generate_ms
        );
        body.push_str(&fragment);
    }
    body.push('}');
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_tokens_are_clamped_to_the_prompt_tokens() {
        // The conversation cache serves at most the prompt, so a cached count
        // above the prompt is clamped to it rather than written raw (the
        // review's clamp).
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
            cached_tokens: 20,
            ..Usage::default()
        };
        let body = usage_json(&usage);
        assert!(
            body.contains("\"cached_tokens\": 10}"),
            "cached_tokens must be clamped to the prompt: {body}"
        );
    }
}
