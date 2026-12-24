//! The streamed answer: the chunk writer and the frames (LC1,
//! `docs/plan.md` §6).
//!
//! Python: `serve/api/openai.py` 70-78 (the chunk writer) and
//! `serve/handler.py` 1074 (`data: [DONE]`). The chunk here is that writer's
//! text, key order for key order.

use crate::errors::py_string;

/// `data: [DONE]` (`serve/handler.py` 1074): the frame that ends a streamed
/// answer, whatever ran before it.
pub const DONE_FRAME: &str = "data: [DONE]\n\n";

/// One `chat.completion.chunk`, in the Python's key order
/// (`serve/api/openai.py` 70-78). `delta` and `finish` are JSON fragments.
/// `logprobs` is the Python `logprobs_part` JSON text, inserted after
/// `finish_reason` when present.
#[must_use]
pub fn chunk(id: &str, model: &str, created: u64, delta: &str, finish: &str, logprobs: Option<&str>) -> String {
    let logprobs = logprobs.map_or_else(String::new, |part| format!(", \"logprobs\": {part}"));
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"delta\": {}, \"finish_reason\": {}{logprobs}}}]}}",
        py_string(id),
        py_string("chat.completion.chunk"),
        created,
        py_string(model),
        delta,
        finish
    )
}

/// The finish chunk: an empty delta, the finish reason, and the counts - or a
/// null `usage` where the stream ends with a usage-only chunk instead
/// (`serve/api/openai.py` 151-155: `last["usage"] = None if include_usage else
/// usage`). `usage_json` is [`flowtilla_api::openai::response::usage_json`]'s
/// text or the literal `null`. `logprobs` follows `finish_reason` in the
/// choice, as in `serve/api/openai.py::openai_chunks`'s `chunk` and residual `chunk`.
#[must_use]
pub fn finish_chunk(
    id: &str,
    model: &str,
    created: u64,
    finish: &str,
    usage_json: &str,
    logprobs: Option<&str>,
) -> String {
    let logprobs = logprobs.map_or_else(String::new, |part| format!(", \"logprobs\": {part}"));
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {created}, \"model\": {}, \"choices\": [{{\"index\": 0, \"delta\": {{}}, \"finish_reason\": {}{logprobs}}}], \"usage\": {usage_json}}}",
        py_string(id),
        py_string("chat.completion.chunk"),
        py_string(model),
        py_string(finish),
    )
}

/// The usage-only chunk that ends a stream asked for `stream_options.include_usage`:
/// empty `choices` and the counts, `OpenAI`'s shape for the totals apart from the
/// finish (`serve/api/openai.py` 156-158). `usage_json` is
/// [`flowtilla_api::openai::response::usage_json`]'s text.
#[must_use]
pub fn usage_chunk(id: &str, model: &str, created: u64, usage_json: &str) -> String {
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {created}, \"model\": {}, \"choices\": [], \"usage\": {usage_json}}}",
        py_string(id),
        py_string("chat.completion.chunk"),
        py_string(model),
    )
}
