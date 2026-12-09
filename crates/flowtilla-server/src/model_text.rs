//! The per-model text port: the model's tokenizer and chat template as the
//! server reads them for llama.cpp's `/tokenize`, `/detokenize` and
//! `/apply-template` (Python `serve/handler.py` 1555-1581 `_tokenize`,
//! `_detokenize` and `_apply_template`, basalt-live-main @ 0db0a4faa, which
//! read `svc.tok.encode`, `svc.tok.decode` and `svc.render_text`).
//!
//! It is the port LC5 fills from `flowtilla-models` (the model's own tokenizer
//! and its chat template); the tests here use fakes.

use flowtilla_engine::generate::{ChatMessage, ReasoningSpec, ToolSpec};

/// What one model does with text: its tokenizer and its chat template, as the
/// server reads them for the three text routes.
pub trait ModelText: Send + Sync {
    /// The model's token ids for `text`; with `parse_special`, special-token
    /// text is read as its token (llama.cpp's `/tokenize`).
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32>;

    /// The text of `ids`; `Err` when an id is outside the model's vocabulary.
    ///
    /// # Errors
    ///
    /// The id the model has no token for - Python's `decode` raising
    /// `IndexError`/`KeyError`, which `serve/handler.py` 1572-1575 turns into
    /// the 400 "tokens: an id outside the model's vocabulary".
    fn detokenize(&self, ids: &[u32]) -> Result<String, String>;

    /// The chat template rendered for `messages`, `tools` and the reasoning
    /// ask, as the prompt text; `Err` is the template's refusal.
    ///
    /// # Errors
    ///
    /// The template's own refusal text - the `Err` the `/apply-template` route
    /// answers as the 400 `invalid_request_error`.
    fn render(&self, messages: &[ChatMessage], tools: &[ToolSpec], reasoning: &ReasoningSpec)
        -> Result<String, String>;
}
