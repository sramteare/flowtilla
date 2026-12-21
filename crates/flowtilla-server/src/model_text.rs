//! The per-model text port: the model's tokenizer and chat template as the
//! server reads them for llama.cpp's `/tokenize`, `/detokenize` and
//! `/apply-template` (Python `serve/handler.py` 1555-1589 `_tokenize`,
//! `_detokenize`, `_apply_template` and `_count_tokens`, basalt-live-main @
//! 0db0a4faa, which read `svc.tok.encode`, `svc.tok.decode`,
//! `svc.render_text` and `svc.encode_prompt`), and the production port the
//! start-up wiring fills from a Basalt pack ([`BasaltText`]: the pack's leaked
//! [`Bpe`](flowtilla_models::bpe::Bpe) and its [`RenderModel`] - the same two
//! pieces `basalt_backend` already built for the shaping kit and the served
//! backend).
//!
//! The fakes in the tests stand where the pack's tokenizer and template would
//! be; the routes read the port through the trait alone.

use std::sync::Arc;

use flowtilla_engine::basalt::render::{encode_rendered, render_text, RenderModel, RenderedText};
use flowtilla_engine::generate::{ChatMessage, GenRequest, Prompt, ReasoningSpec, ToolChoice, ToolSpec};
use flowtilla_models::bpe::Bpe;
use serde_json::Value;

/// What one model does with text: its tokenizer and its chat template, as the
/// server reads them for the text routes.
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
    /// ask, as the prompt text; `Err` is the template's refusal. The
    /// `response_format` is the request's checked format (`render_format`'s
    /// chat-shaped value), which the render states in the prompt.
    ///
    /// # Errors
    ///
    /// The template's own refusal text - the `Err` the `/apply-template` route
    /// answers as the 400 `invalid_request_error`.
    fn render(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<String, String>;

    /// The token count of the rendered prompt of `messages`, `tools` and the
    /// reasoning ask (Anthropic's `/v1/messages/count_tokens`, Python
    /// `serve/handler_raw.py::RawRoutes._count_tokens`:
    /// `len(svc.encode_prompt(messages, tools, kw))`), with the request's
    /// checked `response_format` stated in the prompt as [`ModelText::render`]
    /// states it.
    ///
    /// The default is the count the routes ran before the port grew this
    /// method - the prompt rendered and tokenized whole with special tokens
    /// read as tokens - which is Python's answer for a template with no plain
    /// spans and no cuts. A port whose tokenizer reads plain spans and cuts
    /// (the Basalt segment encoder's) overrides it: `encode_prompt` encodes
    /// the rendered prompt with them (`serve/service.py` 1407-1417), and a
    /// flat tokenization of the prompt is not that count.
    ///
    /// # Errors
    ///
    /// The template's refusal (as [`ModelText::render`]'s), or the tokenizer's
    /// refusal of the rendered prompt - both the 400
    /// `invalid_request_error` the count route answers.
    fn count_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<u32, String> {
        let prompt = self.render(messages, tools, reasoning, response_format)?;
        Ok(u32::try_from(self.tokenize(&prompt, true).len()).unwrap_or(u32::MAX))
    }
}

/// The refusal of a model whose pack carries no render this server can read
/// (a template-less Qwen pack: Python falls back to its bundled
/// `serve/chat_template.jinja`, `basalt @ 0db0a4faa serve/server.py`
/// 496-497, which this port has no copy of - `basalt_kit::render_of`'s
/// documented `rust_differs`). Its `/tokenize` and `/detokenize` still answer
/// off the pack's tokenizer; `render` and `count_tokens` answer this refusal
/// as the 400 (a documented follow-up: the bundled template's vendor row).
const NO_TEMPLATE: &str = "this model's pack has no chat template this server can read";

/// The production [`ModelText`] of one Basalt model (task B2): the pack's
/// leaked [`Bpe`] and its [`RenderModel`], the SAME two pieces
/// `main.rs`'s `basalt_backend` built for the shaping kit and
/// `ServedBasalt::with_render` - the port rebuilds neither.
///
/// Python: the `Service` the three text routes read (`serve/handler.py`
/// 1555-1589): `svc.tok` is the pack's tokenizer (`serve/server.py`
/// 354-366 `tokenizer_of`, leaked once by `basalt_kit`), and `svc.render_text`
/// / `svc.encode_prompt` are the engine's Basalt render path
/// (`flowtilla_engine::basalt::render`, the port of `serve/service.py`
/// 1368-1381 and 1407-1417 over the pack's dialect's template).
pub struct BasaltText {
    /// The pack's tokenizer, leaked once by `basalt_kit` (the same `&'static`
    /// the shaping kit and the render carry).
    tok: &'static Bpe,
    /// The pack's chat render, when the pack's dialect has one
    /// (`basalt_kit::render_of`): the same `Arc`
    /// `ServedBasalt::with_render` carries.
    render: Option<Arc<RenderModel>>,
}

impl BasaltText {
    /// The port of one checked Basalt model: its leaked tokenizer and its
    /// render, `None` for a pack the dialect gives no render (see
    /// [`NO_TEMPLATE`]).
    #[must_use]
    pub fn new(tok: &'static Bpe, render: Option<Arc<RenderModel>>) -> Self {
        Self { tok, render }
    }

    /// The rendered prompt of one ask, Python's `svc.render_text`
    /// (`serve/service.py` 1368-1381) over the engine's Basalt render path.
    ///
    /// The [`GenRequest`] the render takes is `Prompt::Messages` with the
    /// request's tools and reasoning and [`ToolChoice::Auto`]: the route's
    /// translation ([`template_request`](flowtilla_api::openai::request::template_request)
    /// / [`count_tokens_request`](flowtilla_api::anthropic::request::count_tokens_request))
    /// already dropped the tools for a none choice and checked the choice, and
    /// Python's `RawRoutes._apply_template` / `RawRoutes._count_tokens`
    /// (`serve/handler_raw.py`) discard the forced opening
    /// (`tools, _ = forced_call(...)`) - so the template sees the tools either
    /// way and no tail is ever part of the prompt these two routes answer.
    ///
    /// `max_context` is [`u32::MAX`] only because `render_text` asks for one to
    /// settle `max_new` (the engine's own text path passes the same shape,
    /// `session_run_steps.rs`); the body and the encoding never read it.
    ///
    /// # Errors
    ///
    /// [`NO_TEMPLATE`] for a pack with no render, else the render's own
    /// refusal - `render_text`'s `EngineError` text, the Python's `ValueError`
    /// the routes answer as the 400.
    fn rendered(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<RenderedText, String> {
        let model = self.render.as_ref().ok_or(NO_TEMPLATE)?;
        let mut request = GenRequest::new(Prompt::Messages(messages.to_vec()), 0);
        request.tools = tools.to_vec();
        request.tool_choice = ToolChoice::Auto;
        request.reasoning = reasoning.clone();
        request.response_format = response_format.cloned();
        let (text, _max_new) = render_text(model, &request, u32::MAX).map_err(|e| e.to_string())?;
        Ok(text)
    }
}

impl ModelText for BasaltText {
    /// Python's `svc.tok.encode(content, parse_special=parse)`
    /// (`serve/handler.py` 1562): the pack's tokenizer over the text, with no
    /// plain spans and no cuts - the `/tokenize` route hands the content as it
    /// is.
    ///
    /// The tokenizer's refusal (`BpeError`: a BPE piece the vocabulary holds no
    /// token for, a failed match) is the Python's uncaught `KeyError` of
    /// `_encode_plain` (`tools/tokenizer.py` 279), which reaches no handler arm
    /// and ends the request at the connection; the trait's `Vec<u32>` cannot
    /// carry an error, so the port logs it and answers the empty list - a
    /// divergence recorded here, unreachable on a pack the start-up accepted
    /// (the kit refuses a pack whose marked tags are not control tokens, and
    /// the byte alphabet covers every byte).
    fn tokenize(&self, text: &str, parse_special: bool) -> Vec<u32> {
        match self.tok.encode(text, parse_special, &[], &[]) {
            Ok(ids) => ids,
            Err(e) => {
                tracing::error!(error = %e, "the tokenizer refused text on /tokenize");
                Vec::new()
            }
        }
    }

    /// Python's `svc.tok.decode(ids)` (`serve/handler.py` 1572): the text of
    /// the ids. An id the vocabulary has no token for - the Python's
    /// `IndexError`/`KeyError` - is the `Err` the route answers as the 400
    /// "tokens: an id outside the model's vocabulary" (1570-1572).
    fn detokenize(&self, ids: &[u32]) -> Result<String, String> {
        self.tok.decode(ids).map_err(|e| e.to_string())
    }

    /// Python's `svc.render_text(messages, tools, thinking_kwargs(kw))[0]`
    /// (`serve/handler_raw.py::RawRoutes._apply_template`): the rendered
    /// prompt body, the tail apart - the count routes discard the forced
    /// opening, so the body is the whole answer.
    fn render(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<String, String> {
        Ok(self.rendered(messages, tools, reasoning, response_format)?.body)
    }

    /// Python's `len(svc.encode_prompt(messages, tools, kw))`
    /// (`serve/handler_raw.py::RawRoutes._count_tokens`): the rendered prompt encoded with its plain
    /// spans and cuts (`serve/service.py` 1407-1417 - the segment encoder's
    /// data spans stay plain text and each segment tokenizes on its own), the
    /// tail apart as `render` is. `encode_rendered` is the engine's one encode
    /// of a [`RenderedText`] (`render.rs`), so the count and the engine's own
    /// prompt ids cannot drift.
    fn count_tokens(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<u32, String> {
        let model = self.render.as_ref().ok_or(NO_TEMPLATE)?;
        let text = self.rendered(messages, tools, reasoning, response_format)?;
        let ids = encode_rendered(model, &text).map_err(|e| e.to_string())?;
        Ok(u32::try_from(ids.len()).unwrap_or(u32::MAX))
    }
}
