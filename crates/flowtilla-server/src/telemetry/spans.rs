//! The OpenTelemetry span definitions (task TM11, plan §6 phase-2 table;
//! docs/design.md line 9: `tracing` with `OpenTelemetry`, OTLP export).
//!
//! One constructor per span, so a route or the router glue opens one in a line
//! and every attribute key is spelled once, here. The names and the attribute
//! keys are the contract the collector's dashboards read: the OpenTelemetry
//! semantic-convention keys where one exists (`http.request.method`,
//! `url.path`, `http.response.status_code`, `http.request.header.*`,
//! `gen_ai.usage.*_tokens`) and the `flowtilla.*` prefix for the rest.
//!
//! Every attribute a span can carry is declared in its constructor, with
//! `tracing::field::Empty` for the ones only known later; the `record_*`
//! helpers fill those in. A span is therefore created per request and per
//! lifecycle action and never per token or per stream chunk: the whole
//! per-request cost is one `http.server`, one `router.grant` and one
//! `engine.generate`.
//!
//! Nothing here builds an exporter. The `SdkTracerProvider`, the OTLP exporter
//! and the `tracing_opentelemetry` layer belong to start-up
//! (`crate::startup::telemetry::init_telemetry`, task LC5), which installs them
//! only when `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` - or the
//! `OTEL_EXPORTER_OTLP_ENDPOINT` base - is set. Without that the spans are
//! plain `tracing` spans: the `fmt` layer prints them and nothing is exported.
//! [`set_remote_parent`] follows the same rule - it is the SDK's W3C
//! propagator under `#[cfg(feature = "otel")]` and a no-op without it.

use tracing::{field, Span};

/// The API family a request belongs to: the `flowtilla.api` value of its
/// `http.server` span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Api {
    /// `OpenAI`-shaped routes: `/v1/chat/completions`, `/v1/completions`,
    /// `/v1/embeddings`.
    Openai,
    /// The Anthropic-shaped routes: `/v1/messages`.
    Anthropic,
    /// The Responses routes: `/v1/responses`.
    Responses,
    /// A control route: a model's lifecycle, the registry, the shutdown.
    Control,
    /// A status route: `/health`, `/v1/status`, `/metrics`, `/props`.
    Status,
}

impl Api {
    /// The `flowtilla.api` attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Openai => "openai",
            Self::Anthropic => "anthropic",
            Self::Responses => "responses",
            Self::Control => "control",
            Self::Status => "status",
        }
    }
}

/// What an engine lifecycle action does: the `flowtilla.action` value of its
/// `engine.lifecycle` span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    /// The model is loaded into a replica.
    Load,
    /// The model is released from a replica.
    Unload,
    /// The model is parked: its weights stay resident, its slot is released.
    Park,
    /// A parked model is woken again.
    Wake,
}

impl Action {
    /// The `flowtilla.action` attribute value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Load => "load",
            Self::Unload => "unload",
            Self::Park => "park",
            Self::Wake => "wake",
        }
    }
}

/// What one generation ended with: the `engine.generate` span's attributes,
/// all of them recorded once the engine answered `Done`.
///
/// The finish reason and the two milliseconds are the words of the engine's
/// `DONE` line (basalt @ 0db0a4faa serve/engine/process.py 750-754:
/// `prompt_ms` f[3], `decode_ms` f[4], `finish` f[5]), which
/// `flowtilla-engine`'s `FinishReason` and `Timings` already carry; the
/// seconds-to-first-token is the route's own measurement, which the Python
/// does not keep.
///
/// The token counts are `u32` because that is what the engine's `Usage`
/// carries (`flowtilla-engine`'s `Usage::prompt_tokens` and
/// `Usage::completion_tokens`) and because an OpenTelemetry attribute integer
/// is a signed 64-bit value: [`record_generate_end`] widens them with
/// `i64::from`, never with an `as` cast.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerateEnd {
    /// Why the reply ended: the engine's `FinishReason::as_str`, i.e. `stop`,
    /// `length`, `cancel` or `error`.
    pub finish_reason: &'static str,
    /// The prompt's tokens (`gen_ai.usage.input_tokens`).
    pub input_tokens: u32,
    /// The reply's tokens (`gen_ai.usage.output_tokens`).
    pub output_tokens: u32,
    /// Seconds from the request to the first token (`flowtilla.ttft_s`).
    pub ttft_s: f64,
    /// The prompt read's milliseconds (`flowtilla.prompt_ms`), the engine's
    /// `Timings::prompt_ms`.
    pub prompt_ms: f64,
    /// The decode's milliseconds (`flowtilla.decode_ms`), the engine's
    /// `Timings::generate_ms`.
    pub decode_ms: f64,
}

/// The root of one request: opened when the request arrives, closed when its
/// answer is written.
///
/// `method` and `path` are the request line's own words; `model` is the model
/// the request is served by; `api` the family it belongs to; `request_id` the
/// client's `X-Request-Id`, recorded under the semantic-convention header key
/// only when the client sent one. [`record_http_status`] fills in the status
/// code, which is the one attribute not known at open.
#[must_use]
pub fn http_server(method: &str, path: &str, model: &str, api: Api, request_id: Option<&str>) -> Span {
    let span = tracing::info_span!(
        "http.server",
        "http.request.method" = method,
        "url.path" = path,
        "http.response.status_code" = field::Empty,
        "flowtilla.model" = model,
        "flowtilla.api" = api.as_str(),
        "http.request.header.x-request-id" = field::Empty,
    );
    if let Some(request_id) = request_id {
        span.record("http.request.header.x-request-id", request_id);
    }
    span
}

/// The status code the request answered with, as the span closes.
pub fn record_http_status(span: &Span, status: u16) {
    span.record("http.response.status_code", i64::from(status));
}

/// The router's grant of one request to one replica: opened when the request
/// enters the queue, closed when the router grants it. A child of the
/// request's `http.server`, so the wait shows as the gap between the two.
///
/// `model` is declared at open; [`record_grant`] fills in the replica and
/// whether the request queued at all, which are only known at the grant.
#[must_use]
pub fn router_grant(model: &str) -> Span {
    tracing::info_span!(
        "router.grant",
        "flowtilla.model" = model,
        "flowtilla.replica" = field::Empty,
        "flowtilla.queued" = field::Empty,
    )
}

/// The replica the router granted and whether the request waited for it.
pub fn record_grant(span: &Span, replica: &str, queued: bool) {
    span.record("flowtilla.replica", replica);
    span.record("flowtilla.queued", queued);
}

/// One generation: opened when the router's grant lands, closed when the
/// engine answers `Done`. A child of the request's `http.server`, after
/// `router.grant`.
///
/// Every attribute is recorded at the end, through [`record_generate_end`]:
/// none of them is known when the span opens, and the span is one per
/// generation, never one per token.
#[must_use]
pub fn engine_generate() -> Span {
    tracing::info_span!(
        "engine.generate",
        "flowtilla.finish_reason" = field::Empty,
        "gen_ai.usage.input_tokens" = field::Empty,
        "gen_ai.usage.output_tokens" = field::Empty,
        "flowtilla.ttft_s" = field::Empty,
        "flowtilla.prompt_ms" = field::Empty,
        "flowtilla.decode_ms" = field::Empty,
    )
}

/// What the generation ended with, all at once: the finish reason, the two
/// token counts and the three timings.
pub fn record_generate_end(span: &Span, end: &GenerateEnd) {
    span.record("flowtilla.finish_reason", end.finish_reason);
    span.record("gen_ai.usage.input_tokens", i64::from(end.input_tokens));
    span.record("gen_ai.usage.output_tokens", i64::from(end.output_tokens));
    span.record("flowtilla.ttft_s", end.ttft_s);
    span.record("flowtilla.prompt_ms", end.prompt_ms);
    span.record("flowtilla.decode_ms", end.decode_ms);
}

/// One engine lifecycle action: its own root, because an action such as
/// `unload` belongs to no request. Opened when the action starts, closed when
/// it finishes; [`record_lifecycle_outcome`] fills in what it finished with.
#[must_use]
pub fn engine_lifecycle(model: &str, action: Action) -> Span {
    tracing::info_span!(
        "engine.lifecycle",
        "flowtilla.model" = model,
        "flowtilla.action" = action.as_str(),
        "flowtilla.outcome" = field::Empty,
    )
}

/// What the action finished with: `done`, `failed`, `skipped` - whatever the
/// caller's own words are for it.
pub fn record_lifecycle_outcome(span: &Span, outcome: &str) {
    span.record("flowtilla.outcome", outcome);
}

/// An inbound request's headers as the propagator's carrier: the SDK reads
/// `traceparent` and `tracestate` through the `Extractor` trait, and an
/// `axum::http::HeaderMap` lookup is already case-insensitive, so the two are
/// joined here rather than by a second header parser.
#[cfg(feature = "otel")]
struct InboundHeaders<'a>(&'a axum::http::HeaderMap);

#[cfg(feature = "otel")]
impl opentelemetry::propagation::Extractor for InboundHeaders<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|value| value.to_str().ok())
    }

    fn keys(&self) -> Vec<&str> {
        self.0.keys().map(axum::http::HeaderName::as_str).collect()
    }
}

/// Makes `span` a child of the caller's span when the request carried an
/// inbound W3C `traceparent` (and its `tracestate`): the SDK's
/// `TraceContextPropagator` reads the two headers into a remote span context
/// and tracing-opentelemetry's `set_parent` hangs the span off it, so one
/// trace runs from the caller through this request.
///
/// Call it before the span is entered or recorded on: once a span has been
/// started its parent cannot be changed, and `set_parent` then answers
/// `AlreadyStarted`, which is logged at debug and otherwise ignored. A header
/// that is not a `traceparent` is ignored by the propagator - the span stays a
/// root of a new trace - and with no OpenTelemetry layer installed (no
/// endpoint set) there is no layer to find, so this is a no-op either way.
///
/// Without the `otel` feature there is no propagator in the tree at all and
/// this does nothing.
#[cfg(feature = "otel")]
pub fn set_remote_parent(span: &Span, headers: &axum::http::HeaderMap) {
    use opentelemetry::propagation::TextMapPropagator as _;
    use tracing_opentelemetry::OpenTelemetrySpanExt as _;

    let parent = opentelemetry_sdk::propagation::TraceContextPropagator::new()
        .extract_with_context(&opentelemetry::Context::new(), &InboundHeaders(headers));
    if let Err(err) = span.set_parent(parent) {
        tracing::debug!("remote parent not set on the span: {err}");
    }
}

/// See [`set_remote_parent`]: with no `otel` feature there is no propagator,
/// no span context and nothing to hang a span off, so this does nothing.
#[cfg(not(feature = "otel"))]
pub fn set_remote_parent(_span: &Span, _headers: &axum::http::HeaderMap) {}
