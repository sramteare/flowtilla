//! TM11: the four span definitions of `flowtilla_server::telemetry::spans`,
//! measured with an in-memory exporter.
//!
//! Every test installs its OWN subscriber through
//! `tracing::subscriber::with_default` - never the global one, which
//! `startup::telemetry::init_telemetry` owns - and reads back what its
//! `SdkTracerProvider` exported through a `SimpleSpanProcessor`: the span
//! names, the attribute keys and values, and the parent links. The bridge is
//! `tracing_opentelemetry::layer().with_tracer(..)` with the attributes the
//! layer itself adds - `code.*`, `thread.*`, `target` and the `busy_ns` /
//! `idle_ns` inactivity timings - switched off, so the exported attribute set
//! is exactly the set the span definitions declare and nothing the bridge
//! contributes.
//!
//! A span is opened once per request and once per lifecycle action, never per
//! token or per stream chunk, so `open_the_four` below is the whole cost the
//! tests pay.

#![cfg(feature = "otel")]

use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use opentelemetry::trace::TracerProvider as _;
use opentelemetry::trace::{SpanId, TraceId};
use opentelemetry::KeyValue;
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::trace::{SdkTracerProvider, SpanData, SpanExporter};
use tracing_subscriber::layer::SubscriberExt as _;

use flowtilla_server::telemetry::spans::{self, Action, Api, GenerateEnd};

/// The model the tests name.
const MODEL: &str = "qwen4-35b-a3b";

/// The inbound trace the `traceparent` tests send: the W3C example of the
/// specification, version `00`, the sampled flag set.
const INBOUND_TRACEPARENT: &str = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
const INBOUND_TRACE: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
const INBOUND_SPAN: &str = "00f067aa0ba902b7";

/// A `traceparent` that is not one: the version, the trace id and the span id
/// are all the wrong shape, so the propagator must reject the whole header.
const BROKEN_TRACEPARENT: &str = "qw-not-a-trace-not-a-span-qw";

/// The test's exporter: every exported batch goes to a channel the test
/// drains, so no lock is involved and the SDK's `testing` feature is not
/// asked for.
#[derive(Debug)]
struct CollectingExporter {
    tx: SyncSender<SpanData>,
}

impl CollectingExporter {
    /// Hands one batch to the test's receiver, stopping at a receiver the test
    /// has already dropped: the test then sees missing spans rather than a
    /// hang.
    fn hand_over(&self, batch: Vec<SpanData>) {
        for span in batch {
            if self.tx.send(span).is_err() {
                break;
            }
        }
    }
}

impl SpanExporter for CollectingExporter {
    /// The SDK's `SimpleSpanProcessor` calls this and blocks on the future
    /// (`span_processor.rs:330`), so a future that is ready at once is all the
    /// collector needs; nothing here touches a runtime.
    fn export(&self, batch: Vec<SpanData>) -> impl std::future::Future<Output = OTelSdkResult> + Send {
        self.hand_over(batch);
        std::future::ready(Ok(()))
    }
}

/// One request's four spans, opened the way the router glue will open them:
/// `http.server` at the root with the attributes it knows at once,
/// `router.grant` and `engine.generate` as children entered inside it, and
/// `engine.lifecycle` on its own trace after the request is over.
fn open_the_four() {
    let root = spans::http_server("POST", "/v1/chat/completions", MODEL, Api::Openai, Some("req-1"));
    {
        let request = root.enter();
        spans::record_http_status(&root, 200);

        let grant = spans::router_grant(MODEL);
        {
            let granted = grant.enter();
            spans::record_grant(&grant, "replica-0", true);
            drop(granted);
        }

        let generate = spans::engine_generate();
        {
            let generating = generate.enter();
            spans::record_generate_end(
                &generate,
                &GenerateEnd {
                    finish_reason: "stop",
                    input_tokens: 11,
                    output_tokens: 7,
                    ttft_s: 0.25,
                    prompt_ms: 12.5,
                    decode_ms: 34.25,
                },
            );
            drop(generating);
        }
        drop(request);
    }

    let lifecycle = spans::engine_lifecycle(MODEL, Action::Unload);
    {
        let running = lifecycle.enter();
        spans::record_lifecycle_outcome(&lifecycle, "done");
        drop(running);
    }
}

/// Runs `body` under a subscriber of its own - the `fmt` layer start-up always
/// builds, plus the OpenTelemetry layer when `with_otel_layer` - and answers
/// the spans the provider exported.
fn exported(with_otel_layer: bool, body: impl FnOnce()) -> Vec<SpanData> {
    let (tx, rx) = sync_channel(64);
    let provider = SdkTracerProvider::builder()
        .with_simple_exporter(CollectingExporter { tx })
        .build();
    let otel_layer = with_otel_layer.then(|| {
        tracing_opentelemetry::layer()
            .with_location(false)
            .with_threads(false)
            .with_target(false)
            .with_tracked_inactivity(false)
            .with_tracer(provider.tracer("flowtilla"))
    });
    let subscriber = tracing_subscriber::registry()
        .with(otel_layer)
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::sink));
    tracing::subscriber::with_default(subscriber, body);
    drain(&rx)
}

/// The spans a subscriber with the OpenTelemetry layer exported.
fn exported_with_otel(body: impl FnOnce()) -> Vec<SpanData> {
    exported(true, body)
}

/// The spans a subscriber with the `fmt` layer alone exported: what runs when
/// no endpoint is set and no provider is built (start-up's `Telemetry::exporting`
/// answers false).
fn exported_without_otel(body: impl FnOnce()) -> Vec<SpanData> {
    exported(false, body)
}

/// Everything the exporter received, in arrival order.
fn drain(rx: &Receiver<SpanData>) -> Vec<SpanData> {
    let mut spans = Vec::new();
    while let Ok(span) = rx.try_recv() {
        spans.push(span);
    }
    spans
}

/// The exported spans' names, sorted, so a test can compare the whole set.
fn names(spans: &[SpanData]) -> Vec<String> {
    let mut names: Vec<String> = spans.iter().map(|span| span.name.to_string()).collect();
    names.sort_unstable();
    names
}

/// One span by name, or a panic naming what was exported instead.
fn span_named<'a>(spans: &'a [SpanData], name: &str) -> &'a SpanData {
    match spans.iter().find(|span| span.name == name) {
        Some(span) => span,
        None => panic!("no `{name}` span was exported; got {:#?}", names(spans)),
    }
}

/// A span's attributes sorted by key, so a test compares the whole set and not
/// one of them.
fn sorted(mut attributes: Vec<KeyValue>) -> Vec<KeyValue> {
    attributes.sort_by(|left, right| left.key.as_str().cmp(right.key.as_str()));
    attributes
}

/// One exported span's attributes, sorted by key.
fn attributes(data: &SpanData) -> Vec<KeyValue> {
    sorted(data.attributes.clone())
}

/// A header map from static pairs, so no test builds a header by hand.
fn header_map(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in pairs {
        headers.insert(HeaderName::from_static(name), HeaderValue::from_static(value));
    }
    headers
}

/// The four span names are the contract: a route opens them by name and the
/// collector's dashboards read them by name.
#[test]
fn the_four_span_names_are_exported() {
    let spans = exported_with_otel(open_the_four);
    assert_eq!(
        names(&spans),
        ["engine.generate", "engine.lifecycle", "http.server", "router.grant"],
        "the four spans, and nothing else, are exported"
    );
}

/// `http.server` carries the request's own words: the method, the path, the
/// status recorded at the end, the model and the API family, and the client's
/// `X-Request-Id` under the semantic-convention header key.
#[test]
fn http_server_carries_the_request_attributes() {
    let spans = exported_with_otel(open_the_four);
    let root = span_named(&spans, "http.server");
    assert_eq!(
        attributes(root),
        sorted(vec![
            KeyValue::new("flowtilla.api", "openai"),
            KeyValue::new("flowtilla.model", MODEL),
            KeyValue::new("http.request.header.x-request-id", "req-1"),
            KeyValue::new("http.request.method", "POST"),
            KeyValue::new("http.response.status_code", 200i64),
            KeyValue::new("url.path", "/v1/chat/completions"),
        ]),
        "every `http.server` attribute, its semantic-convention key and its value"
    );
}

/// `router.grant` carries the model, the replica the router granted (recorded
/// at the grant) and whether the request waited in the queue.
#[test]
fn router_grant_carries_the_grant_attributes() {
    let spans = exported_with_otel(open_the_four);
    let grant = span_named(&spans, "router.grant");
    assert_eq!(
        attributes(grant),
        sorted(vec![
            KeyValue::new("flowtilla.model", MODEL),
            KeyValue::new("flowtilla.queued", true),
            KeyValue::new("flowtilla.replica", "replica-0"),
        ]),
        "every `router.grant` attribute"
    );
}

/// `engine.generate` carries what the generation ended with: the finish
/// reason, the two token counts, and the three timings, all recorded at the
/// end.
#[test]
fn engine_generate_carries_the_generation_attributes() {
    let spans = exported_with_otel(open_the_four);
    let generate = span_named(&spans, "engine.generate");
    assert_eq!(
        attributes(generate),
        sorted(vec![
            KeyValue::new("flowtilla.decode_ms", 34.25f64),
            KeyValue::new("flowtilla.finish_reason", "stop"),
            KeyValue::new("flowtilla.prompt_ms", 12.5f64),
            KeyValue::new("flowtilla.ttft_s", 0.25f64),
            KeyValue::new("gen_ai.usage.input_tokens", 11i64),
            KeyValue::new("gen_ai.usage.output_tokens", 7i64),
        ]),
        "every `engine.generate` attribute"
    );
}

/// `engine.lifecycle` is its own root: an action such as `unload` belongs to
/// no request, so it starts a trace of its own and carries the action and the
/// outcome.
#[test]
fn engine_lifecycle_is_its_own_root() {
    let spans = exported_with_otel(open_the_four);
    let lifecycle = span_named(&spans, "engine.lifecycle");
    assert_eq!(
        attributes(lifecycle),
        sorted(vec![
            KeyValue::new("flowtilla.action", "unload"),
            KeyValue::new("flowtilla.model", MODEL),
            KeyValue::new("flowtilla.outcome", "done"),
        ]),
        "every `engine.lifecycle` attribute"
    );
    assert_eq!(
        lifecycle.parent_span_id,
        SpanId::INVALID,
        "a lifecycle action has no parent"
    );
    let root = span_named(&spans, "http.server");
    assert_ne!(
        lifecycle.span_context.trace_id(),
        root.span_context.trace_id(),
        "a lifecycle action is on its own trace"
    );
}

/// `router.grant` is a child of `http.server`: same trace, and the request
/// span as its parent.
#[test]
fn router_grant_is_a_child_of_http_server() {
    let spans = exported_with_otel(open_the_four);
    let root = span_named(&spans, "http.server");
    let grant = span_named(&spans, "router.grant");
    assert_eq!(
        grant.span_context.trace_id(),
        root.span_context.trace_id(),
        "`router.grant` joins the request's trace"
    );
    assert_eq!(
        grant.parent_span_id,
        root.span_context.span_id(),
        "`router.grant`'s parent is the request span"
    );
}

/// `engine.generate` is a child of `http.server` too, through the grant.
#[test]
fn engine_generate_is_a_child_of_http_server() {
    let spans = exported_with_otel(open_the_four);
    let root = span_named(&spans, "http.server");
    let generate = span_named(&spans, "engine.generate");
    assert_eq!(
        generate.span_context.trace_id(),
        root.span_context.trace_id(),
        "`engine.generate` joins the request's trace"
    );
    assert_eq!(
        generate.parent_span_id,
        root.span_context.span_id(),
        "`engine.generate`'s parent is the request span"
    );
}

/// An inbound W3C `traceparent` makes `http.server` a child of the caller:
/// the inbound trace id and the inbound span id, not a new trace.
#[test]
fn an_inbound_traceparent_makes_http_server_a_child() {
    let spans = exported_with_otel(|| {
        let headers = header_map(&[
            ("traceparent", INBOUND_TRACEPARENT),
            ("tracestate", "congo=t61rcWkgMzE"),
        ]);
        let root = spans::http_server("POST", "/v1/chat/completions", MODEL, Api::Control, None);
        spans::set_remote_parent(&root, &headers);
        let request = root.enter();
        spans::record_http_status(&root, 204);
        drop(request);
    });
    let root = span_named(&spans, "http.server");
    assert_eq!(
        root.span_context.trace_id().to_string(),
        INBOUND_TRACE,
        "the request joins the caller's trace"
    );
    assert_eq!(
        root.parent_span_id.to_string(),
        INBOUND_SPAN,
        "the request span's parent is the caller's span"
    );
    assert!(
        root.parent_span_is_remote,
        "the parent came from the wire, so it is remote"
    );
}

/// A `traceparent` that is not one is ignored: the request starts a new trace
/// with no parent rather than failing or inventing an id.
#[test]
fn a_malformed_traceparent_starts_a_new_trace() {
    let spans = exported_with_otel(|| {
        let headers = header_map(&[("traceparent", BROKEN_TRACEPARENT)]);
        let root = spans::http_server("GET", "/v1/status", MODEL, Api::Status, None);
        spans::set_remote_parent(&root, &headers);
        let request = root.enter();
        spans::record_http_status(&root, 200);
        drop(request);
    });
    let root = span_named(&spans, "http.server");
    assert_eq!(
        root.parent_span_id,
        SpanId::INVALID,
        "a broken `traceparent` leaves the request a root"
    );
    assert_ne!(
        root.span_context.trace_id().to_string(),
        INBOUND_TRACE,
        "a broken `traceparent` does not seed the trace id"
    );
    assert!(
        root.span_context.trace_id() != TraceId::INVALID,
        "the new trace still has an id of its own"
    );
}

/// With no OpenTelemetry layer at all - what runs when no endpoint is set -
/// nothing is exported, while the same body exports four spans once the layer
/// is installed. The second half is what keeps the first from passing on a
/// module that exports nothing.
#[test]
fn with_no_otel_layer_no_spans_are_exported() {
    let without = exported_without_otel(open_the_four);
    assert!(
        without.is_empty(),
        "no endpoint means no provider and no export, got {:#?}",
        names(&without)
    );
    let with = exported_with_otel(open_the_four);
    assert_eq!(
        with.len(),
        4,
        "the same body exports four spans once the OTel layer is installed"
    );
}
