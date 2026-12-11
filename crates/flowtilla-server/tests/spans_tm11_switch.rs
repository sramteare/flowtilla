//! TM11 round 2, item 4: the real switch between "spans are exported" and
//! "spans are not".
//!
//! The test this replaces (`with_no_otel_layer_no_spans_are_exported`) built a
//! subscriber with no OpenTelemetry layer and asserted that nothing was
//! exported. It could not fail: with no layer there is no provider, so nothing
//! was ever going to reach an exporter, and the assertion held whether or not
//! anything in the crate worked.
//!
//! What CAN fail is start-up's own switch. `init_telemetry` builds an exporter
//! only when `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, or the
//! `OTEL_EXPORTER_OTLP_ENDPOINT` base, answers a URL, and
//! `Telemetry::exporting` says whether it did. This test drives that function
//! with neither variable set and checks the two halves of the switch:
//!
//! - the reported half: `Telemetry::exporting()` answers `false`;
//! - the observable half: a span created under the subscriber that was
//!   installed carries NO OpenTelemetry span - no layer, no provider, nothing
//!   for a collector to receive - while the very same span definition under a
//!   subscriber that DOES have the layer does carry one, so the `false` is the
//!   missing layer and not an API that always answers `false`.
//!
//! `init_telemetry` is pure over its lookup, so "the variables are unset" is a
//! lookup that answers `None` for both of them - exactly what a process with
//! neither variable set gives - and this test never depends on the environment
//! it happens to run in.
//!
//! `init_telemetry` installs the GLOBAL subscriber, once per process, so this
//! is the only test in this file that calls it; the second call is asserted to
//! be refused, the rule `src/startup/telemetry.rs`'s own test states. The
//! startup-side test of the same switch is
//! `flowtilla_server`'s unit test
//! `startup::telemetry::tests::telemetry_installs_once_and_never_exports_without_endpoint`.

#![cfg(feature = "otel")]

use opentelemetry::trace::TraceContextExt as _;
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_opentelemetry::OpenTelemetrySpanExt as _;
use tracing_subscriber::layer::SubscriberExt as _;

use flowtilla_server::startup::{init_telemetry, otlp_endpoint, traces_endpoint};
use flowtilla_server::telemetry::spans::{self, Api};

/// A process with neither endpoint variable set: the lookup answers `None` for
/// every key, which is what `std::env::var` gives for both of them when they
/// are absent.
fn no_endpoint(_key: &str) -> Option<String> {
    None
}

/// One `http.server`, opened and answered the way a route opens it.
fn open_a_request() -> tracing::Span {
    let span = spans::http_server("GET", "/v1/status", "/v1/status", None, Api::Status, Some("req-1"));
    let entered = span.enter();
    spans::record_http_status(&span, 200);
    drop(entered);
    span
}

/// With neither endpoint variable set, start-up reports no exporter, and a span
/// opened under the subscriber it installed has no OpenTelemetry span at all:
/// there is no layer to have created one and no provider to export it to.
#[test]
fn no_endpoint_means_no_exporter_and_no_span_context() {
    let telemetry = match init_telemetry(no_endpoint) {
        Ok(telemetry) => telemetry,
        Err(err) => panic!("the first install of this process succeeds: {err}"),
    };
    assert!(
        !telemetry.exporting(),
        "neither endpoint variable is set, so start-up builds no exporter"
    );

    // The switch's own inputs, read off the lookup start-up uses: both
    // variables absent, and a set base is what would turn the exporter on.
    assert_eq!(otlp_endpoint(no_endpoint), None, "the base variable is unset");
    assert_eq!(traces_endpoint(no_endpoint), None, "so no traces URL either");
    assert_eq!(
        traces_endpoint(|key: &str| {
            (key == "OTEL_EXPORTER_OTLP_ENDPOINT").then(|| "http://127.0.0.1:4318".to_owned())
        }),
        Some("http://127.0.0.1:4318/v1/traces".to_owned()),
        "a set base is the other half of the switch"
    );

    // The observable half: the span is live under the installed subscriber -
    // it was opened, entered and recorded above - and it carries no
    // OpenTelemetry span, so nothing about it can reach a collector.
    let span = open_a_request();
    assert!(
        !span.context().has_active_span(),
        "no exporter means no OpenTelemetry layer means no span to export"
    );

    // The converse, which is what keeps the assertion above from passing on an
    // API that always answers `false`: the very same span definition under a
    // subscriber that DOES have the layer carries a span.
    let provider = SdkTracerProvider::builder().build();
    let with_layer =
        tracing_subscriber::registry().with(tracing_opentelemetry::layer().with_tracer(provider.tracer("flowtilla")));
    tracing::subscriber::with_default(with_layer, || {
        let span = open_a_request();
        assert!(
            span.context().has_active_span(),
            "with the layer installed the same span does carry an OpenTelemetry span"
        );
    });

    // The global subscriber is a singleton: a second install is refused.
    match init_telemetry(no_endpoint) {
        Err(err) => assert_eq!(err, "telemetry is already set up"),
        Ok(_) => panic!("the second install must be refused"),
    }
    drop(telemetry);
}
