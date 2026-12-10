#[cfg(not(feature = "otel"))]
use tracing_subscriber::layer::Identity;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::EnvFilter;

#[cfg(feature = "otel")]
use opentelemetry::trace::TracerProvider as _;
#[cfg(feature = "otel")]
use opentelemetry_sdk::trace::SdkTracerProvider;

/// The OTLP collector's base URL: `OTEL_EXPORTER_OTLP_ENDPOINT` read through
/// the given lookup and trimmed, `None` when absent or blank (plan §12 item 3,
/// docs/design.md line 9: `tracing` with `OpenTelemetry`, OTLP export). Pure
/// over the lookup, so a test passes its own and no environment is touched.
/// [`traces_endpoint`] turns this base into the URL the exporter gets.
#[must_use]
pub fn otlp_endpoint(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    var("OTEL_EXPORTER_OTLP_ENDPOINT")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// The URL the span exporter is pointed at (the OTLP/HTTP signal-path rule,
/// which opentelemetry-otlp 0.33 applies only to endpoints read from the
/// environment, never to a programmatically set one): a set
/// `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (trimmed, non-blank - the per-signal
/// variable of the OTLP specification) stands as-is; else the
/// [`otlp_endpoint`] base without its trailing `/` plus the traces path
/// `/v1/traces`; else `None`. Pointing the exporter at the bare base instead
/// posts spans to `http://host:4318` where a collector answers 404.
#[must_use]
pub fn traces_endpoint(var: impl Fn(&str) -> Option<String>) -> Option<String> {
    var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .or_else(|| otlp_endpoint(&var).map(|base| format!("{}/v1/traces", base.trim_end_matches('/'))))
}

/// The telemetry half of the installed global subscriber. With the `otel`
/// feature and a [`traces_endpoint`] it owns the `SdkTracerProvider` whose
/// batch exporter feeds the collector; without either it owns nothing and
/// [`Telemetry::exporting`] says so. Dropping it flushes and shuts that
/// provider down, so spans recorded before the process exits still reach the
/// collector (`shutdown` drains the batch buffer and joins the batch
/// processor's worker thread; it needs no async runtime). Basalt's `[server]`
/// console lines are not kept (docs/design.md line 87) - log lines are
/// `tracing` events only.
pub struct Telemetry {
    #[cfg(feature = "otel")]
    provider: Option<SdkTracerProvider>,
}

impl Telemetry {
    /// Whether an OTLP exporter is live: only with the `otel` feature and a
    /// provider built from an endpoint; false whenever nothing is exported.
    #[must_use]
    pub fn exporting(&self) -> bool {
        #[cfg(feature = "otel")]
        {
            self.provider.is_some()
        }
        #[cfg(not(feature = "otel"))]
        {
            false
        }
    }
}

#[cfg(feature = "otel")]
impl Drop for Telemetry {
    fn drop(&mut self) {
        if let Some(provider) = self.provider.take() {
            if let Err(err) = provider.shutdown() {
                tracing::debug!("otel tracer provider shutdown failed: {err}");
            }
        }
    }
}

/// Installs the global `tracing` subscriber exactly once (plan §12 item 3,
/// docs/design.md line 9): a `fmt` layer to stderr filtered by an `EnvFilter`
/// from `RUST_LOG` read through `var` (default `info`), plus - `otel` feature
/// compiled in AND [`traces_endpoint`] answering `Some` - an OTLP http/proto
/// span exporter on the stable `BatchSpanProcessor` (its own worker thread),
/// bridged by `tracing_opentelemetry::layer()`. Without an endpoint no
/// exporter, no provider and no network client is built at all. The service
/// name resource of the provider is `flowtilla`. Basalt's `[server]` console
/// lines are not kept (docs/design.md line 87): every line goes through
/// `tracing`.
///
/// Call it BEFORE a tokio runtime is built (`main.rs` will do so in a later
/// run): with an endpoint the exporter's blocking reqwest client is created
/// here, and reqwest's blocking client panics when built inside a runtime.
///
/// # Errors
///
/// - `RUST_LOG` does not parse as an `EnvFilter`;
/// - the exporter half fails to build (`otlp_provider`'s text);
/// - a subscriber is already installed: `"telemetry is already set up"`.
pub fn init_telemetry(var: impl Fn(&str) -> Option<String>) -> Result<Telemetry, String> {
    let filter = EnvFilter::try_new(var("RUST_LOG").unwrap_or_else(|| "info".to_owned()))
        .map_err(|err| format!("RUST_LOG: {err}"))?;

    #[cfg(feature = "otel")]
    let provider = traces_endpoint(&var).map(|url| otlp_provider(&url)).transpose()?;
    #[cfg(feature = "otel")]
    let otel_layer = provider
        .as_ref()
        .map(|provider| tracing_opentelemetry::layer().with_tracer(provider.tracer("flowtilla")));
    #[cfg(not(feature = "otel"))]
    let otel_layer: Option<Identity> = None;

    let subscriber = tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(otel_layer);
    subscriber
        .try_init()
        .map_err(|_| "telemetry is already set up".to_owned())?;

    tracing::debug!("telemetry subscriber installed");
    Ok(Telemetry {
        #[cfg(feature = "otel")]
        provider,
    })
}

/// The exporting half on its own (only compiled with `otel`): the OTLP
/// http/proto span exporter aimed at the full traces URL `traces_url` (what
/// [`traces_endpoint`] answers - the exporter uses a programmatic endpoint
/// as-is and appends no signal path), batched on the stable
/// `BatchSpanProcessor` (its own worker thread, no runtime argument) under a
/// provider whose `service.name` is `flowtilla`. Nothing touches the network:
/// the exporter connects only when a batch is sent, so building against an
/// absent collector succeeds. It does build the blocking reqwest client, so
/// like `init_telemetry` it must not run inside a tokio runtime.
#[cfg(feature = "otel")]
fn otlp_provider(traces_url: &str) -> Result<SdkTracerProvider, String> {
    use opentelemetry_otlp::WithExportConfig as _;
    use opentelemetry_sdk::trace::BatchSpanProcessor;

    let exporter = opentelemetry_otlp::SpanExporter::builder()
        .with_http()
        .with_endpoint(traces_url)
        .build()
        .map_err(|err| format!("OTLP span exporter for {traces_url}: {err}"))?;
    let batch = BatchSpanProcessor::builder(exporter).build();
    let resource = opentelemetry_sdk::Resource::builder()
        .with_service_name("flowtilla".to_owned())
        .build();
    Ok(SdkTracerProvider::builder()
        .with_span_processor(batch)
        .with_resource(resource)
        .build())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    // `otlp_endpoint`: absent, blank (trimmed away) and set (trimmed).
    #[test]
    fn otlp_endpoint_absent_blank_or_trimmed() {
        assert_eq!(otlp_endpoint(|_| None), None);
        assert_eq!(otlp_endpoint(|_| Some("  ".to_owned())), None);
        let found = otlp_endpoint(|k| {
            if k == "OTEL_EXPORTER_OTLP_ENDPOINT" {
                Some(" http://127.0.0.1:4318 ".to_owned())
            } else {
                None
            }
        });
        assert_eq!(found.as_deref(), Some("http://127.0.0.1:4318"));
    }

    // `traces_endpoint`: the base gets the traces path (with or without a
    // trailing `/`), the per-signal variable stands as-is and wins over the
    // base, blank or absent values answer `None`.
    #[test]
    fn traces_endpoint_appends_the_path_or_takes_the_per_signal_url() {
        let base = |v: &str| {
            let v = v.to_owned();
            move |k: &str| (k == "OTEL_EXPORTER_OTLP_ENDPOINT").then(|| v.clone())
        };
        assert_eq!(
            traces_endpoint(base("http://h:4318")).as_deref(),
            Some("http://h:4318/v1/traces")
        );
        assert_eq!(
            traces_endpoint(base("http://h:4318/")).as_deref(),
            Some("http://h:4318/v1/traces")
        );
        assert_eq!(
            traces_endpoint(|k| match k {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" => Some(" http://t:4318/v1/traces?sig=1 ".to_owned()),
                "OTEL_EXPORTER_OTLP_ENDPOINT" => Some("http://h:4318".to_owned()),
                _ => None,
            })
            .as_deref(),
            Some("http://t:4318/v1/traces?sig=1"),
        );
        assert_eq!(traces_endpoint(|_| None), None);
        assert_eq!(traces_endpoint(|_| Some("  ".to_owned())), None);
    }

    // The global subscriber is a process-wide singleton, so EVERYTHING that
    // installs one lives in this one test: the first `init_telemetry` (its
    // `RUST_LOG` through the lookup, no endpoint) installs the fmt-only
    // subscriber and exports nothing, and the second call is refused. No
    // other test may call `init_telemetry`.
    #[test]
    fn telemetry_installs_once_and_never_exports_without_endpoint() {
        let telemetry = init_telemetry(|k| if k == "RUST_LOG" { Some("warn".to_owned()) } else { None })
            .expect("the first install succeeds");
        assert!(!telemetry.exporting(), "no endpoint means no exporter");
        drop(telemetry);
        match init_telemetry(|_| None) {
            Err(err) => assert_eq!(err, "telemetry is already set up"),
            Ok(_) => panic!("the second install must be refused"),
        }
    }

    // With `otel` on: `traces_endpoint` turns a set base into the full
    // traces URL, and the exporter half alone (`otlp_provider`) builds for
    // `http://127.0.0.1:4318/v1/traces` with no collector listening -
    // building sends nothing. A plain `#[test]` on purpose: the exporter's
    // blocking reqwest client must be built OUTSIDE a tokio runtime, and the
    // std-thread batch processor needs none. The test does not flush; the
    // `shutdown` error (there is no collector) is ignored.
    #[cfg(feature = "otel")]
    #[test]
    fn traces_endpoint_value_and_provider_builds_without_collector() {
        let found = traces_endpoint(|k| {
            if k == "OTEL_EXPORTER_OTLP_ENDPOINT" {
                Some(" http://127.0.0.1:4318 ".to_owned())
            } else {
                None
            }
        });
        assert_eq!(found.as_deref(), Some("http://127.0.0.1:4318/v1/traces"));
        let provider =
            otlp_provider("http://127.0.0.1:4318/v1/traces").expect("the exporter half builds with nothing listening");
        let _ = provider.shutdown();
    }
}
