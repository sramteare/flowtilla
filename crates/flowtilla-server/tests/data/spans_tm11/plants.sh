#!/usr/bin/env bash
# TM11 plants: one per assertion the span module's tests make. A plant breaks
# the code that assertion guards, runs the suite, and is caught only when a
# named test FAILS - nextest's `FAIL [` lines - with the judging rule in
# judge() as the only criterion.
#
# usage: bash crates/flowtilla-server/tests/data/spans_tm11/plants.sh
#
# SNAPSHOTS rule: every run copies each source it plants into
# target/plants/spans_tm11/<name>.orig FRESH from the current working file and
# restores only from the copy it made in that same run. A snapshot already
# present at start is a leftover from an earlier run - it may be older than the
# working file (a finished run) or the only clean copy of it (a killed run), and
# the script never decides which, so it refuses to run (exit 2) rather than
# silently reverting a newer edit. Every snapshot is deleted at the end of a
# clean run, after the final restore and md5 check.
#
# Every plant is applied to the real source and undone with `cp`, never with
# git. The md5 of BOTH sources is compared before and after the whole run, so a
# plant that was left applied is a FAIL the script reports rather than leaves
# behind.
#
# Plain cargo: no guard, no jobserver wrapper, no scope. Run it from anywhere
# inside the repository; it finds the root from its own path.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
ROOT="$(cd "$HERE/../../../../.." && pwd)" || exit 1
SPANS="crates/flowtilla-server/src/telemetry/spans.rs"
STARTUP="crates/flowtilla-server/src/startup/telemetry.rs"
PLANTS="$ROOT/target/plants/spans_tm11"

[ -f "$ROOT/$SPANS" ] || {
    echo "plants: $ROOT/$SPANS is missing"
    exit 1
}
[ -f "$ROOT/$STARTUP" ] || {
    echo "plants: $ROOT/$STARTUP is missing"
    exit 1
}
mkdir -p "$PLANTS" || exit 1

# The stale-snapshot rule: a .orig already under target/plants/spans_tm11 came
# from an earlier run. It may be older than the working file (a finished run) or
# the only clean copy of it (a killed run), so the script never decides which and
# refuses to run.
STALE=0
for snap in "$PLANTS"/*.orig; do
    [ -e "$snap" ] || continue
    echo "SCRIPT ERROR: snapshot $snap is left from an earlier run. If that run was killed, the working file may still be planted: diff the two, restore the working file from the snapshot if it is planted, then delete the snapshot"
    STALE=1
done
[ "$STALE" -eq 0 ] || exit 2

# snapshot: THIS run's pristine copies, taken fresh from the working files.
snapshot() {
    cp "$ROOT/$SPANS" "$PLANTS/spans.orig" && cp "$ROOT/$STARTUP" "$PLANTS/startup.orig"
}

# restore: put the working files back to THIS run's snapshots - never to any
# other copy. A no-op before the snapshots exist (nothing was planted yet).
restore() {
    if [ -f "$PLANTS/spans.orig" ] && [ -f "$PLANTS/startup.orig" ]; then
        cp "$PLANTS/spans.orig" "$ROOT/$SPANS" && cp "$PLANTS/startup.orig" "$ROOT/$STARTUP"
    fi
}

snapshot || exit 1
trap restore EXIT

BEFORE_SPANS="$(md5sum "$ROOT/$SPANS" | cut -d' ' -f1)"
BEFORE_STARTUP="$(md5sum "$ROOT/$STARTUP" | cut -d' ' -f1)"

NOT_CAUGHT=""
FAILED=0
JUDGE_RESULT=""

# counts OUT: nextest's own tally, for the report's table. A run with nothing
# failing has no ", N failed" in its Summary at all, so the tail is optional.
counts() {
    grep -Eo '[0-9]+ tests? run: [0-9]+ passed(, [0-9]+ failed)?' "$1" | tail -1
}

# judge NAME LOG RC: the integrator's plant-judging rule, in ONE function and
# on no other criterion. Sets JUDGE_RESULT to not_caught or caught. A plant
# that did not compile, ran no tests, or failed with no named FAIL line is a
# SCRIPT ERROR (restore, exit 2) - never a plant that bit.
judge() { # $1 plant name, $2 log file, $3 cargo exit code
    JUDGE_RESULT=""
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then
        echo "SCRIPT ERROR: $1 did not compile"
        restore
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$2" || grep -q 'no tests to run' "$2"; then
        echo "SCRIPT ERROR: $1 ran no tests"
        restore
        exit 2
    fi
    if [ "$3" -eq 0 ]; then
        echo "$1 NOT CAUGHT"
        NOT_CAUGHT="$NOT_CAUGHT $1"
        JUDGE_RESULT=not_caught
        return
    fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then
        echo "SCRIPT ERROR: $1 failed with no named test"
        restore
        exit 2
    fi
    echo "$1 caught by:"
    grep -E '^\s+FAIL \[' "$2" | sort -u
    JUDGE_RESULT=caught
}

# apply NAME: splice one (old, new) pair into the plant's own source file,
# refusing to run when the anchor is not there exactly once.
apply() {
    python3 - "$ROOT" "$1" <<'PY'
import sys
from pathlib import Path

root, name = Path(sys.argv[1]), sys.argv[2]

SPANS = "crates/flowtilla-server/src/telemetry/spans.rs"
STARTUP = "crates/flowtilla-server/src/startup/telemetry.rs"

PLANTS = {
    # P1: the `engine.generate` span is opened under another name, so the test
    # that asserts the four names fails.
    "p1": (
        SPANS,
        '        "engine.generate",\n',
        '        "engine.renamed",\n',
    ),
    # P2: `router.grant` is opened WITHOUT the parent - its OTel parent is
    # forced to an empty context, so it roots its own trace instead of hanging
    # off `http.server`.
    "p2": (
        SPANS,
        """pub fn router_grant(model: &str) -> Span {
    tracing::info_span!(
        "router.grant",
        "otel.kind" = "internal",
        "flowtilla.model" = model,
        "flowtilla.replica" = field::Empty,
        "flowtilla.queued" = field::Empty,
    )
}
""",
        """pub fn router_grant(model: &str) -> Span {
    let span = tracing::info_span!(
        "router.grant",
        "otel.kind" = "internal",
        "flowtilla.model" = model,
        "flowtilla.replica" = field::Empty,
        "flowtilla.queued" = field::Empty,
    );
    {
        use tracing_opentelemetry::OpenTelemetrySpanExt as _;
        let _ = span.set_parent(opentelemetry::Context::new());
    }
    span
}
""",
    ),
    # P3: `set_remote_parent` does nothing under `otel`: the propagator is
    # never consulted and no parent is set, so an inbound `traceparent` is
    # dropped and the request roots a new trace.
    "p3": (
        SPANS,
        """    let parent = opentelemetry_sdk::propagation::TraceContextPropagator::new()
        .extract_with_context(&opentelemetry::Context::new(), &InboundHeaders(headers));
    if let Err(err) = span.set_parent(parent) {
        match err {
            SetParentError::LayerNotFound => {}
            SetParentError::AlreadyStarted | SetParentError::SpanDisabled => {
                tracing::debug!("remote parent not set on the span: {err}");
            }
        }
    }
}
""",
        """    let _ = (span, headers);
}
""",
    ),
    # P4: `http.server` never records the model, so a request that HAS one
    # exports no `flowtilla.model` at all.
    "p4": (
        SPANS,
        """    if let Some(model) = model {
        span.record("flowtilla.model", model);
    }
""",
        """    let _ = model;
""",
    ),
    # P5: `http.server` loses its kind, so it is exported as an `Internal` span
    # instead of a `Server` one.
    "p5": (
        SPANS,
        '        "otel.kind" = "server",\n',
        "",
    ),
    # P6: `record_http_status` never sets the error status: a 5xx answers with
    # a span whose status is still unset.
    "p6": (
        SPANS,
        """    if status >= 500 {
        span.record("otel.status_code", "error");
        span.record("error.type", status.to_string());
    }
""",
        "",
    ),
    # P7: `router.grant` never records whether the request queued, so the
    # attribute is missing from the exported span.
    "p7": (
        SPANS,
        '    span.record("flowtilla.queued", queued);\n',
        "    let _ = queued;\n",
    ),
    # P8: `engine.generate` never records the decode time, so the attribute is
    # missing from the exported span.
    "p8": (
        SPANS,
        '    span.record("flowtilla.decode_ms", end.decode_ms);\n',
        "    let _ = end.decode_ms;\n",
    ),
    # P9: `engine.lifecycle` is opened WITH a parent although an action belongs
    # to no request: the propagator is handed a fixed, always-parseable
    # `traceparent` and its context becomes the span's parent.
    "p9": (
        SPANS,
        """pub fn engine_lifecycle(model: &str, action: Action) -> Span {
    tracing::info_span!(
        "engine.lifecycle",
        "otel.kind" = "internal",
        "flowtilla.model" = model,
        "flowtilla.action" = action.as_str(),
        "flowtilla.outcome" = field::Empty,
        "otel.status_code" = field::Empty,
        "error.type" = field::Empty,
    )
}
""",
        """pub fn engine_lifecycle(model: &str, action: Action) -> Span {
    let span = tracing::info_span!(
        "engine.lifecycle",
        "otel.kind" = "internal",
        "flowtilla.model" = model,
        "flowtilla.action" = action.as_str(),
        "flowtilla.outcome" = field::Empty,
        "otel.status_code" = field::Empty,
        "error.type" = field::Empty,
    );
    {
        use opentelemetry::propagation::TextMapPropagator as _;
        use tracing_opentelemetry::OpenTelemetrySpanExt as _;
        let mut accepted = axum::http::HeaderMap::new();
        accepted.insert(
            axum::http::HeaderName::from_static("traceparent"),
            axum::http::HeaderValue::from_static("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
        );
        let parent = opentelemetry_sdk::propagation::TraceContextPropagator::new()
            .extract_with_context(&opentelemetry::Context::new(), &InboundHeaders(&accepted));
        let _ = span.set_parent(parent);
    }
    span
}
""",
    ),
    # P10: `engine.generate` is opened WITHOUT the parent of `http.server`: its
    # OTel parent is forced to an empty context, so it roots its own trace
    # instead of joining the request's.
    "p10": (
        SPANS,
        """pub fn engine_generate() -> Span {
    tracing::info_span!(
        "engine.generate",
        "otel.kind" = "internal",
        "flowtilla.finish_reason" = field::Empty,
        "gen_ai.usage.input_tokens" = field::Empty,
        "gen_ai.usage.output_tokens" = field::Empty,
        "flowtilla.ttft_s" = field::Empty,
        "flowtilla.prompt_ms" = field::Empty,
        "flowtilla.decode_ms" = field::Empty,
        "otel.status_code" = field::Empty,
        "error.type" = field::Empty,
    )
}
""",
        """pub fn engine_generate() -> Span {
    let span = tracing::info_span!(
        "engine.generate",
        "otel.kind" = "internal",
        "flowtilla.finish_reason" = field::Empty,
        "gen_ai.usage.input_tokens" = field::Empty,
        "gen_ai.usage.output_tokens" = field::Empty,
        "flowtilla.ttft_s" = field::Empty,
        "flowtilla.prompt_ms" = field::Empty,
        "flowtilla.decode_ms" = field::Empty,
        "otel.status_code" = field::Empty,
        "error.type" = field::Empty,
    );
    {
        use tracing_opentelemetry::OpenTelemetrySpanExt as _;
        let _ = span.set_parent(opentelemetry::Context::new());
    }
    span
}
""",
    ),
    # P11: a `traceparent` that is not one is adopted anyway - the propagator is
    # handed a fixed, always-parseable header instead of the inbound one, so
    # whatever the client sent becomes the parent.
    "p11": (
        SPANS,
        """    let parent = opentelemetry_sdk::propagation::TraceContextPropagator::new()
        .extract_with_context(&opentelemetry::Context::new(), &InboundHeaders(headers));
""",
        """    let mut accepted = axum::http::HeaderMap::new();
    accepted.insert(
        axum::http::HeaderName::from_static("traceparent"),
        axum::http::HeaderValue::from_static("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"),
    );
    let parent = opentelemetry_sdk::propagation::TraceContextPropagator::new()
        .extract_with_context(&opentelemetry::Context::new(), &InboundHeaders(&accepted));
    let _ = headers;
""",
    ),
    # P12: start-up builds an exporter even when neither endpoint variable is
    # set, so `Telemetry::exporting` answers true with no endpoint.
    "p12": (
        STARTUP,
        """    let provider = traces_endpoint(&var).map(|url| otlp_provider(&url)).transpose()?;
""",
        """    let provider = Some(otlp_provider("http://127.0.0.1:4318/v1/traces")?);
""",
    ),
    # P13: the `EnvFilter` goes back on the REGISTRY, so it filters every layer
    # and `RUST_LOG=warn` drops the INFO spans before the OTel layer sees them.
    "p13": (
        STARTUP,
        """    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_filter(filter),
        )
        .with(otel_layer);
""",
        """    let subscriber = tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_writer(std::io::stderr))
        .with(otel_layer);
""",
    ),
    # P14: the carrier hides the `tracestate` header from the propagator, so
    # the inbound trace state never reaches the request's span context while
    # the trace id and the parent still do.
    "p14": (
        SPANS,
        """    fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).and_then(|value| value.to_str().ok())
    }
""",
        """    fn get(&self, key: &str) -> Option<&str> {
        if key == "tracestate" {
            return None;
        }
        self.0.get(key).and_then(|value| value.to_str().ok())
    }
""",
    ),
    # P15: `http.server` loses the matched route template, so the attribute is
    # missing from the exported span.
    "p15": (
        SPANS,
        '        "http.route" = route,\n',
        "",
    ),
    # P16: a 4xx is treated as a server error - the `>= 500` comparison becomes
    # `>= 400`, so a 404 marks the request span as an error.
    "p16": (
        SPANS,
        "    if status >= 500 {\n",
        "    if status >= 400 {\n",
    ),
    # P17: `record_http_status` keeps the error status but stops recording
    # `error.type`, so the exported 5xx span has the status and no type. P6
    # removes the two together; this one removes the type alone.
    "p17": (
        SPANS,
        '        span.record("error.type", status.to_string());\n',
        "",
    ),
    # P18: the error-finish path stops marking the generation span: a
    # generation that ended in `error` leaves the status unset and records no
    # `error.type` - the whole block goes, so the plant covers both the status
    # and the error.type assertions.
    "p18": (
        SPANS,
        """    if end.finish_reason == "error" {
        span.record("otel.status_code", "error");
        span.record("error.type", end.finish_reason);
    }
""",
        "",
    ),
    # P19: the failed-lifecycle path stops marking its span: a `failed` action
    # leaves the status unset and records no `error.type`.
    "p19": (
        SPANS,
        """    if outcome == "failed" {
        span.record("otel.status_code", "error");
        span.record("error.type", "failed");
    }
""",
        "",
    ),
    # P20: the fmt layer's filter is pinned to a fixed `info`, so RUST_LOG=warn
    # no longer quiets the console and the info line is printed anyway.
    "p20": (
        STARTUP,
        """    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_filter(filter),
        )
        .with(otel_layer);
""",
        """    let _ = filter;
    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_filter(LevelFilter::INFO),
        )
        .with(otel_layer);
""",
    ),
    # P21: `http.server` no longer records the scheme, so `url.scheme` is
    # missing from the exported span. P15 removes the route; this one the
    # scheme.
    "p21": (
        SPANS,
        '        "url.scheme" = "http",\n',
        "",
    ),
}

if name not in PLANTS:
    sys.exit(f"plants: unknown plant {name}")
rel, old, new = PLANTS[name]
path = root / rel
text = path.read_text(encoding="utf-8")
count = text.count(old)
if count != 1:
    sys.exit(f"plants: {name}: the anchor is in {rel} {count} times, expected 1")
path.write_text(text.replace(old, new), encoding="utf-8")
print(rel)
PY
}

# run_suite OUT: the spans_tm11 suite - all three of its binaries - as it is.
# The filter names the TEST FILES with binary(): this nextest's test() matches
# function names only and can select nothing.
run_suite() {
    local out="$1"
    (cd "$ROOT" && cargo nextest run --retries 0 -p flowtilla-server -E 'binary(/spans_tm11/)') \
        >"$out" 2>&1
}

# baseline: with no plant applied the suite must run N > 0 tests and be all
# green, otherwise every plant result below is void.
baseline() {
    local out="$PLANTS/baseline.log" rc
    restore || return 1
    run_suite "$out"
    rc=$?
    if grep -qE 'could not compile|^error\[E|^error: could not' "$out"; then
        echo "SCRIPT ERROR: baseline did not compile"
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$out" || grep -q 'no tests to run' "$out"; then
        echo "SCRIPT ERROR: baseline ran no tests"
        exit 2
    fi
    if [ "$rc" -ne 0 ]; then
        echo "FAIL baseline: the suite did not pass without a plant (see $out)"
        return 1
    fi
    echo "ok   baseline: $(counts "$out")"
}

# run_plant NAME EXPECTED_TEST: restore this run's snapshots, apply the plant
# (an anchor not found exactly once, or a replace that changes nothing, is a
# SCRIPT ERROR), run the suite, judge it with judge(), then require the NAMED
# test to be among the FAIL lines - the plant exists to guard that assertion.
run_plant() {
    local name="$1" expected="$2" out rel before after rc
    restore || return 1
    before="$(md5sum "$ROOT/$SPANS" "$ROOT/$STARTUP")"
    rel="$(apply "$name")" || {
        echo "SCRIPT ERROR: $name: the anchor is not in the file exactly once"
        restore
        exit 2
    }
    case "$rel" in
    */spans.rs | */telemetry.rs) ;;
    *)
        echo "SCRIPT ERROR: $name went into an unknown file, $rel"
        restore
        exit 2
        ;;
    esac
    after="$(md5sum "$ROOT/$SPANS" "$ROOT/$STARTUP")"
    if [ "$before" = "$after" ]; then
        echo "SCRIPT ERROR: $name changed nothing"
        restore
        exit 2
    fi
    out="$PLANTS/$name.log"
    run_suite "$out"
    rc=$?
    judge "$name" "$out" "$rc"
    if [ "$JUDGE_RESULT" != caught ]; then
        return 0
    fi
    if grep -E '^\s+FAIL \[' "$out" | grep -q "$expected"; then
        echo "ok   $name: caught by the named test; $(counts "$out")"
    else
        echo "FAIL $name: caught, but NOT by the named test $expected"
        FAILED=1
    fi
}

baseline || exit 1
run_plant p1 the_four_span_names_are_exported || FAILED=1
run_plant p2 router_grant_is_a_child_of_http_server || FAILED=1
run_plant p3 an_inbound_traceparent_makes_http_server_a_child || FAILED=1
run_plant p4 http_server_carries_the_request_attributes || FAILED=1
run_plant p5 the_spans_carry_their_kinds || FAILED=1
run_plant p6 a_5xx_status_marks_the_request_span_as_an_error || FAILED=1
run_plant p7 router_grant_carries_the_grant_attributes || FAILED=1
run_plant p8 engine_generate_carries_the_generation_attributes || FAILED=1
run_plant p9 engine_lifecycle_is_its_own_root || FAILED=1
run_plant p10 engine_generate_is_a_child_of_http_server || FAILED=1
run_plant p11 a_malformed_traceparent_starts_a_new_trace || FAILED=1
run_plant p12 no_endpoint_means_no_exporter_and_no_span_context || FAILED=1
run_plant p13 rust_log_warn_keeps_the_console_quiet_and_the_span_exported || FAILED=1
run_plant p14 an_inbound_traceparent_makes_http_server_a_child || FAILED=1
run_plant p15 http_server_carries_the_scheme_and_the_route_template || FAILED=1
run_plant p16 a_4xx_status_leaves_the_request_span_unset || FAILED=1
run_plant p17 a_5xx_status_marks_the_request_span_as_an_error || FAILED=1
run_plant p18 an_error_finish_reason_marks_the_generation_span || FAILED=1
run_plant p19 a_failed_lifecycle_action_marks_its_span || FAILED=1
run_plant p20 rust_log_warn_keeps_the_console_quiet_and_the_span_exported || FAILED=1
run_plant p21 http_server_carries_the_scheme_and_the_route_template || FAILED=1

restore
AFTER_SPANS="$(md5sum "$ROOT/$SPANS" | cut -d' ' -f1)"
AFTER_STARTUP="$(md5sum "$ROOT/$STARTUP" | cut -d' ' -f1)"
MD5_OK=1
if [ "$BEFORE_SPANS" != "$AFTER_SPANS" ]; then
    echo "FAIL: $SPANS is not as it was: before $BEFORE_SPANS, after $AFTER_SPANS"
    MD5_OK=0
    FAILED=1
fi
if [ "$BEFORE_STARTUP" != "$AFTER_STARTUP" ]; then
    echo "FAIL: $STARTUP is not as it was: before $BEFORE_STARTUP, after $AFTER_STARTUP"
    MD5_OK=0
    FAILED=1
fi
echo "md5 of $SPANS: before $BEFORE_SPANS, after $AFTER_SPANS"
echo "md5 of $STARTUP: before $BEFORE_STARTUP, after $AFTER_STARTUP"

# the snapshots of a clean run are deleted only once the final restore and the
# md5 check above have succeeded; a run that cannot prove the sources are back
# leaves them for the operator to compare.
if [ "$MD5_OK" -eq 1 ]; then
    rm -f "$PLANTS"/*.orig || exit 1
fi

if [ -n "$NOT_CAUGHT" ] || [ "$FAILED" -ne 0 ]; then
    echo "plants: FAIL (not caught:$NOT_CAUGHT)"
    exit 1
fi
echo "plants: PASS (21 plants, each caught by the test it guards, both sources restored, snapshots deleted)"