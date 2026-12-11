#!/usr/bin/env bash
# TM11 plants: one per assertion the span module's tests make. A plant breaks
# the code that assertion guards, runs the suite, and the plant is a PASS only
# when the suite FAILS and the test named for that plant is among the failures.
#
# usage: bash crates/flowtilla-server/tests/data/spans_tm11/plants.sh
#
# Every plant is applied to the real source and undone with `cp` from the copy
# taken first under target/plants/, never with git. The md5 of the source is
# compared before and after the whole run, so a plant that was left applied is
# a FAIL the script reports rather than leaves behind.
#
# Plain cargo: no guard, no jobserver wrapper, no scope. Run it from anywhere
# inside the repository; it finds the root from its own path.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1
ROOT="$(cd "$HERE/../../../../.." && pwd)" || exit 1
SRC="$ROOT/crates/flowtilla-server/src/telemetry/spans.rs"
PLANTS="$ROOT/target/plants"
ORIG="$PLANTS/spans.orig"

[ -f "$SRC" ] || {
    echo "plants: $SRC is missing"
    exit 1
}
mkdir -p "$PLANTS" || exit 1
cp "$SRC" "$ORIG" || exit 1
BEFORE="$(md5sum "$SRC" | cut -d' ' -f1)"

restore() {
    cp "$ORIG" "$SRC"
}
trap restore EXIT

# apply PLANT: splice one (old, new) pair into the source, refusing to run when
# the anchor is not there exactly once.
apply() {
    python3 - "$SRC" "$1" <<'PY'
import sys

path, name = sys.argv[1], sys.argv[2]

PLANTS = {
    # P1: the `engine.generate` span is opened under another name, so the test
    # that asserts the four names fails.
    "p1": (
        '        "engine.generate",\n',
        '        "engine.renamed",\n',
    ),
    # P2: `router.grant` is opened WITHOUT the parent - its OTel parent is
    # forced to an empty context, so it roots its own trace instead of hanging
    # off `http.server`.
    "p2": (
        """pub fn router_grant(model: &str) -> Span {
    tracing::info_span!(
        "router.grant",
        "flowtilla.model" = model,
        "flowtilla.replica" = field::Empty,
        "flowtilla.queued" = field::Empty,
    )
}
""",
        """pub fn router_grant(model: &str) -> Span {
    let span = tracing::info_span!(
        "router.grant",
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
        "    let parent = opentelemetry_sdk::propagation::TraceContextPropagator::new()\n"
        "        .extract_with_context(&opentelemetry::Context::new(), &InboundHeaders(headers));\n"
        "    if let Err(err) = span.set_parent(parent) {\n"
        '        tracing::debug!("remote parent not set on the span: {err}");\n'
        "    }\n"
        "}\n",
        "    let _ = (span, headers);\n}\n",
    ),
    # P4: `flowtilla.model` is dropped from `http.server`.
    "p4": (
        '        "flowtilla.model" = model,\n        "flowtilla.api" = api.as_str(),\n',
        '        "flowtilla.api" = api.as_str(),\n',
    ),
}

if name not in PLANTS:
    sys.exit(f"plants: unknown plant {name}")
old, new = PLANTS[name]
with open(path, encoding="utf-8") as handle:
    text = handle.read()
count = text.count(old)
if count != 1:
    sys.exit(f"plants: {name}: the anchor is in the source {count} times, expected 1")
with open(path, "w", encoding="utf-8") as handle:
    handle.write(text.replace(old, new))
PY
}

# run_plant NAME EXPECTED_TEST: apply, run, require the named test to fail.
run_plant() {
    local name="$1" expected="$2" out rc
    restore || return 1
    cp "$SRC" "$PLANTS/$name.orig" || return 1
    if ! apply "$name"; then
        echo "FAIL $name: the plant did not apply"
        return 1
    fi
    out="$PLANTS/$name.log"
    (cd "$ROOT" && cargo nextest run --retries 0 -p flowtilla-server -E 'binary(/spans_tm11/)') \
        >"$out" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "FAIL $name: the suite still passed with the plant applied"
        return 1
    fi
    if ! grep -q "FAIL .*${expected}" "$out"; then
        echo "FAIL $name: ${expected} did not fail (see $out)"
        return 1
    fi
    echo "ok   $name: ${expected} failed as planted"
}

FAILED=0
run_plant p1 the_four_span_names_are_exported || FAILED=1
run_plant p2 router_grant_is_a_child_of_http_server || FAILED=1
run_plant p3 an_inbound_traceparent_makes_http_server_a_child || FAILED=1
run_plant p4 http_server_carries_the_request_attributes || FAILED=1

restore
AFTER="$(md5sum "$SRC" | cut -d' ' -f1)"
if [ "$BEFORE" != "$AFTER" ]; then
    echo "FAIL: the source is not as it was: before $BEFORE, after $AFTER"
    FAILED=1
fi
echo "md5 of crates/flowtilla-server/src/telemetry/spans.rs: before $BEFORE, after $AFTER"

if [ "$FAILED" -ne 0 ]; then
    echo "plants: FAIL"
    exit 1
fi
echo "plants: PASS (4 plants, each failed the test it guards, source restored)"