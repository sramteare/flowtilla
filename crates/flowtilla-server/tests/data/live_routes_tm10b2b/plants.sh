#!/usr/bin/bash
# TM10b-2b-1 plants: mutate one behaviour at a time, prove the tests catch it,
# restore, verify md5.
#
# Three files are planted, one behaviour each: the mount of the four live
# routes in src/main.rs (P1-P4: the logs state, the monitor hub, the "srv" tee
# and the engine-log tail), the load-bar port in src/telemetry/logs.rs (P5) and
# the monitor hub's clear in src/telemetry/mod.rs (P6).
#
# Every plant runs the REAL-BINARY test file, `live_routes_tm10b2b_bin.rs`: it
# boots the built `flowtilla` and reads the running server, so a plant that
# removes a mount, a tee or a tail turns its named test red there and nowhere
# else can hide it.
#
# The in-process golden replay (`live_routes_tm10b2b.rs`) is NOT in this run,
# and that is a decision, named here: on this tree it differs from the goldens
# on exactly one case - `K1-logs`, where `routes/logs.rs` runs no key gate and
# the Python's `do_GET` does (`serve/handler.py` 543-545). That gap is a
# finding for the report and its fix belongs to TM6, the owner of that file, so
# the baseline of this run cannot be green with the replay in it. P5 and P6 are
# therefore judged against the binary tests' own assertions of the same
# behaviour: the tail's skip (the load bar the child writes must NOT reach
# `/api/logs`) and the clear's answer (`{"remaining": 0}`).
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm10b2b1/, this run's own folder inside the
# build's own directory (every plant script keeps its own).
#
# Judging (integrator rule, 2026-12-11, judge() below): a build error, a run
# with no tests, a nonzero exit with no named FAIL line, or an anchor that
# matches nothing is a SCRIPT ERROR (exit 2), never a plant that bit. Tests are
# selected by BINARY, never by test(): on this nextest test() matches only
# function names and can select nothing.
set -u
cd "$(git rev-parse --show-toplevel)"
MAIN=crates/flowtilla-server/src/main.rs
LOGS=crates/flowtilla-server/src/telemetry/logs.rs
HUB=crates/flowtilla-server/src/telemetry/mod.rs
ROUTES=crates/flowtilla-server/src/routes/logs.rs
TELEMETRY=crates/flowtilla-server/src/startup/telemetry.rs
OUT=target/plants/tm10b2b1
SELECT=(-E 'binary(/live_routes_tm10b2b_bin/)')
# The one run of every plant: the real-binary test file, five tests, one per
# route plus the engine-log tail.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test live_routes_tm10b2b_bin)
mkdir -p "$OUT"
BASELINE_MAIN=$(md5sum "$MAIN" | sort)
BASELINE_LOGS=$(md5sum "$LOGS" | sort)
BASELINE_HUB=$(md5sum "$HUB" | sort)
BASELINE_ROUTES=$(md5sum "$ROUTES" | sort)
BASELINE_TELEMETRY=$(md5sum "$TELEMETRY" | sort)

# Snapshots (integrator rule, 2026-12-11): this run copies the source it plants
# FRESH from the working file and restores only from copies it made itself. A
# snapshot left over from an earlier run is older than the working file -
# restoring from it would silently revert newer edits - so the run refuses to
# start on one; compare it with the source and delete it first.
BK="$OUT/backup"
for stale in "$OUT"/*.orig "$BK"; do
    if [ -e "$stale" ]; then
        echo "SCRIPT ERROR: stale snapshot $stale; compare it with the source and delete it"
        exit 2
    fi
done
mkdir -p "$BK"
cp "$MAIN" "$BK/main.rs"
cp "$LOGS" "$BK/telemetry-logs.rs"
cp "$HUB" "$BK/telemetry-mod.rs"
cp "$ROUTES" "$BK/routes-logs.rs"
cp "$TELEMETRY" "$BK/telemetry-startup.rs"
restore_all() {
    cp "$BK/main.rs" "$MAIN"
    cp "$BK/telemetry-logs.rs" "$LOGS"
    cp "$BK/telemetry-mod.rs" "$HUB"
    cp "$BK/routes-logs.rs" "$ROUTES"
    cp "$BK/telemetry-startup.rs" "$TELEMETRY"
}
trap 'restore_all; exit 130' INT
trap 'restore_all; exit 143' TERM
trap restore_all EXIT

broken=0
not_caught=0

# The one judge (integrator rule, 2026-12-11). Sets CAUGHT=1 when a named
# test failed, CAUGHT=0 when the run passed; SCRIPT ERROR exits 2.
judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then
        echo "SCRIPT ERROR: $1 did not compile"
        restore_all
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$2" || grep -q 'no tests to run' "$2"; then
        echo "SCRIPT ERROR: $1 ran no tests"
        restore_all
        exit 2
    fi
    if [ "$3" -eq 0 ]; then
        echo "$1 NOT CAUGHT"
        not_caught=$((not_caught + 1))
        CAUGHT=0
        return
    fi
    if ! grep -qE '^[[:space:]]+FAIL \[' "$2"; then
        echo "SCRIPT ERROR: $1 failed with no named test"
        restore_all
        exit 2
    fi
    echo "$1 caught by:"
    grep -E '^[[:space:]]+FAIL \[' "$2" | sort -u
    CAUGHT=1
}

plant() { # name file sed-expression
    local name=$1 file=$2 expr=$3
    local before after rc
    before=$(md5sum "$file" | cut -d' ' -f1)
    cp "$file" "$OUT/$name.orig"
    sed -i "$expr" "$file"
    if cmp -s "$file" "$OUT/$name.orig"; then
        echo "SCRIPT ERROR: $name the anchor matched nothing - the sed changed nothing"
        cp "$OUT/$name.orig" "$file"
        restore_all
        exit 2
    fi
    "${RUN[@]}" "${SELECT[@]}" > "$OUT/$name.txt" 2>&1
    rc=$?
    CAUGHT=1
    judge "$name" "$OUT/$name.txt" "$rc"
    cp "$OUT/$name.orig" "$file"
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" != "$after" ]; then
        echo "$name: BROKEN md5 $before -> $after"
        broken=$((broken + 1))
    elif [ "$CAUGHT" -eq 1 ]; then
        echo "$name: OK caught, md5 restored $after"
    else
        echo "$name: NOT CAUGHT, md5 restored $after"
    fi
}

# Baseline (integrator rule): the un-planted tree must run the tests and be
# green before any plant is judged.
"${RUN[@]}" "${SELECT[@]}" > "$OUT/baseline.txt" 2>&1
base_rc=$?
if grep -qE 'could not compile|^error\[E|^error: could not' "$OUT/baseline.txt"; then
    echo "SCRIPT ERROR: baseline did not compile"
    exit 2
fi
if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$OUT/baseline.txt" || grep -q 'no tests to run' "$OUT/baseline.txt"; then
    echo "SCRIPT ERROR: baseline ran no tests"
    exit 2
fi
if [ "$base_rc" -ne 0 ] || grep -qE '^[[:space:]]+FAIL \[' "$OUT/baseline.txt"; then
    echo "SCRIPT ERROR: baseline is not green"
    exit 2
fi
grep -E 'Summary' "$OUT/baseline.txt"
echo "baseline: OK"

# P1 the logs state is not mounted: `GET /api/logs` and `/api/logs/stream` fall
# through to the app's fallback, so the binary's logs test answers 404 where the
# golden owes 200 and the ring's lines are unreachable.
plant P1-logs-not-mounted "$MAIN" \
    's|^        logs: Some(routes::logs::LogsState::new(Arc::clone(log_ring), drain_rx.clone())),$|        logs: None,|'

# P2 the monitor hub is not mounted: `GET /api/monitor` and the clear fall
# through to the fallback, so the binary's monitor tests answer 404.
plant P2-monitor-not-mounted "$MAIN" \
    's|^        monitor: Some(hub),$|        monitor: None,|'

# P3 the "srv" tee is not installed: the subscriber carries no ring layer, so
# the server's own lines never reach the ring and the binary's "ready http://"
# assertion finds no `srv` line.
plant P3-no-srv-tee "$MAIN" \
    's|^        Some(TracingLogLayer::new(log_ring.sink())),$|        None,|'

# P4 the engine-log tails are not spawned: the child's log is never followed,
# so no `eng` line reaches `/api/logs` and the binary's tail test runs out its
# bound. The loop is `wire_live_routes`'s.
plant P4-no-engine-tails "$MAIN" \
    '/^    for (_, name) in &cfg\.models {$/,/^    }$/d'

# P5 the load bar is never recognised: `load_progress` answers `None` for every
# line, so the tail's skip drops nothing and the bar the child writes reaches
# the ring beside the ordinary line.
plant P5-load-progress-always-none "$LOGS" \
    '/^pub fn load_progress/,/^}$/ s|^    let parts = py_split(line);$|    return None;\n    let parts = py_split(line);|'

# P6 the hub's clear answers one request left: the binary's clear test asserts
# `{"remaining": 0}` and reads 1.
plant P6-clear-answers-one "$HUB" \
    's|^            let _ = reply.send(monitor::clear(&mut state.monitors));$|            let _ = reply.send(serde_json::json!({"remaining": 1}));|'

# ROUND 2 (TM10b-2b-1): the key gate on the two log routes - P7 removes the
# `check_auth` call from the GET /api/logs handler, P8 from the stream handler.
# Two corrections to the header above, both round 1's text: "Three files are
# planted" is now four (this one joins them), and the paragraph that keeps the
# in-process golden replay OUT of the run described round 1's tree, where that
# file was red on the K1-logs finding. The gate now lands (handler.py 543-548
# translated into routes/logs.rs), the replay is green, so P7's run selects
# BOTH files - the one regex `binary(/live_routes_tm10b2b/)` names the bin
# file and the in-process replay alike - and P8 keeps the same two-file run
# (the golden owes no keyed-stream case, so P8 is judged by the new binary
# test's FAIL line, as the brief asks). The baseline above stays the bin-only
# run, so P1-P6 are judged exactly as round 1 judged them.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test live_routes_tm10b2b_bin --test live_routes_tm10b2b)
SELECT=(-E 'binary(/live_routes_tm10b2b/)')

# P7 the GET /api/logs handler runs no key gate: on the keyed server of the
# K1 goldens the route answers the whole ring 200 where the Python's
# `_authorized` (serve/handler.py 453-462 at 543-545) answers the 401 - the
# new binary test AND the K1 golden test both go red, and judge() names both.
plant P7-logs-gate-removed "$ROUTES" \
    '/^async fn logs_get/,/^}$/ { /^    if let Some(deny) = gates::check_auth(&routes\.shared, req\.headers()) {$/,/^    }$/d }'

# P8 the stream handler runs no key gate: the new binary test's
# GET /api/logs/stream 401 goes red (a 200 stream the reader cuts short, never
# a read waiting the bound out); the golden owes no keyed-stream case and
# stays green.
plant P8-stream-gate-removed "$ROUTES" \
    '/^async fn stream_get/,/^}$/ { /^    if let Some(deny) = gates::check_auth(&routes\.shared, req\.headers()) {$/,/^    }$/d }'

# P9 (round 3, TM10b-2b-1): the "srv" tee's OWN filter is removed - the tee is
# installed unfiltered again, the exact defect this round fixes. The "ready
# http://" binary test still passes (the ready line is a flowtilla info! event,
# which any filter admits), so P9 is judged by logs_tm10b2b_tee_filter.rs:
# test (a) sees the registry max level raised to TRACE and test (b) sees a
# dependency's warn (the OTLP exporter) reach the ring. This is the last plant,
# so RUN/SELECT are re-pointed at the tee-filter test file here.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test logs_tm10b2b_tee_filter)
SELECT=(-E 'binary(/logs_tm10b2b_tee_filter/)')
plant P9-tee-filter-removed "$TELEMETRY" \
    's|layer\.with_filter(crate::telemetry::logs::srv_targets())|layer|'

# P10 (round 3b, TM10b-2b-1): the prefix rule is narrowed to one crate name -
# the directive reads "flowtilla_server" instead of "flowtilla", so targets of
# other flowtilla_* crates and the flowtillaish edge stop reaching the ring.
# Test (c) of logs_tm10b2b_tee_filter.rs goes red: its `future` and `no` lines
# (and the bare-`flowtilla` warn) are missing from the sink, while `hello`
# survives. RUN/SELECT are still the tee-filter file P9 re-pointed them at.
plant P10-prefix-narrowed "$LOGS" \
    's|with_target("flowtilla", LevelFilter::INFO)|with_target("flowtilla_server", LevelFilter::INFO)|'

if [ "$(md5sum "$MAIN" | sort)" = "$BASELINE_MAIN" ] && [ "$(md5sum "$LOGS" | sort)" = "$BASELINE_LOGS" ] && [ "$(md5sum "$HUB" | sort)" = "$BASELINE_HUB" ]; then
    echo "restored: all three source files match their pre-plant md5"
else
    echo "RESTORE-FAILED: a source file differs from its pre-plant md5"
    broken=$((broken + 1))
fi
if [ "$(md5sum "$ROUTES" | sort)" = "$BASELINE_ROUTES" ]; then
    echo "restored: routes/logs.rs matches its pre-plant md5"
else
    echo "RESTORE-FAILED: routes/logs.rs differs from its pre-plant md5"
    broken=$((broken + 1))
fi
if [ "$(md5sum "$TELEMETRY" | sort)" = "$BASELINE_TELEMETRY" ]; then
    echo "restored: startup/telemetry.rs matches its pre-plant md5"
else
    echo "RESTORE-FAILED: startup/telemetry.rs differs from its pre-plant md5"
    broken=$((broken + 1))
fi
echo "plants: not_caught=$not_caught md5-broken=$broken"
if [ "$not_caught" -gt 0 ] || [ "$broken" -gt 0 ]; then
    exit 1
fi
# Clean run: the snapshots of THIS run are no longer needed - delete them so
# the next run starts fresh (a stale snapshot is a SCRIPT ERROR).
trap - EXIT INT TERM
rm -f "$OUT"/*.orig
rm -rf "$BK"
echo "clean: snapshots deleted"