#!/usr/bin/bash
# TM5 plants: mutate the implementation one behaviour at a time, prove the
# monitor tests catch it, restore, verify md5.
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm5/, this script's own folder inside the
# build's own directory (every plant script keeps its own).
#
# Judging (integrator rule, 2026-12-11, judge() below): a build error, a run
# with no tests, a nonzero exit with no named FAIL line, or an anchor that
# matches nothing is a SCRIPT ERROR (exit 2), never a plant that bit. Tests
# are selected by BINARY, never by test(): on this nextest test() matches
# only function names and can select nothing.
set -u
cd "$(git rev-parse --show-toplevel)"
MON=crates/flowtilla-server/src/telemetry/monitor.rs
ROU=crates/flowtilla-server/src/routes/monitor.rs
OUT=target/plants/tm5
mkdir -p "$OUT"
BASELINE=$(md5sum "$MON" "$ROU" | sort)

# Snapshots (integrator rule, 2026-12-11): this run copies the sources it
# plants FRESH from the working files and restores only from copies it made
# itself. A snapshot left over from an earlier run is older than the working
# files - restoring from it would silently revert newer edits - so the run
# refuses to start on one; compare it with the source and delete it first.
BK="$OUT/backup"
for stale in "$OUT"/*.orig "$BK"; do
    if [ -e "$stale" ]; then
        echo "SCRIPT ERROR: stale snapshot $stale; compare it with the source and delete it"
        exit 2
    fi
done
mkdir -p "$BK"
cp "$MON" "$BK/telemetry-monitor.rs"
cp "$ROU" "$BK/routes-monitor.rs"
restore_all() {
    cp "$BK/telemetry-monitor.rs" "$MON"
    cp "$BK/routes-monitor.rs" "$ROU"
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
    cargo nextest run --retries 0 -p flowtilla-server -E 'binary(/monitor_tm5/)' \
        > "$OUT/$name.txt" 2>&1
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
cargo nextest run --retries 0 -p flowtilla-server -E 'binary(/monitor_tm5/)' \
    > "$OUT/baseline.txt" 2>&1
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

# P1 `serve/monitor.py` 15 RECORDS: the ring holds 100, not 101.
plant P1-records-cap "$MON" 's/^pub const RECORDS: usize = 100;$/pub const RECORDS: usize = 101;/'
# P2 `serve/monitor.py` 117-125 clear: the in-flight records must stay.
plant P2-clear-drops-in-flight "$MON" 's/^            if record\.finished_at\.is_none() {$/            if false {/'
# P3 `serve/monitor.py` 315-322 snapshot: newest first.
plant P3-snapshot-oldest-first "$MON" 's/self\.records\.iter()\.rev()\.map(Record::summary)/self.records.iter().map(Record::summary)/'
# P4 `serve/monitor.py` 23-24 _truncate: CHARS characters, not half of them.
plant P4-truncate-by-half "$MON" 's/\.take(CHARS)\.collect();$/.take(CHARS \/ 2).collect();/'
# P5 the monitor is always on: `begin` must not record while disabled. The
# `0,/re/` address takes the first of the four `enabled` guards, `begin`'s.
plant P5-disabled-still-records "$MON" '0,/if !self\.config\.enabled {/s//if false {/'
# P6 `serve/monitor.py` 317-321 snapshot: an unknown id answers nothing, so the
# route answers 404.
plant P6-unknown-id-answers-200 "$ROU" 's/StatusCode::NOT_FOUND,/StatusCode::OK,/'
# P7 `serve/monitor.py` 127-147 finish: once it ran the record is closed, so a
# later eat/reply does nothing (golden case 13).
plant P7-closed-ignored "$MON" 's/if self\.records\[index\]\.closed {/if false {/'
# P8 `serve/monitor.py` 317-321 snapshot: an id resolves to the NEWEST record.
plant P8-find-oldest "$MON" 's/iter()\.rposition(/iter().position(/'
# P9 `serve/monitor.py` 245-247 _eat: first_token_s is the chunk's own counter
# minus the record's own clock, never another clock source (the ring-wide
# counter P9 used to name is gone - item 4 of round 3 removed it; the plant
# reads the wrong clock instead).
plant P9-eat-ring-counter "$MON" 's/first_token_s = Some(py_round(stamp\.counter - record\.clock, 3))/first_token_s = Some(py_round(stamp.unix - record.clock, 3))/'
# P10 `serve/monitor.py` 268 json: response_truncated is assigned on every
# reply, so a short reply clears it (golden case 14).
plant P10-never-clear-response-truncated "$MON" '/^            self\.0 &= !bit;$/d'
# P11 `serve/monitor.py` 143 finish: a non-empty timings survives, a dict or not.
plant P11-timings-replaced-anyway "$MON" 's/if !py_truthy(&record\.timings) {/if record.timings.as_object().is_none_or(Map::is_empty) {/'
# P12 `serve/monitor.py` 288-296 _replied_calls: a content or output that is a
# string or a dict yields nothing but the walk goes on.
plant P12-replied-calls-bail "$MON" 's/if matches!(content, Some(Value::Bool(_) | Value::Number(_))) {/if matches!(content, Some(Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_))) {/'
# P13 `serve/monitor.py` 27-31, 268-271: str() of a float is Python's repr.
plant P13-py-str-float-display "$MON" 's/Some(float) => flowtilla_models::pyfmt::repr(float),/Some(float) => float.to_string(),/'
# P14 the same two lines: repr() of a container escapes the non-printables. The
# escape set lives in flowtilla_models::pyfmt (not this task's file), so the
# plant breaks the call site instead.
plant P14-repr-str-no-escapes "$MON" "s/return flowtilla_models::pyfmt::py_repr_str(s);/return format!(\"'{s}'\");/"
# P15 `serve/monitor.py` 29 _line: str.split() also splits on U+001C-U+001F.
plant P15-line-rust-whitespace "$MON" 's/^    c\.is_whitespace() || matches!(c, .*/    c.is_whitespace()/'

# Round 3 plants (the brief names these four):

# P-auth `serve/handler.py` 505-507: the GET's key gate skipped - a keyed
# server answers the gather without asking, so the 401 test fails.
plant P-auth-get-skips-key "$ROU" 's/gates::check_auth(&state\.shared, &headers)/None/'
# P-body `serve/handler.py` 629-630, 982-1014: the clear's control body check
# skipped - an over-cap Content-Length answers 200 instead of the 413.
plant P-body-clear-skips-length "$ROU" '/if let Err(deny) = control_body(/,/^    }$/d'
# P-share `serve/service.py` 283-288 + `serve/monitor.py` 325-341: the
# shared-ring hub visits a replica's entry too - records, in_flight and
# capacity count the shared ring twice.
plant P-share-no-ptr-skip "$ROU" 's/Arc::ptr_eq(ring, &model\.ring)/false/'
# P-float `serve/monitor.py` 168, 196: Slot::of rejects floats again - the
# float-index case's chunks drop whole, as they did before round 3. The first
# command deletes the float arm's tail; the second closes the arm it leaves
# behind with the comma that tail carried.
plant P-float-slot-rejects-floats "$MON" '/\.or_else(|| n\.as_f64()\.map(float_slot)),$/d; s/try_from(u)\.ok())\.map(Self::Int))$/try_from(u).ok()).map(Self::Int)),/'

# Round 5 plant (the brief names this one):

# P-async `routes/monitor.rs` list_monitor: the awaited boxed future is
# busy-polled to Ready on the worker instead of being awaited, as a
# synchronous hub call used to do - the handler holds the worker for the
# hub's whole 500 ms, so the second request cannot run. (Edition 2021 has no
# `Future` in the prelude, so the plant calls `poll` through the trait path.)
plant P-async-blocks-worker "$ROU" 's/match state\.hub\.gather(request_id)\.await {/match { let mut fut = state.hub.gather(request_id); let waker = futures_util::task::noop_waker(); let mut cx = std::task::Context::from_waker(\&waker); loop { if let std::task::Poll::Ready(v) = std::future::Future::poll(fut.as_mut(), \&mut cx) { break v; } std::thread::yield_now(); } } {/'

if [ "$(md5sum "$MON" "$ROU" | sort)" = "$BASELINE" ]; then
    echo "restored: both source files match their pre-plant md5s"
else
    echo "RESTORE-FAILED: a source file differs from its pre-plant md5"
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
exit 0
