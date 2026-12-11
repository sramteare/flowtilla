#!/usr/bin/bash
# TM10b-1 plants: mutate the boot hook one behaviour at a time, prove the
# telemetry_boot_tm10b tests catch it, restore, verify md5.
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm10b1/, this run's own folder inside the
# build's own directory (every plant script keeps its own).
#
# Judging (integrator rule, 2026-12-11, judge() below): a build error, a run
# with no tests, a nonzero exit with no named FAIL line, or an anchor that
# matches nothing is a SCRIPT ERROR (exit 2), never a plant that bit. Tests
# are selected by BINARY, never by test(): on this nextest test() matches
# only function names and can select nothing.
set -u
cd "$(git rev-parse --show-toplevel)"
MOD=crates/flowtilla-server/src/telemetry/mod.rs
OUT=target/plants/tm10b1
SELECT=(-E 'binary(/telemetry_boot_tm10b/)')
mkdir -p "$OUT"
BASELINE=$(md5sum "$MOD" | sort)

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
cp "$MOD" "$BK/telemetry-mod.rs"
restore_all() {
    cp "$BK/telemetry-mod.rs" "$MOD"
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

plant() { # name sed-expression
    local name=$1 expr=$2
    local before after rc
    before=$(md5sum "$MOD" | cut -d' ' -f1)
    cp "$MOD" "$OUT/$name.orig"
    sed -i "$expr" "$MOD"
    if cmp -s "$MOD" "$OUT/$name.orig"; then
        echo "SCRIPT ERROR: $name the anchor matched nothing - the sed changed nothing"
        cp "$OUT/$name.orig" "$MOD"
        restore_all
        exit 2
    fi
    cargo nextest run --retries 0 -p flowtilla-server --test telemetry_boot_tm10b "${SELECT[@]}" \
        > "$OUT/$name.txt" 2>&1
    rc=$?
    CAUGHT=1
    judge "$name" "$OUT/$name.txt" "$rc"
    cp "$OUT/$name.orig" "$MOD"
    after=$(md5sum "$MOD" | cut -d' ' -f1)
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
cargo nextest run --retries 0 -p flowtilla-server --test telemetry_boot_tm10b "${SELECT[@]}" \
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

# P1 the `send` closure drops the sample: the hub never hears of a hardware
# reading, so no snapshot ever carries a `hardware` block and every case that
# waits for one runs out its bound.
plant P1-send-drops-the-sample \
    's/Box::new(move |sample| sender\.send(TelemetryMsg::Hardware(Box::new(sample))))/Box::new(move |_sample| { let _ = sender.dropped(); })/'

# P2 `shutdown` skips the sampler stop: the sampler thread outlives the hub, so
# its next samples drop on the closed inbox and the drop counter keeps growing
# after `shutdown` returned.
plant P2-shutdown-skips-the-sampler-stop \
    '/^        self\.sampler\.stop();$/d'

# P3 `start` ignores `indices` and samples no card: a machine that answers one
# card per index it is asked for delivers an empty `now.gpus`.
plant P3-start-ignores-indices \
    's/^            indices,$/            Vec::new(),/'

if [ "$(md5sum "$MOD" | sort)" = "$BASELINE" ]; then
    echo "restored: the source file matches its pre-plant md5"
else
    echo "RESTORE-FAILED: the source file differs from its pre-plant md5"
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