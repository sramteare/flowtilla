#!/usr/bin/bash
# TM10b-1 plants: mutate one behaviour at a time, prove the tests catch it,
# restore, verify md5.
#
# Three files are planted, one behaviour each: the boot hook itself in
# src/telemetry/mod.rs (P1-P3), its CALL in src/main.rs (P4, the boot the
# started server makes), and the watched-cards port in src/startup/mod.rs
# (P5-P7). Every plant runs all three test binaries - the in-process
# telemetry_boot_tm10b, the real-binary telemetry_boot_tm10b_bin, and the
# settings-level watched_cards_tm10b_config - because each plant is caught by
# a different one: P1-P3 leave the call in place and are caught by the
# in-process cases, P4 leaves the hook intact and is caught by the real-binary
# one alone, and P5-P7 plant the watched-cards port and are caught by the
# settings-level cases alone.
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
MAIN=crates/flowtilla-server/src/main.rs
STARTUP=crates/flowtilla-server/src/startup/mod.rs
OUT=target/plants/tm10b1
SELECT=(-E 'binary(/telemetry_boot_tm10b|watched_cards_tm10b_config/)')
# The one run of every plant: all three test binaries - the in-process hook, the
# real-binary boot, and the settings-level watched-cards port - so a plant is
# judged against the whole of TM10b-1's tests.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test telemetry_boot_tm10b --test telemetry_boot_tm10b_bin --test watched_cards_tm10b_config)
mkdir -p "$OUT"
BASELINE_MOD=$(md5sum "$MOD" | sort)
BASELINE_MAIN=$(md5sum "$MAIN" | sort)
BASELINE_STARTUP=$(md5sum "$STARTUP" | sort)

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
cp "$MAIN" "$BK/main.rs"
cp "$STARTUP" "$BK/startup-mod.rs"
restore_all() {
    cp "$BK/telemetry-mod.rs" "$MOD"
    cp "$BK/main.rs" "$MAIN"
    cp "$BK/startup-mod.rs" "$STARTUP"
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

# P1 the `send` closure drops the sample: the hub never hears of a hardware
# reading, so no snapshot ever carries a `hardware` block and every case that
# waits for one runs out its bound.
plant P1-send-drops-the-sample "$MOD" \
    's/Box::new(move |sample| sender\.send(TelemetryMsg::Hardware(Box::new(sample))))/Box::new(move |_sample| { let _ = sender.dropped(); })/'

# P2 `shutdown` skips the sampler stop: the sampler thread outlives the hub, so
# its next samples drop on the closed inbox and the drop counter keeps growing
# after `shutdown` returned.
plant P2-shutdown-skips-the-sampler-stop "$MOD" \
    '/^        self\.sampler\.stop();$/d'

# P3 `start` ignores `indices` and samples no card: a machine that answers one
# card per index it is asked for delivers an empty `now.gpus`.
plant P3-start-ignores-indices "$MOD" \
    's/^            indices,$/            Vec::new(),/'

# P4 the started server never boots the hook: the whole
# `let telemetry = telemetry::TelemetryBoot::start(` statement goes, and with it
# the `if !telemetry.shutdown() { .. }` block that joins it, so the file still compiles
# (the now-unused `telemetry` import and `TELEMETRY_CAP` warn and nothing more)
# and the binary serves with no hub thread and no sampler thread. The three
# in-process cases stay green on this tree - they call the hook themselves - so
# only the real-binary test can catch it, which is the merge rule's whole ask.
plant P4-no-boot-in-main "$MAIN" \
    '/^    let telemetry = telemetry::TelemetryBoot::start($/,/^    );$/d;/^    if !telemetry\.shutdown() {$/,/^    }$/d'

# P5 the watched-cards result sorted at the end: the union comes out in card
# order instead of first-seen order, which no Python reading does
# (`dict.fromkeys` keeps the order seen). `watched_cards_matches_every_golden`
# fails: the "1,0" row reads [0, 1] where the Python owes [1, 0].
plant P5-watched-cards-sorted-at-the-end "$STARTUP" \
    's/^    watched$/    { let mut sorted = watched; sorted.sort(); sorted }/'

# P6 only the first `--gpu` item taken: the comma list is cut to its first item
# right after the split, so `--gpu 1,0` watches card 1 alone. Scoped to
# `model_cards` (the range) so the session-headers split is untouched.
# `watched_cards_matches_every_golden` fails: the "1,0" row reads [1].
plant P6-only-first-gpu-item "$STARTUP" \
    "/fn model_cards/,/^}/ s/^        \.split(',')$/        .split(',').take(1)/"

# P7 the dedup dropped: the `contains` guard goes, so every card is pushed and a
# card two models share is watched twice. `watched_cards_matches_every_golden`
# fails: the "1" then "0,1" row reads [1, 0, 1] where the Python owes [1, 0].
plant P7-watched-cards-dedup-dropped "$STARTUP" \
    's/^            if !watched\.contains(&card) {$/            if true {/'

if [ "$(md5sum "$MOD" | sort)" = "$BASELINE_MOD" ] && [ "$(md5sum "$MAIN" | sort)" = "$BASELINE_MAIN" ] && [ "$(md5sum "$STARTUP" | sort)" = "$BASELINE_STARTUP" ]; then
    echo "restored: all three source files match their pre-plant md5"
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