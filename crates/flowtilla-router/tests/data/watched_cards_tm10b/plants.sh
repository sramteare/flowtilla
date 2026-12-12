#!/usr/bin/bash
# TM10b-1 plants (lane E): mutate `views::watched_union` one behaviour at a
# time, prove the watched_cards_tm10b tests catch it, restore, verify md5.
#
# One file is planted, src/views.rs, one behaviour each:
#
#   P1 the dedup dropped (`dict.fromkeys` gone): every card is pushed, so a card
#      two engines share is watched twice. `overlapping_models_first_seen` and
#      `the_public_setup_watches_overlapping_models_first_seen` fail: the union
#      reads [1, 0, 1] where the Python owes [1, 0] (`serve/router.py` 1382).
#   P2 the models walked in reverse id order: the config order is gone.
#      `overlapping_models_first_seen` and
#      `the_public_setup_watches_overlapping_models_first_seen` fail: B is seen
#      before A, so the union reads [0, 1] (`serve/router.py` 334).
#   P3 the result sorted at the end: the union comes out in card order instead of
#      first-seen order. `pool_replicas_1_then_0`,
#      `overlapping_models_first_seen`, `cardless_replica_position` and
#      `placements_sorted_each` fail: [1, 0] reads [0, 1] and [1, 2, 0] reads
#      [0, 1, 2].
#   P4 a card-less replica skipped instead of giving 0: the engine with no cards
#      of its own drops out of the list. `cardless_replica_position` fails: the
#      union reads [1, 2] where the Python owes [1, 0, 2]
#      (`serve/router.py` 122, `or [0]` per engine).
#   P5 a placement's cards not sorted: the placement's own set comes out in set
#      order reversed. `placements_sorted_each` and `placement_with_vision_card`
#      fail: [1, 2, 0] reads [2, 1, 0] (`serve/router.py` 127, `sorted(cards)`).
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm10b1-watched-cards/, this run's own folder
# inside the build's own directory (every plant script keeps its own).
#
# Judging (integrator rule, 2026-12-11, judge() below): a build error, a run
# with no tests, a nonzero exit with no named FAIL line, or an anchor that
# matches nothing is a SCRIPT ERROR (exit 2), never a plant that bit. Tests
# are selected by BINARY, never by test(): on this nextest test() matches
# only function names and can select nothing.
set -u
cd "$(git rev-parse --show-toplevel)"
SRC=crates/flowtilla-router/src/views.rs
OUT=target/plants/tm10b1-watched-cards
SELECT=(-E 'binary(/watched_cards_tm10b/)')
# The one run of every plant: the whole watched-cards binary, so a plant is
# judged against all ten cases.
RUN=(cargo nextest run --retries 0 -p flowtilla-router --test watched_cards_tm10b)
mkdir -p "$OUT"
BASELINE_SRC=$(md5sum "$SRC" | sort)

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
cp "$SRC" "$BK/views.rs"
restore_all() {
    cp "$BK/views.rs" "$SRC"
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
    local before after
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
    local rc=$?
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

# P1 the dedup dropped: the `contains` guard goes, so every card the walk reads
# is pushed and a card two engines share is watched twice.
plant P1-dedup-dropped "$SRC" \
    's/^                if !watched\.contains(&card) {$/                if true {/'

# P2 the models walked in reverse id order: the books' keys are the never-reused
# ids the config registered them under, so reversing them reverses the config.
plant P2-models-in-reverse-id-order "$SRC" \
    's/for entry in core\.models\.values() {/for entry in core.models.values().rev() {/'

# P3 the result sorted at the end: the union is ordered by card, not by first
# sight, which no Python reading does (`dict.fromkeys` keeps the order seen).
plant P3-result-sorted-at-the-end "$SRC" \
    's/^    watched$/    { let mut sorted = watched; sorted.sort(); sorted }/'

# P4 a card-less replica skipped instead of giving 0: the plain reading's `or
# [0]` is gone, so an engine with no cards of its own is not watched anywhere.
plant P4-cardless-replica-skipped "$SRC" \
    's/^                    _ => cards\.push(0),$/                    _ => (),/'

# P5 a placement's cards not sorted: the placement's set comes out reversed
# instead of `sorted(cards)`.
plant P5-placement-cards-not-sorted "$SRC" \
    's/cards\.extend(placed\.iter()\.copied()),/cards.extend(placed.iter().rev().copied()),/'

if [ "$(md5sum "$SRC" | sort)" = "$BASELINE_SRC" ]; then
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