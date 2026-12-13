#!/usr/bin/bash
# TM10b-2b-2 B3b plants: mutate the MOUNT, prove the tests catch it, restore,
# verify md5.
#
# Four plants, one per assertion group of tests/pricing_mount_tm10b2b2.rs:
#
# P1 the pricing merge is removed from app() (src/routes/mod.rs): the routes
#    are no longer mounted, so every keyed case answers the app's fallback 404
#    where the goldens owe 415/403/413/200 - case b and case d go red. Case a,
#    c and e stay green on purpose and the report names why: the app's own
#    fallback answers the keyless 401 (gates::api_gates over check_auth) and
#    the GET/None 404 identically to the mounted routes, so those three cases
#    cannot tell a missing mount from a present one - a fact about the app,
#    not a test bug, and never a reason to weaken an assertion.
# P2 the totals-reset route is removed from gated_router (src/routes/pricing.rs):
#    the reset cases answer the fallback 404 - case b and case d go red (the
#    pricing half of both stays green); the reset half of case a and c stay
#    green for the same fallback-masking reason as P1.
# P3 check_auth is dropped from post_gates (src/routes/gates.rs, inside this
#    script only, restored after): on the keyed rig the keyless case_a POST
#    reaches the route and answers 200 where the golden owes the 401 - case a
#    goes red. This plant touches gates.rs only inside the script.
# P4 the live_totals condition is inverted (src/routes/mod.rs): the routes are
#    mounted even where cfg.live.totals stands None, over the inert
#    TotalsRegistry::default(), so the never-mounted case_e POST answers the
#    owner_gone 503 where it owes the app's 404 - case e goes red. The brief
#    names this plant "built from cfg.live.logs": that cannot compile (a
#    LogsState is no TotalsRegistry), so the plant takes the recommended
#    alternative - the Option condition inverted, the routes mounted regardless
#    - and the report names the deviation.
#
# DOCUMENTED DEVIATION (2026-12-13): in this tree `cargo nextest run` cannot
# build the package: cargo 1.99 compiles the package's bin for every
# `cargo test`/`cargo nextest` invocation even with `--test` selection (a
# minimal probe under a scratch dir proved it), and the B3b hunk's
# `LiveRoutes.totals` field breaks the bin's `LiveRoutes { .. }` literal in
# src/main.rs (E0063) - a hook file this round reports by name and never
# edits. The script still calls plain `cargo nextest run` first; when the ONLY
# build error is that known bin breakage and the selected test binary was
# freshly rebuilt by the same cargo step, the script runs the fresh binary
# directly and judges its libtest output (a `test result:` line with a nonzero
# count stands in for the nextest Summary line - the run proved tests ran).
# Any other build error, a stale binary or a run with no tests is a SCRIPT
# ERROR (exit 2), never a plant that bit. In a healthy tree the nextest path
# is the only one taken.
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm10b2b2b3b/, this run's own folder inside
# the build's own directory (every plant script keeps its own).
set -u
cd "$(git rev-parse --show-toplevel)"
MOD=crates/flowtilla-server/src/routes/mod.rs
PRICING=crates/flowtilla-server/src/routes/pricing.rs
GATES=crates/flowtilla-server/src/routes/gates.rs
OUT=target/plants/tm10b2b2b3b
SELECT=(-E 'binary(/pricing_mount_tm10b2b2/)')
# The one run of every plant: the mount test file, selected by BINARY (on this
# nextest test() matches only function names and can select nothing).
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test pricing_mount_tm10b2b2)
mkdir -p "$OUT"
BASELINE_MOD=$(md5sum "$MOD" | sort)
BASELINE_PRICING=$(md5sum "$PRICING" | sort)
BASELINE_GATES=$(md5sum "$GATES" | sort)

# Snapshots (integrator rule): this run copies the source it plants FRESH from
# the working file and restores only from copies it made itself. A snapshot
# left over from an earlier run is older than the working file - restoring from
# it would silently revert newer edits - so the run refuses to start on one.
BK="$OUT/backup"
for stale in "$OUT"/*.orig "$BK"; do
    if [ -e "$stale" ]; then
        echo "SCRIPT ERROR: stale snapshot $stale; compare it with the source and delete it"
        exit 2
    fi
done
mkdir -p "$BK"
cp "$MOD" "$BK/mod.rs"
cp "$PRICING" "$BK/pricing.rs"
cp "$GATES" "$BK/gates.rs"
restore_all() {
    cp "$BK/mod.rs" "$MOD"
    cp "$BK/pricing.rs" "$PRICING"
    cp "$BK/gates.rs" "$GATES"
}
trap 'restore_all; exit 130' INT
trap 'restore_all; exit 143' TERM
trap restore_all EXIT

broken=0
not_caught=0

# The known bin-only breakage: the package bin (src/main.rs) fails on the
# E0063 the B3b hunk's field causes, and nothing else fails to build.
bin_only_break() { # $1 log
    grep -q 'could not compile `flowtilla-server` (bin "flowtilla")' "$1" &&
        grep -q 'main\.rs' "$1" &&
        ! grep -qE 'could not compile `flowtilla-server` \(test' "$1"
}

# One run of the tests: nextest first, the fresh binary directly when the only
# breakage is the known one. Sets LOG, RC and MODE (nextest|fallback).
run_tests() { # $1 planted file (for the freshness check)
    local planted=$1
    LOG="$OUT/last-nextest.txt"
    "${RUN[@]}" "${SELECT[@]}" > "$LOG" 2>&1
    RC=$?
    MODE=nextest
    if [ "$RC" -ne 0 ] && bin_only_break "$LOG"; then
        local bin
        bin=$(ls -t target/debug/deps/pricing_mount_tm10b2b2-* | grep -v '\.d$' | head -1)
        if [ -z "$bin" ] || [ ! -x "$bin" ]; then
            echo "SCRIPT ERROR: the test binary stands nowhere"
            exit 2
        fi
        if [ ! "$bin" -nt "$planted" ]; then
            echo "SCRIPT ERROR: the test binary $bin is older than the planted $planted - it was not rebuilt"
            exit 2
        fi
        LOG="$OUT/last-fallback.txt"
        "$bin" --test-threads=2 > "$LOG" 2>&1
        RC=$?
        MODE=fallback
    fi
}

# The one judge. Sets CAUGHT=1 when every named test failed, CAUGHT=0 when the
# run passed; a build error (other than the known bin breakage, which the
# fallback above handled), a run with no tests, or a malformed failure list is
# a SCRIPT ERROR (exit 2), never a plant that bit.
judge() { # $1 plant name, $2.. named tests that must go red
    local name=$1
    shift
    local expected=("$@")
    local one
    if [ "$MODE" = nextest ]; then
        if grep -qE 'could not compile|^error\[E|^error: could not' "$LOG"; then
            echo "SCRIPT ERROR: $name did not compile"
            exit 2
        fi
        if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$LOG" || grep -q 'no tests to run' "$LOG"; then
            echo "SCRIPT ERROR: $name ran no tests"
            exit 2
        fi
    else
        if ! grep -qE '^test result: ' "$LOG"; then
            echo "SCRIPT ERROR: $name ran no tests"
            exit 2
        fi
        if ! grep -E '^test result:' "$LOG" | grep -qE '[1-9][0-9]* passed|[1-9][0-9]* failed'; then
            echo "SCRIPT ERROR: $name ran no tests"
            exit 2
        fi
    fi
    if [ "$RC" -eq 0 ]; then
        echo "$name NOT CAUGHT (the run passed)"
        not_caught=$((not_caught + 1))
        CAUGHT=0
        return
    fi
    for one in "${expected[@]}"; do
        if [ "$MODE" = nextest ]; then
            if ! grep -qE "FAIL \[.*${one}" "$LOG"; then
                echo "$name NOT CAUGHT: ${one} stayed green"
                not_caught=$((not_caught + 1))
                CAUGHT=0
                return
            fi
        else
            if ! grep -qE "^    ${one}\$" "$LOG"; then
                echo "$name NOT CAUGHT: ${one} stayed green"
                not_caught=$((not_caught + 1))
                CAUGHT=0
                return
            fi
        fi
    done
    echo "$name caught by:"
    if [ "$MODE" = nextest ]; then
        grep -E '^[[:space:]]+FAIL \[' "$LOG" | sort -u
    else
        grep -E '^    [a-z]' "$LOG" | sort -u
    fi
    CAUGHT=1
}

plant() { # $1 name, $2 file, $3 python edit program on stdin, $4.. named tests
    local name=$1 file=$2
    shift 2
    local expected=("$@")
    local before after
    before=$(md5sum "$file" | cut -d' ' -f1)
    cp "$file" "$OUT/$name.orig"
    python3 - "$file" || {
        echo "SCRIPT ERROR: $name the edit did not apply"
        cp "$OUT/$name.orig" "$file"
        restore_all
        exit 2
    }
    if cmp -s "$file" "$OUT/$name.orig"; then
        echo "SCRIPT ERROR: $name the anchor matched nothing - the edit changed nothing"
        cp "$OUT/$name.orig" "$file"
        restore_all
        exit 2
    fi
    run_tests "$file"
    judge "$name" "${expected[@]}"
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
run_tests "$MOD"
if [ "$MODE" = nextest ]; then
    if grep -qE 'could not compile|^error\[E|^error: could not' "$LOG"; then
        echo "SCRIPT ERROR: baseline did not compile"
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$LOG" || grep -q 'no tests to run' "$LOG"; then
        echo "SCRIPT ERROR: baseline ran no tests"
        exit 2
    fi
else
    if ! grep -E '^test result:' "$LOG" | grep -q '^test result: ok\.'; then
        echo "SCRIPT ERROR: baseline is not green"
        exit 2
    fi
fi
if [ "$RC" -ne 0 ]; then
    echo "SCRIPT ERROR: baseline is not green"
    exit 2
fi
if [ "$MODE" = nextest ]; then
    grep -E 'Summary' "$LOG"
else
    grep -E '^test result:' "$LOG"
fi
echo "baseline: OK ($MODE mode)"

# P1 the pricing merge is removed from app(): the routes are not mounted, the
# keyed cases answer the fallback 404 - case b and case d go red (case a, c and
# e stay green: the fallback masks a missing mount for the keyless 401, the GET
# 404 and the None 404 - the report names this).
plant P1-pricing-merge-removed "$MOD" \
    b_the_gated_requests_answer_their_goldens_on_both_routes \
    d_with_the_key_both_routes_answer_their_goldens_and_the_file_moves <<'PYEOF'
import sys
path = sys.argv[1]
text = open(path).read()
old = '''    if let Some(routes) = live_totals {
        app = app.merge(pricing::gated_router(routes).with_state(()));
    }
'''
assert text.count(old) == 1, f"anchor found {text.count(old)} times"
open(path, "w").write(text.replace(old, "", 1))
PYEOF

# P2 the totals-reset route is removed from gated_router: the reset cases
# answer the fallback 404 - case b and case d go red.
plant P2-reset-route-removed "$PRICING" \
    b_the_gated_requests_answer_their_goldens_on_both_routes \
    d_with_the_key_both_routes_answer_their_goldens_and_the_file_moves <<'PYEOF'
import sys
path = sys.argv[1]
text = open(path).read()
old = '''        .route("/api/totals-reset", post(totals_reset))
'''
assert text.count(old) == 1, f"anchor found {text.count(old)} times"
open(path, "w").write(text.replace(old, "", 1))
PYEOF

# P3 check_auth is dropped from post_gates: the keyless case_a POST reaches the
# route and answers 200 where the golden owes the 401 - case a goes red. The
# block stands twice in the file (api_gates carries the same lines), so the
# edit is scoped to the post_gates body.
plant P3-check-auth-removed "$GATES" \
    a_the_keyless_post_answers_the_401_goldens_on_both_routes <<'PYEOF'
import sys
path = sys.argv[1]
text = open(path).read()
head, sep, tail = text.partition("pub(crate) fn post_gates")
assert sep, "post_gates not found"
old = '''    if let Some(deny) = check_auth(shared, headers) {
        return Err(deny);
    }
'''
assert tail.count(old) >= 1, "the check_auth block is not in post_gates"
open(path, "w").write(head + sep + tail.replace(old, "", 1))
PYEOF

# P4 the live_totals condition is inverted: the routes are mounted even where
# cfg.live.totals stands None, over the inert default registry - the never-
# mounted case_e POST answers the owner_gone 503 where it owes the app's 404.
plant P4-totals-condition-inverted "$MOD" \
    e_without_a_totals_registry_the_routes_are_not_mounted <<'PYEOF'
import sys
path = sys.argv[1]
text = open(path).read()
old = '''    let live_totals = cfg
        .live
        .totals
        .clone()
        .map(|registry| pricing::PricingRoutes::new(handle.clone(), cfg.clone(), registry));
'''
new = '''    let live_totals = Some(pricing::PricingRoutes::new(
        handle.clone(),
        cfg.clone(),
        cfg.live.totals.clone().unwrap_or_default(),
    ));
'''
assert text.count(old) == 1, f"anchor found {text.count(old)} times"
open(path, "w").write(text.replace(old, new, 1))
PYEOF

if [ "$(md5sum "$MOD" | sort)" = "$BASELINE_MOD" ]; then
    echo "restored: routes/mod.rs matches its pre-plant md5"
else
    echo "RESTORE-FAILED: routes/mod.rs differs from its pre-plant md5"
    broken=$((broken + 1))
fi
if [ "$(md5sum "$PRICING" | sort)" = "$BASELINE_PRICING" ]; then
    echo "restored: routes/pricing.rs matches its pre-plant md5"
else
    echo "RESTORE-FAILED: routes/pricing.rs differs from its pre-plant md5"
    broken=$((broken + 1))
fi
if [ "$(md5sum "$GATES" | sort)" = "$BASELINE_GATES" ]; then
    echo "restored: routes/gates.rs matches its pre-plant md5"
else
    echo "RESTORE-FAILED: routes/gates.rs differs from its pre-plant md5"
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