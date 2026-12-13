#!/usr/bin/bash
# TM10b-2b-2 B1 plants: mutate one gate at a time, prove the tests catch it,
# restore, verify md5.
#
# Two files are planted, one gate each: the start-up gate of the gated pricing
# handler in src/routes/pricing.rs (P1) and the two gates `post_gates` runs for
# every control POST in src/routes/gates.rs (P2 the key, P3 the own-page check)
# - the Python's `do_POST` order (`basalt @ 0db0a4faa serve/handler.py`
# 618-628): the `starting_guard` first, then `_authorized`, then the
# `OWN_PAGE_ROUTES` own-page check.
#
# Every plant runs the golden-replay test file `pricing_tm10b2b2.rs`: the
# P1-*, P1B-* and G1-*-pricing cases over the real servers, the session's one
# reset step, and the start-up gate's own test. P1 is judged by the start-up
# gate's test - the goldens' servers are all up, so no golden case makes the
# start-up gate fire, and dropping the gate turns the never-registered rig's
# start-up 503 (with `Retry-After`) into the owner_gone 503. P2 turns
# `G1-401-pricing` red (the keyed server answers the route instead of the 401)
# and P3 turns `G1-403-pricing` red (a foreign origin controls the server).
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm10b2b2b2/, this run's own folder inside the
# build's own directory (every plant script keeps its own).
#
# Judging (integrator rule, 2026-12-11, judge() below): a build error, a run
# with no tests, a nonzero exit with no named FAIL line, or an anchor that
# matches nothing is a SCRIPT ERROR (exit 2), never a plant that bit. Tests are
# selected by BINARY, never by test(): on this nextest test() matches only
# function names and can select nothing.
set -u
cd "$(git rev-parse --show-toplevel)"
PRICING=crates/flowtilla-server/src/routes/pricing.rs
GATES=crates/flowtilla-server/src/routes/gates.rs
OUT=target/plants/tm10b2b2b2
SELECT=(-E 'binary(/pricing_tm10b2b2/)')
# The one run of every plant: the golden replay and the start-up gate's test.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test pricing_tm10b2b2)
mkdir -p "$OUT"
BASELINE_PRICING=$(md5sum "$PRICING" | sort)
BASELINE_GATES=$(md5sum "$GATES" | sort)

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
cp "$PRICING" "$BK/pricing.rs"
cp "$GATES" "$BK/gates.rs"
restore_all() {
    cp "$BK/pricing.rs" "$PRICING"
    cp "$BK/gates.rs" "$GATES"
}
trap 'restore_all; exit 130' INT
trap 'restore_all; exit 143' TERM
trap restore_all EXIT

broken=0
not_caught=0

# The one judge (integrator rule, 2026-12-11; F5, fix round 1: it now requires
# the NAMED catcher test for each plant, the way plants_mount.sh checks names -
# any FAIL line is no longer "caught"). Sets CAUGHT=1 when every named test
# failed, CAUGHT=0 when the run passed or a named test stayed green; SCRIPT
# ERROR exits 2.
judge() { # $1 plant name, $2 log file, $3 cargo exit code, $4.. named tests that must go red
    local name=$1 log=$2 rc=$3
    shift 3
    local expected=("$@")
    local one
    if grep -qE 'could not compile|^error\[E|^error: could not' "$log"; then
        echo "SCRIPT ERROR: $name did not compile"
        restore_all
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$log" || grep -q 'no tests to run' "$log"; then
        echo "SCRIPT ERROR: $name ran no tests"
        restore_all
        exit 2
    fi
    if [ "$rc" -eq 0 ]; then
        echo "$name NOT CAUGHT (the run passed)"
        not_caught=$((not_caught + 1))
        CAUGHT=0
        return
    fi
    for one in "${expected[@]}"; do
        if ! grep -qE "FAIL \[.*${one}" "$log"; then
            echo "$name NOT CAUGHT: ${one} stayed green"
            not_caught=$((not_caught + 1))
            CAUGHT=0
            return
        fi
    done
    echo "$name caught by:"
    grep -E '^[[:space:]]+FAIL \[' "$log" | sort -u
    CAUGHT=1
}

plant() { # name file sed-expression expected-tests... (F5: the named catchers)
    local name=$1 file=$2 expr=$3
    shift 3
    local expected=("$@")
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
    judge "$name" "$OUT/$name.txt" "$rc" "${expected[@]}"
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

# plant_py - the python-edit sibling of plant() for the fix-round-1 plants whose
# edit is a block MOVE (the start-up gate back to the top of a handler), which a
# one-line sed cannot express. Same contract as plant(): the python program reads
# the file path from argv[1] on stdin, the named catchers follow the file, and
# the md5 is checked after the restore.
plant_py() { # name file expected-tests... (python edit program on stdin)
    local name=$1 file=$2
    shift 2
    local expected=("$@")
    local before after rc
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
    "${RUN[@]}" "${SELECT[@]}" > "$OUT/$name.txt" 2>&1
    rc=$?
    CAUGHT=1
    judge "$name" "$OUT/$name.txt" "$rc" "${expected[@]}"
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

# P1 the start-up gate is dropped from the gated pricing handler: the
# never-registered rig's POST /api/pricing reaches the telemetry view, finds no
# shown model and answers the owner_gone 503 where the start-up 503 (with
# `Retry-After`, rule R5.1) is owed - the start-up gate's test goes red.
plant P1-starting-gate-removed "$PRICING" \
    '/^async fn pricing(/,/^}$/ { /^    if let Some(answer) = starting_gate(&routes\.shared) {$/,/^    }$/d }' \
    the_starting_gate_answers_the_startup_503

# P2 the key gate is dropped from `post_gates`: on the keyed server of the
# G1-401 goldens the route answers the whole reply where the Python's
# `_authorized` (`serve/handler.py` 453-462 at 621-622) answers the 401 -
# `G1-401-pricing` goes red.
plant P2-key-gate-removed "$GATES" \
    '/^pub(crate) fn post_gates/,/^}$/ { /^    if let Some(deny) = check_auth(shared, headers) {$/,/^    }$/d }' \
    the_pricing_goldens_replay

# P3 the own-page check is dropped from `post_gates`: a foreign origin controls
# the server where the Python's `_own_page` (`serve/handler.py` 1016-1031, over
# `OWN_PAGE_ROUTES` 71-86 at 627-628) answers the 403 - `G1-403-pricing` goes
# red.
plant P3-own-page-removed "$GATES" \
    '/^pub(crate) fn post_gates/,/^}$/ { /^    if let Some(deny) = own_page(shared, what, headers) {$/,/^    }$/d }' \
    the_pricing_goldens_replay

# TM10b-2b-2 B2 plants: the three the B2 brief names, each mutating the gated
# `totals_reset` handler in src/routes/pricing.rs (P1-P3 above plant the
# pricing handler and the shared gates). P4 drops the start-up gate from
# totals_reset - judged by the reset route's own start-up test (the goldens'
# servers are all up, so no golden case makes the gate fire). P5 drops the
# post_gates call from totals_reset - G1-401-reset, G1-403-reset and
# G1-415-reset go red in the golden replay (the key, own-page and
# content-type gates all live in post_gates). P6 skips the send to the core -
# the ticket never completes: every awaiting case (G1-same-reset in BOTH
# replays, R1-first, R1-again, R1-missing) waits the keeper's real bound,
# outer_cap() = TOTALS_RESET_DEADLINE (120 s) + RESET_BOUND (35 s) = 155 s,
# and answers the 503 "the totals reset was not answered" - the code has NO
# shorter test bound (all consts), so this plant run takes ~5 x 155 s and the
# report names that.
plant P4-reset-starting-gate-removed "$PRICING" \
    '/^async fn totals_reset(/,/^}$/ { /^    if let Some(answer) = starting_gate(&routes\.shared) {$/,/^    }$/d }' \
    the_totals_reset_starting_gate_answers_the_startup_503

plant P5-reset-post-gates-removed "$PRICING" \
    '/^async fn totals_reset(/,/^}$/ { /^    if let Err(deny) = post_gates(&routes\.shared, "\/api\/totals-reset", RESET_WHAT, &parts\.headers) {$/,/^    }$/d }' \
    the_totals_reset_goldens_replay

plant P6-reset-send-to-core-removed "$PRICING" \
    '/^async fn totals_reset(/,/^}$/ { /^            if let Err(err) = routes\.shared\.handle\.totals_reset(\*model_id, ticket) {$/,/^            }$/d }' \
    the_totals_reset_goldens_replay

# P7 (TM10b-2b-2 B3a) the post_gates call is dropped from the gated PRICING
# handler ALONE (the reset handler keeps its own): on the keyed server of the
# G1-401 goldens the pricing route answers the whole reply where the Python's
# `_authorized` (`serve/handler.py` 453-462 at 621-622) answers the 401, and
# this route's own-page check and the content-type check inside `post_gates`
# go with it - the goldens' G1-401-pricing, G1-403-pricing and
# G1-415-pricing cases go red in BOTH replays (the reset replay rides the
# session-A pricing steps as state). The run selects BOTH test binaries: P7b
# below judges the same run's TM4 side - the route tests stay GREEN under the
# plant (their cases carry an empty key, no Origin and a JSON Content-Type, so
# no gate ever fires for them): the TM4 route tests catch NOTHING about
# gating, the golden replay does.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test totals_tm4_route --test pricing_tm10b2b2)
SELECT=()
plant P7-pricing-post-gates-removed "$PRICING" \
    '/^async fn pricing(/,/^}$/ { /^    if let Err(deny) = post_gates(&routes\.shared, "\/api\/pricing", PRICING_WHAT, &parts\.headers) {$/,/^    }$/d }' \
    the_pricing_goldens_replay

# P7b the TM4 side of P7's run: the route tests stayed green under the plant -
# they catch nothing about gating. A red TM4 run here is a finding (broken),
# a run with no TM4 tests is a script error.
P7_LOG="$OUT/P7-pricing-post-gates-removed.txt"
if grep -qE '^[[:space:]]+FAIL \[.*totals_tm4_route' "$P7_LOG"; then
    echo "P7b: totals_tm4_route went RED under the plant - it DOES catch the dropped gates"
    broken=$((broken + 1))
elif ! grep -qE '^[[:space:]]+PASS \[.*totals_tm4_route' "$P7_LOG"; then
    echo "SCRIPT ERROR: P7b totals_tm4_route ran no tests"
    exit 2
else
    echo "P7b: totals_tm4_route stayed green under P7 - catches nothing about gating"
fi

# Fix round 1 (F1, F3). P7 above left RUN/SELECT on the two-binary set; the
# fix-round plants run the pricing test binary alone (every catcher below is in
# it), so the selection goes back to the default.
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test pricing_tm10b2b2)
SELECT=(-E 'binary(/pricing_tm10b2b2/)')

# P-order-pricing (F1): the start-up gate goes back FIRST in the pricing handler
# - the order before fix round 1, when `starting_gate` ran before `_authorized`.
# The edit MOVES the gate's three code lines from after the control body to the
# top of the handler (its comment stays behind, cosmetic and temporary), so a
# keyless request on the keyed start-up rig is answered by the gate (503) before
# the key gate can answer its 401 - case (a) of the start-up test goes red. The
# old P1 (gate removed entirely) is still caught by case (c) above.
plant_py P-order-pricing-starting-gate-first "$PRICING" the_starting_gate_answers_the_startup_503 <<'PYEOF'
import sys
path = sys.argv[1]
lines = open(path).read().split("\n")
sig = next(i for i, line in enumerate(lines) if line.startswith("async fn pricing("))
gate = next(i for i in range(sig, len(lines)) if "if let Some(answer) = starting_gate(&routes.shared) {" in lines[i])
block = lines[gate:gate + 3]
del lines[gate:gate + 3]
lines[sig + 1:sig + 1] = block
open(path, "w").write("\n".join(lines))
PYEOF

# P-order-reset (F1): the same move in the totals-reset handler - case (a) of
# the reset route's start-up test goes red.
plant_py P-order-reset-starting-gate-first "$PRICING" the_totals_reset_starting_gate_answers_the_startup_503 <<'PYEOF'
import sys
path = sys.argv[1]
lines = open(path).read().split("\n")
sig = next(i for i, line in enumerate(lines) if line.startswith("async fn totals_reset("))
gate = next(i for i in range(sig, len(lines)) if "if let Some(answer) = starting_gate(&routes.shared) {" in lines[i])
block = lines[gate:gate + 3]
del lines[gate:gate + 3]
lines[sig + 1:sig + 1] = block
open(path, "w").write("\n".join(lines))
PYEOF

# P-shown (F3): the routes act on the first CONFIGURED model instead of the
# SHOWN one. shown_model - the single source of the shown name for BOTH handlers
# - answers the first configured model's name rather than the telemetry view's
# shown name. The two-model test (BETA registered first = shown, ALPHA configured
# first = cfg.models[0]) goes red: the routes write ALPHA's files where BETA's
# are owed. (The brief's expression is `routes.shared.cfg.models[0].1.clone()`;
# inside shown_model the same state is `shared.cfg.models[0].1.clone()`.)
plant P-shown-first-configured-model "$PRICING" \
    's/Reply::Telemetry(view) => Ok(view\.shown),/Reply::Telemetry(_) => Ok(Some(shared.cfg.models[0].1.clone())),/' \
    the_routes_act_on_the_shown_model_not_the_first_configured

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
