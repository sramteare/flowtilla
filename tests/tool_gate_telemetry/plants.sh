#!/usr/bin/env bash
# TM13 round 2 (lane F): the plants for the telemetry tool gate's layer 1.
#
# Product-side plants in crates/flowtilla-server/src/telemetry/assemble.rs,
# each caught by `llm_stats_parses_python_and_flowtilla_metrics_alike` (the
# corpus test may also fail; that is fine):
#
#   P1 totals.reused off by one       totals_block's carry loop
#   P2 live.queued off by one         live_block's queue_depth read
#   P3 a record's ttft_s dropped      requests_of's record carry
#   P4 live.slots.active off by one   live_block's slots insert
#   P5 a nonfinite entry dropped      put_float's nonfinite record
#
# Round-2 rule: a plant counts as CAUGHT only when the failing test's output
# names the planted field - each plant's expected diff-line strings are
# checked in its log; a failure without them is NOT CAUGHT (wrong reason).
#
# FLOWTILLA_TOOLS_DIR comes from the caller (the token wrapper's
# environment); unset is a SCRIPT ERROR. Snapshots and logs live in
# target/plants/tm13/ only. The whole script runs under ONE operator token,
# so its own cargo calls stay plain.
set -u

REPO_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd) || exit 2
cd "$REPO_ROOT" || exit 2
SRC=crates/flowtilla-server/src/telemetry/assemble.rs
DIR=target/plants/tm13
SNAP=$DIR/assemble.rs.orig
ORIG_MD5=$(md5sum "$SRC" | cut -d' ' -f1)
NOT_CAUGHT=""

if [ -z "${FLOWTILLA_TOOLS_DIR:-}" ]; then
    echo "SCRIPT ERROR: FLOWTILLA_TOOLS_DIR is not set"
    exit 2
fi
if [ ! -f "$SRC" ]; then
    echo "SCRIPT ERROR: $SRC not found under $REPO_ROOT"
    exit 2
fi
mkdir -p "$DIR" || exit 2
if [ -e "$SNAP" ]; then
    echo "SCRIPT ERROR: stale snapshot $SNAP; compare it with the source and delete it"
    exit 2
fi
cp "$SRC" "$SNAP" || exit 2

restore() {
    cp "$SNAP" "$SRC"
    touch "$SRC"
}

# One plant: replace the exact anchor text (found exactly once, the file's
# own bytes) with the planted text. A python replacement, so no escaping
# games; a zero or two-plus match is a failure, never a partial plant.
apply_plant() { # $1 plant name
    python3 -I - "$SRC" "$1" <<'PYEOF'
import sys

path, plant = sys.argv[1], sys.argv[2]

PLANTS = {
    # P1: totals.reused off by one - the carry loop of totals_block.
    "p1-totals-reused": (
        """            totals.insert(key.clone(), carried);
""",
        """            let carried = if matches!(key.as_str(), "reused") {
                match carried.as_i64() {
                    Some(n) => Value::from(n + 1),
                    None => carried,
                }
            } else {
                carried
            };
            totals.insert(key.clone(), carried);
""",
    ),
    # P2: live.queued off by one - live_block's read of the slot stats'
    # queue_depth (the non-hole path; a NaN hole rides its own arm).
    "p2-live-queued": (
        """                    .and_then(|o| o.get("queue_depth"))
                    .cloned()
""",
        """                    .and_then(|o| o.get("queue_depth"))
                    .cloned()
                    .map(|v| match v.as_i64() {
                        Some(n) => Value::from(n + 1),
                        None => v,
                    })
""",
    ),
    # P3: a record's ttft_s dropped - requests_of carries each record whole;
    # the plant drops the key from the first (newest) one.
    "p3-ttft-dropped": (
        """    let mut requests = svc.history.clone();
""",
        """    let mut requests = svc.history.clone();
    if let Some(first) = requests.first_mut().and_then(Value::as_object_mut) {
        first.remove("ttft_s");
    }
""",
    ),
    # P4: live.slots.active off by one - live_block inserts the slot stats
    # as the live slots; the plant bumps `active` on the copy it inserts.
    "p4-slots-active": (
        """    live.insert("slots".to_string(), slots.clone());
""",
        """    let mut slots = slots.clone();
    if let Some(o) = slots.as_object_mut() {
        if let Some(a) = o.get("active").and_then(Value::as_i64) {
            o.insert("active".to_string(), Value::from(a + 1));
        }
    }
    live.insert("slots".to_string(), slots);
""",
    ),
    # P5: a non-finite value comes out as null without its nonfinite entry -
    # put_float records every non-finite hole it inserts; the plant drops the
    # record, so the driver never restores the value and the live family
    # diffs the field (python NaN, flowtilla null on case 29-nan-and-inf's
    # /live/tok_s). The `pointer` parameter goes unused: a warning, never an
    # error, and the plant is transient.
    "p5-nonfinite-entry-dropped": (
        """            self.nonfinite.push((pointer.to_string(), v));
""",
        "",
    ),
}

if plant not in PLANTS:
    sys.exit(f"unknown plant {plant}")
old, new = PLANTS[plant]
with open(path, encoding="utf-8") as handle:
    text = handle.read()
count = text.count(old)
if count != 1:
    sys.exit(f"anchor not found exactly once ({count} matches)")
with open(path, "w", encoding="utf-8") as handle:
    handle.write(text.replace(old, new, 1))
PYEOF
}

# The plant judgement, in ONE function, per the integrator's rule (2026-12-11,
# round 2 LOW b): a plant counts as CAUGHT only when the failing test's output
# names the planted field - not merely when the test fails. The expected
# strings are the corpus test's diff-line shape ("<family>.<field>: python"),
# so a failure that does not name the field - a panic elsewhere, or the
# self-test's own "did not show up as a <field> diff" - is NOT CAUGHT (wrong
# reason).
judge() { # $1 plant name, $2 log file, $3 cargo exit code, $4.. expected strings
    PLANT=$1
    LOG=$2
    CODE=$3
    shift 3
    if grep -qE 'could not compile|^error\[E|^error: could not' "$LOG"; then
        echo "SCRIPT ERROR: $PLANT did not compile"
        restore
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$LOG" || grep -q 'no tests to run' "$LOG"; then
        echo "SCRIPT ERROR: $PLANT ran no tests"
        restore
        exit 2
    fi
    if [ "$CODE" -eq 0 ]; then
        echo "$PLANT NOT CAUGHT"
        NOT_CAUGHT="$NOT_CAUGHT $PLANT"
        return
    fi
    if ! grep -qE '^\s+FAIL \[' "$LOG"; then
        echo "SCRIPT ERROR: $PLANT failed with no named test"
        restore
        exit 2
    fi
    MISSING=""
    for WANT in "$@"; do
        if ! grep -qF -- "$WANT" "$LOG"; then
            MISSING="$MISSING $WANT"
        fi
    done
    if [ -n "$MISSING" ]; then
        echo "$PLANT NOT CAUGHT (wrong reason): the failure names no$MISSING"
        NOT_CAUGHT="$NOT_CAUGHT $PLANT"
        return
    fi
    echo "$PLANT caught by:"
    grep -E '^\s+FAIL \[' "$LOG" | sort -u
    echo "  names:$*"
}

# Each plant's expected field(s), as the corpus test's diff lines name them.
plant_checks() { # $1 plant name: one expected string per line
    case $1 in
        p1-totals-reused)
            printf '%s\n' \
                "counters.prompt_tokens_total: python" \
                "counters.prompt_tokens_cached_total: python"
            ;;
        p2-live-queued)
            printf '%s\n' \
                "counters.requests_deferred: python" \
                "load.queued: python"
            ;;
        p3-ttft-dropped)
            printf '%s\n' "records.0.ttft_s: python"
            ;;
        p4-slots-active)
            printf '%s\n' \
                "counters.requests_processing: python" \
                "load.active: python"
            ;;
        p5-nonfinite-entry-dropped)
            printf '%s\n' "29-nan-and-inf: model-a: live.tok_s: python"
            ;;
    esac
}

echo "== baseline (no plant) =="
LOG=$DIR/baseline.log
cargo nextest run -p flowtilla-server --test tool_gate_telemetry >"$LOG" 2>&1
CODE=$?
if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$LOG" || grep -q 'no tests to run' "$LOG"; then
    echo "SCRIPT ERROR: baseline ran no tests"
    restore
    exit 2
fi
if [ "$CODE" -ne 0 ] || ! grep -qE '[0-9]+ passed' "$LOG" || grep -qE '^\s+FAIL \[' "$LOG"; then
    echo "SCRIPT ERROR: baseline did not pass (exit $CODE)"
    restore
    exit 2
fi
grep -E 'Summary .* tests? run' "$LOG"

for plant in p1-totals-reused p2-live-queued p3-ttft-dropped p4-slots-active p5-nonfinite-entry-dropped; do
    echo "== $plant =="
    BEFORE=$(md5sum "$SRC" | cut -d' ' -f1)
    if ! apply_plant "$plant"; then
        echo "SCRIPT ERROR: $plant anchor not found exactly once"
        restore
        exit 2
    fi
    AFTER=$(md5sum "$SRC" | cut -d' ' -f1)
    if [ "$BEFORE" = "$AFTER" ]; then
        echo "SCRIPT ERROR: $plant changed nothing"
        restore
        exit 2
    fi
    LOG=$DIR/$plant.log
    cargo nextest run -p flowtilla-server --test tool_gate_telemetry >"$LOG" 2>&1
    CODE=$?
    CHECKS=$(plant_checks "$plant")
    if [ -z "$CHECKS" ]; then
        echo "SCRIPT ERROR: $plant has no expected fields"
        restore
        exit 2
    fi
    mapfile -t CHECKS <<< "$CHECKS"
    judge "$plant" "$LOG" "$CODE" "${CHECKS[@]}"
    restore
    NOW=$(md5sum "$SRC" | cut -d' ' -f1)
    if [ "$NOW" != "$ORIG_MD5" ]; then
        echo "SCRIPT ERROR: $plant restore did not match the starting md5"
        exit 2
    fi
done

# The end: restore every file, check each md5 against its starting value,
# and delete the snapshots of this run.
restore
NOW=$(md5sum "$SRC" | cut -d' ' -f1)
if [ "$NOW" != "$ORIG_MD5" ]; then
    echo "SCRIPT ERROR: the source does not match its starting md5"
    exit 2
fi
rm -f "$SNAP"
if [ -n "$NOT_CAUGHT" ]; then
    echo "plants NOT CAUGHT:$NOT_CAUGHT"
    exit 1
fi
echo "all plants caught; snapshot deleted; source md5 $ORIG_MD5 verified"
exit 0