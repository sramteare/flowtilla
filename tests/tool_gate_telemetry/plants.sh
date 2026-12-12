#!/usr/bin/env bash
# TM13 round 1 (lane F): the plants for the telemetry tool gate's layer 1.
#
# Product-side plants in crates/flowtilla-server/src/telemetry/assemble.rs,
# each caught by `llm_stats_parses_python_and_flowtilla_metrics_alike` (the
# corpus test may also fail; that is fine):
#
#   P1 totals.reused off by one       totals_block's carry loop
#   P2 live.queued off by one         live_block's queue_depth read
#   P3 a record's ttft_s dropped      requests_of's record carry
#   P4 live.slots.active off by one   live_block's slots insert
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
    python3 - "$SRC" "$1" <<'PYEOF'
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

# The plant judgement, in ONE function, per the integrator's rule (2026-12-11).
judge() { # $1 plant name, $2 log file, $3 cargo exit code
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
        return
    fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then
        echo "SCRIPT ERROR: $1 failed with no named test"
        restore
        exit 2
    fi
    echo "$1 caught by:"
    grep -E '^\s+FAIL \[' "$2" | sort -u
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

for plant in p1-totals-reused p2-live-queued p3-ttft-dropped p4-slots-active; do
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
    judge "$plant" "$LOG" "$CODE"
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