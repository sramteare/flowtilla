#!/usr/bin/env bash
# TM10b-2 (lane E): the plants for the finished request's hub feed and its
# read-back.
#
# Product-side plants, each caught by a named test of
# telemetry_feed_tm10b2:
#
#   P1 the feed's send removed   `TurnGuard::feed_telemetry` builds the
#                                message and drops it instead of sending it,
#                                so the hub's registry never records the
#                                finished request (routes/turn.rs; caught by
#                                `a_finished_request_feeds_the_hub`, and the
#                                two-model case catches it too: both drive the
#                                collect path through `TurnGuard::end_now`).
#   P2 the per-model prom read   `live_snapshot` answers every service's
#      dropped                     `prom` with the zero snapshot
#      (live_input.rs)               (`empty_prom`) instead of the hub's
#                                per-model `PromStats`, so `/metrics` never
#                                reads the feed back (caught by
#                                `a_finished_request_moves_the_models_metrics_prom`).
#
# One script, one command: copy the planted files to target/plants/*.orig
# first, plant, run the tests, restore with cp, and check the md5s at the end.
# No git.
#
# Judging (integrator rule 2026-12-11). The plant run is judged ONLY by
# `judge`, from the run's log and exit code:
#  - the log shows a compile error -> SCRIPT ERROR, restore, exit 2;
#  - no `Summary ... N tests run` with N > 0, or "no tests to run" ->
#    SCRIPT ERROR, restore, exit 2;
#  - exit 0 -> the plant is NOT CAUGHT (counted, not fatal at that point);
#  - otherwise it is caught only if the log has a `FAIL [` line naming the
#    catcher: print "<plant> caught by:" with those lines; a nonzero exit with
#    no FAIL line is a SCRIPT ERROR (exit 2).
# An anchor that changes nothing (the file's md5 is unchanged after the python
# sub block) is a SCRIPT ERROR too, never a catch. A baseline run (no plant)
# goes first and must exit 0 with N > 0 tests run. At the end the files are
# restored, their md5s checked against the starting values, and the script
# exits 1 if a plant was NOT CAUGHT, 0 if all were caught.
#
# `set -e` is deliberately off: the plant makes the test run exit nonzero by
# design and that exit code is handed to `judge`, which is the only thing that
# decides what an error is. `-u` and `pipefail` stay on.
#
# The repo is public: this file calls plain `cargo nextest run` and keeps its
# scratch under target/plants/; run the whole script through the review guard.
set -uo pipefail
cd "$(dirname "$0")/../../../../.."

SRC=crates/flowtilla-server/src/routes/turn.rs
SRC2=crates/flowtilla-server/src/telemetry/live_input.rs
DIR=target/plants/tm10b2_feed
SNAP=$DIR/turn.rs.orig
SNAP2=$DIR/live_input.rs.orig
mkdir -p "$DIR" || exit 2
if [ ! -f "$SRC" ]; then
    echo "SCRIPT ERROR: $SRC not found"
    exit 2
fi
if [ ! -f "$SRC2" ]; then
    echo "SCRIPT ERROR: $SRC2 not found"
    exit 2
fi
if [ -e "$SNAP" ]; then
    echo "SCRIPT ERROR: stale snapshot $SNAP; compare it with the source and delete it"
    exit 2
fi
if [ -e "$SNAP2" ]; then
    echo "SCRIPT ERROR: stale snapshot $SNAP2; compare it with the source and delete it"
    exit 2
fi
cp "$SRC" "$SNAP" || { echo "SCRIPT ERROR: cannot seed $SNAP"; exit 2; }
cp "$SRC2" "$SNAP2" || { echo "SCRIPT ERROR: cannot seed $SNAP2"; exit 2; }
ORIG_MD5=$(md5sum "$SRC" | cut -d' ' -f1)
ORIG_MD5_2=$(md5sum "$SRC2" | cut -d' ' -f1)

restore() {
    # The trap may run after the script has restored and deleted the snapshots
    # itself: a missing snapshot is the restored state, never an error.
    if [ -f "$SNAP" ]; then
        cp "$SNAP" "$SRC"
        touch "$SRC"
    fi
    if [ -f "$SNAP2" ]; then
        cp "$SNAP2" "$SRC2"
        touch "$SRC2"
    fi
}
trap restore EXIT

run_tests() { # $1: log file; returns the nextest exit code (75 = review window: wait and retry)
    local log=$1 rc
    while true; do
        cargo nextest run --retries 0 -p flowtilla-server --test telemetry_feed_tm10b2 >"$log" 2>&1
        rc=$?
        [ "$rc" -ne 75 ] && return "$rc"
        echo "a review window is open; waiting 60 s"
        sleep 60
    done
}

show_fails() { grep -E 'FAIL|Summary|panicked|no tests to run' "$1" || true; }

judge() { # $1 plant name, $2 log file, $3 cargo exit code, $4.. expected catcher names
    local plant=$1 log=$2 code=$3
    shift 3
    if grep -qE 'could not compile|^error\[E|^error: could not' "$log"; then
        echo "SCRIPT ERROR: $plant did not compile"
        restore
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$log" || grep -q 'no tests to run' "$log"; then
        echo "SCRIPT ERROR: $plant ran no tests"
        restore
        exit 2
    fi
    if [ "$code" -eq 0 ]; then
        echo "$plant NOT CAUGHT"
        NOT_CAUGHT="$NOT_CAUGHT $plant"
        return
    fi
    if ! grep -qE '^\s+FAIL \[' "$log"; then
        echo "SCRIPT ERROR: $plant failed with no named test"
        restore
        exit 2
    fi
    local missing=""
    local want
    for want in "$@"; do
        if ! grep -qF -- "$want" "$log"; then
            missing="$missing $want"
        fi
    done
    if [ -n "$missing" ]; then
        echo "$plant NOT CAUGHT (wrong reason): the failure names no$missing"
        NOT_CAUGHT="$NOT_CAUGHT $plant"
        return
    fi
    echo "$plant caught by:"
    grep -E '^\s+FAIL \[' "$log" | sort -u
    echo "  names:$*"
}

NOT_CAUGHT=""

echo "== baseline: the suite is green with no plant =="
run_tests "$DIR/baseline.log"
BASELINE_RC=$?
if [ "$BASELINE_RC" -ne 0 ] || ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$DIR/baseline.log"; then
    echo "SCRIPT ERROR: baseline ran no tests or failed (rc $BASELINE_RC)"
    show_fails "$DIR/baseline.log"
    restore
    exit 2
fi
echo "baseline green:"
show_fails "$DIR/baseline.log"

echo "== P1: the feed's send removed =="
BEFORE=$(md5sum "$SRC" | cut -d' ' -f1)
python3 - "$SRC" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()

old = "        handle.send(finished_msg(alias, summary, self.prom_ttft_s()));\n"
new = "        let _ = (handle, alias, summary, self.prom_ttft_s());\n"
count = text.count(old)
if count != 1:
    sys.exit(f"anchor not found exactly once ({count} matches)")
with open(path, "w") as handle:
    handle.write(text.replace(old, new, 1))
EOF
if [ $? -ne 0 ]; then
    echo "SCRIPT ERROR: P1 anchor not found exactly once"
    restore
    exit 2
fi
AFTER=$(md5sum "$SRC" | cut -d' ' -f1)
if [ "$BEFORE" = "$AFTER" ]; then
    echo "SCRIPT ERROR: P1 anchor changed nothing"
    restore
    exit 2
fi

run_tests "$DIR/p1-send-removed.log"
P1_RC=$?
judge "p1-send-removed" "$DIR/p1-send-removed.log" "$P1_RC" \
    "a_finished_request_feeds_the_hub" "the_two_model_case_keys_the_hub_by_the_right_alias"

# The P1 plant comes out before the next plant goes in: each run is judged
# with its own plant alone, so the next run's failures name its own catcher.
restore

echo "== P2: the per-model prom read dropped =="
BEFORE=$(md5sum "$SRC2" | cut -d' ' -f1)
python3 - "$SRC2" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()

old = "            prom: service_prom(hub.as_deref(), name),\n"
new = "            prom: empty_prom(),\n"
count = text.count(old)
if count != 1:
    sys.exit(f"anchor not found exactly once ({count} matches)")
with open(path, "w") as handle:
    handle.write(text.replace(old, new, 1))
EOF
if [ $? -ne 0 ]; then
    echo "SCRIPT ERROR: P2 anchor not found exactly once"
    restore
    exit 2
fi
AFTER=$(md5sum "$SRC2" | cut -d' ' -f1)
if [ "$BEFORE" = "$AFTER" ]; then
    echo "SCRIPT ERROR: P2 anchor changed nothing"
    restore
    exit 2
fi

run_tests "$DIR/p2-prom-read-dropped.log"
P2_RC=$?
judge "p2-prom-read-dropped" "$DIR/p2-prom-read-dropped.log" "$P2_RC" \
    "a_finished_request_moves_the_models_metrics_prom"

# The end: restore the files, check their md5s against the starting values,
# and delete the snapshots of this run.
restore
NOW=$(md5sum "$SRC" | cut -d' ' -f1)
if [ "$NOW" != "$ORIG_MD5" ]; then
    echo "SCRIPT ERROR: the source does not match its starting md5"
    exit 2
fi
NOW2=$(md5sum "$SRC2" | cut -d' ' -f1)
if [ "$NOW2" != "$ORIG_MD5_2" ]; then
    echo "SCRIPT ERROR: $SRC2 does not match its starting md5"
    exit 2
fi
rm -f "$SNAP" "$SNAP2"
if [ -n "$NOT_CAUGHT" ]; then
    echo "plants NOT CAUGHT:$NOT_CAUGHT"
    exit 1
fi
echo "all plants caught; snapshots deleted; source md5s $ORIG_MD5 and $ORIG_MD5_2 verified"
exit 0
