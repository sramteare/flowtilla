#!/usr/bin/env bash
# The plants of tests/totals_reset_tm10b2a.rs (TM10b-2a fix run S, lane A).
#
# Each plant breaks the code one assertion guards, runs the test file, and
# requires the run to have FAILED with tests run (a filtered run that selects
# nothing is a SCRIPT ERROR, never a plant that bit). Every file is copied to
# target/plants/<name>.orig before the plant and restored with cp afterwards;
# the md5 of every restored file is checked against the copy at the end. Never
# git checkout/restore to undo a plant.
#
# The script calls plain `cargo nextest run`; the WHOLE script is run through
# the guard from the repo root:
#   <guard> bash crates/flowtilla-server/tests/data/totals_reset_tm10b2a/plants.sh
set -u

FILTER='binary(/totals_reset_tm10b2a/)'
LIVE='crates/flowtilla-server/src/telemetry/live_input.rs'
SCHED='crates/flowtilla-router/src/schedule.rs'
OUT='target/plants'
mkdir -p "$OUT"
fail=0

plant_run() {
    local name="$1"
    local log="$OUT/$name.log"
    cargo nextest run --retries 0 -p flowtilla-server -E "$FILTER" >"$log" 2>&1
    local status=$?
    local summary
    summary=$(grep -E 'tests run' "$log" | tail -1)
    echo "== $name: exit $status, $summary"
    if [ "$status" -eq 0 ]; then
        echo "PLANT $name DID NOT BREAK ITS TEST"
        fail=1
    fi
    if ! echo "$summary" | grep -qE '[1-9][0-9]* tests run'; then
        echo "PLANT $name SELECTED NO TESTS - SCRIPT ERROR"
        fail=1
    fi
}

restore() {
    local name="$1"
    local file="$2"
    cp "$OUT/$name.orig" "$file"
    local a b
    a=$(md5sum "$file" | cut -d' ' -f1)
    b=$(md5sum "$OUT/$name.orig" | cut -d' ' -f1)
    if [ "$a" != "$b" ]; then
        echo "MD5 MISMATCH after restoring $name"
        fail=1
    fi
}

# p_zero_first: the core zeroes requests_done at the reset's BEGINNING (the
# old order) instead of on the report -> test a: the failed reset's chat 4 is
# numbered 1, the file's requests is not the golden's 4.
echo "== p_zero_first: on_totals_reset zeroes requests_done at once"
cp "$SCHED" "$OUT/p_zero_first.orig"
python3 - "$SCHED" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = (
    "    let name = entry.name.clone();\n"
    "    // A reset already runs: the lock serializes them, so this one queues.\n"
)
plant = (
    "    let name = entry.name.clone();\n"
    "    if let Some(entry) = core.models.get_mut(&model) {\n"
    "        entry.requests_done = 0;\n"
    "    }\n"
    "    // A reset already runs: the lock serializes them, so this one queues.\n"
)
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_zero_first
restore p_zero_first "$SCHED"

# p_no_report: the forwarder never calls totals_reset_done -> test c (and a,
# b): the core holds the reset pending and the next one waits for the 120 s
# sweep, longer than the tests' 10 s bound.
echo "== p_no_report: forward never reports the reset's outcome"
cp "$LIVE" "$OUT/p_no_report.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "router.borrow_and_update().clone()"
plant = "None::<RouterHandle>"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_no_report
restore p_no_report "$LIVE"

# p_ok_on_error: the forwarder reports ok always -> test a: the failed reset's
# report zeroes the core's count, chat 4 is numbered 1, the file's requests is
# not the golden's 4.
echo "== p_ok_on_error: the reset's outcome is reported ok always"
cp "$LIVE" "$OUT/p_ok_on_error.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "let ok = answer.is_ok();"
plant = "let ok = true;"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_ok_on_error
restore p_ok_on_error "$LIVE"

# --- TM10b-2a F-server (lane A): the unit-test plants -------------------------
#
# The same helpers as above; the FILTER below selects the lib's unit tests
# (crates/flowtilla-server/src/telemetry/live_input.rs, `mod tests`), so each
# plant_run below runs the five new tests and requires the run to FAIL with
# tests run. TOTALS is this run's second planted file.

FILTER='binary(flowtilla_server) & test(/telemetry::live_input::tests/)'
TOTALS='crates/flowtilla-server/src/telemetry/totals.rs'

# p_timer_from_expect_reset: the keeper arms RESET_BOUND at Hold instead of
# the outer cap -> test a: the 503 fires at 35 s, before the owner's Ok at
# 40 s; the route hears a failure instead of the owner's answer.
echo "== p_timer_from_expect_reset: the route's timer runs from expect_reset"
cp "$LIVE" "$OUT/p_timer_from_expect_reset.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "arm_timer(&tickets, ticket, epoch, outer_cap());"
plant = "arm_timer(&tickets, ticket, epoch, RESET_BOUND);"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_timer_from_expect_reset
restore p_timer_from_expect_reset "$LIVE"

# p_reset_give_up: the forwarder uses `reset` (the 30 s give-up) instead of
# `reset_awaited` -> test b: the forwarder answers a failure at 30 s while
# the owner answers Ok at 40 s; the route hears the failure.
echo "== p_reset_give_up: the forwarder uses the 30 s give-up reset"
cp "$LIVE" "$OUT/p_reset_give_up.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "let answer = match handle.reset_awaited(deadline).await {"
plant = "let _ = deadline;\n                let answer = match handle.reset().await {"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_reset_give_up
restore p_reset_give_up "$LIVE"

# p_no_outer_cap: the keeper arms no timer at Hold -> test c: with no
# forwarder taking the reset and no Started, the route is never answered;
# the test's outer-cap bound expires as a failure.
echo "== p_no_outer_cap: the keeper arms no timer at Hold"
cp "$LIVE" "$OUT/p_no_outer_cap.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "                arm_timer(&tickets, ticket, epoch, outer_cap());\n"
plant = ""
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_no_outer_cap
restore p_no_outer_cap "$LIVE"

# p_epoch_unchecked: the keeper answers ANY expiry for a waiting ticket,
# whatever epoch it was armed under -> test d: the stale outer-cap expiry
# (fired after Started re-armed the ticket) preempts the owner's answer.
echo "== p_epoch_unchecked: the keeper answers any expiry"
cp "$LIVE" "$OUT/p_epoch_unchecked.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "let stale = waiting.get(&ticket).is_none_or(|waiting| waiting.epoch != fired);"
plant = "let stale = waiting.get(&ticket).is_none_or(|_waiting| false);"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_epoch_unchecked
restore p_epoch_unchecked "$LIVE"

# p_owner_no_deadline: the owner never refuses a reset past its deadline ->
# test e: the late owner applies the reset; the file is moved and zeroed
# while the core keeps its count - the M2 inconsistency.
echo "== p_owner_no_deadline: the owner never refuses a late reset"
cp "$TOTALS" "$OUT/p_owner_no_deadline.orig"
python3 - "$TOTALS" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "if deadline.is_some_and(|at| Instant::now() >= at) {"
plant = "if false {"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_owner_no_deadline
restore p_owner_no_deadline "$TOTALS"

echo "== final md5s"
md5sum "$LIVE" "$OUT/p_no_report.orig" "$OUT/p_ok_on_error.orig" "$SCHED" "$OUT/p_zero_first.orig"
exit "$fail"