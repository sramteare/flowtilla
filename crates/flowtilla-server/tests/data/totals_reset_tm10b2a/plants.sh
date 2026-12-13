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

# named_check NAME TEST (TM10b-2a G-server, M2): the plant's comment names the
# test that catches it; the run's FAIL line must carry that test. A plant that
# failed some OTHER test is a SCRIPT ERROR, not a plant that bit.
named_check() {
    local name="$1"
    local want="$2"
    local log="$OUT/$name.log"
    if grep -q "FAIL.*$want" "$log"; then
        echo "  named test $want FAILED as expected"
    else
        echo "PLANT $name DID NOT FAIL ITS NAMED TEST $want"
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
named_check p_zero_first a_failed_file_reset_keeps_the_books_and_the_core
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
named_check p_no_report c_two_resets_in_a_row_are_both_answered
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
named_check p_ok_on_error a_failed_file_reset_keeps_the_books_and_the_core
restore p_ok_on_error "$LIVE"

# --- TM10b-2a F-server (lane A): the unit-test plants -------------------------
#
# The same helpers as above; the FILTER below selects the lib's unit tests
# (crates/flowtilla-server/src/telemetry/live_input.rs, `mod tests`), so each
# plant_run below runs the tests and requires the run to FAIL with tests run
# AND its named test among the failures (named_check). TOTALS is this run's
# second planted file.

FILTER='binary(flowtilla_server) & test(/telemetry::live_input::tests/)'
TOTALS='crates/flowtilla-server/src/telemetry/totals.rs'

# p_timer_from_expect_reset: the keeper arms RESET_BOUND at Hold instead of
# the outer cap -> test a: the 503 fires at 30 s, before the take at ~50 s;
# the route hears the failure instead of the owner's answer. (c, d and g fail
# under it too: c's first check, d's stale-expiry story, g's late truth.)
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
named_check p_timer_from_expect_reset a_queued_reset_is_answered_with_the_owners_ok_not_a_503
restore p_timer_from_expect_reset "$LIVE"

# p_reset_give_up: the forwarder uses `reset` (the 30 s give-up) instead of
# `reset_awaited` -> test b: the forwarder answers a failure at 30 s while
# the owner answers Ok at 40 s; the route hears the failure. (g fails under
# it too: its take + 60 s truth arrives after the 30 s give-up.)
echo "== p_reset_give_up: the forwarder uses the 30 s give-up reset"
cp "$LIVE" "$OUT/p_reset_give_up.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "let answer = match handle.reset_awaited(owner_deadline).await {"
plant = "let _ = owner_deadline;\n                let answer = match handle.reset().await {"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_reset_give_up
named_check p_reset_give_up b_a_slow_reset_is_awaited_past_the_thirty_second_give_up
restore p_reset_give_up "$LIVE"

# p_no_outer_cap: the keeper arms no timer at Hold -> test c: with no
# forwarder taking the reset and no Take to extend, the route is never
# answered; the test's bound expires as a failure. (f fails under it too:
# the cap's 503 - the answer f's story hangs on - never comes.)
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
named_check p_no_outer_cap c_a_dead_forwarder_is_answered_503_at_the_outer_cap
restore p_no_outer_cap "$LIVE"

# p_epoch_unchecked: the keeper answers ANY expiry for a waiting ticket,
# whatever epoch it was armed under -> test d: the stale outer-cap expiry
# (fired after the reset's Take extended the ticket) preempts the owner's
# answer. (g fails under it too: its stale 155 s expiry is not ignored, and
# the 503 preempts the owner's 190 s truth.)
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
named_check p_epoch_unchecked d_an_old_epochs_expiry_after_started_is_ignored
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
named_check p_owner_no_deadline e_the_owner_refuses_a_reset_past_its_deadline_and_the_file_agrees
restore p_owner_no_deadline "$TOTALS"

# --- TM10b-2a G-server (lane A), M1: the Take decision's plants ---------------

# p_take_always_true: the keeper answers a Take for an answered/unknown ticket
# with true anyway -> test f: the forwarder asks the owner for a reset whose
# 503 already went out; the owner's op stream carries a Reset op and the test
# fails on "the owner received an op". (a-e and g keep their tickets waiting at
# the take, so only f bites.)
echo "== p_take_always_true: the keeper answers every Take true"
cp "$LIVE" "$OUT/p_take_always_true.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "let _ = reply.send(false);"
plant = "let _ = reply.send(true);"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_take_always_true
named_check p_take_always_true f_a_core_queued_reset_past_its_cap_never_reaches_the_owner
restore p_take_always_true "$LIVE"

# p_take_no_extend: the keeper's Take does not extend the expiry -> test g:
# the un-extended cap (155 s) fires before the owner's Ok (190 s) and the
# route hears a 503 instead of the truth. (d fails under it too: with no
# re-arm the epoch-1 expiry at 155 s is not stale.)
echo "== p_take_no_extend: the Take does not extend the expiry"
cp "$LIVE" "$OUT/p_take_no_extend.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = (
    "                        let later = owner_deadline + RESET_BOUND;\n"
    "                        if later > waiting.deadline {\n"
    "                            epoch += 1;\n"
    "                            waiting.epoch = epoch;\n"
    "                            waiting.deadline = later;\n"
    "                            arm_timer(&tickets, ticket, epoch, later - Instant::now());\n"
    "                        }\n"
)
plant = "                        let _ = owner_deadline;\n"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_take_no_extend
named_check p_take_no_extend g_a_taken_late_reset_is_answered_with_the_owners_ok
restore p_take_no_extend "$LIVE"

# --- TM10b-2a round 4 (lane A), review MEDIUM 2: the Take decision's branches ---

# p_taken_twice_true: the `taken: true` arm never matches (a pattern on an epoch
# no ticket has), so a ticket already taken is taken again -> test k.
echo "== p_taken_twice_true: a taken ticket can be taken again"
cp "$LIVE" "$OUT/p_taken_twice_true.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "None | Some(Waiting { taken: true, .. }) => {"
plant = "None | Some(Waiting { taken: true, epoch: u64::MAX, .. }) => {"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_taken_twice_true
named_check p_taken_twice_true k_a_ticket_is_taken_at_most_once
restore p_taken_twice_true "$LIVE"

# p_take_false_not_reported: the forwarder refused by the keeper does not tell
# the router the reset failed -> test h: the core's reset stays pending.
echo "== p_take_false_not_reported: the refused take is not reported"
cp "$LIVE" "$OUT/p_take_false_not_reported.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = (
    "                if !may_run.await.unwrap_or(false) {\n"
    "                    if let Some(router) = router.borrow().clone() {\n"
)
plant = (
    "                if !may_run.await.unwrap_or(false) {\n"
    "                    if let Some(router) = router.borrow().clone().filter(|_| false) {\n"
)
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_take_false_not_reported
named_check p_take_false_not_reported h_a_refused_take_is_reported_to_the_router
restore p_take_false_not_reported "$LIVE"

# p_dead_owner_answered_ok: a dead owner's reset is answered Ok instead of 503
# -> test i.
echo "== p_dead_owner_answered_ok: a dead owner answers the route Ok"
cp "$LIVE" "$OUT/p_dead_owner_answered_ok.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "Err(_) => Err(not_answered()),"
plant = "Err(_) => Ok(Value::Null),"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_dead_owner_answered_ok
named_check p_dead_owner_answered_ok i_a_dead_owner_is_answered_503_and_reported_failed
restore p_dead_owner_answered_ok "$LIVE"

# p_no_forwarder_not_reported: the hook's no-forwarder path does not report the
# failure to the router -> test j: the core's reset stays pending.
echo "== p_no_forwarder_not_reported: the no-forwarder path is not reported"
cp "$LIVE" "$OUT/p_no_forwarder_not_reported.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "        if let Some(router) = self.inner.router.borrow().clone() {\n"
plant = "        if let Some(router) = self.inner.router.borrow().clone().filter(|_| false) {\n"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_no_forwarder_not_reported
named_check p_no_forwarder_not_reported j_a_core_model_without_a_forwarder_is_reported_failed
restore p_no_forwarder_not_reported "$LIVE"

# --- TM10b-2a flake fix (lane A): the held-owner hook test, one plant per assertion ---

# p_hook_blocks: every hook call sleeps 10 ms before its send -> the loop of 1,000
# calls takes ~10 s, past the test's 5 s bound: the call-loop assertion ("took")
# is the one that fails, not the order assertion.
echo "== p_hook_blocks: the hook blocks on every call"
cp "$LIVE" "$OUT/p_hook_blocks.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "        let message = Forward::Accounted {\n"
plant = "        std::thread::sleep(Duration::from_millis(10));\n        let message = Forward::Accounted {\n"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_hook_blocks
named_check p_hook_blocks l_a_held_owner_never_blocks_the_hook_and_nothing_is_dropped
if grep -q "hook calls took" "$OUT/p_hook_blocks.log"; then
    echo "  the call-loop assertion is the one that failed"
else
    echo "PLANT p_hook_blocks FAILED ON ANOTHER ASSERTION"
    fail=1
fi
restore p_hook_blocks "$LIVE"

# p_hook_drops: the hook drops every second call -> the owner receives 1, 3, 5, ...
# and the order assertion ("one per call, in order") is the one that fails.
echo "== p_hook_drops: the hook drops every second call"
cp "$LIVE" "$OUT/p_hook_drops.orig"
python3 - "$LIVE" <<'PY'
import sys
path = sys.argv[1]
text = open(path).read()
anchor = "        let message = Forward::Accounted {\n"
plant = "        if number % 2 == 0 {\n            return;\n        }\n        let message = Forward::Accounted {\n"
assert text.count(anchor) == 1, "anchor not unique"
open(path, "w").write(text.replace(anchor, plant))
PY
plant_run p_hook_drops
named_check p_hook_drops l_a_held_owner_never_blocks_the_hook_and_nothing_is_dropped
if grep -q "one per call, in order" "$OUT/p_hook_drops.log"; then
    echo "  the order assertion is the one that failed"
else
    echo "PLANT p_hook_drops FAILED ON ANOTHER ASSERTION"
    fail=1
fi
restore p_hook_drops "$LIVE"

echo "== final md5s"
md5sum "$LIVE" "$OUT/p_no_report.orig" "$OUT/p_ok_on_error.orig" "$SCHED" "$OUT/p_zero_first.orig"
md5sum "$TOTALS" "$OUT/p_timer_from_expect_reset.orig" "$OUT/p_reset_give_up.orig" "$OUT/p_no_outer_cap.orig" "$OUT/p_epoch_unchecked.orig" "$OUT/p_owner_no_deadline.orig" "$OUT/p_take_always_true.orig" "$OUT/p_take_no_extend.orig" "$OUT/p_taken_twice_true.orig" "$OUT/p_take_false_not_reported.orig" "$OUT/p_dead_owner_answered_ok.orig" "$OUT/p_no_forwarder_not_reported.orig" "$OUT/p_hook_blocks.orig" "$OUT/p_hook_drops.orig"
exit "$fail"