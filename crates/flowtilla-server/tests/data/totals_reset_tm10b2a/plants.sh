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

echo "== final md5s"
md5sum "$LIVE" "$OUT/p_no_report.orig" "$OUT/p_ok_on_error.orig" "$SCHED" "$OUT/p_zero_first.orig"
exit "$fail"