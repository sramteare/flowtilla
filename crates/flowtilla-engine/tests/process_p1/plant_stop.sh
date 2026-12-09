#!/usr/bin/env bash
# Plant (b) for the process supervisor (plan §6 P1, §7.3): TERM goes to the
# pid and not the process group - the stop ladder signals the child alone,
# so a forked grandchild survives - and the fork test must fail (the
# grandchild is still alive when the test checks it died with the group).
# md5 before/after each: the file is restored byte-for-byte. Run:
# `bash plant_stop.sh` from anywhere.
#
# The plant mutates crates/flowtilla-engine/src/process/signal.rs; the test
# runs through the sanctioned path, `tools/check.sh --only test` (choom +
# the memory cap). The orphan the plant leaves (the grandchild) is ended
# here, by pid, so the shared machine stays clean.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
TARGET="$ROOT/crates/flowtilla-engine/src/process/signal.rs"
TEST=the_forked_grandchild_is_in_the_tree_and_dies_with_the_group
TMP="$ROOT/logs/tmp/p1"
BAK="$TMP/plant_stop_signal.rs.bak"
mkdir -p "$TMP"
MARK="$TMP/plant_stop.mark"
: >"$MARK"

# The per-run identity the sweeper kills by: exported BEFORE check.sh so the
# test binary and every process it spawns inherit it (see sweep_children.sh).
export FLOWTILLA_SWEEP_TOKEN="plant-$$-$(date +%s%N)"

if [ ! -f "$TARGET" ]; then
  echo "PLANT FAILED: $TARGET is missing"
  exit 2
fi

md5_before="$(md5sum "$TARGET" | cut -d' ' -f1)"
cp "$TARGET" "$BAK" || exit 2

# The plant: the ladder signals the child's pid, not its group, and not its
# tree either - the stop ladder signals the child alone, so a forked
# grandchild survives. Both signals live in `signal.rs` now (round 1's B1 and
# round 2's R3 moved them out of the ladder), so that is what the plant
# mutates: the group signal becomes a pid signal, and the signal to a tree
# member becomes a no-op.
sed -i 's/match kill_process_group(group, signal) {/match kill_process(group, signal) {/' "$TARGET"
sed -i 's|^    match kill_process(target, signal) {$|    if true {\n        return Ok(());\n    }\n    match kill_process(target, signal) {|' "$TARGET"
if ! grep -q "match kill_process(group, signal) {" "$TARGET" || ! grep -q "if true {" "$TARGET"; then
  echo "PLANT FAILED: the mutation did not apply to signal.rs"
  cp "$BAK" "$TARGET"
  exit 2
fi
echo "planted: TERM/KILL go to the pid, not the group ($TARGET)"

# The mutation must compile: a plant that does not build proves nothing.
if ! choom -n 1000 -- cargo check --offline --manifest-path "$ROOT/Cargo.toml" -p flowtilla-engine >"$TMP/plant_check.log" 2>&1; then
  echo "PLANT FAILED: the mutation does not compile"
  tail -n 8 "$TMP/plant_check.log"
  cp "$BAK" "$TARGET"
  exit 2
fi

# Run the suite through the sanctioned path; the fork test must fail.
tools/check.sh --only test >"$TMP/plant_stop.log" 2>&1
run_rc=$?

plant_ok=0
if grep -qE "FAIL .*process_p1_tree $TEST" "$ROOT/logs/check/test.log"; then
  echo "PLANT OK: $TEST failed - the grandchild survived a pid-only TERM"
  plant_ok=1
else
  echo "PLANT FAILED: $TEST did not fail (check.sh rc=$run_rc)"
  tail -n 5 "$TMP/plant_stop.log"
fi

# End the children the cancelled run orphaned: a failing test cancels
# the rest of the run, and a worker the script `exec`'d into leaves no
# command line to recognise. The sweeper (inheriting the exported token)
# kills only children whose environ carries that token, and answers 1
# when something is left.
bash "$HERE/sweep_children.sh" "$MARK" || plant_ok=0

# Restore, byte for byte.
cp "$BAK" "$TARGET" || exit 2
md5_after="$(md5sum "$TARGET" | cut -d' ' -f1)"
if [ "$md5_before" = "$md5_after" ]; then
  echo "MD5 OK: stop.rs restored ($md5_after)"
else
  echo "MD5 MISMATCH: $md5_before -> $md5_after"
  plant_ok=0
fi

if [ "$plant_ok" = 1 ]; then
  echo "plant_stop: PASS"
  exit 0
fi
echo "plant_stop: FAIL"
exit 1