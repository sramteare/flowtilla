#!/usr/bin/env bash
# Plant for review B1 (engine process supervisor): the stop ladder decides on
# the process GROUP LEADER alone - the rungs are gated on `leader.is_none()`
# instead of on the group and the pid tree, and the wait for the rest of the
# engine is dropped - so the ladder answers `Exited` as soon as the leader ends
# while a forked worker that ignored TERM keeps its VRAM. Both worker tests
# must fail. md5 before/after each: the file is restored byte for byte.
#
# The plant mutates crates/flowtilla-engine/src/process/stop.rs; the test runs
# through the sanctioned path, `tools/check.sh --only test` (choom + the memory
# cap). The orphan the plant leaves (the worker the ladder answered around) is
# ended here, by pid, so the shared machine stays clean.
# Run: `bash plant_stop_leader.sh` from anywhere.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
TARGET="$ROOT/crates/flowtilla-engine/src/process/stop.rs"
TESTS=(
  a_worker_that_ignores_term_is_killed_before_the_ladder_answers
  a_worker_outside_the_group_is_ended_and_an_empty_group_is_not_an_error
)
TMP="$ROOT/logs/tmp/p1"
BAK="$TMP/plant_stop_leader.rs.bak"
WORKER_PIDS=(
  "$ROOT/logs/tmp/process_p1/stop_worker/worker.pid"
  "$ROOT/logs/tmp/process_p1/stop_setsid/worker.pid"
)
mkdir -p "$TMP"

if [ ! -f "$TARGET" ]; then
  echo "PLANT FAILED: $TARGET is missing"
  exit 2
fi

md5_before="$(md5sum "$TARGET" | cut -d' ' -f1)"
cp "$TARGET" "$BAK" || exit 2

# The plant: the rungs are gated on the leader, and the wait for the rest of
# the engine (the group and the tree) is dropped.
sed -i 's/if !gone(child\.pid(), &group_tree) {/if leader.is_none() {/g' "$TARGET"
sed -i 's/        wait_gone(child\.pid(), &group_tree, deadline);/        let _ = deadline;/' "$TARGET"
if grep -q "if !gone(child" "$TARGET" || grep -q "wait_gone(child" "$TARGET"; then
  echo "PLANT FAILED: the mutation did not apply to stop.rs"
  cp "$BAK" "$TARGET"
  exit 2
fi
echo "planted: the ladder decides on the group leader alone ($TARGET)"

# The mutation must compile: a plant that does not build proves nothing.
if ! choom -n 1000 -- cargo check --offline --manifest-path "$ROOT/Cargo.toml" -p flowtilla-engine >"$TMP/plant_check.log" 2>&1; then
  echo "PLANT FAILED: the mutation does not compile"
  tail -n 8 "$TMP/plant_check.log"
  cp "$BAK" "$TARGET"
  exit 2
fi

# Run the suite through the sanctioned path; both worker tests must fail.
tools/check.sh --only test >"$TMP/plant_stop_leader.log" 2>&1
run_rc=$?

failures=0
for test in "${TESTS[@]}"; do
  if grep -qE "FAIL .*process_p1_stop ${test}\$" "$ROOT/logs/check/test.log"; then
    echo "PLANT OK: $test failed - the ladder answered while a worker was alive"
  else
    echo "PLANT FAILED: $test did not fail (check.sh rc=$run_rc)"
    failures=$((failures + 1))
  fi
done
if [ "$failures" -gt 0 ]; then
  tail -n 5 "$TMP/plant_stop_leader.log"
fi

# End the orphans the plant leaves: the worker the ladder answered around.
for pidfile in "${WORKER_PIDS[@]}"; do
  [ -f "$pidfile" ] || continue
  worker="$(cat "$pidfile" 2>/dev/null || true)"
  case "$worker" in
    '' | *[!0-9]*) ;;
    *)
      kill -9 "$worker" 2>/dev/null || true
      ;;
  esac
done
pkill -f "tests/process_p1/fork_ignore_term" 2>/dev/null
pkill -f "tests/process_p1/fork_setsid" 2>/dev/null
sleep 1
for pidfile in "${WORKER_PIDS[@]}"; do
  [ -f "$pidfile" ] || continue
  worker="$(cat "$pidfile" 2>/dev/null || true)"
  case "$worker" in
    '' | *[!0-9]*) ;;
    *)
      if [ -d "/proc/$worker" ]; then
        echo "WARNING: worker $worker is still alive"
        failures=$((failures + 1))
      fi
      ;;
  esac
done

# Restore, byte for byte.
cp "$BAK" "$TARGET" || exit 2
md5_after="$(md5sum "$TARGET" | cut -d' ' -f1)"
if [ "$md5_before" = "$md5_after" ]; then
  echo "MD5 OK: stop.rs restored ($md5_after)"
else
  echo "MD5 MISMATCH: $md5_before -> $md5_after"
  failures=$((failures + 1))
fi

if [ "$failures" -eq 0 ]; then
  echo "plant_stop_leader: PASS"
  exit 0
fi
echo "plant_stop_leader: FAIL"
exit 1