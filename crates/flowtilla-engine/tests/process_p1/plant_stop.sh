#!/usr/bin/env bash
# Plant (b) for the process supervisor (plan §6 P1, §7.3): TERM goes to the
# pid and not the process group - the stop ladder signals the child alone,
# so a forked grandchild survives - and the fork test must fail (the
# grandchild is still alive when the test checks it died with the group).
# md5 before/after each: the file is restored byte-for-byte. Run:
# `bash plant_stop.sh` from anywhere.
#
# The plant mutates crates/flowtilla-engine/src/process/stop.rs; the test
# runs through the sanctioned path, `tools/check.sh --only test` (choom +
# the memory cap). The orphan the plant leaves (the grandchild) is ended
# here, by pid, so the shared machine stays clean.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
TARGET="$ROOT/crates/flowtilla-engine/src/process/stop.rs"
TEST=the_forked_grandchild_is_in_the_tree_and_dies_with_the_group
TMP="$ROOT/logs/tmp/p1"
BAK="$TMP/plant_stop.rs.bak"
PIDFILE="$ROOT/logs/tmp/process_p1/tree_fork/grandchild.pid"
mkdir -p "$TMP"

if [ ! -f "$TARGET" ]; then
  echo "PLANT FAILED: $TARGET is missing"
  exit 2
fi

md5_before="$(md5sum "$TARGET" | cut -d' ' -f1)"
cp "$TARGET" "$BAK" || exit 2

# The plant: the ladder signals the child's pid, not its group.
sed -i 's/match kill_process_group(group, signal) {/match rustix::process::kill_process(group, signal) {/' "$TARGET"
if ! grep -q "rustix::process::kill_process(group, signal)" "$TARGET"; then
  echo "PLANT FAILED: the mutation did not apply to stop.rs"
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

# End the orphan the plant leaves: the grandchild (the fork child itself
# died on the pid-only TERM).
if [ -f "$PIDFILE" ]; then
  gc="$(cat "$PIDFILE" 2>/dev/null || true)"
  case "$gc" in
    '' | *[!0-9]*) ;;
    *) kill -9 "$gc" 2>/dev/null || true ;;
  esac
fi
pkill -f "tests/process_p1/fork_sleep.sh" 2>/dev/null
sleep 1
if [ -f "$PIDFILE" ]; then
  gc="$(cat "$PIDFILE" 2>/dev/null || true)"
  case "$gc" in
    '' | *[!0-9]*) ;;
    *)
      if [ -d "/proc/$gc" ]; then
        echo "WARNING: grandchild $gc is still alive"
        plant_ok=0
      fi
      ;;
  esac
fi
leftover="$(pgrep -f "tests/process_p1/fork_sleep.sh" 2>/dev/null || true)"
if [ -n "$leftover" ]; then
  echo "WARNING: fork_sleep.sh processes remain: $leftover"
  plant_ok=0
fi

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