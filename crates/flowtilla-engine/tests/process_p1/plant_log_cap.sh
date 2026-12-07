#!/usr/bin/env bash
# Plant for review B3 (engine process supervisor): the running cap renames the
# log while the child holds it open - `rotate_running` copies and then renames
# `name.log` over the copy instead of truncating it, so the child goes on
# writing to `name.log.1` without bound and `name.log` goes missing under the
# death note. The running-cap test must fail. md5 before/after each: the file
# is restored byte for byte.
#
# The plant mutates crates/flowtilla-engine/src/process/logs.rs; the test runs
# through the sanctioned path, `tools/check.sh --only test` (choom + the memory
# cap). Run: `bash plant_log_cap.sh` from anywhere.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
TARGET="$ROOT/crates/flowtilla-engine/src/process/logs.rs"
TEST=the_running_cap_caps_a_log_the_child_holds_open
TMP="$ROOT/logs/tmp/p1"
BAK="$TMP/plant_log_cap.rs.bak"
mkdir -p "$TMP"

if [ ! -f "$TARGET" ]; then
  echo "PLANT FAILED: $TARGET is missing"
  exit 2
fi

md5_before="$(md5sum "$TARGET" | cut -d' ' -f1)"
cp "$TARGET" "$BAK" || exit 2

# The plant: the truncate becomes a rename of the live log over the copy, so
# the child's descriptor follows `name.log.1` and `name.log` disappears.
sed -i 's|^    fs::OpenOptions::new().*set_len(copied)?;$|    let _ = (copied, fs::rename(path, \&copy_path(path, 1)));|' "$TARGET"
if grep -q "set_len(copied)" "$TARGET" || ! grep -q "fs::rename(path, &copy_path(path, 1))" "$TARGET"; then
  echo "PLANT FAILED: the mutation did not apply to logs.rs"
  cp "$BAK" "$TARGET"
  exit 2
fi
echo "planted: the running cap renames the log the child holds ($TARGET)"

# The mutation must compile: a plant that does not build proves nothing.
if ! choom -n 1000 -- cargo check --offline --manifest-path "$ROOT/Cargo.toml" -p flowtilla-engine >"$TMP/plant_check.log" 2>&1; then
  echo "PLANT FAILED: the mutation does not compile"
  tail -n 8 "$TMP/plant_check.log"
  cp "$BAK" "$TARGET"
  exit 2
fi

# Run the suite through the sanctioned path; the running-cap test must fail.
tools/check.sh --only test >"$TMP/plant_log_cap.log" 2>&1
run_rc=$?

plant_ok=0
if grep -qE "FAIL .*process_p1_logs ${TEST}\$" "$ROOT/logs/check/test.log"; then
  echo "PLANT OK: $TEST failed - the cap renamed a log the child holds open"
  plant_ok=1
else
  echo "PLANT FAILED: $TEST did not fail (check.sh rc=$run_rc)"
  tail -n 5 "$TMP/plant_log_cap.log"
fi

# End the orphan the plant leaves: the chatty child, whose test stopped before
# it could stop it (the handle's Drop ends it, but the machine stays clean).
pkill -f "tests/process_p1/chatty" 2>/dev/null
sleep 1
leftover="$(pgrep -f "tests/process_p1/chatty" 2>/dev/null || true)"
if [ -n "$leftover" ]; then
  echo "WARNING: chatty children remain: $leftover"
  plant_ok=0
fi

# Restore, byte for byte.
cp "$BAK" "$TARGET" || exit 2
md5_after="$(md5sum "$TARGET" | cut -d' ' -f1)"
if [ "$md5_before" = "$md5_after" ]; then
  echo "MD5 OK: logs.rs restored ($md5_after)"
else
  echo "MD5 MISMATCH: $md5_before -> $md5_after"
  plant_ok=0
fi

if [ "$plant_ok" = 1 ]; then
  echo "plant_log_cap: PASS"
  exit 0
fi
echo "plant_log_cap: FAIL"
exit 1