#!/usr/bin/env bash
# Plant for review R1/R2 (engine process supervisor): the running cap keeps
# the bytes it just copied - `rotate_running` truncates `name.log` to the
# length it copied instead of to zero. Those are exactly the bytes the copy
# took, so `name.log` never shrinks: the cap frees nothing and every rotation
# duplicates the whole file. The running-cap test must fail on its own
# assertion that `name.log` is back under the cap.
#
# The plant mutates crates/flowtilla-engine/src/process/logs.rs; the test runs
# through the sanctioned path, `tools/check.sh --only test` (choom + the memory
# cap). Run: `bash plant_log_truncate.sh` from anywhere.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
TARGET="$ROOT/crates/flowtilla-engine/src/process/logs.rs"
TEST=the_running_cap_caps_a_log_the_child_holds_open
TMP="$ROOT/logs/tmp/p1"
BAK="$TMP/plant_log_truncate.rs.bak"
mkdir -p "$TMP"
MARK="$TMP/plant_log_truncate.mark"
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

# The plant: bind the copied length and truncate to it, which is what the
# review found - the file keeps exactly the bytes just copied.
sed -i 's|^    copy_file(path, &copy_path(path, 1))?;$|    let copied = copy_file(path, \&copy_path(path, 1))?;|' "$TARGET"
sed -i 's|\.set_len(0)?;$|.set_len(copied)?;|' "$TARGET"
if ! grep -q "let copied = copy_file" "$TARGET" || ! grep -q "set_len(copied)" "$TARGET"; then
  echo "PLANT FAILED: the mutation did not apply to logs.rs"
  cp "$BAK" "$TARGET"
  exit 2
fi
echo "planted: the running cap truncates to the length copied ($TARGET)"

# The mutation must compile: a plant that does not build proves nothing.
if ! choom -n 1000 -- cargo check --offline --manifest-path "$ROOT/Cargo.toml" -p flowtilla-engine >"$TMP/plant_check.log" 2>&1; then
  echo "PLANT FAILED: the mutation does not compile"
  tail -n 8 "$TMP/plant_check.log"
  cp "$BAK" "$TARGET"
  exit 2
fi

# Run the suite through the sanctioned path; the running-cap test must fail.
tools/check.sh --only test >"$TMP/plant_log_truncate.log" 2>&1
run_rc=$?

plant_ok=0
if grep -qE "FAIL .*process_p1_logs ${TEST}\$" "$ROOT/logs/check/test.log"; then
  echo "PLANT OK: $TEST failed - name.log never shrank under the cap"
  plant_ok=1
else
  echo "PLANT FAILED: $TEST did not fail (check.sh rc=$run_rc)"
  tail -n 5 "$TMP/plant_log_truncate.log"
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
  echo "MD5 OK: logs.rs restored ($md5_after)"
else
  echo "MD5 MISMATCH: $md5_before -> $md5_after"
  plant_ok=0
fi

if [ "$plant_ok" = 1 ]; then
  echo "plant_log_truncate: PASS"
  exit 0
fi
echo "plant_log_truncate: FAIL"
exit 1