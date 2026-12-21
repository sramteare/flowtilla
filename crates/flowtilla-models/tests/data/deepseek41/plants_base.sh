#!/bin/bash
# Plants for the MF2 R0 base assertions in crates/flowtilla-families/tests/deepseek41_base.rs.
#
# Each plant breaks one thing the base tests guard, runs ONLY the deepseek41_base
# test binary (a filtered run; the Summary line must show 3 tests run), and the
# named test must FAIL:
#
#   A  ASSISTANT_SP_TOKEN altered            -> constants_match_the_goldens
#   B  Mode::parse's "chat" arm removed      -> mode_parse_matches_the_goldens
#   C  one task token altered (query)        -> task_tokens_match_the_golden
#
# The source file is copied to target/plants/<name>.orig before each plant and
# restored with cp; the md5 of the restored file is compared with the md5 taken
# before the first plant, and the unplanted source is run once more at the end as
# the baseline. A plant whose sed does not apply, whose run selects no tests, or
# whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_base.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../../../../.." && pwd)
SRC="$ROOT/crates/flowtilla-families/src/deepseek41/encoding.rs"
OUT="$ROOT/target/plants"
mkdir -p "$OUT"
cd "$ROOT"

BEFORE=$(md5sum "$SRC" | cut -d" " -f1)
echo "source md5 before: $BEFORE"
failed=0

# plant <name> <named test that must FAIL> <sed script> <verify>
#   verify "present:<string>" -> the string must be in the file after the sed
#   verify "absent:<string>"  -> the string must be gone after the sed
plant() {
  name=$1
  test_name=$2
  sed_script=$3
  verify=$4
  cp "$SRC" "$OUT/$name.orig" || return 1
  sed -i "$sed_script" "$SRC"
  case $verify in
    present:*)
      if ! grep -qF "${verify#present:}" "$SRC"; then
        echo "PLANT $name: SCRIPT ERROR - the sed replacement did not apply"
        cp "$OUT/$name.orig" "$SRC"
        failed=1
        return 1
      fi
      ;;
    absent:*)
      if grep -qF "${verify#absent:}" "$SRC"; then
        echo "PLANT $name: SCRIPT ERROR - the sed deletion did not apply"
        cp "$OUT/$name.orig" "$SRC"
        failed=1
        return 1
      fi
      ;;
  esac
  log="$OUT/$name.log"
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_base/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$SRC"
  restored=$(md5sum "$SRC" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE 'Summary.*3 tests run' "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '3 tests run' in the Summary of $log"
    failed=1
  elif ! grep -q "FAIL.*$test_name" "$log"; then
    echo "PLANT $name: FAILED TO BITE - rc=$rc but $test_name did not FAIL"
    failed=1
  elif [ "$restored" != "$BEFORE" ]; then
    echo "PLANT $name: RESTORE FAILED - md5 $restored != $BEFORE"
    failed=1
  else
    echo "PLANT $name: bit ($test_name failed as expected, md5 restored)"
  fi
}

plant assistant_sp_token_altered constants_match_the_goldens \
  's@<｜Assistant｜>@<｜assistant｜>@' 'present:<｜assistant｜>'
plant mode_parse_chat_arm_removed mode_parse_matches_the_goldens \
  '/"chat" => Ok(Mode::Chat),/d' 'absent:"chat" => Ok(Mode::Chat),'
plant task_token_altered task_tokens_match_the_golden \
  's@("query", "<｜query｜>")@("query", "<｜Query｜>")@' 'present:("query", "<｜Query｜>")'

# Baseline: the unplanted source must pass again.
log="$OUT/baseline.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_base/)' --retries 0 > "$log" 2>&1
rc=$?
after=$(md5sum "$SRC" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted source does not pass (rc=$rc)"
  failed=1
elif ! grep -qE 'Summary.*3 tests run: 3 passed' "$log"; then
  echo "BASELINE: FAILED - no '3 tests run: 3 passed' in the Summary of $log"
  failed=1
elif [ "$after" != "$BEFORE" ]; then
  echo "BASELINE: RESTORE FAILED - md5 $after != $BEFORE"
  failed=1
else
  echo "BASELINE: ok (rc=$rc, md5 $after unchanged)"
fi

echo "source md5 after: $after"
exit "$failed"
