#!/bin/bash
# Plants for the MF2 R3 dialect assertions in
# crates/flowtilla-families/tests/deepseek41_dialect.rs.
#
# Each plant breaks one thing the R3 tests guard, runs ONLY the
# deepseek41_dialect test binary (a filtered run; the Summary line must show
# 6 tests run), and the named test must FAIL:
#
#   A  EFFORTS' medium mapped to Some("medium")   -> constants_match_dialect_json
#   B  NAME "deepseek41" -> "deepseek4"           -> class_attributes_match_dialect_json
#   C  effort_level's identity -> always Null     -> effort_level_matches_dialect_json
#   D  template_kwargs' drop_thinking negation    -> template_kwargs_matches_dialect_json
#      dropped
#   E  forced_opening's empty-name guard dropped  -> forced_opening_matches_dialect_json
#   F  literal_tags' sort by chars().count() ->
#      sort by byte len()                         -> literal_tags_matches_dialect_json
#
# The source file is copied to target/plants/<name>.orig before each plant and
# restored with cp; the md5 of the restored file is compared with the md5 taken
# before the first plant, and the unplanted source is run once more at the end as
# the baseline. A plant whose sed does not apply, whose run selects no tests, or
# whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r3.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../../../../.." && pwd)
SRC="$ROOT/crates/flowtilla-families/src/deepseek41/dialect.rs"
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
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_dialect/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$SRC"
  restored=$(md5sum "$SRC" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE 'Summary.*6 tests run' "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '6 tests run' in the Summary of $log"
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

plant efforts_medium_mapped_to_high constants_match_dialect_json \
  's@("medium", None)@("medium", Some("medium"))@' 'present:("medium", Some("medium"))'
plant name_dropped class_attributes_match_dialect_json \
  's@pub const NAME: &str = "deepseek41";@pub const NAME: \&str = "deepseek4";@' 'absent:"deepseek41"'
plant effort_level_identity_broken effort_level_matches_dialect_json \
  's@level\.clone()@EffortInput::Null@' 'present:EffortInput::Null'
plant drop_thinking_sign_kept template_kwargs_matches_dialect_json \
  's@Value::Bool(!py_truthy(&value))@Value::Bool(py_truthy(\&value))@' 'present:Value::Bool(py_truthy(&value))'
plant forced_opening_empty_guard_dropped forced_opening_matches_dialect_json \
  's@Some(n) if !n\.is_empty()@Some(n)@' 'present:Some(n) => format!'
plant literal_tags_sort_by_bytes literal_tags_matches_dialect_json \
  's@\.chars()\.count()@\.len()@' 'present:pair.0.len()'

# Baseline: the unplanted source must pass again.
log="$OUT/baseline_r3.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_dialect/)' --retries 0 > "$log" 2>&1
rc=$?
after=$(md5sum "$SRC" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted source does not pass (rc=$rc)"
  failed=1
elif ! grep -qE 'Summary.*6 tests run: 6 passed' "$log"; then
  echo "BASELINE: FAILED - no '6 tests run: 6 passed' in the Summary of $log"
  failed=1
elif [ "$after" != "$BEFORE" ]; then
  echo "BASELINE: RESTORE FAILED - md5 $after != $BEFORE"
  failed=1
else
  echo "BASELINE: ok (rc=$rc, md5 $after unchanged)"
fi

echo "source md5 after: $after"
exit "$failed"
