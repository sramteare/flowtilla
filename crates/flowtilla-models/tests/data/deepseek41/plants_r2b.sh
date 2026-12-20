#!/bin/bash
# Plants for the MF2 R2b encoder-entry assertions in
# crates/flowtilla-families/tests/deepseek41_encode.rs.
#
# This round's test binary is EXPECTED RED: `render_message` is the temporary
# stand-in of the R2a round (TEMP until R2a), so
# encode_messages_matches_the_corpus fails for every case that reaches it.
# The plants therefore bite the GREEN test only:
#
#   A  the BOS context guard inverted          -> encode_messages_pre_render_outcomes
#   B  BOS_TOKEN pushed as EOS_TOKEN           -> encode_messages_pre_render_outcomes
#
# The corpus-count assertions guard the golden file, which is never edited,
# so no plant can break them (plants_r2c.sh precedent); the parity test is
# red by design until R2a lands, so no plant can bite it either (it fails
# with or without the plant). The encode-052 assertion guards `Mode::parse`
# (R0, above the R2b region), which no plant in this round's file touches.
#
# Each plant: one sed on one line of the source, run ONLY the deepseek41_encode
# test binary (the Summary must show 3 tests run), the named test must FAIL
# (it passes in the baseline). The source file is copied to
# target/plants/<name>.orig before each plant and restored with cp; the md5 of
# the restored file is compared with the md5 taken before the first plant, and
# the unplanted source is run once more at the end as the baseline. A plant
# whose sed does not apply, whose run selects no tests, or whose test stays
# green is a SCRIPT ERROR / FAILED TO BITE, never a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r2b.sh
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

# baseline <label>: the unplanted source must pass the two green tests and
# fail the parity test (the expected red until R2a), with 3 tests run.
baseline() {
  label=$1
  log="$OUT/baseline-$label.log"
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_encode/)' --retries 0 > "$log" 2>&1
  rc=$?
  if ! grep -qE 'Summary.*3 tests run' "$log"; then
    echo "BASELINE $label: SCRIPT ERROR - no '3 tests run' in the Summary of $log"
    failed=1
  elif ! grep -q "PASS.*encode_messages_corpus_count" "$log"; then
    echo "BASELINE $label: FAILED - encode_messages_corpus_count did not pass"
    failed=1
  elif ! grep -q "PASS.*encode_messages_pre_render_outcomes" "$log"; then
    echo "BASELINE $label: FAILED - encode_messages_pre_render_outcomes did not pass"
    failed=1
  elif ! grep -q "FAIL.*encode_messages_matches_the_corpus" "$log"; then
    echo "BASELINE $label: FAILED - the parity test did not fail (expected red until R2a)"
    failed=1
  else
    echo "BASELINE $label: ok (rc=$rc; count+pre_render pass, parity red as expected)"
  fi
}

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
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_encode/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$SRC"
  restored=$(md5sum "$SRC" | cut -d" " -f1)
  if ! grep -qE 'Summary.*3 tests run' "$log"; then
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

baseline start

plant bos_context_guard_inverted encode_messages_pre_render_outcomes \
  's/&& context.is_empty()/\&\& !context.is_empty()/' 'present:&& !context.is_empty()'
plant bos_pushed_as_eos encode_messages_pre_render_outcomes \
  's@prompt.push_str(BOS_TOKEN);@prompt.push_str(EOS_TOKEN);@' 'present:prompt.push_str(EOS_TOKEN);'

# Baseline: the unplanted source must be in the expected state again.
baseline end

after=$(md5sum "$SRC" | cut -d" " -f1)
if [ "$after" != "$BEFORE" ]; then
  echo "FINAL RESTORE FAILED - md5 $after != $BEFORE"
  failed=1
fi
echo "source md5 after: $after"
exit "$failed"
