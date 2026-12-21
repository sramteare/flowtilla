#!/bin/bash
# Plants for the MF2 R2c completion-parsing assertions in
# crates/flowtilla-families/tests/deepseek41_completion.rs.
#
# Each plant breaks one thing the corpus tests guard with a single sed on one
# line of the source, runs ONLY the deepseek41_completion test binary (a
# filtered run; the Summary line must show 2 tests run), and the named test
# must FAIL:
#
#   A  TOOL_CALLS_END_TOKEN altered              -> parse_tool_calls_matches_the_corpus
#   B  the tool-name suffix guard raised (+30)   -> parse_tool_calls_matches_the_corpus
#   C  the param value-end guard (+1 -> +2)      -> parse_tool_calls_matches_the_corpus
#   D  the string flag flipped in decode         -> parse_tool_calls_matches_the_corpus
#   E  the summary read loses the calls stop     -> parse_message_from_completion_text_matches_the_corpus
#   F  the "Missing special token" message altered -> parse_tool_calls_matches_the_corpus
#   G  the "missing EOS token" message altered   -> parse_message_from_completion_text_matches_the_corpus
#
# The two corpus-count assertions (5 and 6 cases) guard the golden file, which
# is never edited, so no plant can break them; every other new assertion has
# one plant above.
#
# The source file is copied to target/plants/<name>.orig before each plant and
# restored with cp; the md5 of the restored file is compared with the md5 taken
# before the first plant, and the unplanted source is run once more at the end
# as the baseline. A plant whose sed does not apply, whose run selects no
# tests, or whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never a
# silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r2c.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../../../../.." && pwd)
SRC="$ROOT/crates/flowtilla-families/src/deepseek41/completion.rs"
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
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_completion/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$SRC"
  restored=$(md5sum "$SRC" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE 'Summary.*2 tests run' "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '2 tests run' in the Summary of $log"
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

plant tool_calls_end_token_altered parse_tool_calls_matches_the_corpus \
  's@</｜DSML｜ calls>@</｜DSML｜ CallS>@' 'present:</｜DSML｜ CallS>'
plant tool_name_guard_raised parse_tool_calls_matches_the_corpus \
  's@>= start + 3 &&@>= start + 30 \&\&@' 'present:start + 30'
plant param_value_end_guard_raised parse_tool_calls_matches_the_corpus \
  's@let end_ok = value_end + 1 == content.len()@let end_ok = value_end + 2 == content.len()@' \
  'present:let end_ok = value_end + 2 == content.len()'
plant decode_string_flag_flipped parse_tool_calls_matches_the_corpus \
  's@if string == "true"@if string == "false"@' 'present:if string == "false"'
plant summary_stops_narrowed parse_message_from_completion_text_matches_the_corpus \
  's@&\[EOS_TOKEN, TOOL_CALLS_START_TOKEN\]@\&[EOS_TOKEN]@' 'absent:EOS_TOKEN, TOOL_CALLS_START_TOKEN]'
plant missing_stop_message_altered parse_tool_calls_matches_the_corpus \
  's@"Missing special token in tool calls".to_string()@"Missing special tokens in tool calls".to_string()@' \
  'absent:"Missing special token in tool calls".to_string()'
plant invalid_eos_message_altered parse_message_from_completion_text_matches_the_corpus \
  's@"Invalid format: missing EOS token".to_string()@"Invalid format: missing EOS tokens".to_string()@' \
  'absent:"Invalid format: missing EOS token".to_string()'

# Baseline: the unplanted source must pass again.
log="$OUT/baseline_r2c.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_completion/)' --retries 0 > "$log" 2>&1
rc=$?
after=$(md5sum "$SRC" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted source does not pass (rc=$rc)"
  failed=1
elif ! grep -qE 'Summary.*2 tests run: 2 passed' "$log"; then
  echo "BASELINE: FAILED - no '2 tests run: 2 passed' in the Summary of $log"
  failed=1
elif [ "$after" != "$BEFORE" ]; then
  echo "BASELINE: RESTORE FAILED - md5 $after != $BEFORE"
  failed=1
else
  echo "BASELINE: ok (rc=$rc, md5 $after unchanged)"
fi

echo "source md5 after: $after"
exit "$failed"