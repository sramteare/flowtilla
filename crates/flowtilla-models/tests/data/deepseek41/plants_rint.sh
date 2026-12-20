#!/bin/bash
# Plants for the MF2 R1int stand-in swap: the R1d region of
# deepseek41_encoding.rs and the TEMP block of deepseek41_completion.rs lost
# their private stand-ins and now delegate to deepseek41_tools. Each plant
# re-introduces one stand-in body with the WRONG spacing into the swapped
# path, runs ONLY the test binary that guards that path (a filtered run; the
# Summary line must show the stated test count), and the named test must
# FAIL:
#
#   1  to_json's object separator ": " -> ":"    -> render_tools_matches_the_golden
#      (deepseek41_render_parts binary; 4 tests run; the swapped render_tools
#       now serializes schemas through deepseek41_tools::to_json)
#   2  decode_dsml's key separator ": " -> ":"   -> parse_tool_calls_matches_the_corpus
#      (deepseek41_completion binary; 2 tests run; the swapped parser now
#       builds arguments through deepseek41_tools::decode_dsml_to_arguments)
#
# The source file is copied to target/plants/<name>.orig before each plant and
# restored with cp; the md5 of the restored file is compared with the md5 taken
# before the first plant, and the unplanted source is run once more at the end
# as the baseline. A plant whose sed does not apply, whose run selects no
# tests, or whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never a
# silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_rint.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../../../../.." && pwd)
SRC="$ROOT/crates/flowtilla-families/src/deepseek41/tools.rs"
OUT="$ROOT/target/plants"
mkdir -p "$OUT"
cd "$ROOT"

BEFORE=$(md5sum "$SRC" | cut -d" " -f1)
echo "source md5 before: $BEFORE"
failed=0

# plant <name> <named test that must FAIL> <sed script> <verify> <binary> <tests run>
#   verify "present:<string>" -> the string must be in the file after the sed
plant() {
  name=$1
  test_name=$2
  sed_script=$3
  verify=$4
  binary=$5
  tests_run=$6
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
  esac
  log="$OUT/$name.log"
  cargo nextest run -p flowtilla-families -E "binary(/$binary/)" --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$SRC"
  restored=$(md5sum "$SRC" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE "Summary.*$tests_run tests run" "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '$tests_run tests run' in the Summary of $log"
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

plant rint_to_json_key_separator render_tools_matches_the_golden \
  's@out.push_str(": ");@out.push_str(":");@' 'present:out.push_str(":");' \
  deepseek41_render_parts 4
plant rint_dsml_key_separator parse_tool_calls_matches_the_corpus \
  's@format!("{}: {value}", @format!("{}:{value}", @' 'present:format!("{}:{value}", to_json' \
  deepseek41_completion 2

# Baseline: the unplanted source must pass both binaries again.
rc_all=0
log="$OUT/baseline_render.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_render_parts/)' --retries 0 > "$log" 2>&1
rc=$?
after=$(md5sum "$SRC" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE render: FAILED - the unplanted source does not pass (rc=$rc)"
  rc_all=1
elif ! grep -qE 'Summary.*4 tests run: 4 passed' "$log"; then
  echo "BASELINE render: FAILED - no '4 tests run: 4 passed' in the Summary of $log"
  rc_all=1
fi
log="$OUT/baseline_completion.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_completion/)' --retries 0 > "$log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "BASELINE completion: FAILED - the unplanted source does not pass (rc=$rc)"
  rc_all=1
elif ! grep -qE 'Summary.*2 tests run: 2 passed' "$log"; then
  echo "BASELINE completion: FAILED - no '2 tests run: 2 passed' in the Summary of $log"
  rc_all=1
fi
if [ "$after" != "$BEFORE" ]; then
  echo "BASELINE: RESTORE FAILED - md5 $after != $BEFORE"
  rc_all=1
fi
if [ "$rc_all" -eq 0 ]; then
  echo "BASELINE: ok (render 4/4, completion 2/2, md5 $after unchanged)"
fi

echo "source md5 after: $after"
exit "$((failed + rc_all))"