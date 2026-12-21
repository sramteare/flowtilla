#!/bin/bash
# Plants for the MF2 R4 parser assertions in
# crates/flowtilla-families/tests/deepseek41_parser.rs.
#
# Each plant breaks one thing the R4 tests guard, runs ONLY the
# deepseek41_parser test binary (a filtered run; the Summary line must show
# 4 tests run), and the named test must FAIL:
#
#   1  hold_back never holds back             -> parser_corpus
#   2  a JSON parameter is never parsed       -> parser_corpus
#   3  the tool_args stream ignores stream_tools
#                                              -> stream_tools_false_streams_only_the_call
#   4  the tool_start announce ignores stream_tools
#                                              -> stream_tools_false_streams_only_the_call
#   5  finish drops the closing quote of a cut-off string value
#                                              -> unfinished_call_finishes_without_tool_call
#   6  the malformed-invoke recovery loses its INVOKE_START routing
#                                              -> parser_corpus
#   7  the content before the opener strips every whitespace, not just newlines
#                                              -> parser_corpus
#
# The source file is copied to target/plants/<name>.orig before each plant and
# restored with cp; the md5 of the restored file is compared with the md5 taken
# before the first plant, and the unplanted source is run once more at the end as
# the baseline. A plant whose sed does not apply, whose run selects no tests, or
# whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r4.sh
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
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_parser/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$SRC"
  restored=$(md5sum "$SRC" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE 'Summary.*4 tests run' "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '4 tests run' in the Summary of $log"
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

plant hold_back_returns_zero parser_corpus \
  's@let longer = best\.is_none() || prefix\.len() > best\.map_or(0, str::len);@let longer = false;@' \
  'absent:let longer = best.is_none()'
plant value_never_parses_json parser_corpus \
  's@Ok(parsed) => parsed,@Ok(parsed) => Value::String(text.to_string()),@' \
  'absent:Ok(parsed) => parsed,'
plant args_ignore_stream_tools stream_tools_false_streams_only_the_call \
  's@!piece\.is_empty() && self\.stream_tools@!piece.is_empty()@' \
  'absent:&& self.stream_tools'
plant tool_start_ignores_stream_tools stream_tools_false_streams_only_the_call \
  's@if self\.stream_tools {@if true {@' \
  'absent:if self.stream_tools {'
plant finish_drops_value_quote unfinished_call_finishes_without_tool_call \
  's@self\.buf) + "\\"\"@self.buf)@' \
  'absent:json_str_inner(&self.buf) + "\""'
plant malformed_routing_drops_invoke_start parser_corpus \
  's@|| s\.starts_with(INVOKE_START_R4)@|| s.is_empty()@' \
  'absent:s.starts_with(INVOKE_START_R4)'
plant content_rstrips_all_whitespace parser_corpus \
  's@trim_end_matches(.\\n.)@trim_end()@' \
  'absent:trim_end_matches'

# Baseline: the unplanted source must pass again.
log="$OUT/baseline.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_parser/)' --retries 0 > "$log" 2>&1
rc=$?
after=$(md5sum "$SRC" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted source does not pass (rc=$rc)"
  failed=1
elif ! grep -qE 'Summary.*4 tests run: 4 passed' "$log"; then
  echo "BASELINE: FAILED - no '4 tests run: 4 passed' in the Summary of $log"
  failed=1
elif [ "$after" != "$BEFORE" ]; then
  echo "BASELINE: RESTORE FAILED - md5 $after != $BEFORE"
  failed=1
else
  echo "BASELINE: ok (rc=$rc, md5 $after unchanged)"
fi

echo "source md5 after: $after"
exit "$failed"