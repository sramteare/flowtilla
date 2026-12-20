#!/bin/bash
# Plants for the MF2 R2a render_message assertions in
# crates/flowtilla-families/tests/deepseek41_render_message.rs.
#
# Each plant breaks one thing the R2a tests guard, runs ONLY the
# deepseek41_render_message test binary (a filtered run; the Summary line
# must show 2 tests run), and the named test must FAIL:
#
#   A  the user branch's USER_SP_TOKEN push emptied      -> render_message_matches_the_golden
#   B  the tail's "index >= last_user_idx" -> ">"        -> render_message_matches_the_golden
#   C  the index range error message truncated           -> render_message_matches_the_golden
#   D  the tool-role error message reworded              -> render_message_matches_the_golden
#   E  the assistant thinking content drop               -> render_message_matches_the_golden
#   F  the conversation-start SYSTEM_SP_TOKEN emptied    -> render_message_matches_single_user_grid_slices
#   G  the reasoning effort prompt push emptied          -> render_message_matches_single_user_grid_slices
#
# The source file is copied to target/plants/<name>.orig before each plant and
# restored with cp; the md5 of the restored file is compared with the md5 taken
# before the first plant, and the unplanted source is run once more at the end as
# the baseline. A plant whose sed does not apply, whose run selects no tests, or
# whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r2a.sh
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
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_render_message/)' --retries 0 > "$log" 2>&1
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

plant user_sp_token_emptied render_message_matches_the_golden \
  's@prompt.push_str(USER_SP_TOKEN);@prompt.push_str("");@' 'present:prompt.push_str("");'
plant last_user_bound_loosened render_message_matches_the_golden \
  's@index >= last_user_idx@index > last_user_idx@' 'present:mode_str == "thinking" && (!drop_thinking || index > last_user_idx)'
plant index_error_message_truncated render_message_matches_the_golden \
  's@Message index out of range: {index}@Message index out of range@' 'absent:Message index out of range: {index}'
plant tool_role_error_reworded render_message_matches_the_golden \
  's@deepseek_v41 merges tool messages@deepseek_v41 merge tool messages@' 'present:deepseek_v41 merge tool messages'
plant assistant_thinking_content_dropped render_message_matches_the_golden \
  '/thinking_part = THINKING_TEMPLATE.replace/d' 'absent:THINKING_TEMPLATE.replace'
plant system_sp_prefix_emptied render_message_matches_single_user_grid_slices \
  '0,/prompt.push_str(SYSTEM_SP_TOKEN);/s//prompt.push_str("");/' 'present:prompt.push_str("");'
plant effort_prompt_emptied render_message_matches_single_user_grid_slices \
  's@prompt.push_str(&reasoning_effort_prompt);@prompt.push_str("");@' 'present:prompt.push_str("");'

# Baseline: the unplanted source must pass again.
log="$OUT/baseline.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_render_message/)' --retries 0 > "$log" 2>&1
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