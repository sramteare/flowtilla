#!/bin/bash
# Plants for the MF2 R1d corpus assertions in
# crates/flowtilla-families/tests/deepseek41_render_parts.rs.
#
# Each plant breaks one thing an R1d test guards, runs ONLY the
# deepseek41_render_parts test binary (a filtered run; the Summary line must
# show 4 tests run), and the named test must FAIL:
#
#   R1  "high" budget 75 -> 74                -> render_reasoning_effort_matches_the_golden
#   R2  error message [1,100] -> [1,99]       -> render_reasoning_effort_matches_the_golden
#   R3  prefix condition index==0 dropped     -> render_reasoning_effort_matches_the_golden
#   R4  None default "high" -> "chat"         -> render_reasoning_effort_matches_the_golden
#   T1  TOOLS_TEMPLATE "## Tools" altered     -> render_tools_matches_the_golden
#   T2  dsml_token substitution altered       -> render_tools_matches_the_golden
#   T3  schema join "\n" -> ""                -> render_tools_matches_the_golden
#   A1  string="true" flag inverted           -> encode_arguments_to_dsml_matches_the_golden
#   A2  JSON-string tolerance loop removed    -> encode_arguments_to_dsml_matches_the_golden
#   A3  wrap key "arguments" -> "wrapped"     -> encode_arguments_to_dsml_matches_the_golden
#   F1  role "user" -> "User"                 -> find_last_user_index_matches_the_golden
#   F2  reverse scan -> forward scan          -> find_last_user_index_matches_the_golden
#   C1..C4  one per test fn: its dispatch filter no longer matches its fn,
#           so checked == 0 and the count assertions fail
#           (C1 effort, C2 tools, C3 args, C4 last-user).
#
# The planted file is copied to target/plants/<name>.orig before the plant and
# restored with cp; the md5 of the restored file is compared with the md5
# taken before the first plant, and the unplanted sources are run once more at
# the end as the baseline. A plant whose sed does not apply, whose run selects
# no tests, or whose test stays green is a SCRIPT ERROR / FAILED TO BITE,
# never a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r1d.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../../../../.." && pwd)
SRC="$ROOT/crates/flowtilla-families/src/deepseek41/encoding.rs"
TST="$ROOT/crates/flowtilla-families/tests/deepseek41_render_parts.rs"
OUT="$ROOT/target/plants"
mkdir -p "$OUT"
cd "$ROOT"

BEFORE_SRC=$(md5sum "$SRC" | cut -d" " -f1)
BEFORE_TST=$(md5sum "$TST" | cut -d" " -f1)
echo "src md5 before: $BEFORE_SRC"
echo "tst md5 before: $BEFORE_TST"
failed=0

# plant <name> <file> <named test that must FAIL> <sed script> <verify>
#   verify "present:<string>" -> the string must be in the file after the sed
plant() {
  name=$1
  file=$2
  test_name=$3
  sed_script=$4
  verify=$5
  cp "$file" "$OUT/$name.orig" || return 1
  sed -i "$sed_script" "$file"
  case $verify in
    present:*)
      if ! grep -qF "${verify#present:}" "$file"; then
        echo "PLANT $name: SCRIPT ERROR - the sed replacement did not apply"
        cp "$OUT/$name.orig" "$file"
        failed=1
        return 1
      fi
      ;;
  esac
  log="$OUT/$name.log"
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_render_parts/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$file"
  restored=$(md5sum "$file" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE 'Summary.*4 tests run' "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '4 tests run' in the Summary of $log"
    failed=1
  elif ! grep -q "FAIL.*$test_name" "$log"; then
    echo "PLANT $name: FAILED TO BITE - rc=$rc but $test_name did not FAIL"
    failed=1
  elif [ "$restored" != "$( [ "$file" = "$SRC" ] && echo "$BEFORE_SRC" || echo "$BEFORE_TST" )" ]; then
    echo "PLANT $name: RESTORE FAILED - md5 $restored mismatch"
    failed=1
  else
    echo "PLANT $name: bit ($test_name failed as expected, md5 restored)"
  fi
}

plant r1_effort_high_budget  "$SRC" render_reasoning_effort_matches_the_golden \
  's/("high", 75)/("high", 74)/' 'present:("high", 74)'
plant r2_effort_error_msg    "$SRC" render_reasoning_effort_matches_the_golden \
  's/int within \[1,100\]/int within [1,99]/' 'present:int within [1,99]'
plant r3_effort_prefix_cond  "$SRC" render_reasoning_effort_matches_the_golden \
  's/if index == 0 && thinking_mode == "thinking"/if thinking_mode == "thinking"/' 'present:if thinking_mode == "thinking"'
plant r4_effort_default      "$SRC" render_reasoning_effort_matches_the_golden \
  's/DEFAULT_REASONING_EFFORT.to_string()/"chat".to_string()/' 'present:"chat".to_string()'
plant t1_tools_template      "$SRC" render_tools_matches_the_golden \
  's/## Tools/## ToolX/' 'present:## ToolX'
plant t2_tools_dsml          "$SRC" render_tools_matches_the_golden \
  's@replace("{dsml_token}", DSML_TOKEN)@replace("{dsml_token}", "XDSML")@' 'present:"XDSML"'
plant t3_tools_join          "$SRC" render_tools_matches_the_golden \
  's/&schemas.join("\\n")/\&schemas.join("")/' 'present:schemas.join("")'
plant a1_args_str_flag       "$SRC" encode_arguments_to_dsml_matches_the_golden \
  's/let is_str = value.is_string();/let is_str = !value.is_string();/' 'present:let is_str = !value.is_string();'
plant a2_args_tolerance      "$SRC" encode_arguments_to_dsml_matches_the_golden \
  's/for _ in 0\.\.2 {/for _ in 0..0 {/' 'present:for _ in 0..0 {'
plant a3_args_wrap_key       "$SRC" encode_arguments_to_dsml_matches_the_golden \
  's/json!({ "arguments": raw })/json!({ "wrapped": raw })/' 'present:json!({ "wrapped": raw })'
plant f1_last_user_role      "$SRC" find_last_user_index_matches_the_golden \
  's/role == Some("user")/role == Some("User")/' 'present:role == Some("User")'
plant f2_last_user_scan      "$SRC" find_last_user_index_matches_the_golden \
  's/for idx in (0\.\.messages\.len())\.rev() {/for idx in 0..messages.len() {/' 'present:for idx in 0..messages.len() {'
plant c1_effort_dispatch     "$TST" render_reasoning_effort_matches_the_golden \
  's/!= Some(EFFORT_FN)/!= Some("effort_x")/' 'present:!= Some("effort_x")'
plant c2_tools_dispatch      "$TST" render_tools_matches_the_golden \
  's/!= Some(TOOLS_FN)/!= Some("tools_x")/' 'present:!= Some("tools_x")'
plant c3_args_dispatch       "$TST" encode_arguments_to_dsml_matches_the_golden \
  's/!= Some(ARGS_FN)/!= Some("args_x")/' 'present:!= Some("args_x")'
plant c4_last_user_dispatch  "$TST" find_last_user_index_matches_the_golden \
  's/!= Some(LAST_USER_FN)/!= Some("last_user_x")/' 'present:!= Some("last_user_x")'

# Baseline: the unplanted sources must pass again.
log="$OUT/baseline.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_render_parts/)' --retries 0 > "$log" 2>&1
rc=$?
after_src=$(md5sum "$SRC" | cut -d" " -f1)
after_tst=$(md5sum "$TST" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted sources do not pass (rc=$rc)"
  failed=1
elif ! grep -qE 'Summary.*4 tests run: 4 passed' "$log"; then
  echo "BASELINE: FAILED - no '4 tests run: 4 passed' in the Summary of $log"
  failed=1
elif [ "$after_src" != "$BEFORE_SRC" ] || [ "$after_tst" != "$BEFORE_TST" ]; then
  echo "BASELINE: RESTORE FAILED - md5 mismatch (src $after_src, tst $after_tst)"
  failed=1
else
  echo "BASELINE: ok (rc=$rc, src md5 $after_src, tst md5 $after_tst unchanged)"
fi

echo "src md5 after: $after_src"
echo "tst md5 after: $after_tst"
exit "$failed"
