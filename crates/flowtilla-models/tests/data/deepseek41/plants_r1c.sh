#!/bin/bash
# Plants for the MF2 R1c image assertions in
# crates/flowtilla-families/tests/deepseek41_images.rs.
#
# Each plant breaks one thing the R1c tests guard, runs ONLY the
# deepseek41_images test binary (a filtered run; the Summary line must show
# 2 tests run), and the named test must FAIL:
#
#   1  placeholder_block_text        (src)  the image block's replacement text
#                                           block no longer carries the image
#                                           placeholder
#   2  content_join_separator        (src)  the rebuilt content joins text
#                                           blocks with "\n" instead of "\n\n"
#   3  content_blocks_move           (src)  the content list never moves to
#                                           content_blocks
#   4  tool_result_recursion         (src)  tool_result blocks are no longer
#                                           traversed recursively
#   5  extract_image_url             (src)  the image_url dict's "url" key is
#                                           not read
#   6  no_source_message             (src)  the no-source ValueError message
#                                           altered
#   7  text_block_placeholder_raise  (src)  the text-block placeholder check
#                                           removed
#   8  sp_token_content_raise        (src)  the content sp-token message altered
#   9  sp_token_reasoning_raise      (src)  the reasoning_content message altered
#  10  count_expected_changed        (test) the expected case count 7 -> 8
#  11  checked_bookkeeping           (test) the per-case counter never increments
#  12  scanner_greedy_close          (src)  the scanner takes the LAST closing
#                                           tag instead of the first
#  13  scanner_open_pattern          (src)  the scanner's opening tag altered
#
# Plants 10 and 11 edit the test file itself: they are the only way to break
# the two assertions that guard the corpus file (which must never be edited),
# by simulating the corpus diverging from the expected count / a case being
# skipped.
#
# Each planted file is copied to target/plants/<name>.orig before the plant and
# restored with cp; the md5 of every restored file is compared with the md5
# taken before the first plant, and the unplanted sources are run once more at
# the end as the baseline. A plant whose sed does not apply, whose run selects
# no tests, or whose test stays green is a SCRIPT ERROR / FAILED TO BITE, never
# a silent pass.
#
# Usage (plain cargo; run the whole script under whatever harness the lane uses):
#   bash crates/flowtilla-models/tests/data/deepseek41/plants_r1c.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$DIR/../../../../.." && pwd)
SRC="$ROOT/crates/flowtilla-families/src/deepseek41/images.rs"
TEST="$ROOT/crates/flowtilla-families/tests/deepseek41_images.rs"
OUT="$ROOT/target/plants"
mkdir -p "$OUT"
cd "$ROOT"

SRC_MD5=$(md5sum "$SRC" | cut -d" " -f1)
TEST_MD5=$(md5sum "$TEST" | cut -d" " -f1)
echo "src md5 before: $SRC_MD5"
echo "test md5 before: $TEST_MD5"
failed=0

# plant <name> <src|test> <named test that must FAIL> <sed script> <verify>
#   verify "present:<string>" -> the string must be in the file after the sed
#   verify "absent:<string>"  -> the string must be gone after the sed
plant() {
  name=$1
  which=$2
  test_name=$3
  sed_script=$4
  verify=$5
  if [ "$which" = src ]; then file=$SRC; before=$SRC_MD5; else file=$TEST; before=$TEST_MD5; fi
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
    absent:*)
      if grep -qF "${verify#absent:}" "$file"; then
        echo "PLANT $name: SCRIPT ERROR - the sed deletion did not apply"
        cp "$OUT/$name.orig" "$file"
        failed=1
        return 1
      fi
      ;;
  esac
  log="$OUT/$name.log"
  cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_images/)' --retries 0 > "$log" 2>&1
  rc=$?
  cp "$OUT/$name.orig" "$file"
  restored=$(md5sum "$file" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified test passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qE 'Summary.*2 tests run' "$log"; then
    echo "PLANT $name: SCRIPT ERROR - no '2 tests run' in the Summary of $log"
    failed=1
  elif ! grep -q "FAIL.*$test_name" "$log"; then
    echo "PLANT $name: FAILED TO BITE - rc=$rc but $test_name did not FAIL"
    failed=1
  elif [ "$restored" != "$before" ]; then
    echo "PLANT $name: RESTORE FAILED - md5 $restored != $before"
    failed=1
  else
    echo "PLANT $name: bit ($test_name failed as expected, md5 restored)"
  fi
}

plant placeholder_block_text src process_image_messages_matches_the_goldens \
  's@Value::String(IMAGE_PLACEHOLDER.to_owned())@Value::String("<image>".to_owned())@' \
  'present:Value::String("<image>".to_owned())'
plant content_join_separator src process_image_messages_matches_the_goldens \
  's@texts.join("\\n\\n")@texts.join("\\n")@' \
  'present:let joined = texts.join("\n");'
plant content_blocks_move src process_image_messages_matches_the_goldens \
  's@if is_list &&@if false \&\&@' 'present:if false &&'
plant tool_result_recursion src process_image_messages_matches_the_goldens \
  's@Some("tool_result")@Some("tool_result_x")@' 'present:Some("tool_result_x")'
plant extract_image_url src process_image_messages_matches_the_goldens \
  's@\.get("url")@\.get("ur_l")@' 'present:.get("ur_l")'
plant no_source_message src process_image_messages_matches_the_goldens \
  's@Image block does not contain a valid source@Image block has no source@' \
  'present:Image block has no source'
plant text_block_placeholder_raise src process_image_messages_matches_the_goldens \
  's@if text.contains(IMAGE_PLACEHOLDER)@if false@' 'present:if false {'
plant sp_token_content_raise src process_image_messages_matches_the_goldens \
  's@Message content contains image special token@Message has the image token@' \
  'present:Message has the image token'
plant sp_token_reasoning_raise src process_image_messages_matches_the_goldens \
  's@reasoning_content contains image special token@reasoning has the image token@' \
  'present:reasoning has the image token'
plant count_expected_changed test process_image_messages_matches_the_goldens \
  's@assert_eq!(n, 7,@assert_eq!(n, 8,@' 'present:assert_eq!(n, 8,'
plant checked_bookkeeping test process_image_messages_matches_the_goldens \
  's@checked += 1;@checked += 0;@' 'present:checked += 0;'
plant scanner_greedy_close src find_image_tags_matches_the_python_pattern \
  's@text\[body\.\.\]\.find(CLOSE)@text[body..].rfind(CLOSE)@' 'present:.rfind(CLOSE)'
plant scanner_open_pattern src find_image_tags_matches_the_python_pattern \
  's@const OPEN: &str = "<image>";@const OPEN: \&str = "<image ";@' \
  'present:const OPEN: &str = "<image ";'

# Baseline: the unplanted sources must pass again.
log="$OUT/r1c-baseline.log"
cargo nextest run -p flowtilla-families -E 'binary(/deepseek41_images/)' --retries 0 > "$log" 2>&1
rc=$?
src_after=$(md5sum "$SRC" | cut -d" " -f1)
test_after=$(md5sum "$TEST" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted sources do not pass (rc=$rc)"
  failed=1
elif ! grep -qE 'Summary.*2 tests run: 2 passed' "$log"; then
  echo "BASELINE: FAILED - no '2 tests run: 2 passed' in the Summary of $log"
  failed=1
elif [ "$src_after" != "$SRC_MD5" ] || [ "$test_after" != "$TEST_MD5" ]; then
  echo "BASELINE: RESTORE FAILED - md5 src $src_after, test $test_after"
  failed=1
else
  echo "BASELINE: ok (rc=$rc, md5s unchanged)"
fi

echo "src md5 after: $src_after"
echo "test md5 after: $test_after"
exit "$failed"