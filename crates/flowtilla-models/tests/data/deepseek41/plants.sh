#!/bin/bash
# Plants for the MF2 G2b order assertions in gen_deepseek41_parser_corpus.py (check_dialect_order).
#
# The generator records every dialect.literal_tags output as list(result.items()) — an ORDERED list of
# [tag, mark] pairs — because serve/models/deepseek41.py:267-269 returns
# dict(sorted(tags.items(), key=lambda t: -len(t[0]))) and the tokenizer matches in that order, while
# dialect.json is dumped with sort_keys. check_dialect_order() asserts three things about that record;
# each plant below breaks exactly one of them and the run must then FAIL.
#
#   A  the output is a non-empty list of [tag, mark] string pairs   -> plant dict_output
#   B  the tags' lengths are non-increasing (longest tag first)     -> plant alphabetical
#   C  a tied pair comes out in the CONTROLS' order, not alphabetical
#      (Python's sort is stable; the tie case is the only input that tells the two apart)
#                                                                    -> plant tie_alphabetical
#
# Every plant runs the generator in --check mode, which compares in memory and never writes a golden, so
# a plant cannot damage dialect.json or parser_corpus.jsonl. The generator file is copied to
# target/plants/<name>.orig before the plant and restored with cp; the md5 of the restored file is
# compared with the md5 taken before the first plant, and the unplanted generator is run once more at the
# end as the baseline.
#
# Usage (BASALT_REF names the read-only basalt tree; it is taken from the environment only):
#   BASALT_REF=/path/to/basalt bash crates/flowtilla-models/tests/data/deepseek41/plants.sh
set -u

DIR=$(cd "$(dirname "$0")" && pwd)
GEN="$DIR/gen_deepseek41_parser_corpus.py"
ROOT=$(cd "$DIR/../../../../.." && pwd)
OUT="$ROOT/target/plants"
: "${BASALT_REF:?BASALT_REF must name the read-only basalt tree}"
PY="$BASALT_REF/.venv/bin/python"
TARGET='return list(result.items())'

mkdir -p "$OUT"
BEFORE=$(md5sum "$GEN" | cut -d" " -f1)
echo "generator md5 before: $BEFORE"
failed=0

run_gen() {
  "$PY" -I "$GEN" --basalt "$BASALT_REF" --check 2>&1
}

# plant <name> <expected message> <sed replacement for the TARGET line>
plant() {
  name=$1
  expect=$2
  replacement=$3
  cp "$GEN" "$OUT/$name.orig" || return 1
  sed -i "s|$TARGET|$replacement|" "$GEN"
  if ! grep -qF "$replacement" "$GEN"; then
    echo "PLANT $name: SCRIPT ERROR - the sed replacement did not apply"
    cp "$OUT/$name.orig" "$GEN"
    failed=1
    return 1
  fi
  log="$OUT/$name.log"
  run_gen > "$log"
  rc=$?
  cp "$OUT/$name.orig" "$GEN"
  restored=$(md5sum "$GEN" | cut -d" " -f1)
  if [ "$rc" -eq 0 ]; then
    echo "PLANT $name: FAILED TO BITE - the unmodified check passed with the plant in place (rc=0)"
    failed=1
  elif ! grep -qF "$expect" "$log"; then
    echo "PLANT $name: FAILED TO BITE - rc=$rc but no '$expect' in the output"
    failed=1
  elif [ "$restored" != "$BEFORE" ]; then
    echo "PLANT $name: RESTORE FAILED - md5 $restored != $BEFORE"
    failed=1
  else
    echo "PLANT $name: bit (rc=$rc, message found, md5 restored)"
  fi
}

plant dict_output "output is a dict, want a list of [tag, mark] pairs" "return dict(result.items())"
plant alphabetical "are not non-increasing" "return sorted(result.items())"
plant tie_alphabetical "out of the controls' order" \
  "return sorted(result.items(), key=lambda p: (-len(p[0]), p[0]))"

run_gen > "$OUT/baseline.log"
rc=$?
after=$(md5sum "$GEN" | cut -d" " -f1)
if [ "$rc" -ne 0 ]; then
  echo "BASELINE: FAILED - the unplanted generator does not pass --check (rc=$rc)"
  failed=1
elif [ "$after" != "$BEFORE" ]; then
  echo "BASELINE: RESTORE FAILED - md5 $after != $BEFORE"
  failed=1
else
  echo "BASELINE: ok (rc=0, md5 $after unchanged)"
fi

echo "generator md5 after: $after"
exit "$failed"
