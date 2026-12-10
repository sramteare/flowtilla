#!/bin/sh
# TM8 hook plants - lane F, tests/records_tm8_hook.rs.
#
# One plant per assertion of the hook test:
#
#   P1  schedule.rs pushes `summary: None` instead of what the event carried.
#       The "stores that summary" assertion fails; the "None stays None"
#       assertion still passes.
#   P2  schedule.rs fabricates a default summary when the route reported none.
#       The "None stays None" assertion fails; the "stores that summary"
#       assertion still passes.
#
# Each plant: copy the file to target/plants/<name>.orig first, apply with
# sed, run the test, restore with cp, and verify the md5 at the end. The
# repo is public, so this script calls plain `cargo nextest run` and names no
# local path; the operator runs the whole script through the run guard. git
# is never used to undo a plant.
set -u

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$D/../../../../..
TARGET=$ROOT/crates/flowtilla-router/src/schedule.rs
ORIG=$ROOT/target/plants/schedule.rs.tm8_hook.orig

mkdir -p "$ROOT/target/plants"
BEFORE=$(md5sum "$TARGET" | cut -d" " -f1)
cp "$TARGET" "$ORIG"

run_target() {
    cargo nextest run -p flowtilla-router --test records_tm8_hook
}

echo "== P1: push summary: None always =="
sed -i "s/summary: summary\.map(|s| \*s)/summary: None/" "$TARGET"
if run_target; then
    echo "P1: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P1: the tests FAILED as expected"
fi
cp "$ORIG" "$TARGET"

echo "== P2: fabricate a default summary when the route reported none =="
sed -i "s/summary: summary\.map(|s| \*s)/summary: Some(summary.map(|s| *s).unwrap_or_default())/" "$TARGET"
if run_target; then
    echo "P2: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P2: the tests FAILED as expected"
fi
cp "$ORIG" "$TARGET"

AFTER=$(md5sum "$TARGET" | cut -d" " -f1)
if [ "$BEFORE" != "$AFTER" ]; then
    echo "MD5 MISMATCH after restore: $BEFORE != $AFTER"
    exit 1
fi
echo "restored, md5 matches: $AFTER"