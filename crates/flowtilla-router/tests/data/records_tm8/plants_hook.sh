#!/bin/sh
# TM8 hook plants - lane F, tests/records_tm8_hook.rs.
#
# One plant per assertion of the hook test. Both plants edit the
# attach_or_push_record call in schedule.rs (schedule.rs:305, the line
# `attach_or_push_record(core, model, turn, replica, summary.map(|s| *s));`):
#
#   P1  that call gets `None` instead of what the event carried.
#       The "stores that summary" assertion fails; the "None stays None"
#       assertion still passes.
#   P2  that call fabricates a default summary when the route reported none.
#       The "None stays None" assertion fails; the "stores that summary"
#       assertion still passes.
#
# Each plant: copy the file to target/plants/tm8/schedule.rs.tm8_hook.orig
# first, apply with sed, run the test, restore with cp, and verify the md5
# at the end. Two guards make a silent no-op impossible:
#
#   - sed matched nothing: if sed leaves the file's md5 unchanged, the
#     search text no longer exists -> print
#     "SCRIPT ERROR: P<n> sed matched nothing", restore, exit 2.
#   - the run is judged by the round-5 `judge` function below: the captured
#     output file is the log, the captured rc is the cargo exit code.
#
# Judging (round 5 rule), inside judge:
#   - the build failed (the log contains `could not compile`, a line
#     starting `error[E`, or `error: could not`): "SCRIPT ERROR: <plant>
#     did not compile", restore, exit 2.
#   - no tests ran (no `Summary ... N tests run` line with N > 0, or the
#     log says "no tests to run"): "SCRIPT ERROR: <plant> ran no tests",
#     restore, exit 2.
#   - the tests passed (exit 0): "<plant> NOT CAUGHT", counted.
#   - otherwise the plant is caught only if the log has at least one
#     `    FAIL [ ... ]` line (a named failing test): "<plant> caught by:"
#     followed by those FAIL lines. A nonzero exit with no FAIL line is a
#     SCRIPT ERROR: restore, exit 2.
#
# At the end the file is restored and its md5 checked against its starting
# value; the script exits 1 if any plant was NOT CAUGHT, 0 if all were
# caught.
#
# The repo is public, so this script calls plain `cargo nextest run` and
# names no local path; the operator runs the whole script through the run
# guard. git is never used to undo a plant.
set -u

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$D/../../../../..
TARGET=$ROOT/crates/flowtilla-router/src/schedule.rs
ORIG=$ROOT/target/plants/tm8/schedule.rs.tm8_hook.orig
OUT_DIR=$ROOT/target/plants/tm8

# BRE search text for the line the plants edit; in BRE only . and * are
# metacharacters here and are escaped - ( ) | are literal - and # is the
# s-command delimiter.
SEARCH='attach_or_push_record(core, model, turn, replica, summary\.map(|s| \*s))'

# A snapshot present at the start of a run is older than the working file:
# restoring from it would silently revert newer edits. Refuse, never reuse.
if [ -e "$ORIG" ]; then
    echo "SCRIPT ERROR: stale snapshot $ORIG; compare it with the source and delete it"
    exit 2
fi

mkdir -p "$OUT_DIR"
BEFORE=$(md5sum "$TARGET" | cut -d" " -f1)
cp "$TARGET" "$ORIG"

run_target() {
    cargo nextest run -p flowtilla-router --test records_tm8_hook
}

restore() {
    # `touch` after every `cp`: a copy keeps the snapshot's older mtime and
    # cargo may then skip the rebuild and test the planted build.
    cp "$ORIG" "$TARGET"
    touch "$TARGET"
}

judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then echo "SCRIPT ERROR: $1 did not compile"; restore; exit 2; fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$2" || grep -q 'no tests to run' "$2"; then echo "SCRIPT ERROR: $1 ran no tests"; restore; exit 2; fi
    if [ "$3" -eq 0 ]; then echo "$1 NOT CAUGHT"; NOT_CAUGHT="$NOT_CAUGHT $1"; return; fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then echo "SCRIPT ERROR: $1 failed with no named test"; restore; exit 2; fi
    echo "$1 caught by:"; grep -E '^\s+FAIL \[' "$2" | sort -u
}

NOT_CAUGHT=""

echo "== P1: push None into attach_or_push_record always =="
sed -i "s#$SEARCH#attach_or_push_record(core, model, turn, replica, None)#" "$TARGET"
SED_MD5=$(md5sum "$TARGET" | cut -d" " -f1)
if [ "$SED_MD5" = "$BEFORE" ]; then
    echo "SCRIPT ERROR: P1 sed matched nothing"
    restore
    exit 2
fi
{ run_target; echo $? > "$OUT_DIR/p1.rc"; } 2>&1 | tee "$OUT_DIR/p1.out"
judge P1 "$OUT_DIR/p1.out" "$(cat "$OUT_DIR/p1.rc")"
restore

echo "== P2: fabricate a default summary when the route reported none =="
sed -i "s#$SEARCH#attach_or_push_record(core, model, turn, replica, Some(summary.map(|s| *s).unwrap_or_default()))#" "$TARGET"
SED_MD5=$(md5sum "$TARGET" | cut -d" " -f1)
if [ "$SED_MD5" = "$BEFORE" ]; then
    echo "SCRIPT ERROR: P2 sed matched nothing"
    restore
    exit 2
fi
{ run_target; echo $? > "$OUT_DIR/p2.rc"; } 2>&1 | tee "$OUT_DIR/p2.out"
judge P2 "$OUT_DIR/p2.out" "$(cat "$OUT_DIR/p2.rc")"
restore

AFTER=$(md5sum "$TARGET" | cut -d" " -f1)
if [ "$BEFORE" != "$AFTER" ]; then
    echo "MD5 MISMATCH after restore: $BEFORE != $AFTER"
    exit 1
fi
echo "restored, md5 matches: $AFTER"
[ -n "$NOT_CAUGHT" ] && { echo "NOT CAUGHT:$NOT_CAUGHT"; exit 1; }
# A clean run leaves no snapshot behind: the next run must take it fresh.
rm -f "$ORIG"
exit 0
