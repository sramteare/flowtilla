#!/usr/bin/env bash
# Plants for the MachineReader::card_stats and card_static forwards (lane F
# skeleton fix, review finding MEDIUM; P3/P4 cover card_static, TM1 round 6).
# One script: copy hardware.rs to target/plants/tm1/
# first, plant, run the tests, restore with cp, verify md5 at the end. No
# git. The runs inside are plain cargo - the whole script is meant to be run
# through the run guard from outside, which is why no guard path, home path
# or logs path appears in it.
#
# Plant judging (integrator, 2026-12-11): one judge function decides every run.
# A run that did not compile, ran no tests, or failed without naming a failing
# test is a SCRIPT ERROR (exit 2); a run whose tests passed is NOT CAUGHT and
# makes the script exit 1 at the end; only a run with a named FAIL line counts
# as caught. An anchor that does not match exactly once - or a replacement that
# leaves the file's md5 unchanged - is a SCRIPT ERROR too. The baseline (no
# plant) runs first and must pass with N > 0 tests.
set -euo pipefail
cd "$(dirname "$0")/../../../../.."

HW=crates/flowtilla-hw/src/hardware.rs
ORIG=target/plants/tm1/hardware.rs.orig
mkdir -p target/plants/tm1
cp "$HW" "$ORIG"
BASE_MD5=$(md5sum "$ORIG" | cut -d' ' -f1)
NOT_CAUGHT=""

restore() { cp "$ORIG" "$HW"; }

# judge <plant> <log> <cargo exit code>: the one judging rule.
judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then echo "SCRIPT ERROR: $1 did not compile"; restore; exit 2; fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$2" || grep -q 'no tests to run' "$2"; then echo "SCRIPT ERROR: $1 ran no tests"; restore; exit 2; fi
    if [ "$3" -eq 0 ]; then echo "$1 NOT CAUGHT"; NOT_CAUGHT="$NOT_CAUGHT $1"; return; fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then echo "SCRIPT ERROR: $1 failed with no named test"; restore; exit 2; fi
    echo "$1 caught by:"; grep -E '^\s+FAIL \[' "$2" | sort -u
}

# edit <old> <new>: one exact replacement in hardware.rs. An anchor that is not
# found exactly once, or a replacement that leaves the file's md5 as it was, is
# an anchor failure, never a plant.
edit() {
    local before after
    before=$(md5sum "$HW" | cut -d' ' -f1)
    if ! python3 - "$HW" "$1" "$2" <<'EOF'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
assert text.count(old) == 1, f"{old!r} found {text.count(old)} times"
open(path, "w").write(text.replace(old, new, 1))
EOF
    then
        echo "SCRIPT ERROR: anchor"
        restore
        exit 2
    fi
    after=$(md5sum "$HW" | cut -d' ' -f1)
    if [ "$before" = "$after" ]; then
        echo "SCRIPT ERROR: anchor"
        restore
        exit 2
    fi
}

# plant <name>: run the file's tests, judge them by the rule above, restore.
# --no-fail-fast so the Summary line always reads "N tests run": with the default
# fail-fast a failing plant stops the run early and nextest prints "1/2 tests
# run", which the rule's "N tests run" match cannot see.
plant() {
    local name=$1 log="target/plants/tm1/skelfix_$1.log" rc
    set +e
    cargo nextest run --retries 0 --no-fail-fast -p flowtilla-hw --test card_stats_machine_reader >"$log" 2>&1
    rc=$?
    set -e
    judge "$name" "$log" "$rc"
    restore
}

# The baseline: no plant, the file's tests green with N > 0 tests.
echo "== baseline: no plant =="
set +e
cargo nextest run --retries 0 -p flowtilla-hw --test card_stats_machine_reader >target/plants/tm1/skelfix_baseline.log 2>&1
BASE_RC=$?
set -e
grep -E 'Summary' target/plants/tm1/skelfix_baseline.log || true
if [ "$BASE_RC" -ne 0 ]; then echo "SCRIPT ERROR: the baseline failed (rc $BASE_RC)"; exit 2; fi
if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' target/plants/tm1/skelfix_baseline.log; then
    echo "SCRIPT ERROR: the baseline ran no tests"
    exit 2
fi
if grep -qE '[1-9][0-9]* failed' target/plants/tm1/skelfix_baseline.log; then
    echo "SCRIPT ERROR: the baseline has failures"
    exit 2
fi

echo "== P1: forward to the RAM reader instead of the card reader =="
edit '        self.card_reader.card_stats(indices)' '        self.ram_reader.card_stats(indices)'
plant p1

echo "== P2: remove the forward =="
edit '    fn card_stats(&self, indices: &[u32]) -> Result<Vec<crate::card_stats::CardStats>, HwError> {
        self.card_reader.card_stats(indices)
    }
' $'\n'
plant p2

echo "== P3: card_static forwards to the RAM reader =="
edit '        self.card_reader.card_static(indices)' '        self.ram_reader.card_static(indices)'
plant p3

echo "== P4: remove the card_static forward =="
edit '    fn card_static(&self, indices: &[u32]) -> Result<crate::card_stats::StaticInfo, HwError> {
        self.card_reader.card_static(indices)
    }
' $'\n'
plant p4

FINAL_MD5=$(md5sum "$HW" | cut -d' ' -f1)
echo "md5 orig   : $BASE_MD5"
echo "md5 final  : $FINAL_MD5"
[ "$BASE_MD5" = "$FINAL_MD5" ] && echo "md5 OK: file restored" || { echo "md5 MISMATCH"; exit 1; }
[ -z "$NOT_CAUGHT" ] || { echo "NOT CAUGHT:$NOT_CAUGHT"; exit 1; }
