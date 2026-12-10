#!/usr/bin/env bash
# Plants for the MachineReader::card_stats forward (lane F skeleton fix,
# review finding MEDIUM). One script: copy hardware.rs to logs/, plant, run
# the tests, restore with cp, verify md5 at the end. No git.
set -euo pipefail
cd "$(dirname "$0")/../../../../.."

HW=crates/flowtilla-hw/src/hardware.rs
ORIG=logs/hardware.rs.orig
mkdir -p logs
cp "$HW" "$ORIG"
BASE_MD5=$(md5sum "$ORIG" | cut -d' ' -f1)

run_tests() { # $1: log file; returns the test exit code (guard 75 = retry)
    local log=$1 rc
    while true; do
        ~/dev/ws/flowtilla/logs/run-guarded.sh lanef choom -n 1000 -- \
            systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
            cargo nextest run --retries 0 -p flowtilla-hw \
            --test card_stats_machine_reader >"$log" 2>&1
        rc=$?
        [ "$rc" -ne 75 ] && return "$rc"
        echo "guard says a review window is open; waiting 60 s"
        sleep 60
    done
}

restore() { cp "$ORIG" "$HW"; }

show_fails() { grep -E '^\s*(FAIL|PASS)|test result|^error' "$1" || true; }

echo "== P1: forward to the RAM reader instead of the card reader =="
sed -i 's|        self\.card_reader\.card_stats(indices)|        self.ram_reader.card_stats(indices)|' "$HW"
grep -q 'self\.ram_reader\.card_stats(indices)' "$HW"
if run_tests logs/plant_p1.log; then
    echo "P1 UNEXPECTED: tests passed with the plant"
else
    echo "P1: tests failed as expected. which:"
    show_fails logs/plant_p1.log
fi
restore

echo "== P2: remove the forward =="
python3 - "$HW" <<'EOF'
import sys
path = sys.argv[1]
text = open(path).read()
block = """
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<crate::card_stats::CardStats>, HwError> {
        self.card_reader.card_stats(indices)
    }
"""
assert text.count(block) == 1, "forward block not found exactly once"
open(path, "w").write(text.replace(block, "\n", 1))
EOF
if run_tests logs/plant_p2.log; then
    echo "P2 UNEXPECTED: tests passed with the plant"
else
    echo "P2: tests failed as expected. which:"
    show_fails logs/plant_p2.log
fi
restore

FINAL_MD5=$(md5sum "$HW" | cut -d' ' -f1)
echo "md5 orig   : $BASE_MD5"
echo "md5 final  : $FINAL_MD5"
[ "$BASE_MD5" = "$FINAL_MD5" ] && echo "md5 OK: file restored" || { echo "md5 MISMATCH"; exit 1; }
