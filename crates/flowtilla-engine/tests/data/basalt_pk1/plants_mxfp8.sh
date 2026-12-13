#!/usr/bin/env bash
# Plant for the MXFP8 goldens (piece M2): remove the Qwen4-35B-A3B-MXFP8.basalt record
# from packs.json, run the pack-parity file with the MXFP8 pack, expect the test named
# for FLOWTILLA_QWEN4_PACK to FAIL, restore by cp and check the md5.
# Run through the guard from the worktree root; the pack paths come from the environment.
set -u

FIXTURES=crates/flowtilla-engine/tests/data/basalt_pk1/packs.json
BACKUP=target/plants/packs_mxfp8.orig
LOG=target/plants/mxfp8-plant.out

mkdir -p target/plants
cp "$FIXTURES" "$BACKUP"
BEFORE=$(md5sum "$FIXTURES" | cut -d' ' -f1)

python3 - "$FIXTURES" <<'PYEOF'
import json
import sys

path = sys.argv[1]
with open(path) as fh:
    data = json.load(fh)
del data["packs"]["Qwen4-35B-A3B-MXFP8.basalt"]
with open(path, "w") as fh:
    fh.write(json.dumps({"packs": data["packs"]}, indent=1, sort_keys=True) + "\n")
PYEOF

FLOWTILLA_QWEN4_PACK="$FLOWTILLA_QWEN4_PACK_MXFP8" cargo nextest run --retries 0 -p flowtilla-engine --test basalt_pk1_pack > "$LOG" 2>&1
PLANT_EXIT=$?

cp "$BACKUP" "$FIXTURES"
AFTER=$(md5sum "$FIXTURES" | cut -d' ' -f1)

grep -E 'FAIL|Summary' "$LOG"

if [ "$PLANT_EXIT" -eq 0 ]; then
    echo "plant DID NOT bite: the run passed with the record removed"
    exit 1
fi
if ! grep -Eq 'FAIL .*qwen4_pack_matches_the_python_fixture' "$LOG"; then
    echo "plant bit the wrong test: the MXFP8 parity test is not named as failed"
    exit 1
fi
if [ "$BEFORE" != "$AFTER" ]; then
    echo "md5 mismatch after restore: $BEFORE != $AFTER"
    exit 1
fi
echo "plant bit: qwen4_pack_matches_the_python_fixture failed with the record removed; restored, md5 $AFTER"