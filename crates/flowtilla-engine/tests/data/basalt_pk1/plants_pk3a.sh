#!/usr/bin/env bash
# Plants for PK3a (the DeepSeek-V4.1 dialect), one per new assertion:
# (1) put "deepseek41" back into NOT_PORTED in dialect.rs - expect
#     dialect_deepseek41_is_picked_by_its_arch_alone to FAIL;
# (2) remove the DeepSeek record from packs.json - expect
#     deepseek41_pack_matches_the_python_fixture to FAIL.
# Restore every touched file by cp and check the md5 at the end.
# Run through the guard from the worktree root; the pack paths come from the environment.
set -u

DIALECT=crates/flowtilla-engine/src/basalt/pack/dialect.rs
FIXTURES=crates/flowtilla-engine/tests/data/basalt_pk1/packs.json
BACKUP_DIR=target/plants
LOG=$BACKUP_DIR/pk3a-plant.out

: "${FLOWTILLA_DEEPSEEK41_PACK:?FLOWTILLA_DEEPSEEK41_PACK is not set}"

mkdir -p "$BACKUP_DIR"

# ---------------------------------------------------------------- plant 1: deepseek41 back into NOT_PORTED
cp "$DIALECT" "$BACKUP_DIR/dialect_pk3a.orig"
BEFORE1=$(md5sum "$DIALECT" | cut -d' ' -f1)

python3 - "$DIALECT" <<'PYEOF'
import sys

path = sys.argv[1]
with open(path) as fh:
    src = fh.read()
old = 'const NOT_PORTED: [&str; 7] = [\n    "gemma4",'
new = 'const NOT_PORTED: [&str; 8] = [\n    "deepseek41",\n    "gemma4",'
assert src.count(old) == 1, "NOT_PORTED does not hold the expected shape"
with open(path, "w") as fh:
    fh.write(src.replace(old, new))
PYEOF

cargo nextest run --retries 0 -p flowtilla-engine --test basalt_pk1_pack > "$LOG" 2>&1
PLANT1_EXIT=$?

cp "$BACKUP_DIR/dialect_pk3a.orig" "$DIALECT"
AFTER1=$(md5sum "$DIALECT" | cut -d' ' -f1)

grep -E 'FAIL|Summary' "$LOG"

if [ "$PLANT1_EXIT" -eq 0 ]; then
    echo "plant 1 DID NOT bite: the run passed with deepseek41 back in NOT_PORTED"
    exit 1
fi
if ! grep -Eq 'FAIL .*dialect_deepseek41_is_picked_by_its_arch_alone' "$LOG"; then
    echo "plant 1 bit the wrong test: dialect_deepseek41_is_picked_by_its_arch_alone is not named as failed"
    exit 1
fi
if [ "$BEFORE1" != "$AFTER1" ]; then
    echo "md5 mismatch after the plant 1 restore: $BEFORE1 != $AFTER1"
    exit 1
fi
echo "plant 1 bit: dialect_deepseek41_is_picked_by_its_arch_alone failed with deepseek41 back in NOT_PORTED; restored, md5 $AFTER1"

# ---------------------------------------------------------------- plant 2: the DeepSeek record removed
cp "$FIXTURES" "$BACKUP_DIR/packs_pk3a.orig"
BEFORE2=$(md5sum "$FIXTURES" | cut -d' ' -f1)

python3 - "$FIXTURES" <<'PYEOF'
import json
import sys

path = sys.argv[1]
with open(path) as fh:
    data = json.load(fh)
del data["packs"]["DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt"]
with open(path, "w") as fh:
    fh.write(json.dumps({"packs": data["packs"]}, indent=1, sort_keys=True) + "\n")
PYEOF

cargo nextest run --retries 0 -p flowtilla-engine --test basalt_pk1_pack > "$LOG" 2>&1
PLANT2_EXIT=$?

cp "$BACKUP_DIR/packs_pk3a.orig" "$FIXTURES"
AFTER2=$(md5sum "$FIXTURES" | cut -d' ' -f1)

grep -E 'FAIL|Summary' "$LOG"

if [ "$PLANT2_EXIT" -eq 0 ]; then
    echo "plant 2 DID NOT bite: the run passed with the DeepSeek record removed"
    exit 1
fi
if ! grep -Eq 'FAIL .*deepseek41_pack_matches_the_python_fixture' "$LOG"; then
    echo "plant 2 bit the wrong test: deepseek41_pack_matches_the_python_fixture is not named as failed"
    exit 1
fi
if [ "$BEFORE2" != "$AFTER2" ]; then
    echo "md5 mismatch after the plant 2 restore: $BEFORE2 != $AFTER2"
    exit 1
fi
echo "plant 2 bit: deepseek41_pack_matches_the_python_fixture failed with the DeepSeek record removed; restored, md5 $AFTER2"