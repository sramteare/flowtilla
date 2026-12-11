#!/usr/bin/env bash
# Plant for the telemetry overhead harness (plan row TM12): a busy-wait of
# PLANT_MS milliseconds (default 8) per streamed delta in the router's SSE
# writer, built as CANDIDATE against a BASE built from the same tree without
# it. The harness must FAIL the plant: exit 1 with the decode_median row
# failing because the CANDIDATE alone is over the engine's pace bound or
# coalesces frames while the BASE stays within it. The TTFT rows are not
# required: how far the first token moves depends on how the runtime flushes
# the coalesced frames. sse.rs is restored from HEAD (md5 checked) before the
# harness runs, and on any exit before that. Builds and results go to logs/tmp/tm12-plant/
# (git-ignored). Run: `bash tools/bench/plant_per_delta.sh` from anywhere;
# `PLANT_MS=2` shows a plant under the engine's step, which the harness PASSes
# (docs/cutover/telemetry-overhead.md section 3), so the script then says
# PLANT NOT CAUGHT and exits 1.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../.." && pwd)" || exit 2
TARGET="$ROOT/crates/flowtilla-api/src/openai/sse.rs"
PLANT_MS="${PLANT_MS:-8}"
TMP="$ROOT/logs/tmp/tm12-plant"
REL="crates/flowtilla-api/src/openai/sse.rs"
mkdir -p "$TMP" || exit 2

if [ ! -f "$TARGET" ]; then
  echo "PLANT FAILED: $TARGET is missing"
  exit 2
fi
# A run killed between the plant and the restore leaves sse.rs planted. Refuse
# a modified sse.rs (BASE would build from it), and restore from HEAD, never
# from a copy of the working tree.
if [ -n "$(git -C "$ROOT" status --porcelain -- "$REL")" ]; then
  echo "PLANT REFUSED: $REL has uncommitted changes (a planted copy from a killed run?)"
  echo "check it, then run: git -C $ROOT checkout -- $REL"
  exit 2
fi
md5_before="$(md5sum "$TARGET" | cut -d' ' -f1)"

restore() {
  if ! git -C "$ROOT" show "HEAD:$REL" >"$TMP/sse.rs.head"; then
    echo "RESTORE FAILED: git show HEAD:$REL failed; $TARGET may still hold the plant: restore it with git checkout -- $REL"
    trap - EXIT
    exit 2
  fi
  mv "$TMP/sse.rs.head" "$TARGET"
  touch "$TARGET"
  local md5_after
  md5_after="$(md5sum "$TARGET" | cut -d' ' -f1)"
  if [ "$md5_after" != "$md5_before" ]; then
    echo "RESTORE FAILED: $TARGET md5 $md5_after, expected $md5_before"
    trap - EXIT
    exit 2
  fi
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

build() {
  local out="$1" name
  name="$(basename "$out")"
  if ! cargo build --release -p flowtilla-server --bin flowtilla --target-dir "$TMP/target" \
    >"$TMP/build-$name.log" 2>&1; then
    echo "BUILD FAILED: see $TMP/build-$name.log"
    exit 2
  fi
  cp "$TMP/target/release/flowtilla" "$out" || exit 2
}

build "$TMP/flowtilla-base"

sed -i "/^pub fn chunk(/a\\    let planted = std::time::Instant::now(); while planted.elapsed() < std::time::Duration::from_millis($PLANT_MS) { std::hint::spin_loop(); }" "$TARGET"
if [ "$(grep -c 'let planted = std::time::Instant::now();' "$TARGET")" != 1 ]; then
  echo "PLANT FAILED: the busy-wait did not land exactly once in $TARGET"
  exit 2
fi
echo "planted: a ${PLANT_MS} ms busy-wait per delta in $TARGET"
build "$TMP/flowtilla-plant"
restore
trap - EXIT
echo "restored: $TARGET md5 $md5_before"

python3 "$HERE/telemetry_overhead.py" --base "$TMP/flowtilla-base" --candidate "$TMP/flowtilla-plant" \
  --work "$TMP/ab" --out "$TMP/ab.json"
rc=$?
if [ "$rc" -ne 1 ]; then
  echo "PLANT NOT CAUGHT: the harness exited $rc, expected 1"
  exit 1
fi
python3 - "$TMP/ab.json" "$HERE" <<'PY'
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[2])
from telemetry_overhead import PACE_FACTOR, PACE_REASON  # noqa: E402

with open(sys.argv[1], encoding="utf-8") as fh:
    result = json.load(fh)
checks = {check["figure"]: check for check in result["checks"]}
decode = checks["decode_median"]
if decode["ok"]:
    sys.exit("PLANT NOT CAUGHT: the decode_median row passed")
if decode["detail"] != PACE_REASON:
    sys.exit(f"PLANT NOT CAUGHT: decode_median failed on noise, not the pace bound ({decode['detail']})")
bound = PACE_FACTOR * 1000.0 / result["params"]["step_ms"]
base, cand = result["base"], result["candidate"]
base_decode = base.get("decode_median") or 0.0
cand_decode = cand.get("decode_median") or 0.0
if base_decode > bound or int(base.get("coalesced") or 0):
    sys.exit(
        f"PLANT NOT CAUGHT: the BASE side tripped the pace check "
        f"(decode {base_decode:.2f} against {bound:.2f}, coalesced {base.get('coalesced')})"
    )
if not (cand_decode > bound or int(cand.get("coalesced") or 0)):
    sys.exit("PLANT NOT CAUGHT: the candidate stayed within the pace bound")
print(f"PLANT CAUGHT: the candidate alone tripped the pace check (decode {cand_decode:.2f} against {bound:.2f}; base {base_decode:.2f})")
PY
