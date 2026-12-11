#!/usr/bin/env bash
# Plant for the telemetry overhead harness (plan row TM12): a busy-wait of
# PLANT_MS milliseconds (default 8) per streamed delta in the router's SSE
# writer, built as CANDIDATE against a BASE built from the same tree without
# it. The harness must FAIL the plant: exit 1 with the decode_median row
# failing. sse.rs is restored byte for byte (md5 checked) before the harness
# runs and again on any exit. Builds and results go to logs/tmp/tm12-plant/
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
BAK="$TMP/sse.rs.bak"
mkdir -p "$TMP" || exit 2

if [ ! -f "$TARGET" ]; then
  echo "PLANT FAILED: $TARGET is missing"
  exit 2
fi
md5_before="$(md5sum "$TARGET" | cut -d' ' -f1)"
cp "$TARGET" "$BAK" || exit 2

restore() {
  cp "$BAK" "$TARGET"
  touch "$TARGET"
  local md5_after
  md5_after="$(md5sum "$TARGET" | cut -d' ' -f1)"
  if [ "$md5_after" != "$md5_before" ]; then
    echo "RESTORE FAILED: $TARGET md5 $md5_after, expected $md5_before"
    exit 2
  fi
}
trap restore EXIT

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
echo "restored: $TARGET md5 $md5_before"

python3 "$HERE/telemetry_overhead.py" --base "$TMP/flowtilla-base" --candidate "$TMP/flowtilla-plant" \
  --work "$TMP/ab" --out "$TMP/ab.json"
rc=$?
if [ "$rc" -ne 1 ]; then
  echo "PLANT NOT CAUGHT: the harness exited $rc, expected 1"
  exit 1
fi
python3 - "$TMP/ab.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    checks = {check["figure"]: check for check in json.load(fh)["checks"]}
decode = checks["decode_median"]
if decode["ok"]:
    sys.exit("PLANT NOT CAUGHT: the decode_median row passed")
print(f"PLANT CAUGHT: decode_median FAIL ({decode['detail']})")
PY
