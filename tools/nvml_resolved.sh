#!/usr/bin/env bash
# Tripwire: the workspace clippy/test runs cover the nvml feature only because
# flowtilla-server enables it on flowtilla-hw. Fail if that edge stops
# resolving the feature, so the workspace runs would never silently stop
# covering hw/src/nvml.rs and hw/tests/cuda_map.rs again.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2
cd "$ROOT" || exit 2

out="$(cargo tree --workspace --offline -e features --prefix none 2>&1)"
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "FAIL cargo tree failed"
  exit 2
fi

if printf '%s\n' "$out" | grep -q '^flowtilla-hw feature "nvml"'; then # PLANT:nvml
  echo "PASS nvml feature resolved on flowtilla-hw"
  exit 0
fi

echo "FAIL nvml feature is not resolved on flowtilla-hw: the workspace runs no longer cover hw/src/nvml.rs and hw/tests/cuda_map.rs"
exit 1