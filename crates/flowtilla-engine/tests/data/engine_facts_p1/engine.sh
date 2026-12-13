#!/usr/bin/env bash
# ENGINE-FACTS P1: ONE engine binary for every start of ONE `BasaltBackend`, so a
# test can restart the same backend with another stub - `engine_bin` is fixed at
# `new`, and the goldens (G3, G4) are about figures that SURVIVE a restart.
#
# The stub to run is the name in a `mode` file: the one next to this script, or -
# when the launch named one with `--facts-mode PATH` - the file at PATH, which is
# how two tests running at once each keep a mode file of their own. That word (and
# its value) is taken off the argv the stub sees; everything else the launch
# rendered is handed on untouched, so the stub sees exactly what a real engine
# would.
set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="$here/mode"
argv=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--facts-mode" ]; then
    mode="$2"
    shift 2
  else
    argv+=("$1")
    shift
  fi
done
exec "$here/../../basalt_la4/$(cat "$mode")" "${argv[@]}"