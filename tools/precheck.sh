#!/usr/bin/env bash
# flowtilla lane pre-check: run the tests a change needs, not the workspace.
#
# usage: tools/precheck.sh [--base REF] [--plan]
#
# tools/precheck_map.py maps the diff against the merge base of REF (default
# origin/phase1) and HEAD; the script then runs fmt, clippy, the selected
# `cargo nextest run` and the doctests of the selected packages. Each step
# logs to logs/precheck/<name>.log; all four run even after a failure; exit 1
# if any failed. --plan prints the plan and runs nothing. Lanes wrap this in
# logs/test-slot.sh themselves; it never takes a slot and runs no choom or
# systemd of its own.
set -u
usage() {
  echo "usage: tools/precheck.sh [--base REF] [--plan]"
  echo "  --base REF  diff base ref (default origin/phase1); the actual base"
  echo "              is git merge-base REF HEAD, falling back to REF itself"
  echo "  --plan      print the plan (mode/packages, filter) and run nothing"
  echo "Steps fmt, clippy, nextest, doctest each log to logs/precheck/<name>.log;"
  echo "all four run even after a failure; exit 1 if any failed. A nextest run"
  echo "that selected 0 tests fails the step: testing nothing is not a pass."
}

# require TOOL INSTALL_HINT -- fails naming the tool when it is missing
# (check.sh house style). Never a silent skip.
require() {
  local loc
  loc="$(command -v "$1" 2>&1 || true)"
  [ -n "$loc" ] && return 0
  echo "required tool '$1' is missing"
  echo "install it with: $2"
  return 1
}

BASE_REF="origin/phase1"
PLAN_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --base) [ $# -ge 2 ] || { echo "error: --base needs a REF" >&2; exit 2; }
      BASE_REF="$2"; shift 2 ;;
    --base=*) BASE_REF="${1#--base=}"; shift ;;
    --plan) PLAN_ONLY=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
require git "install git (https://git-scm.com)" || exit 2
require python3 "install python3 (https://www.python.org)" || exit 2
require cargo "rustup: https://rustup.rs" || exit 2

# Run from anywhere inside the repo: the diff, the tools and the logs are all
# relative to the repository root.
ROOT="$(git rev-parse --show-toplevel 2>&1)" || { echo "precheck: not inside a git repository: $ROOT"; exit 2; }
cd "$ROOT" || exit 2
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"

# The diff base is the merge base of REF and HEAD, so upstream drift never
# over-selects; with no merge base, REF itself (a one-line note says so).
MB="$(git merge-base "$BASE_REF" HEAD 2>&1)" || MB=""
BASE="${MB:-$BASE_REF}"
[ -n "$MB" ] || echo "precheck: no merge base with $BASE_REF; diffing against $BASE_REF itself"

# The plan from tools/precheck_map.py --base <base>, parsed with python3 (no
# jq). A mapper failure exits 2 naming the base - never an empty plan.
PLAN="$(python3 tools/precheck_map.py --base "$BASE" 2>&1)" || {
  echo "precheck: cannot map the diff against base '$BASE_REF':"
  echo "$PLAN"; exit 2; }
FIELDS="$(printf '%s\n' "$PLAN" | python3 -c 'import json, sys
plan = json.load(sys.stdin)
pkgs = "all" if plan["mode"] == "full" else ",".join(plan["packages"])
print(plan["mode"], pkgs, ",".join(plan["doc_packages"]), plan["filter"] or "", sep="\n")')" || { echo "precheck: cannot read the plan: $PLAN"; exit 2; }
MODE="" PKGS="" DOC_PKGS="" FILTER=""
{ read -r MODE; read -r PKGS; read -r DOC_PKGS; read -r FILTER; } <<<"$FIELDS"
SHORT="$(git rev-parse --short "$BASE" 2>&1)" || SHORT=""
[ -n "$SHORT" ] || SHORT="$BASE"
if [ "$MODE" = "none" ]; then
  echo "precheck: nothing changed against $SHORT"; exit 0
fi
echo "precheck: mode=$MODE base=$SHORT packages=$PKGS"
if [ "$PLAN_ONLY" = 1 ]; then
  echo "precheck: filter=${FILTER:-none}"; exit 0
fi

LOG_DIR="$ROOT/logs/precheck"
mkdir -p "$LOG_DIR"
FAILED=""
fail() { FAILED="${FAILED:+$FAILED, }$1"; }
echo "--- fmt"
if ! cargo fmt --all -- --check >"$LOG_DIR/fmt.log" 2>&1; then
  echo "precheck: step fmt FAILED; see $LOG_DIR/fmt.log"; fail fmt
fi
# clippy lints the whole workspace as today: a change anywhere is linted.
echo "--- clippy"
if ! cargo clippy --workspace --all-targets -- -D warnings >"$LOG_DIR/clippy.log" 2>&1; then
  echo "precheck: step clippy FAILED; see $LOG_DIR/clippy.log"; fail clippy
fi
echo "--- nextest"
if ! require cargo-nextest "cargo install cargo-nextest --locked"; then
  echo "precheck: step nextest FAILED; cargo-nextest is missing"; fail nextest
else
  if [ "$MODE" = "full" ]; then
    cargo nextest run --workspace >"$LOG_DIR/nextest.log" 2>&1
  else
    cargo nextest run -E "$FILTER" >"$LOG_DIR/nextest.log" 2>&1
  fi
  rc=$?
  COUNT="$(python3 tools/precheck_map.py --nextest-count "$LOG_DIR/nextest.log")"
  count_rc=$?
  case "$count_rc" in
    3) echo "precheck: nextest ran 0 tests (mode $MODE): refusing to call that a pass"; rc=1 ;;
    0) echo "precheck: nextest ran $COUNT tests (mode $MODE)" ;;
    *) echo "precheck: nextest count failed (rc $count_rc); see $LOG_DIR/nextest.log"; rc=1 ;;
  esac
  if [ "$rc" -ne 0 ]; then
    echo "precheck: step nextest FAILED; see $LOG_DIR/nextest.log"; fail nextest
  fi
fi
echo "--- doctest"
DO_RAN=1
if [ "$MODE" = "full" ]; then
  cargo test --doc --workspace >"$LOG_DIR/doctest.log" 2>&1; rc=$?
elif [ -n "$DOC_PKGS" ]; then
  DOC_ARGS=(); IFS=',' read -ra DOCS <<<"$DOC_PKGS"
  for p in "${DOCS[@]}"; do DOC_ARGS+=(-p "$p"); done
  cargo test --doc "${DOC_ARGS[@]}" >"$LOG_DIR/doctest.log" 2>&1; rc=$?
else
  echo "precheck: no doctest packages"; DO_RAN=0
fi
if [ "$DO_RAN" = 1 ]; then
  COUNT="$(python3 tools/precheck_map.py --doctest-count "$LOG_DIR/doctest.log")" || COUNT=0
  echo "precheck: doctests ran $COUNT"
  if [ "$rc" -ne 0 ]; then
    echo "precheck: step doctest FAILED; see $LOG_DIR/doctest.log"; fail doctest
  fi
fi
if [ -n "$FAILED" ]; then
  echo "precheck: FAIL ($FAILED)"; exit 1
fi
echo "precheck: PASS (mode $MODE)"