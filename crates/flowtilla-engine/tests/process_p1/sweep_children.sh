#!/usr/bin/env bash
# Ends the test children a cancelled plant run orphaned - ONLY that run's.
#
# A plant makes a test fail, and a failing test cancels the rest of the run,
# which orphans the children of the tests that were still going. Two kinds of
# child are left behind:
#
# - a script child, whose command line names `tests/process_p1/`;
# - a worker the script `exec`'d into (`exec sleep 3600`), whose command line
#   is just `sleep 3600` and so cannot be recognised by path at all. Those
#   are the pids the tests recorded in `logs/tmp/process_p1/*/*.pid`,
#   read back here.
#
# This machine is shared: a live router, opencode and other sessions run
# beside the tests, and the kernel recycles pids onto any of them. So NEITHER
# pass kills by pattern or by bare number. The plant exports
# `FLOWTILLA_SWEEP_TOKEN` (a per-run random token) before it starts check.sh;
# the test binaries and every process they spawn inherit it (the engine spawn
# only ADDS env entries). A process is ours only when its `/proc/<pid>/environ`
# holds EXACTLY the entry `FLOWTILLA_SWEEP_TOKEN=<token>` (NUL-separated,
# full-entry match; unreadable environ = skip). A recycled pid of a stranger
# can never carry our token.
#
# Even the token match is re-checked: immediately before every kill the
# environ entry and the start time (field 22 of `/proc/<pid>/stat`, parsed
# after the last `)`) are read a second time and the kill is skipped if either
# changed - the window where a pid could be replaced is closed as far as user
# space can close it.
#
# Without `FLOWTILLA_SWEEP_TOKEN` in the environment the sweeper refuses to
# run (exit 2) and kills nothing. The reporting pass is just as scoped: only
# token-matching leftovers are reported.
#
# `$1` is a mark file the caller touched before the run: only pid files newer
# than it are considered. Run: `FLOWTILLA_SWEEP_TOKEN=<token> bash
# sweep_children.sh <mark>` from anywhere. Answers 0 when nothing of the run
# is left, 1 when something is, 2 when no token was given.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
SCRATCH="$ROOT/logs/tmp/process_p1"
MARK="${1:-$SCRATCH/.sweep-mark}"
TOKEN="${FLOWTILLA_SWEEP_TOKEN:-}"
if [ -z "$TOKEN" ]; then
  echo "SWEEP REFUSED: FLOWTILLA_SWEEP_TOKEN is unset - refusing to kill by pattern or bare pid"
  exit 2
fi
TOKEN_ENTRY="FLOWTILLA_SWEEP_TOKEN=$TOKEN"

# True when `/proc/<pid>/environ` holds EXACTLY the token entry. An
# unreadable or vanished environ is never "ours".
has_token() {
  local -a entries=()
  mapfile -d '' -t entries <"/proc/$1/environ" 2>/dev/null || return 1
  local entry
  for entry in "${entries[@]}"; do
    [ "$entry" = "$TOKEN_ENTRY" ] && return 0
  done
  return 1
}

# The start time (field 22 of `/proc/<pid>/stat`), parsed after the LAST ')'
# (the comm may hold spaces and parentheses). Fails when the process is gone.
start_time() {
  local stat rest
  local -a fields=()
  stat="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  rest="${stat##*)}"
  read -r -a fields <<<"$rest" || return 1
  # fields[0] is field 3 (the state); field 22 is fields[19].
  [ "${#fields[@]}" -ge 20 ] || return 1
  printf '%s' "${fields[19]}"
}

# Kill `pid` only when it is verifiably ours: the token entry present, then
# BOTH the environ entry and the start time re-read immediately before the
# kill, skipping if either changed in between.
kill_if_ours() {
  local pid="$1" st_before st_after
  has_token "$pid" || return 1
  st_before="$(start_time "$pid")" || return 1
  has_token "$pid" || return 1
  st_after="$(start_time "$pid")" || return 1
  [ "$st_before" = "$st_after" ] || return 1
  kill -9 "$pid" 2>/dev/null || true
}

left=0

# The script children: a command line that names this directory and is not
# this sweeper's own - then only ours by token, identity re-checked at the kill.
for d in /proc/[0-9]*; do
  pid="${d#/proc/}"
  # The sweeper itself, and the plant that called it: both name this directory
  # and carry the token, and neither is an orphan.
  [ "$pid" = "$$" ] && continue
  [ "$pid" = "$PPID" ] && continue
  # A process can vanish between the glob and the read.
  [ -r "$d/cmdline" ] || continue
  cl="$(tr '\0' ' ' <"$d/cmdline" 2>/dev/null)" || continue
  case "$cl" in
  *"$HERE/"sweep_children*) ;;
  *"$HERE/"*) kill_if_ours "$pid" ;;
  esac
done

# The workers the scripts exec'ed into, by the pids the tests recorded - and
# only those the token still vouches for.
for pidfile in "$SCRATCH"/*/*.pid; do
  [ -f "$pidfile" ] || continue
  # Only a pid file this run wrote.
  [ "$pidfile" -nt "$MARK" ] || continue
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  case "$pid" in
    '' | *[!0-9]*) continue ;;
  esac
  # A pid the kernel recycled names something else: no token, no kill.
  kill_if_ours "$pid"
done

sleep 1

# Report what is left - only what the token vouches for.
for d in /proc/[0-9]*; do
  pid="${d#/proc/}"
  [ "$pid" = "$$" ] && continue
  [ "$pid" = "$PPID" ] && continue
  [ -r "$d/cmdline" ] || continue
  cl="$(tr '\0' ' ' <"$d/cmdline" 2>/dev/null)" || continue
  case "$cl" in
    *"$HERE/"sweep_children*) ;;
    *"$HERE/"*)
      if has_token "$pid"; then
        echo "WARNING: test child remains: ${d#/proc/} $cl"
        left=1
      fi
      ;;
  esac
done
for pidfile in "$SCRATCH"/*/*.pid; do
  [ -f "$pidfile" ] || continue
  [ "$pidfile" -nt "$MARK" ] || continue
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  case "$pid" in
    '' | *[!0-9]*) continue ;;
  esac
  [ -d "/proc/$pid" ] || continue
  if has_token "$pid"; then
    echo "WARNING: recorded worker $pid is still alive"
    left=1
  fi
done

if [ "$left" = 1 ]; then
  exit 1
fi
exit 0
