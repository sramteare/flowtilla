#!/usr/bin/env bash
# Ends the test children a cancelled run orphaned, by recorded pid.
#
# A plant makes a test fail, and a failing test cancels the rest of the run,
# which orphans the children of the tests that were still going. Two kinds of
# child are left behind:
#
# - a script child, whose command line names `tests/process_p1/`;
# - a worker the script `exec`'d into (`exec sleep 3600`), whose command line
#   is just `sleep 3600` and so cannot be recognised by path at all. Those
#   are the pids the tests recorded in `logs/tmp/process_p1/*/*.pid`,
#   read back here and killed by pid.
#
# Nothing is killed by a pattern that could match something else. A recorded
# pid is only killed when the process still runs from this crate's directory
# and its pid file was written by the run being swept, so a pid the kernel
# recycled since is never touched.
#
# `$1` is a mark file the caller touched before the run: only pid files newer
# than it are considered. Run: `bash sweep_children.sh <mark>` from anywhere.
# Answers 0 when nothing is left, 1 when something is.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)" || exit 2
ROOT="$(cd "$HERE/../../../.." && pwd)" || exit 2
SCRATCH="$ROOT/logs/tmp/process_p1"
MARK="${1:-$SCRATCH/.sweep-mark}"

left=0

# The script children: a command line that names this directory and is not
# this sweeper's own.
for d in /proc/[0-9]*; do
  # A process can vanish between the glob and the read.
  [ -r "$d/cmdline" ] || continue
  cl="$(tr '\0' ' ' <"$d/cmdline" 2>/dev/null)" || continue
  case "$cl" in
  *"$HERE/"sweep_children*) ;;
  *"$HERE/"*)
    kill -9 "${d#/proc/}" 2>/dev/null || true
    ;;
  esac
done

# The workers the scripts exec'ed into, by the pids the tests recorded.
for pidfile in "$SCRATCH"/*/*.pid; do
  [ -f "$pidfile" ] || continue
  # Only a pid file this run wrote.
  [ "$pidfile" -nt "$MARK" ] || continue
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  case "$pid" in
    '' | *[!0-9]*) continue ;;
  esac
  # A pid the kernel recycled names something else: only a process still
  # running from this crate's directory is one of ours.
  cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null)" || continue
  case "$cwd" in
    "$ROOT"/crates/flowtilla-engine) kill -9 "$pid" 2>/dev/null || true ;;
  esac
done

sleep 1

# Report what is left.
for d in /proc/[0-9]*; do
  [ -r "$d/cmdline" ] || continue
  cl="$(tr '\0' ' ' <"$d/cmdline" 2>/dev/null)" || continue
  case "$cl" in
    *"$HERE/"sweep_children*) ;;
    *"$HERE/"*)
      echo "WARNING: test child remains: ${d#/proc/} $cl"
      left=1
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
  cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null)" || continue
  case "$cwd" in
    "$ROOT"/crates/flowtilla-engine)
      echo "WARNING: recorded worker $pid is still alive"
      left=1
      ;;
  esac
done

if [ "$left" = 1 ]; then
  exit 1
fi
exit 0