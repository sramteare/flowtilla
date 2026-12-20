#!/usr/bin/env bash
# =============================================================================
# tools/smoke/basalt_smoke.sh - the real-GPU smoke test of flowtilla's built-in
# Basalt adapter against one Basalt pack (a `.basalt` file) on one card. It is
# the Basalt twin of tools/smoke/openai_child_llama.sh, the llama-server one.
# (docs/plan.md §6 LC5: "smoke checklist: load, stream, cancel, unload".)
#
# What it checks, in order, one `PASS <step>` / `FAIL <step>: <why>` line each:
#   start      flowtilla boots on the one-model `--config`, loads the Basalt
#              pack on the Basalt engine the entry's "gpu" books, and
#              says so over HTTP.
#   chat       a non-streaming POST /v1/chat/completions answers with content.
#   stream     the same with "stream": true answers `data:` frames: at least
#              one token frame, then `data: [DONE]` last.
#   cancel     a long stream cut by the client leaves the engine usable: within
#              10 s a new short chat answers 200 again.
#   unload     POST /v1/unload stops the Basalt engine child: the run's scope
#              then holds flowtilla alone (no pattern match, no pid walk).
#   vram_load  the `--gpu` card's used memory rose by more than 1024 MiB on
#              the load.
#   vram_card  no process of the run (a pid in the run's scope, same start
#              time) holds memory on a card other than the `--gpu` one at the
#              loaded snapshot: the engine sits on the reserved card alone.
#              Attribution is trusted only when the snapshot shows a run
#              process with memory on `--gpu`; otherwise the check falls back
#              to the whole-card rule and says so (no run process visible, or
#              nvidia-smi cannot list compute apps). Another card's whole-card
#              rise with no run process on it is a NOTE, not a FAIL (a live
#              resident on another card is not the smoke's engine).
#   vram_back  after the unload no run process holds memory on any card and
#              the `--gpu` card is back within 512 MiB of its reading before
#              the start, read again once a second for up to VRAM_BACK_WAIT
#              (30 s) while the driver frees it. The decision recorded at
#              load is reused: when attribution was trusted, a successful
#              query listing no run process (even an empty list) is the good
#              case and other cards' totals are NOTE lines; only a failed
#              query falls back to the whole-card rule and says so.
#   stop       SIGTERM ends flowtilla with code 0 within 30 s and takes the
#              Basalt engine child with it: the run's scope reads empty.
# Before them the three preflight steps of their own: `prereq` (the tools and
# the three paths), `port` (the free loopback port) and `config` (the writer of
# <work>/config.json). A failed step marks the run bad and the steps after it
# report "not reached"; the run still walks to its cleanup and its summary.
#
# Every process of the run lives in one systemd user scope (a cgroup) of its own
# (`systemd-run --user --scope --unit=basalt-smoke-<time>-<pid>.scope`): whatever
# flowtilla forks, setsid's or re-parents stays in it, the checks read the
# scope's process list, and the cleanup stops the scope by its unit name - no
# pid tracking. So the script runs only where a user systemd makes transient
# scopes, as on the GPU host; anywhere else it refuses with one line, exit 2.
#
# `--self-test` runs the scope checks, the stream check and the config writer's
# on their own, with no GPU, flowtilla or Basalt engine, on scopes of its own
# (see st_main below).
#
# It loads a real Basalt pack onto a real card, so it is NOT run on a
# workstation: the GPU session runs it as a queue job, and the job's card is the
# `--gpu` the script has to be given - the same card goes to both sides of the
# call:
#
#   gpujob.sh 1 basalt-smoke tools/smoke/basalt_smoke.sh \
#     --gpu 1 \
#     --flowtilla target/release/flowtilla \
#     --basalt <basalt engine binary> \
#     --model <a .basalt pack> [--alias NAME] [--work DIR]
#
# The model entry places the Basalt engine on the one reserved card through its
# top-level "gpu" (an int card number), and the Basalt adapter sets the child's
# CUDA view itself from the booked cards (`child_env`,
# crates/flowtilla-engine/src/basalt/argv.rs:267-275), so the config carries no
# env pinning; `--gpu` is required. A CUDA_VISIBLE_DEVICES already in this
# script's environment must be empty or exactly `--gpu`: another card says the
# job reserved a card other than the one being booked. A `--gpu` that is
# missing, is no card number, or names a card nvidia-smi does not list is an
# argument error: exit 2 with the reason, before any step and before the work
# dir is made.
#
# The three paths are required and no default names a machine path; the script
# builds nothing and takes the binaries as they come. It needs python3, curl,
# nvidia-smi, systemd-run and systemctl (a user systemd) on PATH, reads the cards nvidia-smi lists (no card count,
# index or device is assumed - `--gpu` is only checked against that list), and
# talks to flowtilla on one free loopback port picked at run time. Binding port
# 0 gets a port nothing listens on; --avoid-port lets a caller rule out ports it
# wants kept free, e.g. ones a server may bind later. The Basalt engine's own
# port is not picked here: flowtilla's launcher fills it.
# =============================================================================

set -euo pipefail

# --------------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------------

usage() {
  cat <<'EOF'
usage: basalt_smoke.sh --gpu CARD
                       --flowtilla <flowtilla binary>
                       --basalt <basalt engine binary>
                       --model <path to a Basalt pack (.basalt file or folder)>
                       [--alias NAME (default: smoke)]
                       [--work DIR (default: logs/tmp/smoke-<date>)]
                       [--avoid-port N (repeatable, default: none)]

The real-GPU smoke test of flowtilla's built-in Basalt adapter on one Basalt
pack (a `.basalt` file or folder). Run it on the GPU host through the job queue
(it loads a pack onto a card), and give the job's card to the script too - the
same card on both sides:

  gpujob.sh 1 basalt-smoke tools/smoke/basalt_smoke.sh \
    --gpu 1 \
    --flowtilla target/release/flowtilla \
    --basalt <basalt engine binary> --model <a .basalt pack>

CARD is the physical card index as nvidia-smi numbers it, the one gpujob.sh
reserved; it must be a card nvidia-smi lists. The model entry is written with
it as the entry's "gpu", and the Basalt adapter sets the child's
CUDA_VISIBLE_DEVICES itself from the booked cards. A CUDA_VISIBLE_DEVICES
already set in this script's environment must be empty or exactly CARD.

Needs python3, curl, nvidia-smi and a user systemd (systemd-run --user
--scope) - the run lives in a systemd user scope, as on the GPU host; without
one the script refuses with one line, exit 2. Builds nothing. flowtilla
listens on a free loopback port picked at run time: binding port 0 gets a port
nothing listens on, and --avoid-port lets a caller rule out ports it wants kept
free, e.g. ones a server may bind later.

--self-test runs the scope checks, the stream check and the config writer's on
their own, with no GPU, no flowtilla and no Basalt engine, on scopes of its
own: a forked, setsid'd, double-forked grandchild is gone after the cleanup; a
scope whose pid was never recorded is still emptied by its unit name; the
unload check passes a scope holding its main pid alone and fails one holding a
child too; an unreadable process list reads "unknown", never "empty"; the
stream check rejects a lone `data: [DONE]` and frames without content; and the
config writer is checked for the version-2 one-model config shape - exactly the
top-level keys version, server, engine and models - with the pack, the alias,
vision off, the card and the conversation-cache-dir. It takes no other argument
and exits 0 only when every check passes.
EOF
}

FLOWTILLA=""
BASALT=""
MODEL=""
GPU=""
ALIAS="smoke"
WORK=""
AVOID_PORTS=()
SELF_TEST=0
# --self-test-term-in-s9 (self-test only, for s10): run s9 alone and send the
# script TERM right after its chmod 000, to prove the trap restores the mode.
ST_TERM_IN_S9=0
# --self-test-print-wait (self-test only, for s12): print VRAM_BACK_WAIT as the
# script sets it at start-up and exit, to prove the caller's environment cannot
# change how long the real run waits.
ST_PRINT_WAIT=0
# A self-test hook only (st_s4): never taken from the caller's environment.
unset ST_CGROUP_PATH
# A self-test hook only (st_s8): never taken from the caller's environment.
unset ST_FORCE_PROC_READ_FAIL
# A self-test hook only (s17-s22): stands in for /proc in pid-identity checks.
unset ST_PROC_ROOT

while (($# > 0)); do
  case "$1" in
    --flowtilla | --basalt | --model | --gpu | --alias | --work)
      # Each of these takes a value. A flag whose value is missing is refused
      # here: as the last word, `shift 2` would fail under `set -e` instead of
      # reaching the checks below, so the missing value is named first.
      if (($# < 2)); then
        printf -- '%s: expected a value\n\n' "$1" >&2
        usage >&2
        exit 2
      fi
      case "$1" in
        --flowtilla) FLOWTILLA=$2 ;;
        --basalt) BASALT=$2 ;;
        --model) MODEL=$2 ;;
        --gpu) GPU=$2 ;;
        --alias) ALIAS=$2 ;;
        --work) WORK=$2 ;;
      esac
      shift 2
      ;;
    --avoid-port)
      avoid_port=${2-}
      if [[ ! $avoid_port =~ ^[0-9]+$ ]] || ((10#$avoid_port < 1 || 10#$avoid_port > 65535)); then
        printf -- '--avoid-port %s: expected a port number, 1-65535\n\n' "$avoid_port" >&2
        usage >&2
        exit 2
      fi
      AVOID_PORTS+=("$avoid_port")
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    --self-test-term-in-s9)
      ST_TERM_IN_S9=1
      shift
      ;;
    --self-test-print-wait)
      ST_PRINT_WAIT=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      printf 'unknown argument: %s\n\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

# --------------------------------------------------------------------------------
# the scope: every process of the run lives in one systemd user scope
# --------------------------------------------------------------------------------

# This script runs on a shared machine, so it never decides by a pid number
# what is "ours". flowtilla runs inside a systemd user scope of its own
# (`systemd-run --user --scope --unit=<unique name>`): the scope is a cgroup,
# and every process flowtilla starts - forked, setsid'd, re-parented or
# double-forked - stays in it. "What is left" is the scope's process list;
# cleaning up is `systemctl --user stop <scope>`, which ends the whole cgroup by
# its unit name, with no pid at all. The one signal this script sends by pid is
# the stop step's SIGTERM to flowtilla, and only after reading that pid in the
# scope's own process list (membership in our unique cgroup is the identity).

# need_user_systemd: the run needs a user systemd that makes transient scopes,
# as on the GPU host. Anywhere else the script refuses with one line, exit 2.
need_user_systemd() {
  local state out fs
  state=$(systemctl --user is-system-running 2>&1) || true
  case "$state" in
    running | degraded | starting) ;;
    *)
      printf 'this smoke needs a user systemd (systemd-run --user --scope), as on the GPU host; not available here (systemctl --user is-system-running: %s)\n' "${state:-no answer}" >&2
      exit 2
      ;;
  esac
  # The process lists are read from the unified cgroup hierarchy (cgroup v2):
  # on a v1 or hybrid host every read would come back wrong.
  fs=$(stat -fc %T /sys/fs/cgroup 2>&1) || fs="no answer: $fs"
  if [[ $fs != cgroup2fs ]]; then
    printf 'this smoke needs the unified cgroup v2 hierarchy at /sys/fs/cgroup, as on the GPU host; it is %s here\n' "$fs" >&2
    exit 2
  fi
  # systemd-run expands $VAR in its arguments since v254 unless told not to:
  # a `$` in a path would be rewritten. The flag is used where it exists.
  if out=$(systemd-run --user --scope --expand-environment=no -q true 2>&1); then
    SR_NOEXPAND=(--expand-environment=no)
  elif out=$(systemd-run --user --scope -q true 2>&1); then
    SR_NOEXPAND=()
  else
    printf 'this smoke needs a user systemd (systemd-run --user --scope), as on the GPU host; systemd-run --user --scope cannot start a scope here: %s\n' "$out" >&2
    exit 2
  fi
}

# scope_read <unit>: read the scope's process list into SCOPE_PIDS and set
# SCOPE_STATE to one of three answers - never two:
#   procs    the read succeeded and the scope holds the pids in SCOPE_PIDS;
#   empty    the scope provably holds nothing: its unit is not loaded or not
#            active (a stopped `--collect` scope is gone), its cgroup dir does
#            not exist (ENOENT), or its cgroup.procs read back empty;
#   unknown  anything else - systemctl failed, the file exists but cannot be
#            read. "unknown" is never "empty": a check that passes on "nothing
#            left" fails on it.
# ST_CGROUP_PATH is a self-test hook only (st_s4): it stands in for the cgroup
# path so that a read failure can be forced. A real run never sets it.
SR_NOEXPAND=()
SCOPE_PIDS=()
SCOPE_STATE=unknown
# The cgroup dir of each scope, recorded the first time it is read while the
# unit is loaded (unit name -> /sys/fs/cgroup/... dir).
declare -A SCOPE_DIRS=()
scope_read() {
  local unit=$1 cg dir text active rc events
  SCOPE_PIDS=()
  SCOPE_STATE=unknown
  if [[ -n ${ST_CGROUP_PATH-} ]]; then
    dir=$ST_CGROUP_PATH
  elif [[ -n ${SCOPE_DIRS[$unit]-} ]]; then
    # The dir recorded while the unit was loaded: judged by the dir itself even
    # after the unit is stopped and collected - a cgroup a stuck process keeps
    # alive outlives its unit (review M2).
    dir=${SCOPE_DIRS[$unit]}
  else
    if ! cg=$(systemctl --user show -p ControlGroup --value "$unit" 2>>"$SINK"); then
      printf 'scope_read %s: systemctl show failed - unknown\n' "$unit" >>"$SINK"
      return 0
    fi
    if [[ -z $cg ]]; then
      # No cgroup was ever recorded and the unit has none: empty only when
      # systemctl answers that the unit is inactive or failed - rc 3 (not
      # active) or rc 4 (no such unit: a collected scope) - and a failed
      # systemctl (no such output, another rc) is unknown (review M1).
      rc=0
      active=$(systemctl --user is-active "$unit" 2>>"$SINK") || rc=$?
      if ((rc == 3 || rc == 4)) && [[ $active == inactive || $active == failed ]]; then
        SCOPE_STATE=empty
      else
        printf 'scope_read %s: no ControlGroup and is-active answered "%s" (rc %s) - unknown\n' "$unit" "$active" "$rc" >>"$SINK"
      fi
      return 0
    fi
    dir=/sys/fs/cgroup$cg
    SCOPE_DIRS[$unit]=$dir
  fi
  if [[ ! -e $dir ]]; then
    SCOPE_STATE=empty
    return 0
  fi
  # Emptiness is the cgroup's own recursive word, `populated 0` in
  # cgroup.events (cgroup.procs lists only this cgroup, not its children).
  if ! events=$(cat "$dir/cgroup.events" 2>>"$SINK"); then
    if [[ ! -e $dir ]]; then
      SCOPE_STATE=empty
    else
      printf 'scope_read %s: %s/cgroup.events exists but cannot be read - unknown\n' "$unit" "$dir" >>"$SINK"
    fi
    return 0
  fi
  if [[ $events == *"populated 0"* ]]; then
    SCOPE_STATE=empty
    return 0
  fi
  if [[ $events != *"populated 1"* ]]; then
    printf 'scope_read %s: %s/cgroup.events says neither populated 0 nor 1 - unknown\n' "$unit" "$dir" >>"$SINK"
    return 0
  fi
  if ! text=$(cat "$dir/cgroup.procs" 2>>"$SINK"); then
    printf 'scope_read %s: %s/cgroup.procs cannot be read while populated - unknown\n' "$unit" "$dir" >>"$SINK"
    return 0
  fi
  # Populated: the list may still be empty here when the processes sit in a
  # child cgroup - then the state is procs with no pid of its own, never empty.
  read -ra SCOPE_PIDS <<<"$(printf '%s' "$text" | tr '\n' ' ')"
  SCOPE_STATE=procs
  return 0
}

# in_scope <unit> <pid>: 0 when the scope's list holds the pid, 1 when the read
# proves it does not (the list lacks it, or the scope is empty), 2 when the
# read is unknown.
in_scope() {
  local unit=$1 pid=$2 p
  scope_read "$unit"
  case "$SCOPE_STATE" in
    unknown) return 2 ;;
    empty) return 1 ;;
  esac
  for p in "${SCOPE_PIDS[@]}"; do
    [[ $p == "$pid" ]] && return 0
  done
  return 1
}

# only_main_left <unit> <pid>: the unload check - 0 when the scope's whole
# cgroup tree (its own cgroup.procs and every child cgroup's) holds exactly the
# one pid (flowtilla, its engine child gone), 1 when it holds any other pid too
# or not that pid, 2 when a read is unknown or the scope empty (flowtilla
# itself gone is no passed unload either).
only_main_left() {
  local unit=$1 pid=$2 file text
  local -a all=() words=()
  scope_read "$unit"
  [[ $SCOPE_STATE == procs ]] || return 2
  # Every cgroup of the scope's tree, not only its own cgroup.procs: a
  # process moved into a child cgroup (the user's tree is delegated) is
  # still the run's. Any read that fails is unknown, never "alone".
  local dir=${ST_CGROUP_PATH:-${SCOPE_DIRS[$unit]-}}
  [[ -n $dir ]] || return 2
  # The walk is judged before any file of it is read: a find that fails or
  # complains (a child cgroup unreadable, or gone mid-walk) skipped part of
  # the tree, so the answer is unknown; a walk that found no cgroup.procs at
  # all is unknown too - never "alone", never "not alone".
  local list="$WORK/only_main_left.list" errs="$WORK/only_main_left.err" found=0
  if ! find "$dir" -name cgroup.procs -print0 >"$list" 2>"$errs" || [[ -s $errs ]]; then
    printf 'only_main_left %s: the walk of %s failed - unknown: %s\n' "$unit" "$dir" "$(tr '\n' ' ' <"$errs")" >>"$SINK"
    return 2
  fi
  while IFS= read -r -d '' file; do
    found=$((found + 1))
    if ! text=$(cat "$file" 2>>"$SINK"); then
      printf 'only_main_left %s: %s cannot be read - unknown\n' "$unit" "$file" >>"$SINK"
      return 2
    fi
    read -ra words <<<"$(printf '%s' "$text" | tr '\n' ' ')"
    all+=(${words[@]+"${words[@]}"})
  done <"$list"
  if ((found == 0)); then
    printf 'only_main_left %s: no cgroup.procs under %s - unknown\n' "$unit" "$dir" >>"$SINK"
    return 2
  fi
  SCOPE_PIDS=(${all[@]+"${all[@]}"})
  ((${#all[@]} == 1)) && [[ ${all[0]} == "$pid" ]] && return 0
  return 1
}

# scope_stop <unit>: end every process of the scope by the unit's NAME
# (`systemctl --user stop`: TERM, then KILL after the unit's stop timeout), then
# wait up to 30 s for the scope to read empty. 0 when it did; 1 otherwise, with
# SCOPE_STATE/SCOPE_PIDS saying what was left.
scope_stop() {
  local unit=$1 n
  systemctl --user stop "$unit" >>"$SINK" 2>&1 || true
  for ((n = 0; n < 60; n++)); do
    scope_read "$unit"
    [[ $SCOPE_STATE == empty ]] && return 0
    sleep 0.5
  done
  return 1
}

# The run's scope, set when flowtilla is started in it (and by the self-test).
SCOPE=""

# scope_empty <unit>: the "nothing left" check - true only when the read proves
# the scope empty; "unknown" is never empty.
scope_empty() {
  scope_read "$1"
  [[ $SCOPE_STATE == empty ]]
}

# cleanup_scope: stop the run's scope by its unit NAME whenever one was started
# - whether or not flowtilla's pid was ever learned - and answer whether it
# ends empty. The EXIT/INT/TERM trap of the real run and the self-test's s1/s2
# both call it.
cleanup_scope() {
  [[ -n $SCOPE ]] || return 0
  scope_stop "$SCOPE"
}

# stream_body_ok <file>: the body of a streaming chat completion is accepted
# only with at least one token frame - a `data:` frame whose JSON carries a
# non-empty choices[0].delta.content (a role-only delta or an error frame is no
# token) - AND the last `data:` frame being `data: [DONE]`. A
# lone `data: [DONE]` (an answer that ends at once) is not a stream.
stream_body_ok() {
  python3 - "$1" <<'PY'
import sys

with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
    lines = [line.strip() for line in handle if line.strip()]
import json

frames = [line for line in lines if line.startswith("data:")]


def content_of(frame):
    """The frame's choices[0].delta.content, or "" for anything else: a
    role-only delta, an error object or a frame that is not JSON is no token."""
    try:
        choice = json.loads(frame[5:].strip())["choices"][0]
        return choice["delta"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return ""


tokens = [line for line in frames
          if line != "data: [DONE]" and content_of(line)]
raise SystemExit(0 if tokens and frames[-1:] == ["data: [DONE]"] else 1)
PY
}

# Used MiB per card, one `<index> <mib>` line per card nvidia-smi lists -
# whatever cards this host has. The raw csv stays beside the rows for the eye.
vram_snapshot() {
  local raw=$1 rows=$2
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    >"$raw" 2>>"$SINK" || return 1
  tr ',' ' ' <"$raw" | tr -s ' ' >"$rows" 2>>"$SINK" || return 1
}

# Per-process VRAM, one `<pid> <card> <mib>` line per compute app, with the
# gpu_bus_id of each app mapped to a card index through the bus-id list.
# Fails when either nvidia-smi query fails, the bus-id list is empty, or an
# app line is malformed or names a bus id no card lists; an empty compute-apps
# answer snapshots to an empty file - a successful snapshot, not a failure
# (its meaning depends on the decision recorded at load: see vram_back).
vram_apps_snapshot() {
  local out=$1
  local bus="${out}.bus" raw="${out}.raw"
  nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader \
    >"$bus" 2>>"$SINK" || return 1
  nvidia-smi --query-compute-apps=pid,used_memory,gpu_bus_id \
    --format=csv,noheader,nounits >"$raw" 2>>"$SINK" || return 1
  python3 - "$bus" "$raw" "$out" <<'PY'
import sys


def norm(bus):
    return ":".join((part.lstrip("0") or "0") for part in bus.strip().lower().split(":"))


try:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
        cards = {}
        for line in handle:
            fields = [f.strip() for f in line.split(",") if f.strip()]
            if len(fields) >= 2:
                cards[norm(fields[1])] = fields[0]
    if not cards:
        raise SystemExit(1)
    apps = []
    with open(sys.argv[2], encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            fields = [f.strip() for f in line.split(",")]
            if len(fields) != 3 or norm(fields[2]) not in cards:
                raise SystemExit(1)
            apps.append((int(fields[0]), cards[norm(fields[2])], int(float(fields[1]))))
except (OSError, ValueError):
    raise SystemExit(1)
with open(sys.argv[3], "w", encoding="utf-8") as handle:
    for pid, card, mib in sorted(apps):
        handle.write("%d %s %d\n" % (pid, card, mib))
PY
}

# pid_starttime <pid>: field 22 of /proc/<pid>/stat (start time), the pid's
# identity - a recycled number carries a different one. Fails when the entry
# is gone or unreadable. ST_PROC_ROOT (self-test only) stands in for /proc.
pid_starttime() {
  python3 - "$1" <<'PY'
import os
import sys

try:
    with open(os.path.join(os.environ.get("ST_PROC_ROOT", "/proc"),
                           sys.argv[1], "stat"),
              encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    print(text.rsplit(")", 1)[1].split()[19])
except (OSError, IndexError, ValueError):
    raise SystemExit(1)
PY
}

# record_run_pids <file>: union the pids of the last scope_read (SCOPE_PIDS)
# into the run-pid file as "<pid> <starttime>", skipping pids already filed
# and pids whose start time cannot be read. The caller re-reads the scope
# first; a non-procs read leaves the file untouched.
record_run_pids() {
  local file=$1 pid start
  ((${#SCOPE_PIDS[@]} > 0)) || return 1
  : >>"$file" || return 1
  for pid in "${SCOPE_PIDS[@]}"; do
    if grep -q "^${pid}[[:space:]]" "$file" 2>>"$SINK"; then
      continue
    fi
    start=$(pid_starttime "$pid") || continue
    printf '%s %s\n' "$pid" "$start" >>"$file" || return 1
  done
  return 0
}

# vram_attribution_trusted <pids> <apps> <gpu>: 0 when the loaded snapshot
# SEEN the run - at least one run pid (same start time in /proc) appears in
# the compute-apps list with > 0 MiB on the --gpu card. Any other answer
# (no run pid listed, 0 MiB, foreign only, recycled/gone pid, bad files) is
# not trusted.
vram_attribution_trusted() {
  python3 - "$1" "$2" "$3" <<'PY'
import os
import sys


def proc_starttime(pid):
    try:
        with open(os.path.join(os.environ.get("ST_PROC_ROOT", "/proc"),
                               str(pid), "stat"),
                  encoding="utf-8", errors="replace") as handle:
            return handle.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


try:
    pids = {}
    with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                pids[int(fields[0])] = fields[1]
    apps = []
    with open(sys.argv[2], encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) != 3:
                raise ValueError("bad apps line")
            apps.append((int(fields[0]), fields[1], int(float(fields[2]))))
except (OSError, ValueError):
    raise SystemExit(1)
for pid, card, mib in apps:
    if card == sys.argv[3] and mib > 0 and pid in pids \
            and proc_starttime(pid) == pids[pid]:
        raise SystemExit(0)
raise SystemExit(1)
PY
}

# vram_back <before> <loaded> <after> <cards> [<pids> <apps> <gpu> <decision>]:
# decision is the outcome recorded at load: trusted, no-visible or cannot-list.
# trusted: FAIL only when a run process (same start time in /proc) still holds
# memory on any card, or the --gpu card is not within 512 MiB of its before
# reading; other cards' totals are NOTE lines. A successful post-unload query
# with no run pid in it (even an empty list) is the good case, not a fallback.
# no-visible / cannot-list: the whole-card rule - every raised card and the
# --gpu card (even if not raised) within 512 MiB - named by that fallback.
# Without a decision, or with an unparsable apps file, it is cannot-list.
vram_back() {
  python3 - "$@" <<'PY'
import os
import sys


def read(path):
    used = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                used[fields[0]] = int(float(fields[1]))
    return used


def read_pids(path):
    pids = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                pids[int(fields[0])] = fields[1]
    return pids


def read_apps(path):
    apps = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) != 3:
                raise ValueError("bad apps line")
            apps.append((int(fields[0]), fields[1], int(float(fields[2]))))
    return apps


def proc_starttime(pid):
    try:
        with open(os.path.join(os.environ.get("ST_PROC_ROOT", "/proc"),
                               str(pid), "stat"),
                  encoding="utf-8", errors="replace") as handle:
            return handle.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


def is_run(pid):
    return pid in pids and proc_starttime(pid) == pids[pid]


before, loaded, after = read(sys.argv[1]), read(sys.argv[2]), read(sys.argv[3])
cards = [c for c in sys.argv[4].split(",") if c]
pids, apps, gpu, decision = {}, [], "", "cannot-list"
if len(sys.argv) >= 7:
    try:
        pids, apps, gpu = read_pids(sys.argv[5]), read_apps(sys.argv[6]), sys.argv[7]
    except (OSError, ValueError):
        pids, apps, gpu, decision = {}, [], "", "cannot-list"
    else:
        decision = sys.argv[8] if len(sys.argv) >= 9 else "cannot-list"
        if decision not in ("trusted", "no-visible", "cannot-list"):
            decision = "cannot-list"
if decision == "trusted":
    held = [(pid, card, mib) for pid, card, mib in apps if is_run(pid) and mib > 0]
    if held:
        print("; ".join("run pid %d still holds %d MiB on card %s after the unload"
                        % held_entry for held_entry in
                        [(pid, mib, card) for pid, card, mib in held]))
        raise SystemExit(1)
    if gpu not in before or gpu not in after or abs(after[gpu] - before[gpu]) > 512:
        print("card %s before %s, loaded %s, after %s MiB (not within 512 MiB of before)"
              % (gpu, before.get(gpu, "gone"), loaded.get(gpu, "gone"),
                 after.get(gpu, "gone")))
        raise SystemExit(1)
    print("card %s back: card %s %d -> %d MiB" % (gpu, gpu, before[gpu], after[gpu]))
    for c in cards:
        if c != gpu and c in before and c in after and abs(after[c] - before[c]) > 512:
            print("NOTE card %s total %d -> %d MiB (no run process on it)"
                  % (c, before[c], after[c]))
    raise SystemExit(0)
if decision == "no-visible":
    prefix = "fallback (no run process visible in the compute-apps list): "
else:
    prefix = "fallback (nvidia-smi cannot list compute apps): "
checked = ([gpu] if gpu else []) + [c for c in cards if c != gpu]
bad = [c for c in checked
       if c not in before or c not in after or abs(after[c] - before[c]) > 512]
if bad:
    print(prefix + "; ".join("card %s before %s, loaded %s, after %s MiB (not within 512 MiB of before)"
                             % (c, before.get(c, "(no before reading)"),
                                loaded.get(c, "gone"), after.get(c, "gone"))
                             for c in bad))
    raise SystemExit(1)
print(prefix + "cards " + ",".join(checked) + " back: " +
      "; ".join("card %s %s -> %s MiB" % (c, before.get(c, "(no before reading)"),
                                      after.get(c, "gone")) for c in checked))
PY
}

# How long vram_back waits for the driver to hand a card's memory back: the
# run's scope empties when the Basalt engine exits, and the driver frees its VRAM a
# moment later (GPU row 26: 57361 MiB still used in the after-snapshot taken as
# the scope emptied, the card free 16 s on). Set unconditionally: the caller's
# environment never changes it (a stray VRAM_BACK_WAIT=0 would bring row 26's
# false FAIL back); the self-test (s11) overrides it by a prefix assignment on
# its own call of vram_back_wait, never through the environment of a real run.
VRAM_BACK_WAIT=30

# vram_back_wait <before> <loaded> <after.raw> <after.rows> <cards>
#                [<run-pids> <after.apps> <gpu> <decision>]: re-read the after
# snapshot until it is back (vram_back) or VRAM_BACK_WAIT seconds pass, one
# reading a second. With run pids it also re-reads the per-process snapshot
# each poll and passes the decision recorded at load; a successful snapshot
# with no run pid in it is the good case. Only a failed snapshot falls back
# to the whole-card rule (cannot-list). Prints vram_back's line of the last
# reading; fails only at the deadline.
vram_back_wait() {
  local before=$1 loaded=$2 raw=$3 after=$4 cards=$5 pids=${6-} apps_out=${7-} gpu=${8-} decision=${9-} deadline=$((SECONDS + VRAM_BACK_WAIT)) back=""
  [[ -n $apps_out ]] || apps_out="$after.apps"
  case $decision in
    trusted | no-visible) ;;
    *) decision=cannot-list ;;
  esac
  while :; do
    if vram_snapshot "$raw" "$after"; then
      if [[ -n $pids ]] && vram_apps_snapshot "$apps_out"; then
        if back=$(vram_back "$before" "$loaded" "$after" "$cards" "$pids" "$apps_out" "$gpu" "$decision"); then
          printf '%s\n' "$back"
          return 0
        fi
      elif back=$(vram_back "$before" "$loaded" "$after" "$cards"); then
        printf '%s\n' "$back"
        return 0
      fi
    fi
    if ((SECONDS >= deadline)); then
      printf '%s\n' "${back:-nvidia-smi did not answer}"
      return 1
    fi
    sleep 1
  done
}

# The cards whose used memory rose by more than 1024 MiB between two snapshots:
# printed as a comma list on success, the readings as the reason on failure.
vram_raised() {
  python3 - "$1" "$2" <<'PY'
import sys


def read(path):
    used = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                used[fields[0]] = int(float(fields[1]))
    return used


before, loaded = read(sys.argv[1]), read(sys.argv[2])
raised = [c for c in before if c in loaded and loaded[c] - before[c] > 1024]
if raised:
    print(",".join(raised))
    raise SystemExit(0)
print("no card rose by more than 1024 MiB: " +
      "; ".join("card %s %d -> %s MiB" % (c, before[c], loaded.get(c, "gone"))
                for c in sorted(before)))
raise SystemExit(1)
PY
}

# raised_has_card <raised comma list> <card>: 0 when the list holds the card.
raised_has_card() {
  case ",$1," in
    *",$2,"*) return 0 ;;
    *) return 1 ;;
  esac
}

# vram_one_card <before> <loaded> <gpu> [<pids> <apps>]: attribution is
# trusted only when the loaded snapshot SEEN the run - a run pid (same start
# time in /proc) with > 0 MiB on --gpu. Then FAIL only when a run process
# holds memory on a card other than --gpu (any amount over 0 MiB), naming
# the pid and card; a whole-card rise on another card with no run process on
# it is a NOTE line. A successful snapshot with no such run pid falls back
# named "fallback (no run process visible in the compute-apps list)"; no
# args or an unparsable snapshot falls back named cannot list compute apps.
# Either fallback is the whole-card rule: --gpu must rise, no other card may.
vram_one_card() {
  python3 - "$@" <<'PY'
import os
import sys


def read(path):
    used = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                used[fields[0]] = int(float(fields[1]))
    return used


def read_pids(path):
    pids = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                pids[int(fields[0])] = fields[1]
    return pids


def read_apps(path):
    apps = []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) != 3:
                raise ValueError("bad apps line")
            apps.append((int(fields[0]), fields[1], int(float(fields[2]))))
    return apps


def proc_starttime(pid):
    try:
        with open(os.path.join(os.environ.get("ST_PROC_ROOT", "/proc"),
                               str(pid), "stat"),
                  encoding="utf-8", errors="replace") as handle:
            return handle.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError, ValueError):
        return None


def is_run(pid):
    return pid in pids and proc_starttime(pid) == pids[pid]


before, loaded = read(sys.argv[1]), read(sys.argv[2])
card = sys.argv[3]
pids, apps = {}, []
mode = "cannot-list"
if len(sys.argv) >= 5:
    try:
        pids, apps = read_pids(sys.argv[4]), read_apps(sys.argv[5])
    except (OSError, ValueError):
        pids, apps, mode = {}, [], "cannot-list"
    else:
        mode = "trusted" if any(is_run(pid) and c == card and mib > 0
                                for pid, c, mib in apps) else "no-visible"
if mode == "trusted":
    foreign = [(pid, c, mib) for pid, c, mib in apps
               if is_run(pid) and c != card and mib > 0]
    if foreign:
        print("; ".join("run pid %d holds %d MiB on card %s (not the --gpu card %s)"
                        % (pid, mib, c, card) for pid, c, mib in foreign))
        raise SystemExit(1)
    print("no run process holds memory on a card other than card %s" % card)
    for c in before:
        if c != card and c in loaded and loaded[c] - before[c] > 1024:
            print("NOTE card %s %d -> %d MiB rose on the load (no run process on it)"
                  % (c, before[c], loaded[c]))
    raise SystemExit(0)
if mode == "no-visible":
    prefix = "fallback (no run process visible in the compute-apps list): "
else:
    prefix = "fallback (nvidia-smi cannot list compute apps): "
raised = [c for c in before if c in loaded and loaded[c] - before[c] > 1024]
foreign = sorted(c for c in raised if c != card)
if card not in raised:
    print(prefix + "card %s did not rise by more than 1024 MiB on the load (card %s %s -> %s MiB), "
          "so the engine is not on the card the job reserved" %
          (card, card, before.get(card, "gone"), loaded.get(card, "gone")))
    raise SystemExit(1)
if foreign:
    print(prefix + "the engine must sit on card %s alone (the --gpu card the job reserved): " % card +
          "; ".join("card %s %d -> %d MiB rose on the load" % (c, before[c], loaded[c])
                    for c in foreign))
    raise SystemExit(1)
print(prefix + "no card but %s rose by more than 1024 MiB: card %s %s -> %s MiB" %
      (card, card, before.get(card, "gone"), loaded.get(card, "gone")))
PY
}

# --------------------------------------------------------------------------------
# the self-test: the scope checks and the stream check on scopes of its own
# --------------------------------------------------------------------------------

# `--self-test` runs without a GPU, flowtilla or a Basalt engine: it starts its
# own scopes (`basalt-selftest-<time>-<pid>-<n>.scope`) running bash and sleep, and
# exercises the same functions the real run uses on them - cleanup_scope,
# scope_read, only_main_left - plus stream_body_ok. Its trap stops every scope it
# started, by name, and leaves nothing running.

ST_SCOPES=()
ST_SEQ=0
ST_PASSES=0
ST_FAILS=0
ST_FAILED=0
ST_UNIT=""
ST_MAIN=""

st_ok() {
  printf 'PASS %s\n' "$1"
  ST_PASSES=$((ST_PASSES + 1))
}

st_bad() {
  printf 'FAIL %s\n' "$1"
  ST_FAILS=$((ST_FAILS + 1))
  ST_FAILED=1
}

# st_scope <bash payload>: start a scope of the self-test's own running
# `bash -c <payload>`; ST_UNIT is its unit name, ST_MAIN its main pid. Waits up
# to 5 s for the pid to be listed in the scope.
st_scope() {
  local n
  ST_SEQ=$((ST_SEQ + 1))
  ST_UNIT="basalt-selftest-$(date +%Y%m%d-%H%M%S)-$$-$ST_SEQ.scope"
  ST_SCOPES+=("$ST_UNIT")
  systemd-run --user --scope "${SR_NOEXPAND[@]}" --unit="$ST_UNIT" --collect -q -- bash -c "$1" >>"$SINK" 2>&1 &
  ST_MAIN=$!
  for ((n = 0; n < 50; n++)); do
    in_scope "$ST_UNIT" "$ST_MAIN" && return 0
    sleep 0.1
  done
  return 1
}

# s1: a payload that forks a child which setsid's and double-forks a grandchild
# (`sleep 300`, its pid written to a file): the same cleanup the real run uses
# leaves the unit inactive and the scope empty, and the grandchild is gone.
st_s1() {
  local gc_file="$WORK/s1-grandchild.pid" gc="" n
  rm -f "$gc_file"
  if ! st_scope "( setsid bash -c 'sleep 300 & echo \$! >\"$gc_file\"; wait' & ) ; sleep 300"; then
    st_bad "s1: the payload never showed up in its scope $ST_UNIT"
    return 0
  fi
  for ((n = 0; n < 50; n++)); do
    [[ -s $gc_file ]] && break
    sleep 0.1
  done
  gc=$(cat "$gc_file" 2>>"$SINK") || gc=""
  if [[ -z $gc ]] || ! in_scope "$ST_UNIT" "$gc"; then
    st_bad "s1: the double-forked grandchild (${gc:-no pid}) is not listed in the scope"
    return 0
  fi
  SCOPE=$ST_UNIT
  FLOWTILLA_PID=$ST_MAIN
  cleanup_scope || true
  # Judged by a read of its own, not by cleanup_scope's answer.
  if scope_empty "$ST_UNIT"; then
    st_ok "s1: cleanup emptied the scope of a forked, setsid'd, double-forked grandchild"
  else
    st_bad "s1: the scope still reads $SCOPE_STATE after the cleanup: ${SCOPE_PIDS[*]-}"
    SCOPE=""
    FLOWTILLA_PID=""
    return 0
  fi
  local state rc=0
  state=$(systemctl --user is-active "$ST_UNIT" 2>>"$SINK") || rc=$?
  if ! { ((rc == 3 || rc == 4)) && [[ $state == inactive || $state == failed ]]; }; then
    st_bad "s1: the unit $ST_UNIT is not provably stopped after the cleanup (is-active: '$state', rc $rc)"
  fi
  pid_left_in_unit "$gc" "$ST_UNIT"
  if grandchild_cleaned; then
    st_ok "s1: the grandchild $gc is gone"
  else
    case "$PID_VERDICT" in
      elsewhere) st_bad "s1: the grandchild $gc is alive outside the unit (cgroup: $PID_WHERE)" ;;
      in) st_bad "s1: the grandchild $gc is still in the scope" ;;
      *) st_bad "s1: /proc/$gc/cgroup cannot be read while the pid exists - unknown" ;;
    esac
  fi
  wait "$ST_MAIN" 2>>"$SINK" || true
  SCOPE=""
  FLOWTILLA_PID=""
  return 0
}

# s2: "a start that never resolved": the scope runs, but no pid was recorded
# for it. The cleanup stops it by its unit name alone, and it ends empty.
st_s2() {
  if ! st_scope "sleep 300"; then
    st_bad "s2: the payload never showed up in its scope $ST_UNIT"
    return 0
  fi
  SCOPE=$ST_UNIT
  FLOWTILLA_PID=""
  cleanup_scope || true
  # Judged by a read of its own, not by cleanup_scope's answer; a scope that is
  # not empty is left to the self-test's trap (no blocking wait on it).
  if scope_empty "$ST_UNIT"; then
    st_ok "s2: with no pid recorded, the cleanup by unit name emptied the scope"
    wait "$ST_MAIN" 2>>"$SINK" || true
  else
    st_bad "s2: with no pid recorded, the scope still reads $SCOPE_STATE: ${SCOPE_PIDS[*]-}"
  fi
  SCOPE=""
  return 0
}

# s3: the unload check: a scope holding only its main pid passes; one holding
# the main pid and a child of it fails.
st_s3() {
  local rc
  if ! st_scope "sleep 300"; then
    st_bad "s3: the payload never showed up in its scope $ST_UNIT"
    return 0
  fi
  rc=0
  only_main_left "$ST_UNIT" "$ST_MAIN" || rc=$?
  if ((rc == 0)); then
    st_ok "s3: a scope holding only its main pid passes the unload check"
  else
    st_bad "s3: a scope holding only its main pid failed the unload check (rc $rc, $SCOPE_STATE: ${SCOPE_PIDS[*]-})"
  fi
  if scope_stop "$ST_UNIT"; then
    wait "$ST_MAIN" 2>>"$SINK" || true
  fi
  if ! st_scope "sleep 300 & wait"; then
    st_bad "s3: the second payload never showed up in its scope $ST_UNIT"
    return 0
  fi
  for ((rc = 0; rc < 50; rc++)); do
    scope_read "$ST_UNIT"
    ((${#SCOPE_PIDS[@]} >= 2)) && break
    sleep 0.1
  done
  rc=0
  only_main_left "$ST_UNIT" "$ST_MAIN" || rc=$?
  if ((rc == 1)); then
    st_ok "s3: a scope holding its main pid and a child fails the unload check"
  else
    st_bad "s3: a scope holding its main pid and a child answered rc $rc, not 1 ($SCOPE_STATE: ${SCOPE_PIDS[*]-})"
  fi
  if scope_stop "$ST_UNIT"; then
    wait "$ST_MAIN" 2>>"$SINK" || true
  fi
  return 0
}

# s7: the unload check reads the scope's whole cgroup tree: a process moved
# into a child cgroup of the scope (the user's tree is delegated, so a child
# can be made) makes the check fail, although the scope's own cgroup.procs
# then lists the main pid alone.
st_s7() {
  local dir kid rc n
  if ! st_scope "sleep 300 & wait"; then
    st_bad "s7: the payload never showed up in its scope $ST_UNIT"
    return 0
  fi
  for ((n = 0; n < 50; n++)); do
    scope_read "$ST_UNIT"
    ((${#SCOPE_PIDS[@]} >= 2)) && break
    sleep 0.1
  done
  dir=${SCOPE_DIRS[$ST_UNIT]-}
  kid=""
  for n in ${SCOPE_PIDS[@]+"${SCOPE_PIDS[@]}"}; do
    [[ $n != "$ST_MAIN" ]] && kid=$n
  done
  if [[ -z $dir || -z $kid ]] || ! mkdir "$dir/s7-child" 2>>"$SINK" || ! printf '%s\n' "$kid" >"$dir/s7-child/cgroup.procs" 2>>"$SINK"; then
    st_bad "s7: could not move the child $kid into a child cgroup of $ST_UNIT (see $SINK)"
    return 0
  fi
  rc=0
  only_main_left "$ST_UNIT" "$ST_MAIN" || rc=$?
  if ((rc == 1)); then
    st_ok "s7: a process in a child cgroup of the scope fails the unload check"
  else
    st_bad "s7: a process in a child cgroup answered rc $rc, not 1 (${SCOPE_PIDS[*]-})"
  fi
  if scope_stop "$ST_UNIT"; then
    wait "$ST_MAIN" 2>>"$SINK" || true
  fi
  return 0
}

# s4: a cgroup.procs that exists but cannot be read is UNKNOWN, never EMPTY,
# and the "nothing left" check fails on it. The read failure is forced through
# the self-test hook ST_CGROUP_PATH on a dir of the self-test's own whose
# cgroup.procs is mode 000 (a root run can read it anyway: then the check
# cannot be forced and says so).
# pid_left_in_unit <pid> <unit>: where a pid the self-test recorded is now,
# in PID_VERDICT - gone (/proc/<pid> does not exist), elsewhere (it exists
# outside the unit's cgroup: the number is another process now), in (still in
# the unit), or unknown (its /proc/<pid>/cgroup cannot be read while it
# exists). ST_FORCE_PROC_READ_FAIL (self-test only) forces that read to fail.
PID_VERDICT=unknown
PID_WHERE=""
pid_left_in_unit() {
  local pid=$1 unit=$2 where
  PID_VERDICT=unknown
  PID_WHERE=""
  if [[ ! -e /proc/$pid ]]; then
    PID_VERDICT=gone
    return 0
  fi
  if [[ -n ${ST_FORCE_PROC_READ_FAIL-} ]] || ! where=$(cat "/proc/$pid/cgroup" 2>>"$SINK"); then
    [[ -e /proc/$pid ]] || PID_VERDICT=gone
    return 0
  fi
  PID_WHERE=$(printf '%s' "$where" | tr '\n' ' ')
  if [[ $where == *"$unit"* ]]; then
    PID_VERDICT=in
  else
    PID_VERDICT=elsewhere
  fi
  return 0
}

# grandchild_cleaned: 0 only when PID_VERDICT is gone (/proc/<pid> does not
# exist). A pid alive elsewhere - outside the unit's cgroup - escaped the
# cleanup (or the number is reused: no way to tell them apart), so it fails,
# as do in and unknown.
grandchild_cleaned() {
  [[ $PID_VERDICT == gone ]]
}

# s8: the grandchild check's three answers, on a sleep of the self-test's own
# (not in any self-test unit): a forced read failure while it lives is
# unknown, a readable one outside the unit is elsewhere, and once it is reaped
# it is gone.
st_s8() {
  local pid
  sleep 30 &
  pid=$!
  ST_S8_SLEEP=$pid
  ST_FORCE_PROC_READ_FAIL=1
  pid_left_in_unit "$pid" "basalt-selftest-none.scope"
  unset ST_FORCE_PROC_READ_FAIL
  if [[ $PID_VERDICT == unknown ]]; then
    st_ok "s8: a failed /proc/<pid>/cgroup read of a live pid is unknown"
  else
    st_bad "s8: a failed /proc/<pid>/cgroup read of a live pid read $PID_VERDICT"
  fi
  pid_left_in_unit "$pid" "basalt-selftest-none.scope"
  if [[ $PID_VERDICT == elsewhere ]]; then
    st_ok "s8: a live pid outside the unit is elsewhere"
  else
    st_bad "s8: a live pid outside the unit read $PID_VERDICT"
  fi
  if grandchild_cleaned; then
    st_bad "s8: a live pid outside the unit counted as cleaned up"
  else
    st_ok "s8: a live pid outside the unit fails the grandchild check"
  fi
  kill "$pid" 2>>"$SINK" || true
  wait "$pid" 2>>"$SINK" || true
  ST_S8_SLEEP=""
  pid_left_in_unit "$pid" "basalt-selftest-none.scope"
  if [[ $PID_VERDICT == gone ]]; then
    st_ok "s8: a reaped pid is gone"
  else
    st_bad "s8: a reaped pid read $PID_VERDICT"
  fi
  return 0
}

# s9: the unload check's walk of the cgroup tree must be whole: a child
# cgroup the walk cannot enter (mode 000) makes the answer unknown (rc 2),
# never "alone" from the top cgroup.procs. A dir of the self-test's own stands
# in through ST_CGROUP_PATH.
st_s9() {
  local dir="$WORK/s9-cgroup" rc=0
  mkdir -p "$dir/child"
  printf 'populated 1\nfrozen 0\n' >"$dir/cgroup.events"
  printf '123\n' >"$dir/cgroup.procs"
  printf '456\n' >"$dir/child/cgroup.procs"
  ST_RESTORE+=("$dir/child")
  chmod 000 "$dir/child"
  if ((ST_TERM_IN_S9 == 1)); then
    kill -TERM "$$"
    # The trap runs before the next command; nothing below may run.
    sleep 5
  fi
  if ls "$dir/child" >>"$SINK" 2>&1; then
    st_bad "s9: the mode-000 dir is readable (root?): the walk failure cannot be forced"
    chmod 700 "$dir/child"
    return 0
  fi
  ST_CGROUP_PATH=$dir
  only_main_left "s9.scope" 123 || rc=$?
  ST_CGROUP_PATH=""
  chmod 700 "$dir/child"
  if ((rc == 2)); then
    st_ok "s9: a child cgroup the walk cannot enter makes the unload check unknown"
  else
    st_bad "s9: a child cgroup the walk cannot enter answered rc $rc, not 2"
  fi
  return 0
}

# s10: an interrupt inside a self-test leaves no mode-000 path: the script is
# run again with --self-test-term-in-s9 (s9 alone, TERM to itself right after
# its chmod 000) into a work dir of its own; it must exit 143, it must have
# made the dir, and nothing under it may be mode 000 afterwards.
st_s10() {
  local inner="$WORK/s10-inner" rc=0 left
  bash "$0" --self-test --self-test-term-in-s9 --work "$inner" >>"$SINK" 2>&1 || rc=$?
  if [[ ! -d $inner/s9-cgroup/child ]]; then
    st_bad "s10: the interrupted run never reached s9's chmod (rc $rc)"
    return 0
  fi
  left=$(find "$inner" -perm 000 2>>"$SINK")
  if ((rc == 143)) && [[ -z $left ]]; then
    st_ok "s10: a TERM right after s9's chmod 000 leaves no mode-000 path (rc 143)"
  else
    st_bad "s10: after a TERM inside s9 (rc $rc) these paths are still mode 000: ${left:-none}"
    [[ -z $left ]] || chmod -R u+rwx "$inner"
  fi
  return 0
}

st_s4() {
  local dir="$WORK/s4-cgroup"
  mkdir -p "$dir"
  printf 'populated 1\nfrozen 0\n' >"$dir/cgroup.events"
  printf '123\n' >"$dir/cgroup.procs"
  ST_RESTORE+=("$dir/cgroup.events" "$dir/cgroup.procs")
  chmod 000 "$dir/cgroup.events" "$dir/cgroup.procs"
  if cat "$dir/cgroup.events" >>"$SINK" 2>&1; then
    st_bad "s4: the mode-000 file is readable (root?): the read failure cannot be forced"
    chmod 600 "$dir/cgroup.events" "$dir/cgroup.procs"
    return 0
  fi
  ST_CGROUP_PATH=$dir
  scope_read "s4.scope"
  if [[ $SCOPE_STATE == unknown ]]; then
    st_ok "s4: unreadable cgroup files read unknown, not empty"
  else
    st_bad "s4: unreadable cgroup files read $SCOPE_STATE"
  fi
  if scope_empty "s4.scope"; then
    st_bad "s4: the nothing-left check passed on unreadable cgroup files"
  else
    st_ok "s4: the nothing-left check fails on unreadable cgroup files"
  fi
  ST_CGROUP_PATH=""
  chmod 600 "$dir/cgroup.events" "$dir/cgroup.procs"
  return 0
}

# s6: emptiness is the cgroup's recursive `populated` word, not its own
# process list: a cgroup whose cgroup.procs is empty while cgroup.events says
# `populated 1` (its processes sit in a child cgroup, or a stuck one outlived
# the unit) is NOT empty; `populated 0` is. A dir of the self-test's own stands
# in through ST_CGROUP_PATH.
st_s6() {
  local dir="$WORK/s6-cgroup"
  mkdir -p "$dir"
  printf 'populated 1\nfrozen 0\n' >"$dir/cgroup.events"
  : >"$dir/cgroup.procs"
  ST_CGROUP_PATH=$dir
  if scope_empty "s6.scope"; then
    st_bad "s6: a populated cgroup with an empty process list read empty"
  else
    st_ok "s6: a populated cgroup with an empty process list is not empty ($SCOPE_STATE)"
  fi
  printf 'populated 0\nfrozen 0\n' >"$dir/cgroup.events"
  if scope_empty "s6.scope"; then
    st_ok "s6: populated 0 reads empty"
  else
    st_bad "s6: populated 0 read $SCOPE_STATE"
  fi
  ST_CGROUP_PATH=""
  return 0
}

# s5: the stream check: a lone [DONE], role-only and error frames are no
# stream; content frames then [DONE] are.
st_s5() {
  local body="$WORK/s5.body"
  printf 'data: [DONE]\n\n' >"$body"
  if stream_body_ok "$body"; then st_bad "s5: a lone 'data: [DONE]' was accepted"; else st_ok "s5: a lone 'data: [DONE]' is rejected"; fi
  printf 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\ndata: {"error":{"message":"boom"}}\n\ndata: [DONE]\n\n' >"$body"
  if stream_body_ok "$body"; then st_bad "s5: role-only and error frames were accepted as tokens"; else st_ok "s5: role-only and error frames carry no token"; fi
  printf 'data: {"choices":[{"delta":{"content":"one"}}]}\n\ndata: {"choices":[{"delta":{"content":"two"}}]}\n\ndata: [DONE]\n\n' >"$body"
  if stream_body_ok "$body"; then st_ok "s5: content frames followed by 'data: [DONE]' are accepted"; else st_bad "s5: content frames followed by 'data: [DONE]' were rejected"; fi
  return 0
}

# Paths a self-test made mode 000 (s4, s9), and the sleep s8 started: the
# self-test's trap (st_cleanup) restores and ends them, so an interrupt
# mid-test never leaves one behind.
ST_RESTORE=()
ST_S8_SLEEP=""

# st_cleanup: the self-test's trap - restore every mode-000 path, end s8's
# sleep if it is still ours, and stop every scope it started, by name.
st_cleanup() {
  local unit path
  for path in ${ST_RESTORE[@]+"${ST_RESTORE[@]}"}; do
    chmod 700 "$path" || true
  done
  ST_RESTORE=()
  if [[ -n $ST_S8_SLEEP ]]; then
    kill "$ST_S8_SLEEP" 2>>"$SINK" || true
    wait "$ST_S8_SLEEP" 2>>"$SINK" || true
    ST_S8_SLEEP=""
  fi
  for unit in ${ST_SCOPES[@]+"${ST_SCOPES[@]}"}; do
    scope_stop "$unit" || st_bad "self-test cleanup: $unit still reads $SCOPE_STATE: ${SCOPE_PIDS[*]-}"
  done
  ST_SCOPES=()
}

# s11: vram_back waits for the driver. A fake nvidia-smi reports the load for
# its first two readings and the card back from the third: vram_back_wait
# passes. One that never reports the card back fails at the VRAM_BACK_WAIT
# deadline, naming the card with its readings.
st_s11() {
  local bin="$WORK/s11-bin" count="$WORK/s11-count" reason=""
  mkdir -p "$bin"
  printf '1 4276\n' >"$WORK/s11-before.rows"
  printf '1 57233\n' >"$WORK/s11-loaded.rows"
  cat >"$bin/nvidia-smi" <<'SH'
#!/bin/bash
n=$(cat "$ST_S11_COUNT" 2>/dev/null || printf '0')
printf '%s\n' "$((n + 1))" >"$ST_S11_COUNT"
if ((n < ST_S11_SLOW)); then printf '1, 57361\n'; else printf '1, 4300\n'; fi
SH
  chmod +x "$bin/nvidia-smi"
  rm -f "$count"
  if reason=$(PATH="$bin:$PATH" ST_S11_COUNT="$count" ST_S11_SLOW=2 VRAM_BACK_WAIT=10 \
    vram_back_wait "$WORK/s11-before.rows" "$WORK/s11-loaded.rows" "$WORK/s11-after.raw" "$WORK/s11-after.rows" 1 2>>"$SINK"); then
    st_ok "s11: a card the driver frees after two readings is back within the wait ($reason)"
  else
    st_bad "s11: vram_back_wait failed although the card came back on the third reading: $reason"
  fi
  rm -f "$count"
  if reason=$(PATH="$bin:$PATH" ST_S11_COUNT="$count" ST_S11_SLOW=1000 VRAM_BACK_WAIT=2 \
    vram_back_wait "$WORK/s11-before.rows" "$WORK/s11-loaded.rows" "$WORK/s11-after.raw" "$WORK/s11-after.rows" 1 2>>"$SINK"); then
    st_bad "s11: vram_back_wait passed for a card that never came back: $reason"
  elif [[ $reason == *"card 1 before 4276"* ]]; then
    st_ok "s11: a card that never comes back fails at the deadline, named: $reason"
  else
    st_bad "s11: the deadline failure does not name card 1: $reason"
  fi
  return 0
}

# s12: the caller's environment cannot shorten the wait of the real run. A copy
# of the script started with VRAM_BACK_WAIT=0 in its environment prints the wait
# it set at start-up (--self-test-print-wait): the full bound, 30.
st_s12() {
  local got=""
  got=$(VRAM_BACK_WAIT=0 bash "$0" --self-test --self-test-print-wait 2>>"$SINK") || true
  if [[ $got == 30 ]]; then
    st_ok "s12: a VRAM_BACK_WAIT=0 in the caller's environment still leaves the wait at the full 30 s"
  else
    st_bad "s12: the caller's VRAM_BACK_WAIT=0 changed the real run's wait (printed '$got', expected 30)"
  fi
  return 0
}

# st_fake_stat <root> <pid> <starttime>: a /proc/<pid>/stat of the self-test's
# own, field 22 (starttime) set as given - the pid-identity checks read it
# through ST_PROC_ROOT instead of the real /proc.
st_fake_stat() {
  mkdir -p "$1/$2"
  printf '%d (fake) R 1 %d %d 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 %s 0 0\n' \
    "$2" "$2" "$2" "$3" >"$1/$2/stat"
}

# s13 (a): another card's total rises during the run, but no run pid is on it
# (a resident pid 999 is). vram_card passes with a NOTE naming the rise and
# vram_back passes, the --gpu card having come back. The old whole-card rule
# failed both.
st_s13() {
  local out="" bin="$WORK/s13-bin" pids="$WORK/s13-pids.txt" apps="$WORK/s13-loaded.apps" after_apps="$WORK/s13-after.apps" proc="$WORK/s13-proc"
  printf '0 1000\n1 85653\n' >"$WORK/s13-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s13-loaded.rows"
  printf '0 1100\n1 93556\n' >"$WORK/s13-after.rows"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  st_fake_stat "$proc" 999 2000
  printf '111 0 55000\n999 1 6000\n' >"$apps"
  printf '999 1 7000\n' >"$after_apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s13-before.rows" "$WORK/s13-loaded.rows" 0 "$pids" "$apps" 2>>"$SINK"); then
    if [[ $out == *NOTE* && $out == *"card 1 85653 -> 91646"* ]]; then
      st_ok "s13: a rise on card 1 with no run pid on it passes vram_card with a NOTE ($out)"
    else
      st_bad "s13: vram_card passed but its NOTE does not name card 1 85653 -> 91646: $out"
    fi
  else
    st_bad "s13: vram_card failed although no run pid is on card 1: $out"
  fi
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s13-before.rows" "$WORK/s13-loaded.rows" "$WORK/s13-after.rows" "0,1" "$pids" "$after_apps" 0 trusted 2>>"$SINK"); then
    if [[ $out == *NOTE* && $out == *"card 1"* ]]; then
      st_ok "s13: card 1 still high with no run pid on it passes vram_back with a NOTE ($out)"
    else
      st_bad "s13: vram_back passed but its NOTE does not name card 1: $out"
    fi
  else
    st_bad "s13: vram_back failed although no run pid is left and card 0 is back: $out"
  fi
  if declare -F raised_has_card >/dev/null; then
    if raised_has_card "0,1" 0 && ! raised_has_card "1" 0; then
      st_ok "s13: vram_load's raised list must contain the --gpu card"
    else
      st_bad "s13: raised_has_card accepted/rejected the wrong raised list for card 0"
    fi
  else
    st_bad "s13: raised_has_card is missing"
  fi
  mkdir -p "$bin"
  cat >"$bin/nvidia-smi" <<'SH'
#!/bin/bash
case "$*" in
  *--query-compute-apps=*) printf '999, 7000, 00000000:01:10.0\n' ;;
  *--query-gpu=index,pci.bus_id*) printf '0, 00000000:00:10.0\n1, 00000000:01:10.0\n' ;;
  *--query-gpu=index,memory.used*) printf '0, 1100\n1, 93556\n' ;;
  *) exit 1 ;;
esac
SH
  chmod +x "$bin/nvidia-smi"
  if out=$(PATH="$bin:$PATH" ST_PROC_ROOT="$proc" VRAM_BACK_WAIT=2 vram_back_wait "$WORK/s13-before.rows" "$WORK/s13-loaded.rows" "$WORK/s13-after.raw" "$WORK/s13-after2.rows" "0,1" "$pids" "$WORK/s13-wait.apps" 0 trusted 2>>"$SINK"); then
    if [[ $out == *NOTE* && $out == *"card 1"* ]]; then
      st_ok "s13: vram_back_wait passes on a resident-only card 1 with a NOTE ($out)"
    else
      st_bad "s13: vram_back_wait passed but its NOTE does not name card 1: $out"
    fi
  else
    st_bad "s13: vram_back_wait failed although card 0 is back and no run pid is left: $out"
  fi
  return 0
}

# s14 (b): a run pid holds memory on a card other than --gpu. vram_card fails,
# naming the pid and the card - any amount over 0 MiB, not the 1024 MiB whole-
# card threshold. A run pid at 0 MiB on that card is no hit.
st_s14() {
  local out="" pids="$WORK/s14-pids.txt" proc="$WORK/s14-proc"
  printf '0 1000\n1 85653\n' >"$WORK/s14-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s14-loaded.rows"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  printf '111 0 55000\n111 1 5\n' >"$WORK/s14-loaded.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s14-before.rows" "$WORK/s14-loaded.rows" 0 "$pids" "$WORK/s14-loaded.apps" 2>>"$SINK"); then
    st_bad "s14: vram_card passed although run pid 111 holds 5 MiB on card 1: $out"
  elif [[ $out == *"pid 111"* && $out == *"card 1"* ]]; then
    st_ok "s14: a run pid on card 1 fails vram_card, naming pid and card ($out)"
  else
    st_bad "s14: vram_card failed but did not name pid 111 and card 1: $out"
  fi
  printf '111 0 55000\n111 1 0\n' >"$WORK/s14-zero.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s14-before.rows" "$WORK/s14-loaded.rows" 0 "$pids" "$WORK/s14-zero.apps" 2>>"$SINK"); then
    st_ok "s14: a run pid at 0 MiB on card 1 is no hit"
  else
    st_bad "s14: vram_card failed on a run pid at 0 MiB on card 1: $out"
  fi
  return 0
}

# s15 (c): a run pid still holds memory after the unload - on the --gpu card
# and on a foreign card - and, separately, the --gpu card total itself is not
# back within 512 MiB. All fail vram_back.
st_s15() {
  local out="" pids="$WORK/s15-pids.txt" proc="$WORK/s15-proc"
  printf '0 1000\n1 2000\n' >"$WORK/s15-before.rows"
  printf '0 60000\n1 2100\n' >"$WORK/s15-loaded.rows"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  printf '0 60000\n1 2100\n' >"$WORK/s15-after-gpu.rows"
  printf '111 0 50000\n' >"$WORK/s15-after-gpu.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s15-before.rows" "$WORK/s15-loaded.rows" "$WORK/s15-after-gpu.rows" "0" "$pids" "$WORK/s15-after-gpu.apps" 0 trusted 2>>"$SINK"); then
    st_bad "s15: vram_back passed although run pid 111 is still on card 0: $out"
  elif [[ $out == *"pid 111"* && $out == *"card 0"* ]]; then
    st_ok "s15: a run pid still on card 0 after the unload fails vram_back ($out)"
  else
    st_bad "s15: vram_back failed but did not name pid 111 and card 0: $out"
  fi
  printf '0 1100\n1 9000\n' >"$WORK/s15-after-foreign.rows"
  printf '111 1 4000\n' >"$WORK/s15-after-foreign.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s15-before.rows" "$WORK/s15-loaded.rows" "$WORK/s15-after-foreign.rows" "0" "$pids" "$WORK/s15-after-foreign.apps" 0 trusted 2>>"$SINK"); then
    st_bad "s15: vram_back passed although run pid 111 is still on card 1: $out"
  elif [[ $out == *"pid 111"* && $out == *"card 1"* ]]; then
    st_ok "s15: a run pid still on card 1 after the unload fails vram_back ($out)"
  else
    st_bad "s15: vram_back failed but did not name pid 111 and card 1: $out"
  fi
  printf '999 0 50000\n' >"$WORK/s15-after-other.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s15-before.rows" "$WORK/s15-loaded.rows" "$WORK/s15-after-gpu.rows" "0" "$pids" "$WORK/s15-after-other.apps" 0 trusted 2>>"$SINK"); then
    st_bad "s15: vram_back passed although card 0 is not within 512 MiB of before: $out"
  elif [[ $out == *"card 0"* ]]; then
    st_ok "s15: card 0 not back within 512 MiB fails vram_back with no run pid on it ($out)"
  else
    st_bad "s15: vram_back failed but did not name card 0: $out"
  fi
  return 0
}

# s16 (d): nvidia-smi cannot list compute apps. The snapshot fails, and the
# checks fall back to today's whole-card rule, saying so. Bus-id mapping,
# unknown bus ids and empty compute-apps output are covered too.
st_s16() {
  local out="" bin="$WORK/s16-bin" pids="$WORK/s16-pids.txt" proc="$WORK/s16-proc"
  if ! declare -F vram_apps_snapshot >/dev/null; then
    st_bad "s16: vram_apps_snapshot is missing"
    return 0
  fi
  mkdir -p "$bin"
  cat >"$bin/nvidia-smi" <<'SH'
#!/bin/bash
case "$*" in
  *--query-compute-apps=*)
    if [[ -n ${ST_S16_FAIL_APPS-} ]]; then exit 1; fi
    if [[ -n ${ST_S16_EMPTY_APPS-} ]]; then exit 0; fi
    printf '111, 50000, %s\n' "${ST_S16_BUS:-00000000:00:10.0}"
    ;;
  *--query-gpu=index,pci.bus_id*) printf '0, 00000000:00:10.0\n1, 00000000:01:10.0\n' ;;
  *--query-gpu=index,memory.used*) printf '0, 60000\n1, 2000\n' ;;
  *) exit 1 ;;
esac
SH
  chmod +x "$bin/nvidia-smi"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  printf '0 1000\n1 1000\n' >"$WORK/s16-before.rows"
  printf '0 60000\n1 2100\n' >"$WORK/s16-loaded-foreign.rows"
  printf '0 60000\n1 1200\n' >"$WORK/s16-loaded-gpu.rows"
  if out=$(PATH="$bin:$PATH" vram_apps_snapshot "$WORK/s16.apps" 2>>"$SINK") && [[ $(cat "$WORK/s16.apps") == "111 0 50000" ]]; then
    st_ok "s16: compute-apps bus id maps to card 0 (out: $out)"
  else
    st_bad "s16: vram_apps_snapshot did not map 111 to card 0: $out ($(cat "$WORK/s16.apps" 2>>"$SINK" || true))"
  fi
  if PATH="$bin:$PATH" ST_S16_BUS=00000000:09:10.0 vram_apps_snapshot "$WORK/s16-unknown.apps" 2>>"$SINK"; then
    st_bad "s16: vram_apps_snapshot accepted an unknown bus id"
  else
    st_ok "s16: an unknown bus id makes the apps snapshot fail"
  fi
  if PATH="$bin:$PATH" ST_S16_FAIL_APPS=1 vram_apps_snapshot "$WORK/s16-fail.apps" 2>>"$SINK"; then
    st_bad "s16: vram_apps_snapshot passed although the compute-apps query failed"
  else
    st_ok "s16: a failing compute-apps query makes the apps snapshot fail"
  fi
  if out=$(vram_one_card "$WORK/s16-before.rows" "$WORK/s16-loaded-foreign.rows" 0 2>>"$SINK"); then
    st_bad "s16: the whole-card fallback passed although card 1 rose: $out"
  elif [[ $out == *"fallback"* ]]; then
    st_ok "s16: compute-apps failure falls back to the whole-card rule, named ($out)"
  else
    st_bad "s16: the whole-card fallback failed but did not name the fallback: $out"
  fi
  if out=$(vram_one_card "$WORK/s16-before.rows" "$WORK/s16-loaded-gpu.rows" 0 2>>"$SINK"); then
    if [[ $out == *"fallback"* ]]; then
      st_ok "s16: compute-apps failure falls back and passes on the --gpu card alone, named ($out)"
    else
      st_bad "s16: the fallback passed but did not name the fallback: $out"
    fi
  else
    st_bad "s16: the whole-card fallback failed although only card 0 rose: $out"
  fi
  : >"$WORK/s16-empty.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s16-before.rows" "$WORK/s16-loaded-foreign.rows" 0 "$pids" "$WORK/s16-empty.apps" 2>>"$SINK"); then
    st_bad "s16: empty compute-apps passed although card 1 rose: $out"
  elif [[ $out == *"fallback (no run process visible in the compute-apps list)"* ]]; then
    st_ok "s16: empty compute-apps while a card rose falls back, named no run process visible ($out)"
  else
    st_bad "s16: empty compute-apps failed but did not name the no-visible fallback: $out"
  fi
  if PATH="$bin:$PATH" ST_S16_EMPTY_APPS=1 vram_apps_snapshot "$WORK/s16-empty2.apps" 2>>"$SINK" && [[ ! -s $WORK/s16-empty2.apps ]]; then
    st_ok "s16: empty compute-apps output snapshots to an empty apps file (a successful snapshot, not a failure)"
  else
    st_bad "s16: empty compute-apps output did not snapshot to an empty apps file"
  fi
  return 0
}

# s17 (a): the loaded compute-apps list holds only a resident pid - no run pid
# visible. Attribution is not trusted: vram_card falls back, named
# "fallback (no run process visible in the compute-apps list)", on the old
# whole-card rule, and vram_back with the recorded untrusted decision does the
# same. A run pid at 0 MiB on --gpu, or >0 only on a foreign card, is also not
# a visible run process on --gpu.
st_s17() {
  local out="" pids="$WORK/s17-pids.txt" proc="$WORK/s17-proc"
  printf '0 1000\n1 85653\n' >"$WORK/s17-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s17-loaded.rows"
  printf '0 1100\n1 93556\n' >"$WORK/s17-after.rows"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  st_fake_stat "$proc" 999 2000
  printf '999 1 6000\n' >"$WORK/s17-resident.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s17-before.rows" "$WORK/s17-loaded.rows" 0 "$pids" "$WORK/s17-resident.apps" 2>>"$SINK"); then
    st_bad "s17: vram_card passed although no run pid was visible at load: $out"
  elif [[ $out == *"fallback (no run process visible in the compute-apps list)"* ]]; then
    st_ok "s17: only a resident pid at load falls back, named no run process visible ($out)"
  else
    st_bad "s17: vram_card failed but did not name the no-visible fallback: $out"
  fi
  printf '111 0 0\n999 1 6000\n' >"$WORK/s17-zero.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s17-before.rows" "$WORK/s17-loaded.rows" 0 "$pids" "$WORK/s17-zero.apps" 2>>"$SINK"); then
    st_bad "s17: vram_card passed although the run pid held 0 MiB on --gpu: $out"
  elif [[ $out == *"fallback (no run process visible in the compute-apps list)"* ]]; then
    st_ok "s17: a run pid at 0 MiB on --gpu is not a visible run process ($out)"
  else
    st_bad "s17: a 0-MiB run pid failed but did not name the no-visible fallback: $out"
  fi
  printf '111 1 5000\n' >"$WORK/s17-foreign.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_one_card "$WORK/s17-before.rows" "$WORK/s17-loaded.rows" 0 "$pids" "$WORK/s17-foreign.apps" 2>>"$SINK"); then
    st_bad "s17: vram_card passed although the run pid held memory only on a foreign card: $out"
  elif [[ $out == *"fallback (no run process visible in the compute-apps list)"* ]]; then
    st_ok "s17: a run pid only on a foreign card is not visible on --gpu ($out)"
  else
    st_bad "s17: a foreign-only run pid failed but did not name the no-visible fallback: $out"
  fi
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s17-before.rows" "$WORK/s17-loaded.rows" "$WORK/s17-after.rows" "0,1" "$pids" "$WORK/s17-resident.apps" 0 no-visible 2>>"$SINK"); then
    st_bad "s17: untrusted vram_back passed although card 1 stayed high: $out"
  elif [[ $out == *"fallback (no run process visible in the compute-apps list)"* && $out == *"card 1"* ]]; then
    st_ok "s17: untrusted vram_back uses the whole-card fallback, named ($out)"
  else
    st_bad "s17: untrusted vram_back failed but did not name the no-visible fallback and card 1: $out"
  fi
  return 0
}

# s18 (b): attribution trusted at load (a run pid >0 on --gpu), then an empty
# compute-apps list after the unload - the GOOD case. Card 1 (a resident)
# stayed high 85653 -> 91646 -> 93556 while card 0 came back: vram_back PASSes
# with a NOTE, and vram_back_wait does the same on a successful empty query.
st_s18() {
  local out="" bin="$WORK/s18-bin" pids="$WORK/s18-pids.txt" proc="$WORK/s18-proc"
  printf '0 1000\n1 85653\n' >"$WORK/s18-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s18-loaded.rows"
  printf '0 1100\n1 93556\n' >"$WORK/s18-after.rows"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  st_fake_stat "$proc" 999 2000
  printf '111 0 55000\n999 1 6000\n' >"$WORK/s18-loaded.apps"
  if ST_PROC_ROOT="$proc" vram_attribution_trusted "$pids" "$WORK/s18-loaded.apps" 0; then
    st_ok "s18: a run pid >0 on --gpu at load records attribution as trusted"
  else
    st_bad "s18: a run pid >0 on --gpu at load did not record attribution as trusted"
  fi
  : >"$WORK/s18-after.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s18-before.rows" "$WORK/s18-loaded.rows" "$WORK/s18-after.rows" "0,1" "$pids" "$WORK/s18-after.apps" 0 trusted 2>>"$SINK"); then
    if [[ $out == *NOTE* && $out == *"card 1"* ]]; then
      st_ok "s18: empty compute-apps after unload passes vram_back with a NOTE on card 1 ($out)"
    else
      st_bad "s18: empty compute-apps passed but its NOTE does not name card 1: $out"
    fi
  else
    st_bad "s18: empty compute-apps after unload failed vram_back although card 0 is back: $out"
  fi
  mkdir -p "$bin"
  cat >"$bin/nvidia-smi" <<'SH'
#!/bin/bash
case "$*" in
  *--query-compute-apps=*) exit 0 ;;
  *--query-gpu=index,pci.bus_id*) printf '0, 00000000:00:10.0\n1, 00000000:01:10.0\n' ;;
  *--query-gpu=index,memory.used*) printf '0, 1100\n1, 93556\n' ;;
  *) exit 1 ;;
esac
SH
  chmod +x "$bin/nvidia-smi"
  if out=$(PATH="$bin:$PATH" ST_PROC_ROOT="$proc" VRAM_BACK_WAIT=2 vram_back_wait "$WORK/s18-before.rows" "$WORK/s18-loaded.rows" "$WORK/s18-after.raw" "$WORK/s18-after2.rows" "0,1" "$pids" "$WORK/s18-wait.apps" 0 trusted 2>>"$SINK"); then
    if [[ $out == *NOTE* && $out == *"card 1"* ]]; then
      st_ok "s18: vram_back_wait passes on an empty post-unload list with a NOTE on card 1 ($out)"
    else
      st_bad "s18: vram_back_wait passed but its NOTE does not name card 1: $out"
    fi
  else
    st_bad "s18: vram_back_wait failed on a successful empty post-unload list: $out"
  fi
  return 0
}

# s19 (c): the post-unload compute-apps query fails. vram_back_wait falls back
# to the whole-card rule, labelled "fallback (nvidia-smi cannot list compute
# apps)" - a card still high then fails.
st_s19() {
  local out="" bin="$WORK/s19-bin" pids="$WORK/s19-pids.txt" proc="$WORK/s19-proc"
  printf '0 1000\n1 85653\n' >"$WORK/s19-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s19-loaded.rows"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  mkdir -p "$bin"
  cat >"$bin/nvidia-smi" <<'SH'
#!/bin/bash
case "$*" in
  *--query-compute-apps=*) exit 1 ;;
  *--query-gpu=index,pci.bus_id*) printf '0, 00000000:00:10.0\n1, 00000000:01:10.0\n' ;;
  *--query-gpu=index,memory.used*) printf '0, 1100\n1, 93556\n' ;;
  *) exit 1 ;;
esac
SH
  chmod +x "$bin/nvidia-smi"
  if out=$(PATH="$bin:$PATH" ST_PROC_ROOT="$proc" VRAM_BACK_WAIT=2 vram_back_wait "$WORK/s19-before.rows" "$WORK/s19-loaded.rows" "$WORK/s19-after.raw" "$WORK/s19-after.rows" "0,1" "$pids" "$WORK/s19-wait.apps" 0 trusted 2>>"$SINK"); then
    st_bad "s19: vram_back_wait passed although the compute-apps query failed and card 1 stayed high: $out"
  elif [[ $out == *"fallback (nvidia-smi cannot list compute apps)"* && $out == *"card 1"* ]]; then
    st_ok "s19: a failed post-unload query falls back, named cannot list compute apps ($out)"
  else
    st_bad "s19: vram_back_wait failed but did not name the cannot-list fallback and card 1: $out"
  fi
  printf '0 1100\n1 93556\n' >"$WORK/s19-after.rows"
  : >"$WORK/s19-after.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s19-before.rows" "$WORK/s19-loaded.rows" "$WORK/s19-after.rows" "0,1" "$pids" "$WORK/s19-after.apps" 0 cannot-list 2>>"$SINK"); then
    st_bad "s19: cannot-list vram_back passed although card 1 stayed high: $out"
  elif [[ $out == *"fallback (nvidia-smi cannot list compute apps)"* ]]; then
    st_ok "s19: a cannot-list decision uses the whole-card fallback, named ($out)"
  else
    st_bad "s19: a cannot-list decision failed but did not name the fallback: $out"
  fi
  return 0
}

# s20 (d): a run pid recycled - the same number, a different start time - on a
# foreign card is not blamed; a pid whose /proc entry is gone is not a run
# process any more either.
st_s20() {
  local out="" pids="$WORK/s20-pids.txt" recycled="$WORK/s20-recycled-proc" gone="$WORK/s20-gone-proc"
  printf '0 1000\n1 85653\n' >"$WORK/s20-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s20-loaded.rows"
  printf '0 1100\n1 93556\n' >"$WORK/s20-after.rows"
  printf '111 1000\n' >"$pids"
  printf '111 1 4000\n' >"$WORK/s20-after.apps"
  st_fake_stat "$recycled" 111 2000
  if out=$(ST_PROC_ROOT="$recycled" vram_back "$WORK/s20-before.rows" "$WORK/s20-loaded.rows" "$WORK/s20-after.rows" "0,1" "$pids" "$WORK/s20-after.apps" 0 trusted 2>>"$SINK"); then
    st_ok "s20: a recycled pid (different start time) on card 1 is not blamed ($out)"
  else
    st_bad "s20: a recycled pid on card 1 was blamed: $out"
  fi
  mkdir -p "$gone"
  if out=$(ST_PROC_ROOT="$gone" vram_back "$WORK/s20-before.rows" "$WORK/s20-loaded.rows" "$WORK/s20-after.rows" "0,1" "$pids" "$WORK/s20-after.apps" 0 trusted 2>>"$SINK"); then
    st_ok "s20: a pid with no /proc entry is not a run process any more ($out)"
  else
    st_bad "s20: a pid with no /proc entry was blamed: $out"
  fi
  return 0
}

# s21 (e): a worker pid that appears only at the pre-unload scope read is unioned
# into the run-pid file (with its start time, no duplicate of the first pid),
# and still holding memory on card 1 after the unload fails vram_back naming it.
st_s21() {
  local out="" dir="$WORK/s21-cgroup" pids="$WORK/s21-pids.txt" a="" b="" rc=0
  sleep 30 &
  a=$!
  sleep 30 &
  b=$!
  mkdir -p "$dir"
  printf 'populated 1\nfrozen 0\n' >"$dir/cgroup.events"
  printf '%s\n' "$a" >"$dir/cgroup.procs"
  : >"$pids"
  ST_CGROUP_PATH=$dir
  scope_read "s21.scope"
  if [[ $SCOPE_STATE == procs ]]; then
    record_run_pids "$pids" || true
  fi
  printf '%s\n%s\n' "$a" "$b" >"$dir/cgroup.procs"
  scope_read "s21.scope"
  if [[ $SCOPE_STATE == procs ]]; then
    record_run_pids "$pids" || true
  fi
  ST_CGROUP_PATH=""
  if [[ $(wc -l <"$pids") == 2 ]] && grep -q "^$a " "$pids" && grep -q "^$b " "$pids"; then
    st_ok "s21: the pre-unload scope read unions the late worker pid into the run-pid file ($pids: $(tr '\n' ' ' <"$pids"))"
  else
    st_bad "s21: the pre-unload scope read did not union both pids once each (file: $(tr '\n' ' ' <"$pids" 2>>"$SINK" || true))"
  fi
  printf '0 1000\n1 85653\n' >"$WORK/s21-before.rows"
  printf '0 60000\n1 91646\n' >"$WORK/s21-loaded.rows"
  printf '0 1100\n1 93556\n' >"$WORK/s21-after.rows"
  printf '%s 1 4000\n' "$b" >"$WORK/s21-after.apps"
  if out=$(vram_back "$WORK/s21-before.rows" "$WORK/s21-loaded.rows" "$WORK/s21-after.rows" "0,1" "$pids" "$WORK/s21-after.apps" 0 trusted 2>>"$SINK"); then
    st_bad "s21: vram_back passed although late worker pid $b still holds card 1: $out"
  elif [[ $out == *"pid $b"* && $out == *"card 1"* ]]; then
    st_ok "s21: a worker seen only at the pre-unload read, still on card 1, fails vram_back naming it ($out)"
  else
    st_bad "s21: vram_back failed but did not name pid $b and card 1: $out"
  fi
  kill "$a" "$b" 2>>"$SINK" || true
  wait "$a" 2>>"$SINK" || true
  wait "$b" 2>>"$SINK" || true
  return 0
}

# s22 (f): in fallback mode a card missing from `before` fails with the card
# named "(no before reading)" - no traceback - and the --gpu card is checked
# even when it was not among the raised cards.
st_s22() {
  local out="" pids="$WORK/s22-pids.txt" proc="$WORK/s22-proc"
  printf '111 1000\n' >"$pids"
  st_fake_stat "$proc" 111 1000
  printf '0 1000\n' >"$WORK/s22-before.rows"
  printf '0 60000\n1 2100\n' >"$WORK/s22-loaded.rows"
  printf '0 1100\n1 2100\n' >"$WORK/s22-after.rows"
  : >"$WORK/s22.apps"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s22-before.rows" "$WORK/s22-loaded.rows" "$WORK/s22-after.rows" "0,1" "$pids" "$WORK/s22.apps" 0 cannot-list 2>>"$SINK"); then
    st_bad "s22: fallback vram_back passed although card 1 has no before reading: $out"
  elif [[ $out == *"(no before reading)"* && $out != *Traceback* && $out != *KeyError* ]]; then
    st_ok "s22: a card missing from before fails named '(no before reading)', no traceback ($out)"
  else
    st_bad "s22: a card missing from before failed wrongly: $out"
  fi
  printf '0 1000\n1 1000\n' >"$WORK/s22-before2.rows"
  printf '0 1100\n1 60000\n' >"$WORK/s22-loaded2.rows"
  printf '0 6000\n1 1100\n' >"$WORK/s22-after2.rows"
  if out=$(ST_PROC_ROOT="$proc" vram_back "$WORK/s22-before2.rows" "$WORK/s22-loaded2.rows" "$WORK/s22-after2.rows" "1" "$pids" "$WORK/s22.apps" 0 no-visible 2>>"$SINK"); then
    st_bad "s22: fallback vram_back passed although --gpu card 0 was not back and not raised: $out"
  elif [[ $out == *"card 0"* && $out == *"fallback (no run process visible in the compute-apps list)"* ]]; then
    st_ok "s22: fallback vram_back checks --gpu even when it was not raised ($out)"
  else
    st_bad "s22: fallback vram_back did not fail on the unraised --gpu card: $out"
  fi
  return 0
}

# st_config: write_config must produce the version-2, one-model config the start
# step boots on. With a fake work dir, card 3, the pack logs/fake.basalt and the
# alias st, the written JSON has exactly the top-level keys version, server,
# engine and models (nothing else), an empty engine, a server whose only key is
# model-cache-mib 0, and one model whose keys are exactly model, alias, vision,
# max-context, max-running, conversation-cache-dir and gpu - the pack, the
# alias, vision off, 32768, 1, card 3 as its "gpu", no placements key - with a
# conversation-cache-dir under the work dir.
st_config() {
  local cfg_dir="$WORK/st-config" pack="logs/fake.basalt" reason=""
  local saved_work=$WORK saved_model=$MODEL saved_alias=$ALIAS saved_gpu=$GPU
  if ! mkdir -p "$cfg_dir" 2>>"$SINK"; then
    st_bad "st_config: could not make the fake work dir $cfg_dir (see $SINK)"
    return 0
  fi
  WORK=$cfg_dir MODEL=$pack ALIAS=st GPU=3
  if ! write_config 2>>"$SINK"; then
    st_bad "st_config: write_config failed (see $SINK)"
    WORK=$saved_work MODEL=$saved_model ALIAS=$saved_alias GPU=$saved_gpu
    return 0
  fi
  if reason=$(python3 - "$cfg_dir/config.json" "$pack" "$cfg_dir" <<'PY'
import json
import sys

path, pack, work = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path, encoding="utf-8") as handle:
    cfg = json.load(handle)
errs = []
if cfg.get("version") != 2:
    errs.append("version is %r, not 2" % (cfg.get("version"),))
if set(cfg) != {"version", "server", "engine", "models"}:
    errs.append("top-level keys are %s, not exactly version/server/engine/models"
                % (sorted(cfg),))
if cfg.get("engine") != {}:
    errs.append("engine is %r, not {}" % (cfg.get("engine"),))
server = cfg.get("server", {})
if set(server) != {"model-cache-mib"}:
    errs.append("server's keys are %s, not exactly model-cache-mib" % (sorted(server),))
if server.get("model-cache-mib") != 0:
    errs.append("server.model-cache-mib is %r, not 0" % (server.get("model-cache-mib"),))
models = cfg.get("models", [])
if len(models) != 1:
    errs.append("%d models, not 1" % (len(models),))
else:
    m = models[0]
    if set(m) != {"model", "alias", "vision", "max-context", "max-running",
                  "conversation-cache-dir", "gpu"}:
        errs.append("the entry's keys are %s, not exactly model/alias/vision/"
                    "max-context/max-running/conversation-cache-dir/gpu" % (sorted(m),))
    if m.get("model") != pack:
        errs.append("model is %r, not the pack %r" % (m.get("model"), pack))
    if m.get("alias") != "st":
        errs.append("alias is %r, not 'st'" % (m.get("alias"),))
    if m.get("vision") != "off":
        errs.append("vision is %r, not 'off'" % (m.get("vision"),))
    if m.get("max-context") != 32768:
        errs.append("max-context is %r, not 32768" % (m.get("max-context"),))
    if m.get("max-running") != 1:
        errs.append("max-running is %r, not 1" % (m.get("max-running"),))
    if "placements" in m:
        errs.append("the entry has a placements key: a one-item placements list is only read for a shape such as any/all, so the one-card smoke places the engine with the entry's int gpu")
    if m.get("gpu") != 3:
        errs.append("gpu is %r, not 3" % (m.get("gpu"),))
    conv = str(m.get("conversation-cache-dir", ""))
    if not conv.startswith(work + "/"):
        errs.append("conversation-cache-dir %r is not under %r" % (conv, work))
if errs:
    print("; ".join(errs))
    raise SystemExit(1)
PY
  ); then
    st_ok "st_config: the written config is version 2 with exactly the keys version/server/engine/models, an empty engine, a server whose only key is model-cache-mib 0, and the entry's keys exactly model/alias/vision/max-context/max-running/conversation-cache-dir/gpu - the pack, alias st, vision off, max-context 32768, max-running 1, gpu 3, no placements, and the conversation-cache-dir under the work dir"
  else
    st_bad "st_config: $reason"
  fi
  WORK=$saved_work MODEL=$saved_model ALIAS=$saved_alias GPU=$saved_gpu
  return 0
}

# st_loaded: the row rule of metrics_loaded on five bodies of its own: the
# captured /metrics row passes; the same row at status "loading", the same row
# asked for under another alias, the old name/value shape and a non-JSON body
# all fail.
st_loaded() {
  local dir="$WORK/st-loaded"
  local row='{"id": "deepseek-v4.1-flash", "object": "model", "created": 1797529301, "owned_by": "basalt", "status": {"value": "loaded"}, "asleep": false, "meta": {"n_ctx": 716800}}'
  if ! mkdir -p "$dir" 2>>"$SINK"; then
    st_bad "st_loaded: could not make $dir (see $SINK)"
    return 0
  fi
  printf '{"models": [%s]}\n' "$row" >"$dir/a-loaded.json" || return 0
  printf '{"models": [{"id": "deepseek-v4.1-flash", "object": "model", "created": 1797529301, "owned_by": "basalt", "status": {"value": "loading"}, "asleep": false, "meta": {"n_ctx": 716800}}]}\n' >"$dir/b-loading.json" || return 0
  cp "$dir/a-loaded.json" "$dir/c-other-alias.json" || return 0
  printf '{"models": [{"name": "deepseek-v4.1-flash", "value": "loaded"}]}\n' >"$dir/d-old-shape.json" || return 0
  printf 'not json\n' >"$dir/e-not-json.json" || return 0
  if metrics_loaded "$dir/a-loaded.json" "deepseek-v4.1-flash"; then
    st_ok "st_loaded: (a) the captured row - id deepseek-v4.1-flash, status.value loaded - passes"
  else
    st_bad "st_loaded: (a) the captured row must pass, but metrics_loaded failed on it"
  fi
  if metrics_loaded "$dir/b-loading.json" "deepseek-v4.1-flash"; then
    st_bad "st_loaded: (b) the same row at status loading must fail, but metrics_loaded passed it"
  else
    st_ok "st_loaded: (b) the same row with status value loading fails"
  fi
  if metrics_loaded "$dir/c-other-alias.json" "other"; then
    st_bad "st_loaded: (c) the row asked for under another alias must fail, but metrics_loaded passed it"
  else
    st_ok "st_loaded: (c) the captured row asked for the alias other fails"
  fi
  if metrics_loaded "$dir/d-old-shape.json" "deepseek-v4.1-flash"; then
    st_bad "st_loaded: (d) the old name/value shape must fail, but metrics_loaded passed it"
  else
    st_ok "st_loaded: (d) the old name/value shape fails"
  fi
  if metrics_loaded "$dir/e-not-json.json" "deepseek-v4.1-flash"; then
    st_bad "st_loaded: (e) a non-JSON body must fail, but metrics_loaded passed it"
  else
    st_ok "st_loaded: (e) a non-JSON body fails"
  fi
  return 0
}

# st_args: a value flag with no value is an argument error: the script exits 2
# with "expected a value" on stderr, before any other work. It runs the script
# itself as a child, so the real argument parsing is what is checked; the
# children's stderr is kept under the self-test WORK.
st_args() {
  local dir="$WORK/st-args" flag rc
  if ! mkdir -p "$dir" 2>>"$SINK"; then
    st_bad "st_args: could not make $dir (see $SINK)"
    return 0
  fi
  for flag in --gpu --flowtilla; do
    rc=0
    bash "$0" "$flag" 2>"$dir/$flag.err" || rc=$?
    if ((rc != 2)); then
      st_bad "st_args: $flag with no value exited $rc, not 2 (see $dir/$flag.err)"
    elif ! grep -q "expected a value" "$dir/$flag.err"; then
      st_bad "st_args: $flag with no value exited 2 but its stderr names no \"expected a value\" (see $dir/$flag.err)"
    else
      st_ok "st_args: $flag with no value exits 2 and names it on stderr"
    fi
  done
  return 0
}

st_main() {
  if ((ST_PRINT_WAIT == 1)); then
    printf '%s\n' "$VRAM_BACK_WAIT"
    return 0
  fi
  if [[ -z $WORK ]]; then
    WORK="logs/tmp/self-test-$(date +%Y%m%d-%H%M%S)"
  fi
  mkdir -p "$WORK" || return 2
  WORK=$(cd "$WORK" && pwd)
  SINK="$WORK/stderr.sink"
  : >"$SINK" || return 2
  need_user_systemd
  SCOPE=""
  FLOWTILLA_PID=""
  trap 'st_cleanup; exit 130' INT
  trap 'st_cleanup; exit 143' TERM
  trap 'st_cleanup' EXIT
  if ((ST_TERM_IN_S9 == 1)); then
    st_s9
    return 0
  fi
  st_s1
  st_s2
  st_s3
  st_s4
  st_s5
  st_s6
  st_s7
  st_s8
  st_s9
  st_s10
  st_s11
  st_s12
  st_s13
  st_s14
  st_s15
  st_s16
  st_s17
  st_s18
  st_s19
  st_s20
  st_s21
  st_s22
  st_config
  st_loaded
  st_args
  st_cleanup
  printf '\nself-test: %d passed, %d failed\n' "$ST_PASSES" "$ST_FAILS"
  if ((ST_FAILED == 1)); then
    return 1
  fi
  return 0
}

# The one-model `--config`: version 2 and exactly the top-level keys `version`,
# `server`, `engine` and `models` (nothing else), a `server` that parks no model
# (`model-cache-mib: 0`), an empty `engine`, and one model entry that places the
# Basalt engine on the one reserved card. Defined here, before the self-test
# dispatch, because the self-test's st_config calls it.
#
# The card is the entry's "gpu", a plain card number. flowtilla's config takes
# "placements" as a list of at least two placements, in the order of
# preference; a one-item list is read only when its item is a shape such as
# "any" or "all" (crates/flowtilla-config/src/placements.rs), so a one-card
# smoke uses the entry's int "gpu" and gives no "placements" key, which may not
# stand beside the top-level "gpu" either (`load_model_entry`,
# crates/flowtilla-config/src/schema.rs:871-885). The Basalt adapter sets the
# child's CUDA_VISIBLE_DEVICES itself from the booked cards (`child_env`,
# crates/flowtilla-engine/src/basalt/argv.rs:267-275), so the config carries no
# env pinning.
#
# "vision" and "max-running" are model options (`MODEL_OPTIONS`,
# crates/flowtilla-config/src/schema.rs:25-51); "max-context" and
# "conversation-cache-dir" are engine words (`engine_words`,
# crates/flowtilla-config/src/schema.rs:458). `server.model-cache-mib: 0` keeps
# the model from ever parking.
write_config() {
  CFG_PATH="$WORK/config.json" \
    MODEL_PATH="$MODEL" \
    MODEL_ALIAS="$ALIAS" \
    MODEL_GPU="$GPU" \
    CONV_DIR="$WORK/conversations/$ALIAS" \
    python3 - <<'PY'
import json
import os

config = {
    "version": 2,
    "server": {"model-cache-mib": 0},
    "engine": {},
    "models": [{
        "model": os.environ["MODEL_PATH"],
        "alias": os.environ["MODEL_ALIAS"],
        "vision": "off",
        "max-context": 32768,
        "max-running": 1,
        "conversation-cache-dir": os.environ["CONV_DIR"],
        "gpu": int(os.environ["MODEL_GPU"]),
    }],
}
with open(os.environ["CFG_PATH"], "w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
    handle.write("\n")
PY
}

# metrics_loaded <metrics-body-file> <alias>: the row rule of the start step's
# wait, on its own, so the self-test can feed it bodies. It passes only on a
# row whose "id" equals the alias and whose "status" is a dict reading
# {"value": "loaded"}; everything else fails - no such row, another id, a
# status value that is not "loaded", the old {"name": ..., "value": ...}
# shape, a body that is not JSON. Defined here, before the self-test dispatch,
# because the self-test's st_loaded calls it.
metrics_loaded() {
  python3 - "$1" "$2" <<'PY'
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
        body = json.load(handle)
except (OSError, ValueError):
    raise SystemExit(1)
rows = body.get("models", []) if isinstance(body, dict) else []
if not isinstance(rows, list):
    rows = []
row = next((r for r in rows
            if isinstance(r, dict) and r.get("id") == sys.argv[2]), None)
status = row.get("status") if row is not None else None
raise SystemExit(0 if isinstance(status, dict) and status.get("value") == "loaded" else 1)
PY
}

if ((SELF_TEST == 1)); then
  st_rc=0
  st_main || st_rc=$?
  exit "$st_rc"
fi

missing=()
[[ -n $FLOWTILLA ]] || missing+=(--flowtilla)
[[ -n $BASALT ]] || missing+=(--basalt)
[[ -n $MODEL ]] || missing+=(--model)
[[ -n $GPU ]] || missing+=(--gpu)
if ((${#missing[@]} > 0)); then
  printf 'missing required argument(s): %s\n\n' "${missing[*]}" >&2
  usage >&2
  exit 2
fi

# --gpu is a physical card index as nvidia-smi numbers it, so the card is both
# the one the queue job reserved and one flowtilla can place a model on. The
# index space is the nvidia-smi one: the router books the entry's "gpu" as
# given, and the Basalt adapter renders the booked cards into the
# child's CUDA_VISIBLE_DEVICES itself.
if [[ ! $GPU =~ ^[0-9]+$ ]]; then
  printf -- '--gpu %s: expected a card index as nvidia-smi numbers it, like 0 or 1\n\n' "$GPU" >&2
  usage >&2
  exit 2
fi

# An index the host does not have would be a card the job never reserved, so it
# is refused here rather than left to the load.
gpu_rows=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>&1) || {
  printf -- '--gpu %s: nvidia-smi did not answer the card list: %s\n' \
    "$GPU" "$(printf '%s' "$gpu_rows" | tr '\n' '|' | cut -c1-200)" >&2
  exit 2
}
if ! printf '%s\n' "$gpu_rows" | tr -d ' \t\r' | sed '/^$/d' | grep -qx -- "$GPU"; then
  printf -- '--gpu %s: nvidia-smi lists no such card (it lists: %s)\n' \
    "$GPU" "$(printf '%s\n' "$gpu_rows" | tr -d ' \t\r' | sed '/^$/d' | tr '\n' ',' | sed 's/,$//')" >&2
  exit 2
fi

# The child's cards come from the entry's "gpu": the Basalt adapter
# sets the child's CUDA_VISIBLE_DEVICES itself from the booked cards
# (crates/flowtilla-engine/src/basalt/argv.rs:267-275), so the config carries
# no env pinning. A CUDA_VISIBLE_DEVICES naming another card means the job
# reserved a card other than the one being booked, so the run would smoke the
# wrong card: refused as an argument error.
if [[ -n ${CUDA_VISIBLE_DEVICES-} && $CUDA_VISIBLE_DEVICES != "$GPU" ]]; then
  printf -- '--gpu %s: the environment sets CUDA_VISIBLE_DEVICES=%s; the job and the script must name the same card\n\n' \
    "$GPU" "$CUDA_VISIBLE_DEVICES" >&2
  usage >&2
  exit 2
fi

# The run lives in a systemd user scope: no user systemd, no run (exit 2).
need_user_systemd

if [[ -z $WORK ]]; then
  WORK="logs/tmp/smoke-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)

# Every sink this script needs lives under the work dir (the run's rule: no
# /tmp); it is created before any trap can fire, so `$SINK` is always a path.
SINK="$WORK/stderr.sink"
: >"$SINK"

# The absolute form of a path, kept as given when the resolver has nothing to
# say about it (a missing file is the step that names it, not this helper).
abs_path() {
  local resolved
  resolved=$(readlink -f "$1" 2>>"$SINK") || resolved=$1
  printf '%s\n' "$resolved"
}

FLOWTILLA=$(abs_path "$FLOWTILLA")
BASALT=$(abs_path "$BASALT")
MODEL=$(abs_path "$MODEL")
# The config names the pack absolutely; a relative argument is meant from here.
[[ $FLOWTILLA == /* ]] || FLOWTILLA="$PWD/$FLOWTILLA"
[[ $BASALT == /* ]] || BASALT="$PWD/$BASALT"
[[ $MODEL == /* ]] || MODEL="$PWD/$MODEL"

# --------------------------------------------------------------------------------
# the step table and the cleanup of the scope this script started
# --------------------------------------------------------------------------------

STEPS=()
RESULTS=()
FAILED=0
FLOWTILLA_PID=""
VRAM_BEFORE="$WORK/vram-before.rows"
VRAM_LOADED="$WORK/vram-loaded.rows"
VRAM_AFTER="$WORK/vram-after.rows"
VRAM_READY=0
VRAM_LOADED_APPS_OK=0
# The attribution decision recorded at load (trusted / no-visible /
# cannot-list) - vram_back_wait uses it, not a fresh guess after the unload.
VRAM_ATTRIB=cannot-list
# Set when the before-load snapshot is the step that failed: the boot is then
# skipped, because there is nothing to compare the load's readings against.
NO_VRAM_BASELINE=0

record() {
  STEPS+=("$1")
  RESULTS+=("$2")
}

pass() {
  printf 'PASS %s\n' "$1"
  record "$1" "PASS"
}

# fail <step> <why...>: the FAIL line names the step and why, and the run is
# marked bad; the checklist keeps going so the cleanup still sees everything.
fail() {
  local step=$1
  shift
  printf 'FAIL %s: %s\n' "$step" "$*"
  record "$step" "FAIL: $*"
  FAILED=1
}

# The trap: stop the scope by name (every process flowtilla ever started goes
# with it) and say so when it does not end empty - the exit code turns 1 then.
cleanup() {
  local rc=$?
  if [[ -n $SCOPE ]] && ! cleanup_scope; then
    printf 'FAIL cleanup: the scope %s still reads %s after its stop: %s\n' \
      "$SCOPE" "$SCOPE_STATE" "${SCOPE_PIDS[*]-}"
    ((rc != 0)) || rc=1
  fi
  exit "$rc"
}

# INT/TERM exit with their codes; the EXIT trap then runs the cleanup once and
# keeps the code (a cleanup that leaves the scope non-empty turns a 0 into 1).
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

# --------------------------------------------------------------------------------
# the tools, the port and the config
# --------------------------------------------------------------------------------

tools=()
for tool in python3 curl nvidia-smi systemd-run systemctl; do
  command -v "$tool" >>"$SINK" 2>>"$SINK" || tools+=("$tool")
done
[[ -x $FLOWTILLA ]] || tools+=("flowtilla is no executable file: $FLOWTILLA")
[[ -x $BASALT ]] || tools+=("basalt is no executable file: $BASALT")
[[ -e $MODEL ]] || tools+=("model is no existing Basalt pack (.basalt file or folder): $MODEL")
[[ -n $ALIAS ]] || tools+=("--alias is empty")
if ((${#tools[@]} > 0)); then
  fail prereq "${tools[*]}"
else
  pass prereq
fi

# A free loopback port: binding port 0 gets one nothing listens on, and a port
# on the --avoid-port list is picked over.
pick_port() {
  AVOID_PORTS="${AVOID_PORTS[*]-}" python3 - <<'PY'
import os, socket
avoid = {int(word) for word in os.environ["AVOID_PORTS"].split()}
for _ in range(20):
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    if port not in avoid:
        print(port)
        break
PY
}

PORT=""
if ((FAILED == 0)); then
  PORT=$(pick_port)
  if [[ -n $PORT ]]; then
    pass port
  else
    fail port "no loopback port outside --avoid-port in 20 tries"
  fi
else
  fail port "not reached"
fi

if ((FAILED == 0)); then
  if write_config 2>>"$SINK"; then
    pass config
  else
    fail config "the config writer failed (see $SINK)"
  fi
else
  fail config "not reached"
fi

# --------------------------------------------------------------------------------
# the HTTP helpers and the VRAM snapshots
# --------------------------------------------------------------------------------

# http <method> <path> <out file> [json body] [max-time s] -> the status code on
# stdout (000 when curl itself failed), the body in the file.
http() {
  local method=$1 path=$2 out=$3 body=${4-} secs=${5:-120} code
  local args=(-sS --max-time "$secs" -o "$out" -w '%{http_code}'
    -X "$method" "http://127.0.0.1:$PORT$path")
  [[ -n $body ]] && args+=(-H 'Content-Type: application/json' -d "$body") || true
  code=$(curl "${args[@]}" 2>>"$SINK") || true
  printf '%s\n' "${code:-000}"
}

# The request bodies, written by json.dumps so an --alias with a quote or a
# backslash reaches the engine as the one model name it is - a hand-made string
# would break there. python3 is a prereq, so no jq fallback is needed.
#   request_body <user content> <max_tokens> [stream]
request_body() {
  python3 - "$ALIAS" "$1" "$2" "${3-}" <<'PY'
import json
import sys

body = dict(model=sys.argv[1],
            messages=[{"role": "user", "content": sys.argv[2]}],
            max_tokens=int(sys.argv[3]),
            # Qwen4-35B-A3B thinks by default, and a 16-token chat would be
            # spent on reasoning. This is the off switch flowtilla's request
            # reader honours (`reasoning_of`,
            # crates/flowtilla-api/src/openai/request.rs).
            chat_template_kwargs={"enable_thinking": False})
if sys.argv[4] == "stream":
    body["stream"] = True
print(json.dumps(body))
PY
}

# The body of POST /v1/unload, the same rule for the alias.
unload_body() {
  python3 - "$ALIAS" <<'PY'
import json
import sys

print(json.dumps({"model": sys.argv[1]}))
PY
}

# How a step says what the server answered, so a FAIL line carries the body.
body_of() {
  if [[ ! -f $1 ]]; then
    printf 'no body'
    return 0
  fi
  tr '\n' '|' <"$1" | cut -c1-300
}

log_tail() {
  [[ -f $WORK/flowtilla.log ]] || {
    printf 'no flowtilla.log'
    return 0
  }
  tail -c 400 "$WORK/flowtilla.log" 2>>"$SINK" | tr '\n' '|'
}


# --------------------------------------------------------------------------------
# 1. start: boot flowtilla on the config and wait for the model to read loaded
# --------------------------------------------------------------------------------

# What "loaded" means here, from the routes
# (crates/flowtilla-server/src/routes/status.rs):
#   - GET /v1/models lists ids only: it carries no state.
#   - GET /v1/status does have a `loaded` figure, but the whole state half is
#     printed only when the model has engine facts, and the binary leaves
#     `ServerConfig::engine_facts` at the default `no_facts`
#     (crates/flowtilla-server/src/routes/mod.rs; main.rs sets no facts), so
#     /v1/status answers just `{"service", "model"}`.
#   - GET /metrics answers the core's own state word per model: each row of
#     its `models` list is `{"id": <alias>, "object": "model", ..., "status":
#     {"value": <word>}, ...}` - a row captured from a live server reads
#     `{"id": "deepseek-v4.1-flash", "object": "model", "created": 1797529301,
#     "owned_by": "basalt", "status": {"value": "loaded"}, "asleep": false,
#     "meta": {"n_ctx": 716800}}` - the word one of `ModelValue::as_str`
#     (crates/flowtilla-router/src/core/types.rs): "loaded" once the model is
#     up, "loading" while it comes up, "failed" if it was refused.
# So the wait is: GET /health 200 (the start-up 503 while the registration
# runs, 200 once a model is shown) AND the model's /metrics row - the one
# whose "id" is the alias - reading status.value "loaded". The same pair the
# LC5 boot test polls. The row rule lives in metrics_loaded above, before the
# self-test dispatch, so the self-test's st_loaded can call it.

health_and_metrics_loaded() {
  local code
  code=$(http GET /health "$WORK/health.body" "" 10)
  [[ $code == 200 ]] || return 1
  http GET /metrics "$WORK/metrics.body" "" 10 >>"$SINK" || return 1
  metrics_loaded "$WORK/metrics.body" "$ALIAS"
}

STARTED=0
if ((FAILED == 0)); then
  if vram_snapshot "$WORK/vram-before.raw" "$VRAM_BEFORE"; then
    VRAM_READY=1
  else
    NO_VRAM_BASELINE=1
    fail vram_before "nvidia-smi did not answer (see $SINK)"
  fi
fi

if ((FAILED == 0)); then
  # flowtilla keeps its own RAM ledger at $XDG_CACHE_HOME/flowtilla/
  # ram-needs.json and the child logs in the `logs` dir beside it
  # (crates/flowtilla-server/src/startup/hooks.rs:94-124,
  # crates/flowtilla-server/src/main.rs:203-209); an absolute XDG_CACHE_HOME is
  # the form the lookup accepts, and $WORK is absolute from the argument
  # parsing. Without it both would land in $HOME/.cache of the job.
  #
  # The scope: `systemd-run --user --scope` puts itself into a new transient
  # scope and then execs the command, so `$!` is flowtilla's own pid, this
  # script's child (`wait` answers its exit code), and every process it starts
  # stays in the scope. The unit name is unique to this run.
  #
  # The Basalt engine binary goes on the command line as `--engine-bin`: the
  # config file refuses `server.engine-bin`, so a Basalt model needs the engine
  # by path there (crates/flowtilla-server/src/main.rs:2225-2233), the way the
  # canary and flowtilla-live pass it.
  unit="basalt-smoke-$(date +%Y%m%d-%H%M%S)-$$.scope"
  # A unit of that name already loaded is somebody else's: never adopted,
  # never stopped by this run's cleanup (review L2).
  load=$(systemctl --user show -p LoadState --value "$unit" 2>>"$SINK") || load="unknown"
  if [[ $load != not-found ]]; then
    fail start "the unit name $unit is already in use (LoadState $load): not starting"
  else
  XDG_CACHE_HOME="$WORK/cache" \
    systemd-run --user --scope "${SR_NOEXPAND[@]}" --unit="$unit" --collect -q -- \
    "$FLOWTILLA" --config "$WORK/config.json" --engine-bin "$BASALT" \
    --host 127.0.0.1 --port "$PORT" \
    >"$WORK/flowtilla.log" 2>&1 &
  FLOWTILLA_PID=$!

  # The pid is flowtilla's only when the scope lists it (5 s at most).
  listed=1
  for ((n = 0; n < 50; n++)); do
    listed=0
    in_scope "$unit" "$FLOWTILLA_PID" || listed=$?
    ((listed == 0)) && break
    sleep 0.1
  done
  # The cleanup stops the unit by name only once it is provably this run's:
  # our own child's pid is listed in it. A start that never got there leaves
  # SCOPE unset, so a failed start never stops a unit that is not ours.
  ((listed == 0)) && SCOPE=$unit
  if ((listed != 0)); then
    fail start "pid $FLOWTILLA_PID is not listed in the scope $unit (it reads $SCOPE_STATE: ${SCOPE_PIDS[*]-}): $(log_tail)"
  else
    # 900 s is flowtilla's own bound of a big Basalt pack's first load
    # (ENGINE_READY_S, crates/flowtilla-engine/src/bounds.rs), so the smoke
    # waits as long as flowtilla itself does; the poll step is 2 s. An unknown
    # read keeps the poll going: only a read that proves flowtilla gone ends
    # it early.
    loaded_at=0
    deadline=$((SECONDS + 900))
    while ((SECONDS < deadline)); do
      alive=0
      in_scope "$SCOPE" "$FLOWTILLA_PID" || alive=$?
      ((alive == 1)) && break
      if health_and_metrics_loaded; then
        loaded_at=1
        break
      fi
      sleep 2
    done

    if ((loaded_at == 1)); then
      if ((VRAM_READY == 1)) && ! vram_snapshot "$WORK/vram-loaded.raw" "$VRAM_LOADED"; then
        VRAM_READY=0
        fail vram_loaded "nvidia-smi did not answer (see $SINK)"
      fi
      # Per-process VRAM at the loaded moment, for the vram_card/vram_back
      # attribution; a failure here only sends those checks to their
      # whole-card fallback, it does not fail the start.
      if ((VRAM_READY == 1)) && vram_apps_snapshot "$WORK/vram-loaded.apps"; then
        VRAM_LOADED_APPS_OK=1
      fi
      # The engine child is in the scope beside flowtilla: the unload and
      # stop steps look for it there.
      scope_read "$SCOPE"
      if [[ $SCOPE_STATE != procs ]] || ((${#SCOPE_PIDS[@]} < 2)); then
        fail start "the model reads loaded but the scope $SCOPE holds no engine process beside flowtilla ($SCOPE_STATE: ${SCOPE_PIDS[*]-})"
      else
        # The run's processes, from the scope's own list - the same source
        # the unload/stop steps read - saved for the VRAM attribution, with
        # each pid's start time. Attribution is recorded trusted only when
        # the loaded snapshot SEEN the run on --gpu; vram_back uses this
        # decision, not a fresh guess after the unload.
        : >"$WORK/vram-run-pids.txt"
        record_run_pids "$WORK/vram-run-pids.txt" || true
        if ((VRAM_LOADED_APPS_OK == 1)) && [[ -s $WORK/vram-run-pids.txt ]] \
           && vram_attribution_trusted "$WORK/vram-run-pids.txt" "$WORK/vram-loaded.apps" "$GPU"; then
          VRAM_ATTRIB=trusted
        elif ((VRAM_LOADED_APPS_OK == 1)); then
          VRAM_ATTRIB=no-visible
        else
          VRAM_ATTRIB=cannot-list
        fi
        printf '%s\n' "$VRAM_ATTRIB" >"$WORK/vram-attrib.state"
        pass start
        STARTED=1
      fi
    elif ((alive == 1)); then
      fail start "flowtilla (pid $FLOWTILLA_PID) left its scope before the model loaded: $(log_tail)"
    else
      fail start "no loaded model within 900 s: health body [$(body_of "$WORK/health.body")] metrics body [$(body_of "$WORK/metrics.body")]"
    fi
  fi
  fi
else
  if ((NO_VRAM_BASELINE == 1)); then
    fail start "not reached: no VRAM baseline"
  else
    fail start "not reached"
  fi
fi

# --------------------------------------------------------------------------------
# 2. chat: a non-streaming completion answers with content
# --------------------------------------------------------------------------------

if ((STARTED == 1)); then
  code=$(http POST /v1/chat/completions "$WORK/chat.body" \
    "$(request_body "Reply with the single word ready." 16)" 120)
  if [[ $code != 200 ]]; then
    fail chat "HTTP $code: $(body_of "$WORK/chat.body")"
  elif ! python3 - "$WORK/chat.body" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
    answer = json.load(handle)
content = answer["choices"][0]["message"]["content"]
raise SystemExit(0 if content and content.strip() else 1)
PY
  then
    fail chat "HTTP 200 with empty choices[0].message.content: $(body_of "$WORK/chat.body")"
  else
    pass chat
  fi
else
  fail chat "not reached"
fi

# --------------------------------------------------------------------------------
# 3. stream: SSE frames, ending with [DONE]
# --------------------------------------------------------------------------------

if ((STARTED == 1)); then
  code=$(http POST /v1/chat/completions "$WORK/stream.body" \
    "$(request_body "Count from one to five." 64 stream)" 120)
  if [[ $code != 200 ]]; then
    fail stream "HTTP $code: $(body_of "$WORK/stream.body")"
  elif ! stream_body_ok "$WORK/stream.body"; then
    fail stream "no token data: frame followed by a final 'data: [DONE]': $(body_of "$WORK/stream.body")"
  else
    pass stream
  fi
else
  fail stream "not reached"
fi

# --------------------------------------------------------------------------------
# 4. cancel: a stream the client stops reading leaves the engine usable
# --------------------------------------------------------------------------------

if ((STARTED == 1)); then
  # The client hangs up on the first frame: curl's own bound cuts the transfer
  # (exit 28), which is the cancellation the adapter has to survive. A stream
  # that got through its whole answer inside the bound - curl exit not 28, or a
  # `data: [DONE]` among the frames that were written - never met a hang-up, so
  # it cannot test the cancellation; 8000 tokens is what keeps a real answer
  # from fitting into the 5 s.
  curl_code=0
  curl -sS -N --max-time 5 \
    -o "$WORK/cancel.body" -w '%{http_code}' \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d "$(request_body "Write a very long story." 8000 stream)" \
    >"$WORK/cancel.code" 2>>"$SINK" || curl_code=$?
  if ((curl_code != 28)) || grep -q 'data: \[DONE\]' "$WORK/cancel.body" 2>>"$SINK"; then
    fail cancel "the stream ended before the client hung up: cancellation not tested (curl exit $curl_code, HTTP $(cat "$WORK/cancel.code" 2>>"$SINK" || true)): $(body_of "$WORK/cancel.body")"
  elif ! grep -q '^data:' "$WORK/cancel.body" 2>>"$SINK"; then
    fail cancel "the cut stream never produced a data: frame (HTTP $(cat "$WORK/cancel.code" 2>>"$SINK" || true)): $(body_of "$WORK/cancel.body")"
  else
    # Within 10 s of the hang-up a new short chat has to answer 200.
    again=0
    deadline=$((SECONDS + 10))
    while ((SECONDS < deadline)); do
      code=$(http POST /v1/chat/completions "$WORK/after-cancel.body" \
        "$(request_body "Reply with the single word ok." 8)" \
        "$((deadline - SECONDS > 1 ? deadline - SECONDS : 1))")
      [[ $code == 200 ]] && {
        again=1
        break
      } || true
      sleep 1
    done
    if ((again == 1)); then
      pass cancel
    else
      fail cancel "no 200 chat within 10 s of the cancel (last HTTP $code): $(body_of "$WORK/after-cancel.body")"
    fi
  fi
else
  fail cancel "not reached"
fi

# --------------------------------------------------------------------------------
# 5. unload: /v1/unload stops the Basalt engine, and the VRAM comes back
# --------------------------------------------------------------------------------

# The body of POST /v1/unload (crates/flowtilla-server/src/routes/control.rs:166-176
# `v1_unload` -> `target_model`, control.rs:201-212): the model is the string
# under the JSON key "model" - `{"model": "<alias>"}` - and a name nothing
# answers to is the 404. The alias is what /v1/models lists
# (crates/flowtilla-server/src/routes/status.rs:95-105).
if ((STARTED == 1)); then
  # Just before the unload: re-read the scope and union any pid that arrived
  # after the load snapshot (a worker, a restarted engine) into the run-pid
  # file, so vram_back can blame it. A non-procs read leaves the file alone.
  scope_read "$SCOPE"
  if [[ $SCOPE_STATE == procs ]]; then
    record_run_pids "$WORK/vram-run-pids.txt" || true
  fi
  code=$(http POST /v1/unload "$WORK/unload.body" "$(unload_body)" 60)
  if [[ $code != 200 ]]; then
    fail unload "HTTP $code: $(body_of "$WORK/unload.body")"
  else
    # The engine is gone when the scope holds flowtilla alone; an unknown
    # read or flowtilla gone too is no pass.
    gone=0
    deadline=$((SECONDS + 60))
    while ((SECONDS < deadline)); do
      left=0
      only_main_left "$SCOPE" "$FLOWTILLA_PID" || left=$?
      if ((left == 0)); then
        gone=1
        break
      fi
      sleep 2
    done
    if ((gone == 0)); then
      fail unload "the scope $SCOPE does not hold flowtilla alone 60 s after the unload ($SCOPE_STATE: ${SCOPE_PIDS[*]-})"
    else
      pass unload
    fi
  fi

  if ((VRAM_READY == 1)) && vram_snapshot "$WORK/vram-after.raw" "$VRAM_AFTER"; then
    if raised=$(vram_raised "$VRAM_BEFORE" "$VRAM_LOADED" 2>>"$SINK"); then
      if raised_has_card "$raised" "$GPU"; then
        pass vram_load
      else
        fail vram_load "card $GPU did not rise by more than 1024 MiB on the load (raised cards: $raised)"
      fi
      if ((VRAM_LOADED_APPS_OK == 1)) && [[ -s $WORK/vram-run-pids.txt ]]; then
        if only=$(vram_one_card "$VRAM_BEFORE" "$VRAM_LOADED" "$GPU" "$WORK/vram-run-pids.txt" "$WORK/vram-loaded.apps"); then
          pass vram_card
          printf '%s\n' "$only"
        else
          fail vram_card "$only"
        fi
      elif only=$(vram_one_card "$VRAM_BEFORE" "$VRAM_LOADED" "$GPU"); then
        pass vram_card
        printf '%s\n' "$only"
      else
        fail vram_card "$only"
      fi
      if [[ -s $WORK/vram-run-pids.txt ]] && back=$(vram_back_wait "$VRAM_BEFORE" "$VRAM_LOADED" "$WORK/vram-after.raw" "$VRAM_AFTER" "$raised" "$WORK/vram-run-pids.txt" "$WORK/vram-after.apps" "$GPU" "$VRAM_ATTRIB"); then
        pass vram_back
        printf '%s\n' "$back"
      elif [[ -s $WORK/vram-run-pids.txt ]]; then
        fail vram_back "$back"
      elif back=$(vram_back_wait "$VRAM_BEFORE" "$VRAM_LOADED" "$WORK/vram-after.raw" "$VRAM_AFTER" "$raised"); then
        pass vram_back
        printf '%s\n' "$back"
      else
        fail vram_back "$back"
      fi
    else
      fail vram_load "$raised"
      fail vram_card "no card rose by more than 1024 MiB, so the engine is not on card $GPU either"
      fail vram_back "no card of the load was identified, so none can come back"
    fi
  else
    fail vram_load "the VRAM snapshots are incomplete (see the vram_before/vram_loaded steps and $SINK)"
    fail vram_card "the VRAM snapshots are incomplete (see the vram_before/vram_loaded steps and $SINK)"
    fail vram_back "the VRAM snapshots are incomplete (see the vram_before/vram_loaded steps and $SINK)"
  fi
else
  fail unload "not reached"
  fail vram_load "not reached"
  fail vram_card "not reached"
  fail vram_back "not reached"
fi

# --------------------------------------------------------------------------------
# 6. stop: SIGTERM ends flowtilla cleanly and takes the Basalt engine with it
# --------------------------------------------------------------------------------

if ((STARTED == 1)); then
  # The SIGTERM goes to flowtilla's pid only after reading it in the scope's
  # own list just now: membership in this run's unique cgroup is the identity
  # check (a recycled pid would sit in somebody else's cgroup).
  listed=0
  in_scope "$SCOPE" "$FLOWTILLA_PID" || listed=$?
  if ((listed != 0)); then
    fail stop "flowtilla (pid $FLOWTILLA_PID) is not in its scope before the SIGTERM ($SCOPE_STATE: ${SCOPE_PIDS[*]-}): $(log_tail)"
  else
    kill -TERM "$FLOWTILLA_PID" 2>>"$SINK" || true
    deadline=$((SECONDS + 30))
    while ((SECONDS < deadline)); do
      listed=0
      in_scope "$SCOPE" "$FLOWTILLA_PID" || listed=$?
      ((listed == 1)) && break
      sleep 1
    done
    if ((listed != 1)); then
      fail stop "flowtilla (pid $FLOWTILLA_PID) still in its scope 30 s after SIGTERM ($SCOPE_STATE): $(log_tail)"
    else
      rc=0
      wait "$FLOWTILLA_PID" 2>>"$SINK" || rc=$?
      # Nothing left: the scope reads empty within 30 s (unknown fails).
      empty=0
      for ((n = 0; n < 60; n++)); do
        if scope_empty "$SCOPE"; then
          empty=1
          break
        fi
        sleep 0.5
      done
      if ((rc != 0)); then
        fail stop "flowtilla ended by SIGTERM with code $rc, not 0: $(log_tail)"
      elif ((empty == 0)); then
        fail stop "the scope $SCOPE still reads $SCOPE_STATE 30 s after flowtilla ended: ${SCOPE_PIDS[*]-}"
      else
        pass stop
      fi
    fi
  fi
else
  fail stop "not reached"
fi

# --------------------------------------------------------------------------------
# the summary
# --------------------------------------------------------------------------------

printf '\n%-12s %s\n' "STEP" "RESULT"
for index in "${!STEPS[@]}"; do
  printf '%-12s %s\n' "${STEPS[$index]}" "${RESULTS[$index]}"
done
printf '\nlogs: %s\n' "$WORK"
printf '  flowtilla     %s\n' "$WORK/flowtilla.log"
printf '  child logs    %s\n' "$WORK/cache/flowtilla/logs"
printf '  config        %s\n' "$WORK/config.json"
printf '  responses     %s\n' "$WORK/chat.body, $WORK/stream.body, $WORK/cancel.body, $WORK/unload.body"
printf '  vram rows     %s\n' "$WORK/vram-before.rows, $WORK/vram-loaded.rows, $WORK/vram-after.rows"
printf '  curl stderr   %s\n' "$SINK"

if ((FAILED == 1)); then
  exit 1
fi
exit 0
