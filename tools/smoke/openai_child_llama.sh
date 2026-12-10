#!/usr/bin/env bash
# =============================================================================
# tools/smoke/openai_child_llama.sh - the real-GPU smoke test of flowtilla's
# generic `openai_child` adapter against llama.cpp's `llama-server`
# (docs/plan.md §6 LC5: "smoke checklist: load, stream, cancel, unload").
#
# What it checks, in order, one `PASS <step>` / `FAIL <step>: <why>` line each:
#   start      flowtilla boots on the one-profile `--config`, loads the gguf on
#              the child the profile launches, and says so over HTTP.
#   chat       a non-streaming POST /v1/chat/completions answers with content.
#   stream     the same with "stream": true answers `data:` frames: at least
#              one token frame, then `data: [DONE]` last.
#   cancel     a long stream cut by the client leaves the engine usable: within
#              10 s a new short chat answers 200 again.
#   unload     POST /v1/unload stops the llama-server child (found through the
#              session of the flowtilla pid - no pattern match, no parentage
#              alone, anywhere).
#   vram_load  some card's used memory rose by more than 1024 MiB on the load;
#              those are "the engine's cards".
#   vram_card  no card other than the `--gpu` one rose by more than 1024 MiB on
#              the load: the engine sits on the reserved card alone.
#   vram_back  after the unload every one of those cards is back within
#              512 MiB of its reading before the start.
#   stop       SIGTERM ends flowtilla with code 0 within 30 s and takes the
#              llama-server child with it.
# Before them the three preflight steps of their own: `prereq` (the tools and
# the three paths), `port` (the free loopback port) and `config` (the writer of
# <work>/config.json). A failed step marks the run bad and the steps after it
# report "not reached"; the run still walks to its cleanup and its summary.
#
# `--self-test` runs the process guards and the stream check on their own, with
# no GPU, flowtilla or llama-server: the checks run on `sleep` processes the
# self-test starts under its own `setsid` (see st_main below).
#
# It loads a real model onto a real card, so it is NOT run on a workstation:
# the GPU session runs it as a queue job, and the job's card is the `--gpu` the
# script has to be given - the same card goes to both sides of the call:
#
#   gpujob.sh 1 flowtilla-ls1 tools/smoke/openai_child_llama.sh \
#     --gpu 1 \
#     --flowtilla target/release/flowtilla \
#     --llama-server <llama.cpp build>/bin/llama-server \
#     --model <a .gguf> [--alias NAME] [--work DIR]
#
# Nothing but the profile places the engine: the openai_child adapter hands the
# spawner an EMPTY `cuda_order` on purpose, so the supervisor sets the child no
# CUDA_VISIBLE_DEVICES of its own and the child sees every live card unless the
# profile's `env` names them (crates/flowtilla-engine/src/openai_child/
# backend.rs:446-451). So the profile env carries
# `[["CUDA_DEVICE_ORDER","PCI_BUS_ID"],["CUDA_VISIBLE_DEVICES","{cards}"]]` and
# the model entry books the reserved card as its "gpu" - card 0 without it,
# which may well be the live router's card (`first_card`,
# crates/flowtilla-server/src/main.rs:519-529); `--gpu` is required. A
# CUDA_VISIBLE_DEVICES already in this script's environment must be empty or
# exactly `--gpu`: another card says the job reserved a card other than the one
# being booked. A `--gpu` that is missing, is no card number, or names a card
# nvidia-smi does not list is an argument error: exit 2 with the reason, before
# any step and before the work dir is made.
#
# The three paths are required and no default names a machine path; the script
# builds nothing and takes the binaries as they come. It needs python3, curl,
# nvidia-smi and setsid on PATH, reads the cards nvidia-smi lists (no card count,
# index or device is assumed - `--gpu` is only checked against that list), and
# talks to flowtilla on one free loopback port picked at run time. Binding port
# 0 gets a port nothing listens on; --avoid-port lets a caller rule out ports it
# wants kept free, e.g. ones a server may bind later. llama-server's own port is
# not picked here: the profile's `{port}` is filled by flowtilla's launcher.
# =============================================================================

set -euo pipefail

# --------------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------------

usage() {
  cat <<'EOF'
usage: openai_child_llama.sh --gpu CARD
                             --flowtilla <flowtilla binary>
                             --llama-server <llama-server binary>
                             --model <path to a .gguf>
                             [--alias NAME (default: smoke)]
                             [--work DIR (default: logs/tmp/smoke-<date>)]
                             [--avoid-port N (repeatable, default: none)]

The real-GPU smoke test of the openai_child adapter on llama-server. Run it on
the GPU host through the job queue (it loads a model onto a card), and give the
job's card to the script too - the same card on both sides:

  gpujob.sh 1 flowtilla-ls1 tools/smoke/openai_child_llama.sh \
    --gpu 1 \
    --flowtilla target/release/flowtilla \
    --llama-server <llama.cpp build>/bin/llama-server --model <a .gguf>

CARD is the physical card index as nvidia-smi numbers it, the one gpujob.sh
reserved; it must be a card nvidia-smi lists. The model entry is written with
it, and the profile's env renders it into the child's CUDA_VISIBLE_DEVICES -
the openai_child adapter sets no cards itself. A CUDA_VISIBLE_DEVICES already
set in this script's environment must be empty or exactly CARD.

Needs python3, curl, nvidia-smi and setsid on PATH. Builds nothing. flowtilla
listens on a free loopback port picked at run time: binding port 0 gets a port
nothing listens on, and --avoid-port lets a caller rule out ports it wants kept
free, e.g. ones a server may bind later.

--self-test runs the process guards and the stream check on their own, with no
GPU, no flowtilla and no llama-server: sleep processes the self-test starts
under its own setsid show that a pid whose start time no longer matches gets no
signal, that a matching one is signalled, that the session-id scan still finds
a child whose parent was killed first, and that a lone `data: [DONE]` is
rejected. It takes no other argument and exits 0 only when all four checks
pass.
EOF
}

FLOWTILLA=""
LLAMA_SERVER=""
MODEL=""
GPU=""
ALIAS="smoke"
WORK=""
AVOID_PORTS=()
SELF_TEST=0

while (($# > 0)); do
  case "$1" in
    --flowtilla) FLOWTILLA=${2-}; shift 2 ;;
    --llama-server) LLAMA_SERVER=${2-}; shift 2 ;;
    --model) MODEL=${2-}; shift 2 ;;
    --gpu) GPU=${2-}; shift 2 ;;
    --alias) ALIAS=${2-}; shift 2 ;;
    --work) WORK=${2-}; shift 2 ;;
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
# process identity: the one helper that may ever signal, and the session scan
# --------------------------------------------------------------------------------

# This script runs on a shared machine: a pid it recorded can be recycled by
# the kernel into somebody else's process the moment the original dies, so no
# pid is ever signalled on the strength of its number alone. Every process this
# script starts is remembered by its pid AND its start time - field 22 of
# /proc/<pid>/stat, the clock ticks at boot of the process - and the only kill
# in the whole script, signal_if_ours below, re-reads that field before it
# signals and skips the pid when it no longer matches.

# The comm field of /proc/<pid>/stat can hold spaces and parentheses, so the
# fields after it are parsed after the LAST ')', never by splitting the line:
# everything from the state (field 3) on, one word per field.
stat_after_comm() {
  local stat
  # Self-test hook only (st_h): a forced read failure for one pid. Unset in a
  # real run.
  if [[ -n ${ST_FAIL_READ_PID-} && $1 == "$ST_FAIL_READ_PID" ]]; then
    return 1
  fi
  stat=$(cat "/proc/$1/stat" 2>>"$SINK") || return 1
  printf '%s\n' "${stat##*') '}"
}

# proc_field <pid> <n>: field n of /proc/<pid>/stat, counted as man 5 proc
# counts it (comm included). Field 3 is the state, 4 the ppid, 6 the session
# id, 22 the start time in clock ticks since boot.
proc_field() {
  local pid=$1 field=$2 rest
  local -a words
  rest=$(stat_after_comm "$pid") || return 1
  read -ra words <<<"$rest"
  # rest starts at field 3, so field n is word n-3 of it.
  printf '%s\n' "${words[field - 3]-}"
}

proc_start() { proc_field "$1" 22; }

# proc_argv0 <pid>: argv[0] of the process; empty when it has no cmdline (a
# zombie, a kernel thread) - and then it is not ours to signal either.
proc_argv0() {
  local cmd
  cmd=$(cat "/proc/$1/cmdline" 2>>"$SINK" | tr '\0' '\n') || return 1
  printf '%s\n' "${cmd%%$'\n'*}"
}

# The argv[0] basenames this script may ever signal: the basenames of
# --flowtilla and --llama-server, set once their paths are resolved below, and
# in the self-test the processes the self-test itself starts.
OURS_NAMES=""

# is_ours <pid> <start>: the process of <pid> is the one that started at
# <start> and its argv[0] names one of OURS_NAMES. A pid that died, was
# recycled, or belongs to somebody else fails here - the script must never
# signal it.
is_ours() {
  local pid=$1 start=${2-} now name base
  [[ -n $pid && -n $start ]] || return 1
  now=$(proc_start "$pid") || return 1
  [[ $now == "$start" ]] || return 1
  name=$(proc_argv0 "$pid") || return 1
  [[ -n $name ]] || return 1
  base=${name##*/}
  case " $OURS_NAMES " in
    *" $base "*) return 0 ;;
  esac
  return 1
}

# running <pid> <start>: the recorded process is NOT provably gone. It is gone
# only when /proc/<pid> does not exist (ENOENT), when the pid now names a
# process with another start time (ours ended and the number was reused), or
# when it is a zombie (dead, only unreaped). Any OTHER failed read of a
# /proc/<pid> that exists is "unknown" and counts as still there: a check that
# passes on "no member left" must never pass because a read failed. Signalling
# is a separate question - signal_if_ours still needs is_ours (start time and
# argv[0]) and skips anything it cannot prove.
running() {
  local pid=$1 start=${2-} now state
  [[ -n $pid && -n $start ]] || return 1
  [[ -e /proc/$pid ]] || return 1
  if ! now=$(proc_start "$pid" 2>>"$SINK"); then
    [[ -e /proc/$pid ]] || return 1
    printf 'running: pid %s: /proc read failed while the dir exists - unknown, counted as there\n' "$pid" >>"$SINK"
    return 0
  fi
  [[ $now == "$start" ]] || return 1
  if ! state=$(proc_field "$pid" 3 2>>"$SINK"); then
    [[ -e /proc/$pid ]] || return 1
    return 0
  fi
  [[ $state != Z ]]
}

# signal_if_ours <SIG> <pid> <start>: the ONE kill of this script - every
# signal it ever sends goes through here. It signals only when the pid is
# still the process of the recorded start time with an argv[0] of OURS_NAMES
# (is_ours); anything else is logged to $SINK and skipped, never signalled.
# <SIG> is a signal name or number (TERM, KILL).
signal_if_ours() {
  local sig=$1 pid=$2 start=$3
  if is_ours "$pid" "$start"; then
    kill "-$sig" "$pid" 2>>"$SINK" || true
    printf 'signal_if_ours: %s -> pid %s (start %s)\n' \
      "$sig" "$pid" "$start" >>"$SINK" || true
  else
    printf 'signal_if_ours: SKIP %s -> pid %s: not ours (recorded start %s, current start %s)\n' \
      "$sig" "$pid" "$start" \
      "$(proc_start "$pid" 2>>"$SINK" || printf 'gone')" >>"$SINK" || true
  fi
  return 0
}

# session_members <sid>: every pid whose session id (field 6 of its stat) is
# <sid>. Parentage is not consulted here: a child re-parented to init after
# its parent died keeps its session id, and a ppid says nothing about whose
# process a pid is.
session_members() {
  local sid=$1 dir pid stat rest
  local -a fields
  for dir in /proc/[0-9]*; do
    pid=${dir#/proc/}
    stat=$(cat "$dir/stat" 2>>"$SINK") || continue
    rest=${stat##*') '}
    read -ra fields <<<"$rest"
    # rest starts at field 3, so the session (field 6) is word 3 of it.
    if [[ ${fields[3]-} == "$sid" ]]; then
      printf '%s\n' "$pid"
    fi
  done
  return 0
}

# record_session: adopt into CHILD_PIDS/CHILD_STARTS every live member of
# flowtilla's session that is not recorded yet: its start time must not predate
# flowtilla's own (a member of the session cannot have started before the
# session leader), and its argv[0] must name one of OURS_NAMES. This is how a
# child re-parented after flowtilla's own death is still found - and at the
# cleanup still signalled - never by parentage alone.
# same_process <pid> <start>: <pid> is still the process that started at
# <start> - alive or an unreaped zombie (a zombie has no argv[0] but keeps its
# pid, its start time and its session id). Pid plus start time names one
# process for the life of the machine, so this is the identity test for
# reading ids OFF a pid, where is_ours (which also wants an argv[0]) is the
# test for signalling it.
same_process() {
  local now
  [[ -n ${1-} && -n ${2-} ]] || return 1
  now=$(proc_start "$1" 2>>"$SINK") || return 1
  [[ $now == "$2" ]]
}

# session_still_ours: flowtilla's session id (== its pid) is not a stranger's.
# Bash reaps a finished background job on its own, so a dead flowtilla does
# not stay a zombie that pins its pid. What pins it: the kernel never hands out
# a pid number that an existing process still uses as its session or group id,
# so while any member of flowtilla's session lives, nobody else can get that
# number or start a session with it. The id is therefore still ours when
#   - flowtilla itself is still the recorded process (alive or a zombie), or
#   - a recorded child is still its recorded process AND still in that session,
#   - or no process at all holds the pid now (the leader is gone; any member
#     still in the session was ours).
# A DIFFERENT process holding the pid means the number was reused: refused.
# Residual, documented: a stranger that got the pid after every one of our
# members was gone, called setsid, and then exited itself leaving members of
# its own named like our binaries - needs pid reuse, a setsid and our binary
# names together.
session_still_ours() {
  local i
  [[ -n $FLOWTILLA_PID && -n $FLOWTILLA_START ]] || return 1
  same_process "$FLOWTILLA_PID" "$FLOWTILLA_START" && return 0
  for ((i = 0; i < ${#CHILD_PIDS[@]}; i++)); do
    if same_process "${CHILD_PIDS[$i]}" "${CHILD_STARTS[$i]}" &&
      [[ $(proc_field "${CHILD_PIDS[$i]}" 6 2>>"$SINK") == "$FLOWTILLA_PID" ]]; then
      return 0
    fi
  done
  [[ ! -e /proc/$FLOWTILLA_PID ]]
}

record_session() {
  local pid start name base i
  [[ -n $FLOWTILLA_PID && -n $FLOWTILLA_START ]] || return 0
  # Never read members off a session id that may have been reused.
  session_still_ours || return 0
  while read -r pid; do
    [[ -n $pid ]] || continue
    [[ $pid == "$FLOWTILLA_PID" ]] && continue
    start=$(proc_start "$pid" 2>>"$SINK") || continue
    ((10#$start >= 10#$FLOWTILLA_START)) 2>>"$SINK" || continue
    for ((i = 0; i < ${#CHILD_PIDS[@]}; i++)); do
      if [[ ${CHILD_PIDS[$i]} == "$pid" ]]; then
        break
      fi
    done
    if ((i < ${#CHILD_PIDS[@]})); then
      continue
    fi
    name=$(proc_argv0 "$pid" 2>>"$SINK") || continue
    base=${name##*/}
    case " $OURS_NAMES " in
      *" $base "*) ;;
      *) continue ;;
    esac
    CHILD_PIDS+=("$pid")
    CHILD_STARTS+=("$start")
  done < <(session_members "$FLOWTILLA_PID")
  return 0
}

# wait_session_leader <pid> <argv0 basename>: poll every 0.1 s, 2 s at most,
# until <pid> leads its own session (field 6 == pid) and its argv[0] basename
# is the one given - the state right after `setsid PROGRAM &` has exec'd.
# Answers nothing: the callers check field 6 themselves and fail when it never
# came.
wait_session_leader() {
  local pid=$1 want=$2 n name
  for ((n = 0; n < 20; n++)); do
    name=$(proc_argv0 "$pid" 2>>"$SINK") || name=""
    if [[ $(proc_field "$pid" 6 2>>"$SINK") == "$pid" && ${name##*/} == "$want" ]]; then
      return 0
    fi
    sleep 0.1
  done
  return 0
}

# session_child_of <wrapper pid> <argv0 basename>: the pid of the child of a
# LIVE `setsid --fork --wait` wrapper that leads its own session (field 6 ==
# its pid) and has exec'd the named program; empty when there is none (yet).
# The wrapper is this script's own child and waits for that child, so the
# child's parent is the wrapper for its whole life: the lookup reads the
# wrapper's own children list, never a system-wide guess.
session_child_of() {
  local wrapper=$1 want=$2 file kid name
  for file in /proc/"$wrapper"/task/*/children; do
    [[ -r $file ]] || continue
    for kid in $(cat "$file" 2>>"$SINK"); do
      name=$(proc_argv0 "$kid" 2>>"$SINK") || continue
      if [[ $(proc_field "$kid" 6 2>>"$SINK") == "$kid" && ${name##*/} == "$want" ]]; then
        printf '%s\n' "$kid"
        return 0
      fi
    done
  done
  return 0
}

# start_session_child <wrapper start> <argv0 basename>: after
# `setsid --fork --wait PROGRAM ... &` (the wrapper's pid in SETSID_PID), poll
# 5 s at most for the session-leading child and set FLOWTILLA_PID to it. The
# fork is deliberate: setsid then never decides on its own whether to fork,
# the wrapper stays our child while the program lives (and `wait` on it
# answers the program's own exit code), and the program is provably the
# wrapper's child - pid == sid is then asserted by the caller.
start_session_child() {
  local want=$1 n kid
  FLOWTILLA_PID=""
  for ((n = 0; n < 50; n++)); do
    kid=$(session_child_of "$SETSID_PID" "$want")
    if [[ -n $kid ]]; then
      FLOWTILLA_PID=$kid
      return 0
    fi
    sleep 0.1
  done
  return 0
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

# --------------------------------------------------------------------------------
# the self-test: the guards and the stream check on processes of its own
# --------------------------------------------------------------------------------

# `--self-test` runs without a GPU, flowtilla or llama-server: it starts `sleep`
# processes under its own `setsid` and exercises signal_if_ours, the session
# scan and stream_body_ok on them. It signals only pids it started itself, each
# verified the same way (is_ours), and leaves nothing running.

ST_PIDS=()
ST_STARTS=()
ST_PID=""
ST_PASSES=0
ST_FAILS=0
ST_FAILED=0

st_ok() {
  printf 'PASS %s\n' "$1"
  ST_PASSES=$((ST_PASSES + 1))
}

st_bad() {
  printf 'FAIL %s\n' "$1"
  ST_FAILS=$((ST_FAILS + 1))
  ST_FAILED=1
}

# st_gone <pid>: the pid is dead or a zombie - gone for this script.
st_gone() {
  local state
  [[ -e /proc/$1 ]] || return 0
  state=$(proc_field "$1" 3 2>>"$SINK") || return 0
  [[ $state == Z ]]
}

st_wait_gone() {
  local waited=0
  while ! st_gone "$1" && ((waited < 10)); do
    sleep 1
    waited=$((waited + 1))
  done
  st_gone "$1"
}

# st_start_sleep <seconds>: start `sleep <seconds>` in its own session - the
# self-test's own setsid, as the review requires - and set ST_PID to its pid.
# The pid is verified to lead its own session the same way the start step
# verifies flowtilla (field 6 of its stat == its pid); the caller records
# ST_PID and its start time in ST_PIDS/ST_STARTS for the cleanup.
st_start_sleep() {
  local sid
  setsid sleep "$1" &
  ST_PID=$!
  wait_session_leader "$ST_PID" sleep
  sid=$(proc_field "$ST_PID" 6 2>>"$SINK") || sid=""
  if [[ $sid != "$ST_PID" ]]; then
    printf 'st_start_sleep: pid %s is not the leader of its own session (session %s)\n' \
      "$ST_PID" "$sid" >>"$SINK"
    return 1
  fi
  return 0
}

# st_a: a recorded pid whose start time no longer matches gets NO signal. The
# wrong start time is recorded on purpose - a recycled pid would look exactly
# like this - signal_if_ours must skip it, and the sleep must still be alive
# afterwards.
st_a() {
  local pid start wrong
  st_start_sleep 60 || {
    st_bad "st_a: could not start a sleep in its own session (see $SINK)"
    return 0
  }
  pid=$ST_PID
  start=$(proc_start "$pid" 2>>"$SINK") || {
    st_bad "st_a: no start time for pid $pid"
    return 0
  }
  ST_PIDS+=("$pid")
  ST_STARTS+=("$start")
  wrong=$((start + 1000000))
  signal_if_ours TERM "$pid" "$wrong"
  if running "$pid" "$start"; then
    st_ok "st_a: a pid recorded with a wrong start time got no signal (sleep $pid still alive)"
  else
    st_bad "st_a: the sleep $pid was gone after a signal that should have been skipped"
  fi
  signal_if_ours TERM "$pid" "$start"
  if st_wait_gone "$pid"; then
    wait "$pid" 2>>"$SINK" || true
    st_ok "st_a: the same sleep died when signalled with its real start time"
  else
    st_bad "st_a: the sleep $pid survived its real SIGTERM"
  fi
  return 0
}

# st_b: a matching pid IS signalled: the sleep dies on the SIGTERM.
st_b() {
  local pid start
  st_start_sleep 60 || {
    st_bad "st_b: could not start a sleep in its own session (see $SINK)"
    return 0
  }
  pid=$ST_PID
  start=$(proc_start "$pid" 2>>"$SINK") || {
    st_bad "st_b: no start time for pid $pid"
    return 0
  }
  ST_PIDS+=("$pid")
  ST_STARTS+=("$start")
  signal_if_ours TERM "$pid" "$start"
  if st_wait_gone "$pid"; then
    wait "$pid" 2>>"$SINK" || true
    st_ok "st_b: a pid with a matching start time was signalled and the sleep $pid is gone"
  else
    st_bad "st_b: the sleep $pid survived its SIGTERM"
  fi
  return 0
}

# st_c: the session scan finds a child even after its parent was killed first.
# The parent is `setsid bash -c 'sleep 300 & wait'`: a session leader with a
# sleep in its session. The parent bash is killed by its verified pid; the
# sleep is re-parented and invisible to any parentage scan, but it keeps the
# session id, so the session scan still finds it - and the cleanup stops it.
st_c() {
  local pbash pbash_start member sleep_pid="" sstart i waited=0 found=""
  setsid bash -c 'sleep 300 & wait' &
  pbash=$!
  wait_session_leader "$pbash" bash
  pbash_start=$(proc_start "$pbash" 2>>"$SINK") || {
    st_bad "st_c: no start time for the parent bash $pbash"
    return 0
  }
  if [[ $(proc_field "$pbash" 6 2>>"$SINK") != "$pbash" ]]; then
    st_bad "st_c: the parent bash $pbash is not the leader of its own session (see $SINK)"
    return 0
  fi
  ST_PIDS+=("$pbash")
  ST_STARTS+=("$pbash_start")
  # Wait until the session holds the sleep beside the parent.
  while ((waited < 10)) && [[ -z $sleep_pid ]]; do
    while read -r member; do
      if [[ -n $member && $member != "$pbash" ]]; then
        sleep_pid=$member
        break
      fi
    done < <(session_members "$pbash")
    if [[ -z $sleep_pid ]]; then
      sleep 1
      waited=$((waited + 1))
    fi
  done
  if [[ -z $sleep_pid ]]; then
    st_bad "st_c: the session of $pbash never held a second member"
    return 0
  fi
  sstart=$(proc_start "$sleep_pid" 2>>"$SINK") || sstart=""
  if [[ -n $sstart ]]; then
    ST_PIDS+=("$sleep_pid")
    ST_STARTS+=("$sstart")
  fi
  # Kill the parent by its verified pid.
  signal_if_ours TERM "$pbash" "$pbash_start"
  waited=0
  while ! st_gone "$pbash" && ((waited < 10)); do
    sleep 1
    waited=$((waited + 1))
  done
  if ! st_gone "$pbash"; then
    st_bad "st_c: the parent bash $pbash never died"
    return 0
  fi
  # The live scan of the session must still find the re-parented sleep.
  FLOWTILLA_PID=$pbash
  FLOWTILLA_START=$pbash_start
  CHILD_PIDS=()
  CHILD_STARTS=()
  record_session
  for ((i = 0; i < ${#CHILD_PIDS[@]}; i++)); do
    if [[ ${CHILD_PIDS[$i]} == "$sleep_pid" ]] &&
      running "${CHILD_PIDS[$i]}" "${CHILD_STARTS[$i]}"; then
      found=$sleep_pid
    fi
  done
  if [[ -z $found ]]; then
    st_bad "st_c: the session scan did not find the re-parented sleep $sleep_pid after its parent $pbash was killed"
    CHILD_PIDS=()
    CHILD_STARTS=()
    FLOWTILLA_PID=""
    FLOWTILLA_START=""
    return 0
  fi
  st_ok "st_c: the session scan found the re-parented sleep $sleep_pid after its parent $pbash was killed"
  # The cleanup path stops it, verified the same way.
  for ((i = 0; i < ${#CHILD_PIDS[@]}; i++)); do
    signal_if_ours TERM "${CHILD_PIDS[$i]}" "${CHILD_STARTS[$i]}"
  done
  local survived=0
  for ((i = 0; i < ${#CHILD_PIDS[@]}; i++)); do
    if ! st_wait_gone "${CHILD_PIDS[$i]}"; then
      st_bad "st_c: the session member ${CHILD_PIDS[$i]} survived its SIGTERM"
      survived=1
    fi
  done
  wait "$pbash" 2>>"$SINK" || true
  CHILD_PIDS=()
  CHILD_STARTS=()
  FLOWTILLA_PID=""
  FLOWTILLA_START=""
  ((survived == 0)) && st_ok "st_c: the session scan's cleanup stopped the sleep"
  return 0
}

# st_d: the stream check needs at least one token frame before `data: [DONE]`.
# A lone `data: [DONE]` is rejected; token frames followed by [DONE] are
# accepted. The check is fed the two texts directly.
st_d() {
  local lone="$WORK/selftest-lone.body" ok="$WORK/selftest-tokens.body"
  printf 'data: [DONE]\n\n' >"$lone"
  if stream_body_ok "$lone"; then
    st_bad "st_d: a lone 'data: [DONE]' was accepted"
  else
    st_ok "st_d: a lone 'data: [DONE]' is rejected"
  fi
  printf 'data: {"choices":[{"delta":{"content":"one"}}]}\n\n' >"$ok"
  printf 'data: {"choices":[{"delta":{"content":"two"}}]}\n\n' >>"$ok"
  printf 'data: [DONE]\n\n' >>"$ok"
  if stream_body_ok "$ok"; then
    st_ok "st_d: token frames followed by 'data: [DONE]' are accepted"
  else
    st_bad "st_d: token frames followed by 'data: [DONE]' were rejected"
  fi
  return 0
}

# st_e: frames that carry no token are not a stream: a role-only delta and an
# error object followed by `data: [DONE]` are rejected.
st_e() {
  local body="$WORK/selftest-notokens.body"
  printf 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n' >"$body"
  printf 'data: {"error":{"message":"boom"}}\n\n' >>"$body"
  printf 'data: [DONE]\n\n' >>"$body"
  if stream_body_ok "$body"; then
    st_bad "st_e: a role-only delta and an error frame were accepted as tokens"
  else
    st_ok "st_e: a role-only delta and an error frame carry no token"
  fi
  return 0
}

# st_f: once flowtilla's pid is held by a DIFFERENT process (a reused pid),
# nothing is read off it: same_process (the guard of record_children) is false,
# session_still_ours is false, and record_session adopts nothing - although the
# session holds a member named like ours (`sleep`) that it WOULD adopt without
# the guard. The self-test's own `setsid bash -c 'sleep 300 & wait'` plays the
# different process, recorded under a wrong start time, exactly how a reused
# pid looks.
st_f() {
  local pid start member sleep_pid="" waited=0 before
  setsid bash -c 'sleep 300 & wait' &
  pid=$!
  wait_session_leader "$pid" bash
  start=$(proc_start "$pid" 2>>"$SINK") || {
    st_bad "st_f: no start time for the stand-in bash $pid"
    return 0
  }
  ST_PIDS+=("$pid")
  ST_STARTS+=("$start")
  while ((waited < 10)) && [[ -z $sleep_pid ]]; do
    while read -r member; do
      if [[ -n $member && $member != "$pid" ]]; then
        sleep_pid=$member
        break
      fi
    done < <(session_members "$pid")
    if [[ -z $sleep_pid ]]; then
      sleep 1
      waited=$((waited + 1))
    fi
  done
  if [[ -z $sleep_pid ]]; then
    st_bad "st_f: the stand-in session never held its sleep"
    return 0
  fi
  ST_PIDS+=("$sleep_pid")
  ST_STARTS+=("$(proc_start "$sleep_pid" 2>>"$SINK")")
  FLOWTILLA_PID=$pid
  FLOWTILLA_START=$((start - 1))
  before=${#CHILD_PIDS[@]}
  if same_process "$FLOWTILLA_PID" "$FLOWTILLA_START"; then
    st_bad "st_f: a pid held by another process counts as the recorded flowtilla"
  else
    st_ok "st_f: a pid held by another process is not the recorded flowtilla"
  fi
  if session_still_ours; then
    st_bad "st_f: a session id whose pid another process holds counts as ours"
  else
    st_ok "st_f: a session id whose pid another process holds is not ours"
  fi
  record_session
  if ((${#CHILD_PIDS[@]} == before)); then
    st_ok "st_f: record_session adopted nothing off a reused session id (its sleep $sleep_pid stayed out)"
  else
    st_bad "st_f: record_session adopted $((${#CHILD_PIDS[@]} - before)) pids off a reused session id"
  fi
  CHILD_PIDS=("${CHILD_PIDS[@]:0:before}")
  CHILD_STARTS=("${CHILD_STARTS[@]:0:before}")
  FLOWTILLA_PID=""
  FLOWTILLA_START=""
  return 0
}

# st_g: the start the real run uses - `setsid --fork --wait PROGRAM &` - is
# resolved to the session-leading child (pid == sid), and signalling that
# child stops it; the wrapper then exits by itself (its `wait` answers).
st_g() {
  local kid kstart n=0
  setsid --fork --wait sleep 300 2>>"$SINK" &
  SETSID_PID=$!
  SETSID_START=$(proc_start "$SETSID_PID" 2>>"$SINK") || SETSID_START=""
  ST_PIDS+=("$SETSID_PID")
  ST_STARTS+=("$SETSID_START")
  start_session_child sleep
  kid=$FLOWTILLA_PID
  FLOWTILLA_PID=""
  if [[ -z $kid || $(proc_field "$kid" 6 2>>"$SINK") != "$kid" ]]; then
    st_bad "st_g: the setsid --fork child was not resolved as its own session leader (got '${kid}')"
    # Leave nothing running: the wrapper's own session-leading child, if any,
    # is stopped the verified way (its start time read now, off our live
    # wrapper's children list).
    kid=$(session_child_of "$SETSID_PID" sleep)
    if [[ -n $kid ]]; then
      kstart=$(proc_start "$kid" 2>>"$SINK") || kstart=""
      ST_PIDS+=("$kid")
      ST_STARTS+=("$kstart")
      signal_if_ours TERM "$kid" "$kstart"
    fi
    SETSID_PID=""
    return 0
  fi
  kstart=$(proc_start "$kid" 2>>"$SINK") || kstart=""
  ST_PIDS+=("$kid")
  ST_STARTS+=("$kstart")
  st_ok "st_g: the setsid --fork child $kid is resolved and leads its own session"
  signal_if_ours TERM "$kid" "$kstart"
  if st_wait_gone "$kid"; then
    st_ok "st_g: signalling the resolved child stopped it"
  else
    st_bad "st_g: the resolved child $kid survived its SIGTERM"
  fi
  while same_process "$SETSID_PID" "$SETSID_START" && [[ $(proc_field "$SETSID_PID" 3 2>>"$SINK") != Z ]] && ((n < 50)); do
    sleep 0.1
    n=$((n + 1))
  done
  wait "$SETSID_PID" 2>>"$SINK" || true
  SETSID_PID=""
  SETSID_START=""
  return 0
}

# st_h: a failed /proc read of a LIVE process is "unknown", never "gone":
# running answers "still there" for it (the stop check then fails instead of
# passing). The read failure is forced for one pid through the self-test hook.
st_h() {
  local pid start
  if ! st_start_sleep 300; then
    st_bad "st_h: the sleep did not start (see $SINK)"
    return 0
  fi
  pid=$ST_PID
  start=$(proc_start "$pid" 2>>"$SINK") || start=""
  ST_PIDS+=("$pid")
  ST_STARTS+=("$start")
  ST_FAIL_READ_PID=$pid
  if running "$pid" "$start"; then
    st_ok "st_h: a live pid whose /proc read fails counts as still there"
  else
    st_bad "st_h: a live pid whose /proc read fails counted as gone"
  fi
  ST_FAIL_READ_PID=""
  return 0
}

# st_cleanup: the trap of the self-test - signal every pid the self-test
# started that is still running, verified the same way, and leave nothing
# running.
st_cleanup() {
  local i waited=0 alive_count
  for ((i = 0; i < ${#ST_PIDS[@]}; i++)); do
    signal_if_ours TERM "${ST_PIDS[$i]}" "${ST_STARTS[$i]}"
  done
  while ((waited < 10)); do
    alive_count=0
    for ((i = 0; i < ${#ST_PIDS[@]}; i++)); do
      if running "${ST_PIDS[$i]}" "${ST_STARTS[$i]}"; then
        alive_count=$((alive_count + 1))
      fi
    done
    if ((alive_count == 0)); then
      return 0
    fi
    sleep 1
    waited=$((waited + 1))
  done
  for ((i = 0; i < ${#ST_PIDS[@]}; i++)); do
    signal_if_ours KILL "${ST_PIDS[$i]}" "${ST_STARTS[$i]}"
  done
  return 0
}

# st_main: the whole self-test. It needs no GPU, no flowtilla and no llama-
# server: only the sleep processes it starts under its own setsid.
st_main() {
  if [[ -z $WORK ]]; then
    WORK="logs/tmp/self-test-$(date +%Y%m%d-%H%M%S)"
  fi
  mkdir -p "$WORK" || return 2
  WORK=$(cd "$WORK" && pwd)
  SINK="$WORK/stderr.sink"
  : >"$SINK" || return 2
  OURS_NAMES="sleep bash"
  FLOWTILLA_PID=""
  FLOWTILLA_START=""
  CHILD_PIDS=()
  CHILD_STARTS=()
  trap 'st_cleanup; exit 130' INT
  trap 'st_cleanup; exit 143' TERM
  trap 'st_cleanup' EXIT
  st_a
  st_b
  st_c
  st_d
  st_e
  st_f
  st_g
  st_h
  st_cleanup
  printf '\nself-test: %d passed, %d failed\n' "$ST_PASSES" "$ST_FAILS"
  if ((ST_FAILED == 1)); then
    return 1
  fi
  return 0
}

if ((SELF_TEST == 1)); then
  st_rc=0
  st_main || st_rc=$?
  exit "$st_rc"
fi

missing=()
[[ -n $FLOWTILLA ]] || missing+=(--flowtilla)
[[ -n $LLAMA_SERVER ]] || missing+=(--llama-server)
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
# given (`first_card`, crates/flowtilla-server/src/main.rs:519-529) and the
# profile's env renders it into the child's CUDA_VISIBLE_DEVICES.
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

# The child's card comes from the profile's `{cards}`, i.e. from the entry's
# "gpu": the adapter hands the spawner an empty cuda_order, so the supervisor
# adds no CUDA_VISIBLE_DEVICES of its own (crates/flowtilla-engine/src/
# openai_child/backend.rs:446-451) and the inherited device list is the only
# other word on the card. A CUDA_VISIBLE_DEVICES naming another card means the
# job reserved a card other than the one being booked, so the run would smoke
# the wrong card: refused as an argument error.
if [[ -n ${CUDA_VISIBLE_DEVICES-} && $CUDA_VISIBLE_DEVICES != "$GPU" ]]; then
  printf -- '--gpu %s: the environment sets CUDA_VISIBLE_DEVICES=%s; the job and the script must name the same card\n\n' \
    "$GPU" "$CUDA_VISIBLE_DEVICES" >&2
  usage >&2
  exit 2
fi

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
LLAMA_SERVER=$(abs_path "$LLAMA_SERVER")
MODEL=$(abs_path "$MODEL")
# The config names the gguf absolutely; a relative argument is meant from here.
[[ $FLOWTILLA == /* ]] || FLOWTILLA="$PWD/$FLOWTILLA"
[[ $LLAMA_SERVER == /* ]] || LLAMA_SERVER="$PWD/$LLAMA_SERVER"
[[ $MODEL == /* ]] || MODEL="$PWD/$MODEL"

# The only argv[0] basenames this script may ever signal: the two binaries it
# started. is_ours checks them, so a recycled pid belonging to anybody else -
# or to another engine on this shared machine - is never signalled.
OURS_NAMES="${FLOWTILLA##*/} ${LLAMA_SERVER##*/}"

# --------------------------------------------------------------------------------
# the step table and the cleanup of the processes this script started
# --------------------------------------------------------------------------------

STEPS=()
RESULTS=()
FAILED=0
FLOWTILLA_PID=""
FLOWTILLA_START=""
# The `setsid --fork --wait` wrapper flowtilla runs under (this script's own
# child): `wait` on it answers flowtilla's exit code.
SETSID_PID=""
SETSID_START=""
FLOWTILLA_SESSION=""
CHILD_PIDS=()
CHILD_STARTS=()
VRAM_BEFORE="$WORK/vram-before.rows"
VRAM_LOADED="$WORK/vram-loaded.rows"
VRAM_AFTER="$WORK/vram-after.rows"
VRAM_READY=0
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

# running is defined with the process guards above (is_ours and signal_if_ours):
# it is the liveness the whole script checks, and the self-test needs it too.

children_of() {
  local pid=$1 file
  for file in /proc/"$pid"/task/*/children; do
    { [[ -r $file ]] && cat "$file" 2>>"$SINK" && printf ' '; } || true
  done | tr ' ' '\n' | sed '/^$/d'
}

# The pids the flowtilla child ever spawned, recorded while they are alive,
# each with the start time (field 22 of its stat) read at that moment: they are
# the only pids besides flowtilla itself this script may ever signal, and
# signal_if_ours only ever signals a pid whose start time still matches. A pid
# whose start time cannot be read is not recorded at all.
record_children() {
  local kid start
  [[ -n $FLOWTILLA_PID ]] || return 0
  # Children are read off flowtilla's pid only while that pid is still the
  # flowtilla this script started: once it is reaped the pid may be a
  # stranger's, and its children would be recorded with their own (matching)
  # start times. A zombie flowtilla has no children left (they re-parent).
  if [[ -n ${SETSID_PID-} ]] && same_process "$SETSID_PID" "${SETSID_START-}"; then
    record_children_of "$SETSID_PID"
  fi
  same_process "$FLOWTILLA_PID" "${FLOWTILLA_START-}" || return 0
  record_children_of "$FLOWTILLA_PID"
}

# record_children_of <parent>: record the parent's live children (pid and
# start time, read now). The caller has proved the parent is still ours.
record_children_of() {
  local kid start
  while read -r kid; do
    [[ -n $kid ]] || continue
    case " ${CHILD_PIDS[*]-} " in
      *" $kid "*) continue ;;
    esac
    start=$(proc_start "$kid" 2>>"$SINK") || continue
    CHILD_PIDS+=("$kid")
    CHILD_STARTS+=("$start")
  done < <(children_of "$1")
}

cleanup() {
  local i waited=0 left=() left_starts=() still=()
  # First the children of the moment: one spawned since the last poll of the
  # step that was running is then on the list this trap has to clear, and so is
  # any member of flowtilla's session the parentage scan has not seen.
  record_children
  record_session
  left=()
  left_starts=()
  if [[ -n $FLOWTILLA_PID && -n $FLOWTILLA_START ]]; then
    left+=("$FLOWTILLA_PID")
    left_starts+=("$FLOWTILLA_START")
  fi
  for ((i = 0; i < ${#CHILD_PIDS[@]}; i++)); do
    left+=("${CHILD_PIDS[$i]}")
    left_starts+=("${CHILD_STARTS[$i]}")
  done
  ((${#left[@]} > 0)) || return 0
  for ((i = 0; i < ${#left[@]}; i++)); do
    signal_if_ours TERM "${left[$i]}" "${left_starts[$i]}"
  done
  while ((waited < 10)); do
    sleep 1
    waited=$((waited + 1))
    still=()
    for ((i = 0; i < ${#left[@]}; i++)); do
      { running "${left[$i]}" "${left_starts[$i]}" && still+=("$i"); } || true
    done
    ((${#still[@]} > 0)) || return 0
    if ((waited == 10)); then
      for i in ${still[@]+"${still[@]}"}; do
        signal_if_ours KILL "${left[$i]}" "${left_starts[$i]}"
      done
    fi
  done
}

trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM
trap cleanup EXIT

# --------------------------------------------------------------------------------
# the tools, the port and the config
# --------------------------------------------------------------------------------

tools=()
for tool in python3 curl nvidia-smi setsid; do
  command -v "$tool" >>"$SINK" 2>>"$SINK" || tools+=("$tool")
done
[[ -x $FLOWTILLA ]] || tools+=("flowtilla is no executable file: $FLOWTILLA")
[[ -x $LLAMA_SERVER ]] || tools+=("llama-server is no executable file: $LLAMA_SERVER")
[[ -s $MODEL ]] || tools+=("model is no file with content: $MODEL")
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

# The one-profile, one-model `--config`: the shape of the boot test's
# `write_config` (crates/flowtilla-server/tests/boot_openai_child.rs:127-150)
# and the profile of docs/design.md:390-405.
#
# `env` carries the card pinning, and only the profile can: the openai_child
# adapter hands the spawner an EMPTY `cuda_order` on purpose, so the supervisor
# sets the child no CUDA_VISIBLE_DEVICES and `llama-server -ngl 999` would split
# its layers over every live card of the router
# (crates/flowtilla-engine/src/openai_child/backend.rs:446-451). `{cards}` is a
# legal placeholder in an env word (crates/flowtilla-config/src/profile.rs:19-39)
# and renders the entry's "gpu" in NVML numbers (crates/flowtilla-engine/src/
# openai_child/profile.rs:15-23), which is exactly the pair the built-in
# `llama_server` profile carries
# (crates/flowtilla-engine/profiles/llama_server.json:14). The refusal of a
# launch that names cards *and* carries the variable in the profile env
# (crates/flowtilla-engine/src/process/spawn.rs:325-332) does not apply: this
# adapter names no cards, so nothing competes with the profile word.
#
# The entry's "gpu" is a model option (`MODEL_OPTIONS`,
# crates/flowtilla-config/src/schema.rs:25-26) and takes "a number, a list of
# numbers or a string" (`option_words`,
# crates/flowtilla-config/src/schema.rs:399-412), which becomes the `--gpu`
# word whose first entry the server reads as the model's main card
# (`first_card`, crates/flowtilla-server/src/main.rs:519-529). One card, so it
# is a plain number; the entry gives no "placements", which "gpu" may not stand
# beside (`load_model_entry`, crates/flowtilla-config/src/schema.rs:871-885).
write_config() {
  CFG_PATH="$WORK/config.json" \
    LLAMA_BIN="$LLAMA_SERVER" \
    MODEL_PATH="$MODEL" \
    MODEL_ALIAS="$ALIAS" \
    MODEL_GPU="$GPU" \
    python3 - <<'PY'
import json
import os

config = {
    "version": 2,
    "server": {},
    "engine": {},
    "profiles": [{
        "name": "llama",
        "argv": [os.environ["LLAMA_BIN"], "--model", "{model_path}",
                 "--port", "{port}", "--host", "127.0.0.1",
                 "--alias", "{alias}", "-ngl", "999"],
        "env": [["CUDA_DEVICE_ORDER", "PCI_BUS_ID"],
                ["CUDA_VISIBLE_DEVICES", "{cards}"]],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": False, "grammar": False, "logprobs": False,
                 "vision": False, "prompt_cache": False, "multi_card": "one"},
    }],
    "models": [{"model": os.environ["MODEL_PATH"], "alias": os.environ["MODEL_ALIAS"],
                "backend": "openai_child", "profile": "llama",
                "gpu": int(os.environ["MODEL_GPU"])}],
}
with open(os.environ["CFG_PATH"], "w", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
    handle.write("\n")
PY
}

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
            max_tokens=int(sys.argv[3]))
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

# Used MiB per card, one `<index> <mib>` line per card nvidia-smi lists -
# whatever cards this host has. The raw csv stays beside the rows for the eye.
vram_snapshot() {
  local raw=$1 rows=$2
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    >"$raw" 2>>"$SINK" || return 1
  tr ',' ' ' <"$raw" | tr -s ' ' >"$rows" 2>>"$SINK" || return 1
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

# The load on the given card alone: any card other than the `--gpu` one whose
# used memory rose by more than 1024 MiB between the two snapshots is a FAIL
# with its readings - the engine must sit on the card the job reserved. And the
# `--gpu` card itself has to be among the cards that rose: with no rise on it
# there is nothing that puts the engine on the reserved card.
vram_one_card() {
  python3 - "$1" "$2" "$3" <<'PY'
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
card = sys.argv[3]
raised = [c for c in before if c in loaded and loaded[c] - before[c] > 1024]
foreign = sorted(c for c in raised if c != card)
if card not in raised:
    print("card %s did not rise by more than 1024 MiB on the load (card %s %s -> %s MiB), "
          "so the engine is not on the card the job reserved" %
          (card, card, before.get(card, "gone"), loaded.get(card, "gone")))
    raise SystemExit(1)
if foreign:
    print("the engine must sit on card %s alone (the --gpu card the job reserved): " % card +
          "; ".join("card %s %d -> %d MiB rose on the load" % (c, before[c], loaded[c])
                    for c in foreign))
    raise SystemExit(1)
print("no card but %s rose by more than 1024 MiB: card %s %s -> %s MiB" %
      (card, card, before.get(card, "gone"), loaded.get(card, "gone")))
PY
}

# Every raised card back within 512 MiB of its before reading. The FAIL reason
# names each card with its three readings.
vram_back() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import sys


def read(path):
    used = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 2:
                used[fields[0]] = int(float(fields[1]))
    return used


before, loaded, after = read(sys.argv[1]), read(sys.argv[2]), read(sys.argv[3])
cards = [c for c in sys.argv[4].split(",") if c]
bad = [c for c in cards
       if c not in after or abs(after[c] - before[c]) > 512]
if bad:
    print("; ".join("card %s before %d, loaded %s, after %s MiB (not within 512 MiB of before)"
                    % (c, before[c], loaded.get(c, "gone"), after.get(c, "gone"))
                    for c in bad))
    raise SystemExit(1)
print("cards " + ",".join(cards) + " back: " +
      "; ".join("card %s %d -> %s MiB" % (c, before[c], after[c]) for c in cards))
PY
}

# --------------------------------------------------------------------------------
# 1. start: boot flowtilla on the config and wait for the model to read loaded
# --------------------------------------------------------------------------------

# What "loaded" means here, from the routes (crates/flowtilla-server/src/routes/status.rs):
#   - GET /v1/models (status.rs:91-112) lists ids only: it carries no state.
#   - GET /v1/status does have a `loaded` figure (status.rs:332-337), but the
#     whole state half is printed only when the model has engine facts, and the
#     binary leaves `ServerConfig::engine_facts` at the default `no_facts`
#     (crates/flowtilla-server/src/routes/mod.rs:148-150; main.rs sets no
#     facts), so /v1/status answers just `{"service", "model"}`
#     (status.rs:308-316).
#   - GET /metrics (status.rs:209-286) answers the core's own state word per
#     model, `{"models": [{"name": <alias>, "value": "loaded"}, ...]}`
#     (status.rs:234-240; the words are `ModelValue::as_str`,
#     crates/flowtilla-router/src/core/types.rs:791-797).
# So the wait is: GET /health 200 (status.rs:28-41 - the start-up 503 while the
# registration runs, 200 once a model is shown) AND the model's /metrics row
# says "loaded". The same pair the LC5 boot test polls.
health_and_metrics_loaded() {
  local code
  code=$(http GET /health "$WORK/health.body" "" 10)
  [[ $code == 200 ]] || return 1
  http GET /metrics "$WORK/metrics.body" "" 10 >>"$SINK" || return 1
  python3 - "$WORK/metrics.body" "$ALIAS" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
    rows = json.load(handle).get("models", [])
row = next((r for r in rows if r.get("name") == sys.argv[2]), None)
raise SystemExit(0 if row and row.get("value") == "loaded" else 1)
PY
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
  # `setsid` makes flowtilla the leader of its own session, so its pid is the
  # session id: every process it spawns - even one re-parented to init after
  # flowtilla itself has been signalled - stays findable by that session id
  # (field 6 of its stat). That is how the cleanup and the stop step look for
  # leftovers; parentage alone is never used for it.
  #
  # `setsid --fork --wait`: setsid would fork on its own when its caller leads
  # a process group, and then the pid this script holds would be an exited
  # parent. Forking on purpose makes it deterministic: SETSID_PID is the
  # wrapper (our child, alive while flowtilla lives, its `wait` answering
  # flowtilla's exit code) and flowtilla is resolved as the wrapper's child
  # that leads its own session (start_session_child).
  XDG_CACHE_HOME="$WORK/cache" \
    setsid --fork --wait "$FLOWTILLA" --config "$WORK/config.json" --host 127.0.0.1 --port "$PORT" \
    >"$WORK/flowtilla.log" 2>&1 &
  SETSID_PID=$!
  SETSID_START=$(proc_start "$SETSID_PID" 2>>"$SINK") || SETSID_START=""
  start_session_child "${FLOWTILLA##*/}"
  FLOWTILLA_START=""
  FLOWTILLA_SESSION=""
  if [[ -n $FLOWTILLA_PID ]]; then
    FLOWTILLA_START=$(proc_start "$FLOWTILLA_PID" 2>>"$SINK") || FLOWTILLA_START=""
    FLOWTILLA_SESSION=$(proc_field "$FLOWTILLA_PID" 6 2>>"$SINK") || FLOWTILLA_SESSION=""
  fi

  # Asserted before anything relies on it: the recorded flowtilla leads its
  # own session (pid == sid). Otherwise the start fails; the wrapper's
  # children are still adopted by the cleanup (record_children reads them
  # while the wrapper is our same process), so nothing is left running.
  if [[ -z $FLOWTILLA_PID || -z $FLOWTILLA_START || $FLOWTILLA_SESSION != "$FLOWTILLA_PID" ]]; then
    [[ -n $FLOWTILLA_PID ]] && signal_if_ours TERM "$FLOWTILLA_PID" "$FLOWTILLA_START"
    fail start "flowtilla (pid ${FLOWTILLA_PID:-none} under setsid wrapper $SETSID_PID) is not the leader of its own session (session ${FLOWTILLA_SESSION:-gone}): a re-parented child would be out of reach of the session scan"
  else
    # 600 s is the bound of a big gguf's first load; the poll step is 2 s.
    loaded_at=0
    deadline=$((SECONDS + 600))
    while ((SECONDS < deadline)); do
      record_children
      record_session
      if ! running "$FLOWTILLA_PID" "$FLOWTILLA_START"; then
        break
      fi
      if health_and_metrics_loaded; then
        loaded_at=1
        break
      fi
      sleep 2
    done
    record_children
    record_session

    if ((loaded_at == 1)); then
      if ((VRAM_READY == 1)) && ! vram_snapshot "$WORK/vram-loaded.raw" "$VRAM_LOADED"; then
        VRAM_READY=0
        fail vram_loaded "nvidia-smi did not answer (see $SINK)"
      fi
      if ((${#CHILD_PIDS[@]} == 0)); then
        fail start "the model reads loaded but no child pid was ever recorded under pid $FLOWTILLA_PID: the unload and stop steps have nothing to look for"
      else
        pass start
        STARTED=1
      fi
    elif ! running "$FLOWTILLA_PID" "$FLOWTILLA_START"; then
      fail start "flowtilla (pid $FLOWTILLA_PID) exited before the model loaded: $(log_tail)"
    else
      fail start "no loaded model within 600 s: health body [$(body_of "$WORK/health.body")] metrics body [$(body_of "$WORK/metrics.body")]"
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
# 5. unload: /v1/unload stops the llama-server child, and the VRAM comes back
# --------------------------------------------------------------------------------

# The body of POST /v1/unload (crates/flowtilla-server/src/routes/control.rs:166-176
# `v1_unload` -> `target_model`, control.rs:201-212): the model is the string
# under the JSON key "model" - `{"model": "<alias>"}` - and a name nothing
# answers to is the 404. The alias is what /v1/models lists
# (crates/flowtilla-server/src/routes/status.rs:95-105).
if ((STARTED == 1)); then
  record_children
  record_session
  code=$(http POST /v1/unload "$WORK/unload.body" "$(unload_body)" 60)
  if [[ $code != 200 ]]; then
    fail unload "HTTP $code: $(body_of "$WORK/unload.body")"
  else
    gone=0
    deadline=$((SECONDS + 60))
    while ((SECONDS < deadline)); do
      still_running=0
      # All recorded pids, not just the first, each checked against its own
      # start time.
      for ((index = 0; index < ${#CHILD_PIDS[@]}; index++)); do
        { running "${CHILD_PIDS[$index]}" "${CHILD_STARTS[$index]}" && still_running=1; } || true
      done
      [[ $(children_of "$FLOWTILLA_PID" | wc -l) -eq 0 ]] || still_running=1
      if ((still_running == 0)); then
        gone=1
        break
      fi
      sleep 2
    done
    if ((gone == 0)); then
      fail unload "the llama-server child of pid $FLOWTILLA_PID was still there after 60 s (children now: $(children_of "$FLOWTILLA_PID" | tr '\n' ' '))"
    else
      pass unload
    fi
  fi

  if ((VRAM_READY == 1)) && vram_snapshot "$WORK/vram-after.raw" "$VRAM_AFTER"; then
    if raised=$(vram_raised "$VRAM_BEFORE" "$VRAM_LOADED" 2>>"$SINK"); then
      pass vram_load
      if only=$(vram_one_card "$VRAM_BEFORE" "$VRAM_LOADED" "$GPU" 2>>"$SINK"); then
        pass vram_card
      else
        fail vram_card "$only"
      fi
      if back=$(vram_back "$VRAM_BEFORE" "$VRAM_LOADED" "$VRAM_AFTER" "$raised" 2>>"$SINK"); then
        pass vram_back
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
# 6. stop: SIGTERM ends flowtilla cleanly and takes the child with it
# --------------------------------------------------------------------------------

if ((STARTED == 1)); then
  if running "$FLOWTILLA_PID" "$FLOWTILLA_START"; then
    signal_if_ours TERM "$FLOWTILLA_PID" "$FLOWTILLA_START"
  fi
  rc=0
  deadline=$((SECONDS + 30))
  while running "$FLOWTILLA_PID" "$FLOWTILLA_START"; do
    ((SECONDS < deadline)) || break
    sleep 1
  done
  if running "$FLOWTILLA_PID" "$FLOWTILLA_START"; then
    fail stop "flowtilla (pid $FLOWTILLA_PID) still alive 30 s after SIGTERM: $(log_tail)"
  else
    # flowtilla is the wrapper's child, not this script's: `wait` on the
    # `setsid --wait` wrapper answers flowtilla's own exit code.
    wait "$SETSID_PID" 2>>"$SINK" || rc=$?
    # The leftovers are judged from a LIVE scan of flowtilla's session at this
    # moment, not from a list copied before the SIGTERM: a child that died and
    # whose pid was recycled must not count, and one re-parented after
    # flowtilla's own death is only visible through the session id.
    record_session
    left_over=()
    for ((index = 0; index < ${#CHILD_PIDS[@]}; index++)); do
      { running "${CHILD_PIDS[$index]}" "${CHILD_STARTS[$index]}" && left_over+=("${CHILD_PIDS[$index]}"); } || true
    done
    if ((rc != 0)); then
      fail stop "flowtilla ended by SIGTERM with code $rc, not 0: $(log_tail)"
    elif ((${#left_over[@]} > 0)); then
      fail stop "a live scan of the session of pid $FLOWTILLA_PID still finds a member after its SIGTERM: ${left_over[*]}"
    else
      pass stop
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
