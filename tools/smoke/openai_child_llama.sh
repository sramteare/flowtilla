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
#   stream     the same with "stream": true answers `data:` frames ending in
#              `data: [DONE]`.
#   cancel     a long stream cut by the client leaves the engine usable: within
#              10 s a new short chat answers 200 again.
#   unload     POST /v1/unload stops the llama-server child (found through the
#              flowtilla pid's /proc children - no pattern match anywhere).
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
# builds nothing and takes the binaries as they come. It needs python3, curl
# and nvidia-smi on PATH, reads the cards nvidia-smi lists (no card count,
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

Needs python3, curl and nvidia-smi on PATH. Builds nothing. flowtilla listens
on a free loopback port picked at run time: binding port 0 gets a port nothing
listens on, and --avoid-port lets a caller rule out ports it wants kept free,
e.g. ones a server may bind later.
EOF
}

FLOWTILLA=""
LLAMA_SERVER=""
MODEL=""
GPU=""
ALIAS="smoke"
WORK=""
AVOID_PORTS=()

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

# --------------------------------------------------------------------------------
# the step table and the cleanup of the processes this script started
# --------------------------------------------------------------------------------

STEPS=()
RESULTS=()
FAILED=0
FLOWTILLA_PID=""
CHILD_PIDS=()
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

alive() { kill -0 "$1" 2>>"$SINK"; }

# Alive and signallable, and not already dead-but-unreaped: our own flowtilla
# child stays a zombie until this script waits for it, and a zombie is gone.
running() {
  local state
  alive "$1" || return 1
  state=$(sed -e 's/.*) //' -e 's/ .*//' "/proc/$1/stat" 2>>"$SINK") || return 1
  [[ $state != Z ]]
}

children_of() {
  local pid=$1 file
  for file in /proc/"$pid"/task/*/children; do
    { [[ -r $file ]] && cat "$file" 2>>"$SINK" && printf ' '; } || true
  done | tr ' ' '\n' | sed '/^$/d'
}

# The pids the flowtilla child ever spawned, recorded while they are alive:
# they are the only pids besides flowtilla itself this script may ever signal.
record_children() {
  local kid
  [[ -n $FLOWTILLA_PID ]] || return 0
  while read -r kid; do
    [[ -n $kid ]] || continue
    case " ${CHILD_PIDS[*]-} " in
      *" $kid "*) continue ;;
    esac
    CHILD_PIDS+=("$kid")
  done < <(children_of "$FLOWTILLA_PID")
}

cleanup() {
  local pid waited=0 left=() still=()
  # First the children of the moment: one spawned since the last poll of the
  # step that was running is then on the list this trap has to clear.
  record_children
  for pid in "$FLOWTILLA_PID" ${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"}; do
    { [[ -n $pid ]] && running "$pid" && left+=("$pid"); } || true
  done
  ((${#left[@]} > 0)) || return 0
  for pid in "${left[@]}"; do
    kill -TERM "$pid" 2>>"$SINK" || true
  done
  while ((waited < 10)); do
    sleep 1
    waited=$((waited + 1))
    still=()
    for pid in "${left[@]}"; do
      { running "$pid" && still+=("$pid"); } || true
    done
    ((${#still[@]} > 0)) || return 0
    if ((waited == 10)); then
      for pid in "${still[@]}"; do
        kill -KILL "$pid" 2>>"$SINK" || true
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
for tool in python3 curl nvidia-smi; do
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
  XDG_CACHE_HOME="$WORK/cache" \
    "$FLOWTILLA" --config "$WORK/config.json" --host 127.0.0.1 --port "$PORT" \
    >"$WORK/flowtilla.log" 2>&1 &
  FLOWTILLA_PID=$!

  # 600 s is the bound of a big gguf's first load; the poll step is 2 s.
  loaded_at=0
  deadline=$((SECONDS + 600))
  while ((SECONDS < deadline)); do
    record_children
    if ! running "$FLOWTILLA_PID"; then
      break
    fi
    if health_and_metrics_loaded; then
      loaded_at=1
      break
    fi
    sleep 2
  done
  record_children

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
  elif ! running "$FLOWTILLA_PID"; then
    fail start "flowtilla (pid $FLOWTILLA_PID) exited before the model loaded: $(log_tail)"
  else
    fail start "no loaded model within 600 s: health body [$(body_of "$WORK/health.body")] metrics body [$(body_of "$WORK/metrics.body")]"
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
  elif ! python3 - "$WORK/stream.body" <<'PY'
import sys

with open(sys.argv[1], encoding="utf-8", errors="replace") as handle:
    lines = [line.strip() for line in handle if line.strip()]
frames = [line for line in lines if line.startswith("data:")]
raise SystemExit(0 if frames and frames[-1] == "data: [DONE]" else 1)
PY
  then
    fail stream "no data: frames ending in 'data: [DONE]': $(body_of "$WORK/stream.body")"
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
  # All recorded pids, not just the first: `${children-}` is element 0 alone.
  children=(${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"})
  code=$(http POST /v1/unload "$WORK/unload.body" "$(unload_body)" 60)
  if [[ $code != 200 ]]; then
    fail unload "HTTP $code: $(body_of "$WORK/unload.body")"
  else
    gone=0
    deadline=$((SECONDS + 60))
    while ((SECONDS < deadline)); do
      still_running=0
      for pid in ${children[@]+"${children[@]}"}; do
        { [[ -n $pid ]] && running "$pid" && still_running=1; } || true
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
  stop_children=(${CHILD_PIDS[@]+"${CHILD_PIDS[@]}"})
  if running "$FLOWTILLA_PID"; then
    kill -TERM "$FLOWTILLA_PID" 2>>"$SINK" || true
  fi
  rc=0
  deadline=$((SECONDS + 30))
  while running "$FLOWTILLA_PID"; do
    ((SECONDS < deadline)) || break
    sleep 1
  done
  if running "$FLOWTILLA_PID"; then
    fail stop "flowtilla (pid $FLOWTILLA_PID) still alive 30 s after SIGTERM: $(log_tail)"
  else
    wait "$FLOWTILLA_PID" 2>>"$SINK" || rc=$?
    left_over=()
    for pid in ${stop_children[@]+"${stop_children[@]}"}; do
      { [[ -n $pid ]] && running "$pid" && left_over+=("$pid"); } || true
    done
    if ((rc != 0)); then
      fail stop "flowtilla ended by SIGTERM with code $rc, not 0: $(log_tail)"
    elif ((${#left_over[@]} > 0)); then
      fail stop "the recorded child pids are still alive: ${left_over[*]}"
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
