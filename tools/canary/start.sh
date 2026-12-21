#!/usr/bin/env bash
# start.sh: restart the canary after a window, one script (lane D).
#
# With arguments, stores them in <state-dir>/args and starts the supervisor
# through the runner (CANARY_RUNNER, systemd-run by default). With no
# arguments, reuses the stored ones and the stored card. Idempotent: prints
# `already running` when the unit is active. Before starting, the stored card
# must be listed on the router and not be reserved by another holder; other
# residents on the card are not a reason to refuse. CANARY_DRY_RUN=1 prints
# the runner command line instead of running it. After a successful start it
# prints `started` and exits 0; a failed start prints `start failed` on
# stderr and exits 4. It never waits for Flowtilla. Never loop-retries
# the start.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1

STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/flowtilla-canary"
UNIT="${CANARY_UNIT:-flowtilla-canary}"
ROUTER="http://127.0.0.1:8000"
HOLDER="flowtilla-canary"
PORT=8020
CARD=""
CANARY_ARGS=()

need_value() {
  if [ "$2" -lt 2 ]; then
    echo "option $1 needs a value" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --state-dir) need_value "$1" "$#"; STATE_DIR="$2"; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --unit) need_value "$1" "$#"; UNIT="$2"; shift 2 ;;
    --router) need_value "$1" "$#"; ROUTER="$2"; ROUTER_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --holder) need_value "$1" "$#"; HOLDER="$2"; HOLDER_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --port) need_value "$1" "$#"; PORT="$2"; PORT_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --card) need_value "$1" "$#"; CARD="$2"; CARD_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help)
      echo "usage: start.sh [canary.sh arguments]"
      exit 0
      ;;
    *) CANARY_ARGS+=("$1"); shift ;;
  esac
done

# TimeoutStopSec=420: a graceful stop drains admitted turns for
# --stop-drain-s 30, then waits for one engine's disk-tier QUIT (300 s),
# plus 5 s slack and 20 s, plus margin - the old 60 s cut the drain off.
if [ -z "${CANARY_RUNNER:-}" ]; then
  RUNNER="systemd-run --user --collect --unit=$UNIT -p OOMScoreAdjust=1000 -p TimeoutStopSec=420 -p KillMode=mixed"
else
  RUNNER="$CANARY_RUNNER"
fi

if [ ${#CANARY_ARGS[@]} -gt 0 ]; then
  state_given=0
  for arg in "${CANARY_ARGS[@]}"; do
    if [ "$arg" = "--state-dir" ]; then
      state_given=1
      break
    fi
  done
  if [ "$state_given" = "0" ]; then
    CANARY_ARGS+=(--state-dir "$STATE_DIR")
  fi
  mkdir -p "$STATE_DIR" || { echo "cannot create state dir $STATE_DIR" >&2; exit 2; }
  printf '%s\n' "$(printf '%q ' "$SCRIPT_DIR/canary.sh" "${CANARY_ARGS[@]}")" > "$STATE_DIR/args"
fi

if systemctl --user is-active --quiet "$UNIT" 2>/dev/null; then
  echo "already running"
  exit 0
fi

if [ ! -f "$STATE_DIR/args" ]; then
  echo "no stored arguments in $STATE_DIR/args; pass the canary.sh arguments once" >&2
  exit 2
fi

# Reuse the stored arguments for anything not given on the command line.
stored_line="$(cat "$STATE_DIR/args")"
eval "stored_args=($stored_line)"
i=0
while [ "$i" -lt "${#stored_args[@]}" ]; do
  case "${stored_args[$i]}" in
    --router) [ -z "${ROUTER_SET:-}" ] && ROUTER="${stored_args[$((i + 1))]}"; i=$((i + 2)) ;;
    --holder) [ -z "${HOLDER_SET:-}" ] && HOLDER="${stored_args[$((i + 1))]}"; i=$((i + 2)) ;;
    --port) [ -z "${PORT_SET:-}" ] && PORT="${stored_args[$((i + 1))]}"; i=$((i + 2)) ;;
    --card) [ -z "${CARD_SET:-}" ] && CARD="${stored_args[$((i + 1))]}"; i=$((i + 2)) ;;
    *) i=$((i + 1)) ;;
  esac
done

if [ -z "$CARD" ]; then
  if [ -f "$STATE_DIR/card" ]; then
    CARD="$(tr -d ' \n' < "$STATE_DIR/card")"
  fi
fi
if [ -z "$CARD" ]; then
  echo "no stored card in $STATE_DIR/card; pass --card once" >&2
  exit 2
fi

resp="$(curl -s -w $'\n%{http_code}' --connect-timeout 2 --max-time 5 "$ROUTER/v1/cards" 2>/dev/null)" || resp=$'\n000'
code="${resp##*$'\n'}"
body="${resp%$'\n'*}"
if [ "$code" != "200" ]; then
  echo "the router $ROUTER did not answer (HTTP $code)" >&2
  exit 2
fi
if ! printf '%s' "$body" | CARD_NUM="$CARD" HOLDER_NAME="$HOLDER" python3 -c '
import json, os, sys
try:
    data = json.load(sys.stdin)
except Exception:
    print("the router answer is not JSON")
    sys.exit(2)
cards = data.get("cards")
if not isinstance(cards, list):
    print("the router answer has no cards list")
    sys.exit(2)
want = int(os.environ["CARD_NUM"])
holder = os.environ["HOLDER_NAME"]
for c in cards:
    if c.get("card") == want:
        rb = c.get("reserved_by")
        if rb is not None and rb != holder:
            print(f"card {want} is reserved by {rb}, not {holder}")
            sys.exit(2)
        sys.exit(0)
print(f"card {want} is not listed on the router")
sys.exit(2)
'; then
  exit 2
fi

read -ra runner_parts <<< "$RUNNER"
stored_line="$(cat "$STATE_DIR/args")"
eval "cmd=(\"\${runner_parts[@]}\" $stored_line)"

# Add --stop-drain-s 30 at launch, unless already present: 30 s fits the
# unit's TimeoutStopSec=420 with one engine's 300 s disk-tier QUIT plus
# slack. Adding it here (not when storing) also gives it to old stored
# args files that predate the flag.
STOP_DRAIN_SET=0
for arg in "${cmd[@]}"; do
  if [ "$arg" = "--stop-drain-s" ]; then
    STOP_DRAIN_SET=1
    break
  fi
done
if [ "$STOP_DRAIN_SET" = "0" ]; then
  cmd+=(--stop-drain-s 30)
fi

if [ "${CANARY_DRY_RUN:-0}" = "1" ]; then
  printf '%s\n' "${cmd[*]}"
  echo "started"
  exit 0
fi

if [ -z "${CANARY_RUNNER:-}" ]; then
  if systemctl --user is-failed "$UNIT" 2>/dev/null; then
    systemctl --user reset-failed "$UNIT" 2>/dev/null || true
  fi
fi
unit_state="$(systemctl --user show -p SubState --value "$UNIT" 2>/dev/null || true)"
if [ "$unit_state" = "deactivating" ]; then
  echo "unit is stopping"
  exit 5
fi

if "${cmd[@]}"; then
  echo "started"
  exit 0
fi
echo "start failed" >&2
exit 4