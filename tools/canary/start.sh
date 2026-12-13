#!/usr/bin/env bash
# start.sh: restart the canary after a window, one script (lane D).
#
# With arguments, stores them in <state-dir>/args and starts the supervisor
# through the runner (CANARY_RUNNER, systemd-run by default). With no
# arguments, reuses the stored ones and the stored card. Idempotent: prints
# `already running` when the unit is active. Before starting, the stored card
# must be listed on the router and not be reserved by another holder; other
# residents on the card are not a reason to refuse. CANARY_DRY_RUN=1 prints
# the runner command line instead of running it. After the start it prints
# `started` and exits 0; it never waits for Flowtilla. Never loop-retries
# the start.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1

STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/flowtilla-canary"
UNIT="${CANARY_UNIT:-flowtilla-canary}"
RUNNER="${CANARY_RUNNER:-systemd-run --user --unit=$UNIT -p OOMScoreAdjust=1000 -p TimeoutStopSec=60 -p KillMode=mixed}"
ROUTER="http://127.0.0.1:8000"
HOLDER="flowtilla-canary"
PORT=8020
CARD=""
CANARY_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --state-dir) STATE_DIR="${2:-}"; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --unit) UNIT="${2:-}"; shift 2 ;;
    --router) ROUTER="${2:-}"; ROUTER_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --holder) HOLDER="${2:-}"; HOLDER_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --port) PORT="${2:-}"; PORT_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    --card) CARD="${2:-}"; CARD_SET=1; CANARY_ARGS+=("$1" "$2"); shift 2 ;;
    -h|--help)
      echo "usage: start.sh [canary.sh arguments]"
      exit 0
      ;;
    *) CANARY_ARGS+=("$1"); shift ;;
  esac
done

if [ ${#CANARY_ARGS[@]} -gt 0 ]; then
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

if [ "${CANARY_DRY_RUN:-0}" = "1" ]; then
  printf '%s\n' "${cmd[*]}"
  echo "started"
  exit 0
fi

"${cmd[@]}"
echo "started"
exit 0