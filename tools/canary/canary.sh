#!/usr/bin/env bash
# canary.sh: the flowtilla canary supervisor (lane D).
#
# Runs one flowtilla engine on one GPU card: checks the setup, reserves the
# card on the router, waits for the card to clear, starts flowtilla, samples memory and health, keeps the
# reservation alive across router restarts, and releases the card on exit.
# Every log line is `<UTC ISO time> canary: <text>` on stdout.
#
# See start.sh for the restart wrapper and canary.json.in for the config
# template. --check is read-only: it runs the checks and exits 1 on any FAIL.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 1

CARD=""
PORT=8020
ROUTER="http://127.0.0.1:8000"
HOLDER="flowtilla-canary"
FLOWTILLA_BIN=""
ENGINE_BIN=""
ENGINE_MD5=""
PACK=""
ALIAS=""
TEMPLATE="$SCRIPT_DIR/canary.json.in"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/flowtilla-canary"
INTERVAL=10
READY_TIMEOUT=180
STOP_TIMEOUT=20
STOP_DRAIN_S=30
RELEASE_RETRY=20
HEADROOM_MIB=40960
CLEAR_TIMEOUT=300
MIN_FREE_MIB=80000
CHECK_ONLY=0

usage() {
  cat <<'EOF'
usage: canary.sh [options]

  --card N             GPU card to run on (required unless --check without a router)
  --port P             flowtilla port (default 8020)
  --router URL         router base URL (default http://127.0.0.1:8000)
  --holder NAME        reservation holder name (default flowtilla-canary)
  --flowtilla BIN      flowtilla binary
  --engine-bin BIN     engine file
  --engine-md5 SUM     expected md5 of the engine file
  --pack FILE          model pack
  --alias NAME         model alias
  --template FILE      config template (default canary.json.in next to this script)
  --state-dir DIR      state directory (default ${XDG_STATE_HOME:-$HOME/.local/state}/flowtilla-canary)
  --interval S         main loop interval seconds (default 10)
  --ready-timeout S    seconds to wait for flowtilla to become ready (default 180)
  --stop-timeout S     seconds to wait for flowtilla to stop (default 20)
  --release-retry S    seconds to keep retrying the release call (default 20)
  --headroom-mib N     RAM headroom above the 3072 MiB floor (default 40960)
  --clear-timeout S    seconds to wait for the card to clear before starting flowtilla (default 300)
  --min-free-mib N     free_mib the card must reach before starting flowtilla (default 80000)
  --check              read-only: run the checks, print each, exit 1 on any FAIL
  -h, --help           this help
EOF
}

need_value() {
  if [ "$2" -lt 2 ]; then
    echo "option $1 needs a value" >&2
    exit 2
  fi
}

CANARY_ARGV=("$@")

while [ $# -gt 0 ]; do
  case "$1" in
    --card) need_value "$1" "$#"; CARD="$2"; shift 2 ;;
    --port) need_value "$1" "$#"; PORT="$2"; shift 2 ;;
    --router) need_value "$1" "$#"; ROUTER="$2"; shift 2 ;;
    --holder) need_value "$1" "$#"; HOLDER="$2"; shift 2 ;;
    --flowtilla) need_value "$1" "$#"; FLOWTILLA_BIN="$2"; shift 2 ;;
    --engine-bin) need_value "$1" "$#"; ENGINE_BIN="$2"; shift 2 ;;
    --engine-md5) need_value "$1" "$#"; ENGINE_MD5="$2"; shift 2 ;;
    --pack) need_value "$1" "$#"; PACK="$2"; shift 2 ;;
    --alias) need_value "$1" "$#"; ALIAS="$2"; shift 2 ;;
    --template) need_value "$1" "$#"; TEMPLATE="$2"; shift 2 ;;
    --state-dir) need_value "$1" "$#"; STATE_DIR="$2"; shift 2 ;;
    --interval) need_value "$1" "$#"; INTERVAL="$2"; shift 2 ;;
    --ready-timeout) need_value "$1" "$#"; READY_TIMEOUT="$2"; shift 2 ;;
    --stop-timeout) need_value "$1" "$#"; STOP_TIMEOUT="$2"; shift 2 ;;
    --stop-drain-s) need_value "$1" "$#"; STOP_DRAIN_S="$2"; shift 2 ;;
    --release-retry) need_value "$1" "$#"; RELEASE_RETRY="$2"; shift 2 ;;
    --headroom-mib) need_value "$1" "$#"; HEADROOM_MIB="$2"; shift 2 ;;
    --clear-timeout) need_value "$1" "$#"; CLEAR_TIMEOUT="$2"; shift 2 ;;
    --min-free-mib) need_value "$1" "$#"; MIN_FREE_MIB="$2"; shift 2 ;;
    --check) CHECK_ONLY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$CARD" ]; then
  if [ "$CHECK_ONLY" = "1" ] && [ "$ROUTER" = "http://127.0.0.1:8000" ]; then
    : # --check without a router: the card check is skipped
  else
    echo "--card is required" >&2
    exit 2
  fi
fi

log() {
  printf '%s canary: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

# http_code METHOD URL [BODY] -> prints the HTTP status code (000 on no answer)
http_code() {
  local method="$1" url="$2" body="${3:-}" code
  if [ -n "$body" ]; then
    code="$(curl -s -o /dev/null -w '%{http_code}' -X "$method" -H 'Content-Type: application/json' -d "$body" --connect-timeout 3 --max-time 8 "$url" 2>/dev/null)" || code=000
  else
    code="$(curl -s -o /dev/null -w '%{http_code}' -X "$method" --connect-timeout 3 --max-time 8 "$url" 2>/dev/null)" || code=000
  fi
  printf '%s\n' "${code:-000}"
}

# http_req METHOD URL [BODY] -> prints "CODE<TAB>body"
http_req() {
  local method="$1" url="$2" body="${3:-}" out
  if [ -n "$body" ]; then
    out="$(curl -s -w $'\n%{http_code}' -X "$method" -H 'Content-Type: application/json' -d "$body" --connect-timeout 3 --max-time 8 "$url" 2>/dev/null)" || out=$'\n000'
  else
    out="$(curl -s -w $'\n%{http_code}' -X "$method" --connect-timeout 3 --max-time 8 "$url" 2>/dev/null)" || out=$'\n000'
  fi
  local code="${out##*$'\n'}"
  local resp="${out%$'\n'*}"
  printf '%s\t%s\n' "${code:-000}" "$resp"
}

check_port() {
  local port_free=1
  python3 -c 'import socket,sys; s=socket.socket(); s.settimeout(2); r=s.connect_ex(("127.0.0.1",int(sys.argv[1]))); s.close(); sys.exit(1 if r==0 else 0)' "$PORT" # PLANT:portcheck
  port_free=$?
  if [ "$port_free" = "0" ]; then
    echo "PASS port"
    return 0
  fi
  echo "FAIL port: something listens on 127.0.0.1:$PORT"
  return 1
}

check_engine() {
  if [ -z "$ENGINE_BIN" ]; then
    echo "FAIL engine: --engine-bin not given"
    return 1
  fi
  if [ ! -f "$ENGINE_BIN" ]; then
    echo "FAIL engine: $ENGINE_BIN does not exist"
    return 1
  fi
  if [ ! -x "$ENGINE_BIN" ]; then
    echo "FAIL engine: $ENGINE_BIN is not executable"
    return 1
  fi
  if [ -n "$ENGINE_MD5" ]; then
    local sum
    sum="$(md5sum "$ENGINE_BIN" 2>/dev/null | cut -d' ' -f1)"
    if [ "$sum" != "$ENGINE_MD5" ]; then
      echo "FAIL engine: md5 $sum does not match $ENGINE_MD5"
      return 1
    fi
  fi
  echo "PASS engine"
  return 0
}

check_file() {
  local name="$1" path="$2"
  if [ -z "$path" ]; then
    echo "FAIL $name: not given"
    return 1
  fi
  if [ ! -e "$path" ]; then
    echo "FAIL $name: $path does not exist"
    return 1
  fi
  echo "PASS $name"
  return 0
}

check_ram() {
  local meminfo="${CANARY_MEMINFO:-/proc/meminfo}" avail floor=0
  if [ ! -r "$meminfo" ]; then
    echo "FAIL ram: cannot read $meminfo"
    return 1
  fi
  avail="$(awk '/^MemAvailable:/ {print int($2 / 1024); exit}' "$meminfo")"
  if [ -z "$avail" ]; then
    echo "FAIL ram: no MemAvailable in $meminfo"
    return 1
  fi
  floor=$((3072 + HEADROOM_MIB)) # PLANT:ramfloor
  if [ "$avail" -ge "$floor" ]; then
    echo "PASS ram"
    return 0
  fi
  echo "FAIL ram: MemAvailable ${avail} MiB is below the floor ${floor} MiB"
  return 1
}

check_card() {
  if [ -z "$CARD" ]; then
    echo "PASS card (no --card, skipped)"
    return
  fi
  local resp code
  resp="$(http_req GET "$ROUTER/v1/cards")"
  code="${resp%%$'\t'*}"
  if [ "$code" != "200" ]; then
    echo "PASS card (router not reachable, skipped)"
    return
  fi
  local body="${resp#*$'\t'}"
  if printf '%s' "$body" | CARD_NUM="$CARD" HOLDER_NAME="$HOLDER" python3 -c '
import json, os, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(2)
cards = data.get("cards")
if not isinstance(cards, list):
    sys.exit(2)
want = int(os.environ["CARD_NUM"])
holder = os.environ["HOLDER_NAME"]
for c in cards:
    if c.get("card") == want:
        rb = c.get("reserved_by")
        if rb is None or rb == holder:
            sys.exit(0)
        sys.exit(1)
sys.exit(1)
'; then
    echo "PASS card"
    return 0
  fi
  echo "FAIL card: card $CARD is not reserved by $HOLDER on the router"
  return 1
}

run_checks() {
  local fails=0
  check_port || fails=1
  check_engine || fails=1
  check_file pack "$PACK" || fails=1
  check_file flowtilla "$FLOWTILLA_BIN" || fails=1
  check_file template "$TEMPLATE" || fails=1
  check_ram || fails=1
  check_card || fails=1
  return $fails
}

if [ "$CHECK_ONLY" = "1" ]; then
  run_checks
  exit $?
fi

if ! run_checks; then
  log "checks failed"
  exit 1
fi

if [ -z "$FLOWTILLA_BIN" ] || [ ! -x "$FLOWTILLA_BIN" ]; then
  log "--flowtilla must name an executable binary"
  exit 1
fi

mkdir -p "$STATE_DIR" || { log "cannot create state dir $STATE_DIR"; exit 1; }
printf '%s\n' "$CARD" > "$STATE_DIR/card"
printf '%s\n' "$(printf '%q ' "$0" "${CANARY_ARGV[@]}")" > "$STATE_DIR/args" # PLANT:argswrite

render_config() {
  local out="$STATE_DIR/canary.json"
  mkdir -p "$STATE_DIR/conversations" || { log "cannot create the conversation cache dir"; exit 1; }
  CACHE_DIR_NAME="$STATE_DIR/conversations" ALIAS_NAME="$ALIAS" PACK_NAME="$PACK" CARD_NUM="$CARD" \
  python3 -c '
import os, sys
with open(sys.argv[1], encoding="utf-8") as f:
    text = f.read()
text = text.replace("@ALIAS@", os.environ["ALIAS_NAME"])
text = text.replace("@PACK@", os.environ["PACK_NAME"])
text = text.replace("@CARD@", os.environ["CARD_NUM"])
text = text.replace("@CACHE_DIR@", os.environ["CACHE_DIR_NAME"])
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write(text)
' "$TEMPLATE" "$out" || { log "cannot render the template"; exit 1; }
  if grep -q '@' "$out"; then
    log "template rendering left an @ placeholder in $out"
    exit 1
  fi
  if ! python3 -c 'import json, sys; json.load(open(sys.argv[1]))' "$out"; then
    log "rendered config $out is not valid JSON"
    exit 1
  fi
}

RESERVED=0
RESERVE_PENDING=0
RELEASING=0
RELEASE_CODE=""
reserve_card() {
  local deadline=$((SECONDS + READY_TIMEOUT)) body code
  body="{\"reserve\":[$CARD],\"holder\":\"$HOLDER\",\"pid\":$$}" # PLANT:pid
  while :; do
    RESERVE_PENDING=1 # PLANT:pending
    code="$(http_code POST "$ROUTER/v1/cards" "$body")"
    case "$code" in 4*) RESERVE_PENDING=0 ;; esac
    case "$code" in 4*) log "card $CARD reserve refused (HTTP $code); retrying" ;; esac
    if [ "${code:0:1}" = "2" ]; then
      RESERVED=1
      RESERVE_PENDING=0
      log "reserved card $CARD"
      return 0
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      log "could not reserve card $CARD: the router did not answer"
      return 1
    fi
    sleep "$INTERVAL"
  done
}

wait_card_clear() {
  local deadline=$((SECONDS + CLEAR_TIMEOUT)) resp code body others_count free_ok clear_now
  while :; do
    resp="$(http_req GET "$ROUTER/v1/cards")"
    code="${resp%%$'\t'*}"
    if [ "$code" = "200" ]; then
      body="${resp#*$'\t'}"
      read -r others_count free_ok <<<"$(printf '%s' "$body" | CARD_NUM="$CARD" HOLDER_NAME="$HOLDER" MIN_FREE_MIB="$MIN_FREE_MIB" python3 -c '
import json, os, sys
try:
    data = json.load(sys.stdin)
except Exception:
    print("-1 0")
    sys.exit(0)
cards = data.get("cards")
if not isinstance(cards, list):
    print("-1 0")
    sys.exit(0)
want = int(os.environ["CARD_NUM"])
holder = os.environ["HOLDER_NAME"]
min_free = float(os.environ["MIN_FREE_MIB"])
for c in cards:
    if c.get("card") == want:
        others = [r for r in (c.get("residents") or []) if r != holder]  # PLANT:residents
        free = c.get("free_mib")
        ok = isinstance(free, (int, float)) and not isinstance(free, bool) and free >= min_free  # PLANT:freevram
        print(len(others), 1 if ok else 0)
        sys.exit(0)
print("-1 0")
')"
      clear_now=1
      [ "$others_count" = "0" ] && [ "$free_ok" = "1" ] || clear_now=0 # PLANT:clear
      if [ "$clear_now" = "1" ]; then
        log "card clear"
        return 0
      fi
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      log "card not clear"
      release_card
      stop_sampler
      exit 1
    fi
    sleep 2
  done
}

start_flowtilla() {
  "$FLOWTILLA_BIN" --config "$STATE_DIR/canary.json" --engine-bin "$ENGINE_BIN" \
    --host 127.0.0.1 --port "$PORT" --stop-drain-s "$STOP_DRAIN_S" &
  [ -z "${CANARY_TEST_SPAWN_DELAY:-}" ] || sleep "$CANARY_TEST_SPAWN_DELAY" # test hook: widens the window between the fork and the pid
  FT_PID=$!
  log "started flowtilla (pid $FT_PID)"
}

wait_ready() {
  local deadline=$((SECONDS + READY_TIMEOUT)) code models
  while :; do
    if ! kill -0 "$FT_PID" 2>/dev/null; then
      log "flowtilla exited before becoming ready"
      return 1
    fi
    code="$(http_code GET "http://127.0.0.1:$PORT/health")"
    if [ "$code" = "200" ]; then
      models="$(curl -s --connect-timeout 3 --max-time 8 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null)" || models=""
      if printf '%s' "$models" | ALIAS_NAME="$ALIAS" python3 -c '
import json, os, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(1)
models = data.get("data")
if not isinstance(models, list):
    sys.exit(1)
alias = os.environ["ALIAS_NAME"]
sys.exit(0 if any(isinstance(m, dict) and m.get("id") == alias for m in models) else 1)
'; then
        log "ready"
        return 0
      fi
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      log "flowtilla was not ready within ${READY_TIMEOUT}s"
      return 1
    fi
    sleep 1
  done
}

start_sampler() {
  (
    while :; do
      epoch="$(date +%s)"
      avail="$(awk '/^MemAvailable:/ {print $2; exit}' "${CANARY_MEMINFO:-/proc/meminfo}" 2>/dev/null)"
      health="$(curl -s -o /dev/null -w '%{http_code}' --connect-timeout 2 --max-time 4 "http://127.0.0.1:$PORT/health" 2>/dev/null)" || health=000
      printf '%s,%s,%s\n' "$epoch" "${avail:-0}" "${health:-000}" >> "$STATE_DIR/sampler.csv"
      sleep 5
    done
  ) &
  SAMPLER_PID=$!
}

stop_sampler() {
  if [ -n "${SAMPLER_PID:-}" ]; then
    kill "$SAMPLER_PID" 2>/dev/null
    wait "$SAMPLER_PID" 2>/dev/null
    SAMPLER_PID=""
  fi
}

release_card() {
  local deadline=$((SECONDS + RELEASE_RETRY)) body code
  if [ "$RELEASING" = "1" ]; then
    : # PLANT:inflight
    [ "${RELEASE_CODE:0:1}" = "2" ] && { log "released card $CARD"; return 0; } # PLANT:releasing
  else
    [ "$RESERVED" = "1" ] || [ "$RESERVE_PENDING" = "1" ] || { log "not releasing card $CARD: this process never reserved it"; return 0; } # PLANT:reserved
    RELEASING=1
  fi
  body="{\"release\":[$CARD],\"holder\":\"$HOLDER\"}"
  while :; do
    RELEASE_CODE="$(http_code POST "$ROUTER/v1/cards" "$body")" # PLANT:release
    code="$RELEASE_CODE"
    if [ "${code:0:1}" = "2" ]; then
      log "released card $CARD"
      return 0
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      log "failed to release card $CARD: the router did not answer"
      RELEASING=0
      return 1
    fi
    sleep 1
  done
}

stop_flowtilla() {
  if [ -n "${FT_PID:-}" ] && kill -0 "$FT_PID" 2>/dev/null; then
    kill -TERM "$FT_PID" 2>/dev/null
    local waited=0
    while kill -0 "$FT_PID" 2>/dev/null && [ "$waited" -lt "$STOP_TIMEOUT" ]; do
      sleep 1
      waited=$((waited + 1))
    done
    if kill -0 "$FT_PID" 2>/dev/null; then
      kill -KILL "$FT_PID" 2>/dev/null
      wait "$FT_PID" 2>/dev/null
    fi
  fi
}

on_signal() {
  trap - TERM INT
  stop_sampler
  stop_flowtilla
  kill $(jobs -p) 2>/dev/null; wait # PLANT:jobs
  if release_card; then
    exit 0
  fi
  exit 1
}

trap on_signal TERM INT

render_config

if ! reserve_card; then
  exit 1
fi

wait_card_clear

start_flowtilla

if ! wait_ready; then
  stop_sampler
  stop_flowtilla
  release_card
  exit 1
fi

start_sampler

ROUTER_DOWN=0
code2=""
while :; do
  if ! kill -0 "$FT_PID" 2>/dev/null; then
    log "flowtilla exited"
    stop_sampler
    stop_flowtilla
    release_card
    exit 1
  fi
  resp="$(http_req GET "$ROUTER/v1/cards")"
  code="${resp%%$'\t'*}"
  if [ "$code" = "200" ]; then
    ROUTER_DOWN=0
    body="${resp#*$'\t'}"
    if ! printf '%s' "$body" | CARD_NUM="$CARD" HOLDER_NAME="$HOLDER" python3 -c '
import json, os, sys
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(1)
cards = data.get("cards")
if not isinstance(cards, list):
    sys.exit(1)
want = int(os.environ["CARD_NUM"])
holder = os.environ["HOLDER_NAME"]
for c in cards:
    if c.get("card") == want:
        sys.exit(0 if c.get("reserved_by") == holder else 1)
sys.exit(1)
'; then
      body2="{\"reserve\":[$CARD],\"holder\":\"$HOLDER\",\"pid\":$$}" # PLANT:rebody
      code2="$(http_code POST "$ROUTER/v1/cards" "$body2")" # PLANT:rereserve
      if [ "${code2:0:1}" = "2" ]; then
        log "re-reserved after a router restart"
      else
        log "re-reserve failed (HTTP $code2)"
      fi
    fi
  else
    if [ "$ROUTER_DOWN" = "0" ]; then
      log "router not reachable"
      ROUTER_DOWN=1
    fi
  fi
  sleep "$INTERVAL"
done