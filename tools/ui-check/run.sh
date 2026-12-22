#!/usr/bin/env bash
# Real-browser harness for the web pages (P7.8).
# Runs against a fake engine on 127.0.0.1:187xx, never a live server.
# Needs google-chrome (or CHROME=<path>), node, and cc (it compiles the fake NVML library).
# the router sees two fake 96 GB GPUs (tools/shadow/fakehw), never this machine's GPUs (it still reads the real RAM)
set -euo pipefail

cd "$(dirname "$0")/../.."

STAMP=$(date -u +%Y%m%dT%H%M%SZ)-$$
OUT=logs/ui-check/$STAMP
mkdir -p "$OUT"

cargo build -q -p flowtilla-server --bin flowtilla
BIN="${CARGO_TARGET_DIR:-target}/debug/flowtilla"

python3 tools/ui-check/fixture.py "$OUT/fixture" > "$OUT/fixture.json"

PORT=
for p in {18700..18799}; do
    if python3 -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1", int(sys.argv[1])))' "$p" 2>/dev/null; then
        PORT=$p
        break
    fi
done
if [ -z "$PORT" ]; then
    echo "ui-check: no free port in 18700-18799" >&2
    exit 1
fi

HW="$PWD/$OUT/fixture/hw"
SHADOW_HW_STATE="$HW/state.json" LD_LIBRARY_PATH="$HW${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PATH="$HW:$PATH" FLOWTILLA_EVENTS_DIR="$OUT/fixture/events" XDG_CACHE_HOME="$OUT/cache" "$BIN" --config "$OUT/fixture/config.json" --engine-bin "$OUT/fixture/engine-bin" --host 127.0.0.1 --port "$PORT" --co-resident --card-share > "$OUT/router.log" 2>&1 &
ROUTER=$!
trap 'kill "$ROUTER" 2>/dev/null; for _ in {1..50}; do kill -0 "$ROUTER" 2>/dev/null || break; sleep 0.1; done; kill -9 "$ROUTER" 2>/dev/null || true; wait "$ROUTER" 2>/dev/null || true' EXIT

READY=0
for _ in {1..300}; do
    if ! kill -0 "$ROUTER" 2>/dev/null; then echo "ui-check: the router exited during start-up" >&2; tail -20 "$OUT/router.log" >&2; exit 1; fi
    CODE=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/" || true)
    if [ "$CODE" = "200" ]; then
        READY=1
        break
    fi
    sleep 0.1
done
if [ "$READY" -ne 1 ]; then
    tail -20 "$OUT/router.log" >&2
    exit 1
fi

STATUS=0
node tools/ui-check/check.mjs --base "http://127.0.0.1:$PORT" --out "$OUT" || STATUS=$?
rm -rf "$OUT/profile" || true   # Chrome's profile: tens of MB nobody reviews
printf 'ui-check: gallery %s/index.html, report %s/report.json\n' "$OUT" "$OUT"
exit "$STATUS"
