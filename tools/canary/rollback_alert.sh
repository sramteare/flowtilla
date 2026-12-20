#!/usr/bin/env bash
# rollback_alert.sh: the alert hook to call right after a promotion.
#
#   rollback_alert.sh <router url> <model> <questions file> [timeout s]
#
# Watches the router's rollback signals for <model> with
# rollback_signal.py --watch 10 --timeout <timeout> (default 1800 s).
# On a signal (exit 1) it appends one line
#   - <date> rollback signal for <model>: <signal lines>
# to the questions file and, when notify-send is on PATH, sends a
# critical desktop notification. The watcher's exit code passes through
# unchanged: 1 on a signal, 0 when the timeout passes clean, 2 when the
# signals cannot be read. No signal means no append and no notification.
set -u

if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
  echo "usage: rollback_alert.sh <router url> <model> <questions file> [timeout s]" >&2
  exit 2
fi

URL="$1"
MODEL="$2"
QUESTIONS="$3"
TIMEOUT="${4:-1800}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || exit 2

output="$(python3 "$SCRIPT_DIR/rollback_signal.py" --url "$URL" --model "$MODEL" --watch 10 --timeout "$TIMEOUT")"
code=$?

if [ -n "$output" ]; then
  printf '%s\n' "$output"
fi

if [ "$code" -ne 1 ]; then
  exit "$code"
fi

joined="$(printf '%s' "$output" | tr '\n' ' ')"
printf -- '- %s rollback signal for %s: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$MODEL" "$joined" >> "$QUESTIONS"

notify_bin="$(command -v notify-send || true)"
if [ -n "$notify_bin" ]; then
  "$notify_bin" -u critical "rollback signal for $MODEL" "$joined"
fi

exit "$code"
