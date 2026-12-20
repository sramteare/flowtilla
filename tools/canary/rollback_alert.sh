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
# critical desktop notification. On exit 2 (the signals cannot be read
# or the router stopped answering) it appends instead
#   - <date> rollback watch for <model> could not read the router's
#     signals: <watcher output> - treat as a failed promotion until checked
# and notifies the same way. The watcher's exit code passes through
# unchanged: 1 on a signal, 0 when the timeout passes clean, 2 when the
# signals cannot be read. Exit 0 means no append and no notification.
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

output="$(python3 "$SCRIPT_DIR/rollback_signal.py" --url "$URL" --model "$MODEL" --watch 10 --timeout "$TIMEOUT" 2>&1)"
code=$?

if [ -n "$output" ]; then
  printf '%s\n' "$output"
fi

if [ "$code" -eq 0 ]; then
  exit 0
fi

joined="$(printf '%s' "$output" | tr '\n' ' ')"

# The questions file's directory may not exist yet.
mkdir -p "$(dirname "$QUESTIONS")" || true

append_line() {
  if ! printf -- '%s\n' "$1" >> "$QUESTIONS"; then
    echo "rollback_alert: warning: could not append to $QUESTIONS" >&2
  fi
}

notify_critical() {
  notify_bin="$(command -v notify-send || true)"
  if [ -n "$notify_bin" ]; then
    "$notify_bin" -u critical "$1" "$2"
  fi
}

if [ "$code" -eq 1 ]; then
  append_line "- $(date '+%Y-%m-%d %H:%M:%S') rollback signal for $MODEL: $joined"
  notify_critical "rollback signal for $MODEL" "$joined"
elif [ "$code" -eq 2 ]; then
  append_line "- $(date '+%Y-%m-%d %H:%M:%S') rollback watch for $MODEL could not read the router's signals: $joined - treat as a failed promotion until checked"
  notify_critical "rollback watch for $MODEL could not read signals" "$joined"
fi

exit "$code"
