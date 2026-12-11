#!/bin/sh
# TM9's start-up fake: the recorded start-up's INFO lines (startup_info.txt beside
# this script, the pool run's stdout with its server stamp stripped), then READY at
# the conformance fake's context (fake_batch.py:16). QUIT ends it - the stop
# ladder's first rung; every other command is read and passed over (STATS rides
# through, as after_ready writes it without waiting).
cat "$(dirname "$0")/startup_info.txt"
echo "READY 4096 stop"
while read -r line; do
    [ "$line" = "QUIT" ] && exit 0
done