#!/bin/sh
# TM9's silent fake: READY and not one INFO word - `engine_info()` owes
# `Unsupported` until the first INFO word arrives. QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    [ "$line" = "QUIT" ] && exit 0
done