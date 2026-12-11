#!/bin/sh
# TM9's no-DONE fake (the no-DONE endings: cancel and disconnect mid-decode): GEN is
# answered with ONE token and NOTHING else - a STOP is never answered with a DONE, the
# stub just keeps reading until QUIT. So the request's ending cannot come from a DONE
# line: it is a genuine no-DONE ending (Python's `last = {}`, serve/service.py 2286-2288).
# QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*) echo "T 1" ;;
        QUIT) exit 0 ;;
        *) ;; # STOP and everything else: read on, answer nothing (no DONE)
    esac
done