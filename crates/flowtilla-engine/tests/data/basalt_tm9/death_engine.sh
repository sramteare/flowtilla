#!/bin/sh
# TM9's death fake (the engine-death ending): GEN is answered with ONE token, then the
# engine dies - the reader's EOF ends the request (end_core), mid-flight, with no DONE.
# The token stands delivered: Python's `n` counts what the loop wrote (service.py 2306).
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*)
            echo "T 1"
            exit 0
            ;;
        QUIT) exit 0 ;;
    esac
done