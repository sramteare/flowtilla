#!/bin/sh
# TM9's not-sent fake (the requests the engine took but never sent): GEN is answered
# with ONE token, then the engine dies 0.6 s later - long enough for a second request
# to queue behind the first on the solo control line, short enough for the test to see
# the first request's death terminal before the stub is gone. The queued request was
# taken by the engine and never sent: Python's `busy=True` is set BEFORE
# `engine.generate` (serve/service.py 1852, the generate at 1925), so its `finally`
# (2282-2309) adds the figures for this ending too - the not-sent `EngineDied` is
# raised INSIDE generate (process.py 2024). QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*)
            echo "T 1"
            sleep 0.6
            exit 0
            ;;
        QUIT) exit 0 ;;
    esac
done