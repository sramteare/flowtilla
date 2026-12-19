#!/bin/sh
# TM9's DONE-error fake (the engine-error DONE ending): GEN is answered with a DONE whose
# `finish` field (f[5], process.py 753) is `error` - the request ends as an engine error,
# not a Done: serve/service.py 2130-2137 raises EngineError when the last DONE says
# "error" or "room", and the engine-error DONE branch (session_run_passes) notes the
# figures before that terminal. The DONE carries the request's own figures (generated=2,
# prompt_tokens=3, reused=0). QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*) echo "DONE 2 3 5.0 2000.0 error 0 0 0" ;;
        QUIT) exit 0 ;;
    esac
done