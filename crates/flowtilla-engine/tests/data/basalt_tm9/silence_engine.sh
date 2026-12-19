#!/bin/sh
# TM9's silence fake (the stall ending, session_run_bounds): GEN is answered with ONE token
# and then the stub goes SILENT - no DONE, no EOF, no further line. The first token moves
# the request's bound to Stall; the silence runs it out, and the stall ends the request with
# a TimedOut (the stall site's note_ending). A test shrinks the stall bound to seconds.
# QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*) echo "T 1" ;;
        QUIT) exit 0 ;;
    esac
done