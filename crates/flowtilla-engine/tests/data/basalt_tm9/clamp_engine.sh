#!/bin/sh
# TM9's clamp fake (the DONE-driven cancel): GEN is answered with a DONE whose `finish`
# is `cancel` and whose 14th word is `prompt_read` (process.py 762): the prompt seen is
# reused + read, capped at the prompt (prompt_tokens_seen, service.py 2650-2655).
# Fields: generated=0 prompt_tokens=10 prompt_ms=5.0 decode_ms=0.0 finish=cancel
# drafts=0 0 reused=2 hits=0 lookups=0 file_reads=0 offloaded=0 windows=0 prompt_read=4.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*) echo "DONE 0 10 5.0 0.0 cancel 0 0 2 0 0 0 0 0 4" ;;
        QUIT) exit 0 ;;
    esac
done