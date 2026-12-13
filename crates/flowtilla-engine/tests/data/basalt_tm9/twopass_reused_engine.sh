#!/bin/sh
# TM9's two-pass reused stub: the first GEN is answered with a DONE carrying
# `reused=2` and `finish=stop`; the second with a DONE carrying `finish=cancel`,
# `prompt_read=4` and a DIFFERENT `reused=7`. The ending's figures must read the
# FIRST pass's reused - Python books it as `reused0 = min(reused, len(ids))`
# (serve/service.py 2138-2140) and REPLACES the last DONE's `reused` with it
# before `prompt_tokens_seen` and the totals (2291-2292) - so the seen figure is
# min(10, 2 + 4) = 6 and the read 6 - 2 = 4, not min(10, 7 + 4) = 10 and 10 - 7
# = 3. Fields as clamp_engine.sh (process.py 753-766): generated
# prompt_tokens prompt_ms decode_ms finish drafts drafts reused hits lookups
# file_reads offloaded windows prompt_read. No INFO line: a solo engine, the
# request keeps its core between the passes. QUIT ends it.
echo "READY 4096 stop"
gen=0
while read -r line; do
    case "$line" in
        GEN*)
            gen=$((gen + 1))
            if [ "$gen" -eq 1 ]; then
                echo "T 1"
                echo "DONE 1 10 5.0 20.0 stop 0 0 2 0 0 0 0 0 0"
            else
                echo "DONE 1 10 5.0 20.0 cancel 0 0 7 0 0 0 0 0 4"
            fi
            ;;
        QUIT) exit 0 ;;
    esac
done