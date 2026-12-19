#!/bin/sh
# TM9's over-reuse stub (round 6, L9): the request's prompt is 3 ids, its DONE reports
# `reused=50` - cache hits ABOVE the prompt - and a `prompt_tokens` field of 60. Python
# books the first run's `reused` clamped by the REQUEST's `len(ids)`
# (`basalt @ 0db0a4faa serve/service.py` 2138-2140) and replaces the last DONE's `reused`
# with it (2291-2292), so its totals gain `prompt += seen = 3` and `reused += 3`
# (2304-2305). The Rust tally clamps that `reused0` by the FIRST DONE's own
# `prompt_tokens` (60), so its raw `reused` is 50 and the ending's `.min(seen)` cap is what
# keeps the two sides answering the same: hits = seen = 3, read = seen - 50 = 0.
# `ending_over_reuse_capped` in goldens/endings.json is the reference's own figures for
# this line. Fields as clamp_engine.sh (process.py 753-766): generated prompt_tokens
# prompt_ms decode_ms finish drafts drafts reused hits lookups file_reads offloaded
# windows prompt_read. No INFO line: a solo engine. QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*)
            echo "T 1"
            echo "DONE 1 60 5.0 20.0 stop 0 0 50 0 0 0 0 0 0"
            ;;
        QUIT) exit 0 ;;
    esac
done
