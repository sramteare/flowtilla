#!/bin/sh
# TM9's late-INFO stub: one INFO line at start, READY, and a SECOND INFO line
# AFTER READY - printed when the first GEN arrives, so a test can prove the word
# reached engine_info() through the post-READY path (the side task's feed_words,
# session_run_side.rs 25; P523-526). QUIT ends it.
echo "INFO engine=late-stub"
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*)
            echo "INFO late=1"
            echo "T 1"
            echo "DONE 1 3 5.0 2000.0 stop 0 0 0"
            ;;
        QUIT) exit 0 ;;
    esac
done