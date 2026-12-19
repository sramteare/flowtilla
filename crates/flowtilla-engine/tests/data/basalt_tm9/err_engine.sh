#!/bin/sh
# TM9's error fake (the engine-error ending): GEN is answered with an ERR line - the
# core ends the request as an error (session/solo.rs 349), with no DONE. QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*) echo "ERR boom: mid-request failure" ;;
        QUIT) exit 0 ;;
    esac
done