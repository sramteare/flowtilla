#!/bin/sh
# TM9's decode fake (the cancel and the disconnect endings): GEN is answered with one
# token, then a 1 s pause - the test cancels or leaves inside it - then the second
# token and the DONE. No DONE has arrived when the ending lands, so Python's `last`
# is `{}` there (service.py 2282-2309). QUIT ends it.
echo "READY 4096 stop"
while read -r line; do
    case "$line" in
        GEN*)
            echo "T 1"
            sleep 1
            echo "T 2"
            echo "DONE 2 3 5.0 2000.0 stop 0 0 0"
            ;;
        QUIT) exit 0 ;;
    esac
done