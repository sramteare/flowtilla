#!/bin/sh
# TM9's words fake: one INFO line carrying the words the test names - an integer
# (`spill_total`), a comma string (`slot_cards`) and a plain word - then READY.
echo "INFO spill_total=12 slot_cards=0,1 name=x"
echo "READY 4096 stop"
while read -r line; do
    [ "$line" = "QUIT" ] && exit 0
done