#!/bin/sh
# Reads one line; QUIT ends it cleanly (Basalt's QUIT word, docs/design.md
# section 5.2). Any other word leaves it running.
read -r word
if [ "$word" = "QUIT" ]; then
	echo "quitting"
	exit 0
fi
echo "unexpected: $word"
sleep 3600