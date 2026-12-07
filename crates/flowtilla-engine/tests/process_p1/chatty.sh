#!/bin/sh
# Writes blocks of lines with a one-second pause between them: the child
# holds the log's descriptor open the whole time, which is what a rename
# rotation breaks (the rename moves the directory entry, not the inode, so
# the child goes on writing to the copy without bound and name.log goes
# missing under the death note). $1: the lines per block.
block=0
while :; do
	line=0
	while [ "$line" -lt "$1" ]; do
		echo "fill block $block line $line"
		line=$((line + 1))
	done
	echo "marker $block"
	block=$((block + 1))
	sleep 1
done