#!/bin/sh
# Forks a sleeping grandchild and waits for it: the stand-in for vLLM's and
# SGLang's forked VRAM-holding workers. The pid tree must hold both, and a
# signal to the process group must end both. $1: where the grandchild's pid
# is written.
#
# The pid lands through a `mv`: rename is atomic, so `$1` appears whole or not
# at all, never truncated-but-there - a test that waits for the file to exist
# and then reads it never reads an empty one.
sleep 3600 &
grandchild=$!
echo "$grandchild" >"$1.tmp" && mv "$1.tmp" "$1"
echo "forked $grandchild"
wait