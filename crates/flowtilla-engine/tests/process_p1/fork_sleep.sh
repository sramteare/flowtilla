#!/bin/sh
# Forks a sleeping grandchild and waits for it: the stand-in for vLLM's and
# SGLang's forked VRAM-holding workers. The pid tree must hold both, and a
# signal to the process group must end both. $1: where the grandchild's pid
# is written.
sleep 3600 &
grandchild=$!
echo "$grandchild" >"$1"
echo "forked $grandchild"
wait