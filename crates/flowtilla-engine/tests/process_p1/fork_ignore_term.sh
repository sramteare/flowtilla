#!/bin/sh
# Forks a worker that ignores TERM and then waits: the stand-in for a vLLM or
# SGLang tensor-parallel worker stuck in CUDA teardown. The leader keeps
# TERM's default disposition, so a signal to the process group ends the
# leader and not the worker - the worker is what holds the VRAM until the
# ladder's KILL rung, and the ladder must not answer before it is gone.
# The ignored disposition survives the exec, so the sleeper keeps ignoring
# TERM (as in ignore_term.sh).
# $1: the worker's pid file, $2: the ready marker. The WORKER writes its own
# pid ($$ of the sh that later execs sleep) into a tmp file and mv's it over
# $1 before the marker: the rename is atomic, so a marker that exists implies
# a whole pid file. The leader writing $1 after the fork raced that marker -
# a quicker worker left the test reading a missing or empty file. The test
# waits for the marker before it stops the child, so TERM never races the
# trap's installation.
sh -c 'trap "" TERM; echo $$ >"$1.tmp" && mv "$1.tmp" "$1"; echo ready >"$2"; exec sleep 3600' worker "$1" "$2" &
wait
