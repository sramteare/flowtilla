#!/bin/sh
# Forks a worker that ignores TERM and then waits: the stand-in for a vLLM or
# SGLang tensor-parallel worker stuck in CUDA teardown. The leader keeps
# TERM's default disposition, so a signal to the process group ends the
# leader and not the worker - the worker is what holds the VRAM until the
# ladder's KILL rung, and the ladder must not answer before it is gone.
# The ignored disposition survives the exec, so the sleeper keeps ignoring
# TERM (as in ignore_term.sh).
# $1: where the worker's pid goes. $2: the ready marker, written after the
# worker's trap is installed - the test waits for it before it stops the
# child, so TERM never races the trap's installation.
(
	trap '' TERM
	echo ready >"$2"
	exec sleep 3600
) &
worker=$!
echo "$worker" >"$1"
wait