#!/bin/sh
# Forks a worker that leaves the process group with setsid: the stand-in for
# a worker that calls setsid, so a signal to the group cannot reach it and
# only the pid tree - read before the first signal, while the leader is still
# its parent - can find it. Once the leader is reaped the group is empty, so
# the ladder's KILL to the group answers ESRCH: "gone", not an error.
# $1: where the worker's pid goes. $2: the ready marker, written after the
# worker's trap is installed.
setsid sh -c 'trap "" TERM; echo ready >"$1"; exec sleep 3600' _ "$2" &
worker=$!
echo "$worker" >"$1"
wait