#!/bin/sh
# Forks a worker that leaves the process group with setsid: the stand-in for
# a worker that calls setsid, so a signal to the group cannot reach it and
# only the pid tree - read before the first signal, while the leader is still
# its parent - can find it. Once the leader is reaped the group is empty, so
# the ladder's KILL to the group answers ESRCH: "gone", not an error.
# $1: the worker's pid file, $2: the ready marker. The WORKER writes its own
# pid ($$ of the sh that setsid runs and that later execs sleep, so it is
# read after setsid) into a tmp file and mv's it over $1 before the marker:
# the rename is atomic, so a marker that exists implies a whole pid file.
# The leader writing $1 after the fork raced that marker - a quicker worker
# left the test reading a missing or empty file.
setsid sh -c 'trap "" TERM; echo $$ >"$1.tmp" && mv "$1.tmp" "$1"; echo ready >"$2"; exec sleep 3600' _ "$1" "$2" &
wait
