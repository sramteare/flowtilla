#!/bin/sh
# Forks a worker that outlives the leader, then the leader ends while the
# worker is still running: the shape review R3 and R4 are about. Once the
# leader is reaped its workers reparent, the pid tree cannot be read again,
# and the worker's process group id is the reaped leader's pid - a number the
# kernel may hand to a stranger from then on.
#
# $1: the worker's pid file, $2: the ready marker, $3: the seconds the leader
# holds. The hold is long enough for the test to read the pid tree while the
# leader is still the worker's parent; `exec` keeps the hold from adding a
# child of its own to that tree, so the snapshot holds the leader and the
# worker and nothing else.
(
	exec sleep 3600
) &
worker=$!
echo "$worker" >"$1"
echo ready >"$2"
exec sleep "$3"