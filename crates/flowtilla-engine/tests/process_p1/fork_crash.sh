#!/bin/sh
# Forks a worker that outlives the leader, then the leader ends while the
# worker is still running: the shape review R3 and R4 are about. Once the
# leader is reaped its workers reparent, the pid tree cannot be read again,
# and the worker's process group id is the reaped leader's pid - a number the
# kernel may hand to a stranger from then on.
#
# $1: the worker's pid file, $2: the ready marker. The leader holds on
# `read _hold` - one line from its piped stdin - and then exits 0: the test
# releases it once its tree read is done, so no timer races CPU load, and
# the end the test waits for is the script's own, not a signal. `read` is a
# builtin, so the hold adds no child of its own to that tree: the snapshot
# holds the leader and the worker and nothing else.
(
	exec sleep 3600
) &
worker=$!
echo "$worker" >"$1"
echo ready >"$2"
read _hold
exit 0