#!/bin/sh
# Writes a ready marker and then sleeps: the anchor test waits for the marker
# before the thread that spawned it exits, so `setpriv` has armed the
# parent-death signal by then - it arms it before it execs this script, so a
# thread that exits straight after `spawn()` can race the arming and the test
# would prove nothing. $1: where the ready marker goes.
echo ready >"$1"
exec sleep 3600