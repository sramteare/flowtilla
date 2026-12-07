#!/bin/sh
# Ignores TERM: the stop ladder must end it with KILL within the bounds.
# The sleep is exec'd, so the child IS the sleeper (one pid, no separate
# process for a signal to miss). $1: where the ready marker is written,
# after the trap is installed - the test waits for it before it stops the
# child, so TERM never races the trap's installation. An ignored
# disposition survives the exec, so the sleeper keeps ignoring TERM.
trap '' TERM
echo ready >"$1"
echo "ignoring TERM"
exec sleep 3600