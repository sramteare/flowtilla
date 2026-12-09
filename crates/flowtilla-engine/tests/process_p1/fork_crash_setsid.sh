#!/bin/sh
# Forks a worker that LEAVES the leader's process group with `setsid`, then the
# leader ends while the worker is still running: review R4's leak with a worker
# the leader's exit cannot reach. The `KILL` `reap` sends at the leader's exit
# goes to the leader's process GROUP (review F1), and a group signal never
# reaches what left the group - so this worker is ended only by the handle's
# `Drop`, from the pid snapshot read while the leader was still its parent.
# Needs `setsid` on the PATH, as `fork_setsid.sh` does.
#
# The WORKER writes its own pid and its own ready marker, and it writes them
# AFTER `setsid(2)` has run: `setsid` execs the inner `sh` only once the call
# is done, so `$$` of that sh is the pid that execs `sleep`, and a marker that
# exists PROVES the worker is in a group of its own already. The leader must
# not write them where `&` returned: a fork returning only says the child
# EXISTS, and under load the child may not have left the group by the time the
# test reads the tree - then the worker is snapshotted inside the leader's
# group, the group the exit `KILL` reaches, and this test's whole premise (and
# its group asserts) is a coin flip. That is the flake this shape avoids.
#
# `setsid` is used WITHOUT `-f` and does not fork here: the background child of
# a shell without job control is not a process group leader, so `setsid(2)`
# succeeds in the child itself - the pid the worker writes is the sleeper's own,
# its own group leader, which the test checks in `/proc/<pid>/stat`.
#
# $1: the worker's pid file, $2: the ready marker. The pid reaches the file
# through a temp file and `mv`: rename is atomic, so the file appears whole or
# not at all, never half-written, and it lands before the marker. The leader
# holds on `read _hold` - one line from its piped stdin - and then exits 0:
# the test releases it once its snapshot is taken, so no timer races CPU
# load. `read` is a builtin, so the hold adds no child of its own to that
# tree: the snapshot holds the leader and the worker and nothing else.
setsid sh -c 'echo $$ >"$1.tmp" && mv "$1.tmp" "$1"; echo ready >"$2"; exec sleep 3600' _ "$1" "$2" &
read _hold
exit 0
