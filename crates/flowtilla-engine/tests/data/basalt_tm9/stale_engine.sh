#!/bin/sh
# TM9's stale-process stub: one INFO line, READY, and - when named `--kid-dir` -
# a grandchild that inherits stdout and outlives the main process. Killing the
# main process then reports the death (the owner reaps it) while the stdout pipe
# stays open: no EOF, so the old session task lives past a respawn - the late
# ending's window. The grandchild's pid goes to <kid-dir>/kid-<pid>.pid for the
# test to kill.
#
# The grandchild leaves the process group (`setsid`): the spawn ladder KILLs the
# engine's GROUP when its leader exits (process/spawn.rs, review F1), and a
# member that left with setsid is not signalled there (review B1) - an in-group
# `sleep` would die with the leader and the pipe would EOF before the test's
# respawn. GEN is answered with one token and no DONE: the request is
# mid-decode. QUIT ends it.
KID_DIR=""
prev=""
for arg in "$@"; do
    case "$prev" in
        --kid-dir) KID_DIR="$arg" ;;
    esac
    prev="$arg"
done
echo "INFO engine=stale-stub"
echo "READY 4096 stop"
if [ -n "$KID_DIR" ]; then
    setsid sleep 30 &
    echo $! > "$KID_DIR/kid-$$.pid"
fi
while read -r line; do
    case "$line" in
        GEN*) echo "T 1" ;;
        QUIT) exit 0 ;;
    esac
done