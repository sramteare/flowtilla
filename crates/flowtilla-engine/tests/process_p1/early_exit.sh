#!/bin/sh
# Exits early with a log tail: the death note's fixture. $1: the exit code.
echo "first line"
echo "second line"
echo "ERR the pack is missing"
echo "last line"
exit "${1:-3}"