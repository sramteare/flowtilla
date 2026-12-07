#!/bin/sh
# Writes one line to each stream: stdout and stderr both land in the log.
echo "to stdout"
echo "to stderr" >&2