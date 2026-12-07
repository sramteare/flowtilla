#!/bin/sh
# Prints what the spawn handed the child: the cards env, the caller's env
# word and the argv, for the spawn tests to read back from the log.
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"
echo "WORD=${FLOWTILLA_TEST_WORD-<unset>}"
echo "ARGC=$#"
i=0
for arg in "$@"; do
	i=$((i + 1))
	echo "ARG$i=$arg"
done