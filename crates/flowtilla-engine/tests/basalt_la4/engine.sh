#!/bin/sh
# The happy-path engine: the conformance fake, wrapped in a shell script
# because `argv::launch` puts the engine binary at `argv[0]` and hands the
# engine words after `--serve` (which the fake ignores).
exec python3 "$(dirname "$0")/../../../../conformance/fake-engine/fake_batch.py" "$@"
