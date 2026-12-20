#!/bin/sh
# The one executable `--engine-bin` has to be (TG1b-2's real-binary /slots test).
#
# The conformance fake (`conformance/fake-engine/fake_batch.py`) is a Python
# script and the Basalt backend spawns the engine bin as a process
# (`crates/flowtilla-engine/src/basalt/argv.rs`: `[engine_bin, "--serve", ...]`),
# so this is that process. `exec` keeps the fake the very child the router
# spawned: its stdin/stdout ARE the engine's wire, and the stop ladder's signals
# reach it (the fake's reader thread ends on QUIT/EOF, its main loop on the same,
# `fake_batch.py` 54-72, 140).
#
# Two flags of the fake's own (`fake_batch.py` 13-14, 17, 20, 74-77):
#
#   --max-running 2  two slots, so the fake's INFO reports `batch_slots=2` and
#                    `text_prompt=1`. The second is what a TEXT prompt needs:
#                    without it the engine reports no text-prompt support and a
#                    /v1/completions prompt is not the engine's to tokenize
#                    (`crates/flowtilla-engine/src/basalt/session/solo.rs` 107).
#   --multi 1        one token per batch window, so the row's `generated` climbs
#                    one token at a time while the request streams instead of in
#                    one burst of three.
#
# The 20 ms a token takes is the fake's own `STEP` (`fake_batch.py` 20) - slow
# enough to read `/slots` while the request decodes - and it is not a flag: no
# flag of the fake changes it. The two flags stand FIRST so the fake's
# `args.index` (its FIRST occurrence wins, `fake_batch.py` 13-14) reads them even
# behind the router's own words.
if [ "$1" = "--list-flags" ]; then printf '%s\n' --list-flags --serve --model --max-context --max-running --ready --grammar --more-samplers --gbnf-grammar --debug --vision --kv-pool --conversation-cache-dir --multi --reuse --slotcache --slot0solo --soloany --continuous --kv --spec --gpu-plan; exit 0; fi
exec python3 "$(dirname "$0")/../../../../../conformance/fake-engine/fake_batch.py" --max-running 2 --multi 1 "$@"