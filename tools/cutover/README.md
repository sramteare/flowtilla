# tools/cutover

Tools for the MVP cutover documents ([docs/cutover/](../../docs/cutover/)).

## rb1_dryrun.py

The RB1 dry-run harness ([runbook.md](../../docs/cutover/runbook.md) §8): the runbook's spine — the switch, the
forced rollback and the Python's return — run end to end on one host with no GPU work. One `PASS`/`FAIL <step>
<seconds>` line per step; exit 0 only when every step passed and nothing of Flowtilla or the Python remains. A
SIGINT or SIGTERM ends the run through the same cleanup (own trees ended, scratch removed) and exits non-zero.

```
python3 tools/cutover/rb1_dryrun.py [--flowtilla PATH] [--basalt-ref TREE]
                                    [--state-dir DIR] [--soak-secs N] [--json]
```

- `--flowtilla` (default `target/release/flowtilla`) names the release build; the log records the binary and
  the repository commit, so the dry run is run again whenever the commit moves.
- `--basalt-ref` (or the environment's `BASALT_REF`) runs the reference tree's `serve.server --mock-engine` as
  the live Python, on the tree's own venv python (`.venv/bin/python` or `.venv/bin/python3`; a missing tree or
  venv is an error naming both). With neither, the harness's stdlib stand-in runs (the dry run's default) and
  the log says which was used.
- `--state-dir` is the scratch state dir: created and removed by the run, absent or empty, and inside a git
  checkout only when git-ignored (the ignore check reads the nearest existing ancestor's git root, so a
  not-yet-created dir is judged correctly). The default is under the repository's ignored `logs/`; `/tmp` is
  never used unless the caller gives it here.
- `--soak-secs` is the short soak's length (0 skips it; 300 is the dry run's five minutes).
- `--json` prints the run as one compact document (steps with results and seconds, the port, the pids,
  `models_restored`). No request body, key or Authorization value is printed either way.

Rules of the run: no `pkill`/`pgrep`, no name-pattern killing — only the process groups the harness started, by
their pids, and the engine processes this run's unique marker (its fake-engine path under its scratch dir)
finds are ever signalled. The engines run in process groups of their own, so they are re-enumerated by the
marker at the stop and in the cleanup — an engine Flowtilla started after the snapshot is ended too — each by
its own group when it leads one, and only while its command line still carries the marker. Every file lives
under the scratch state dir; the baseline `/v1/models` is compared after the rollback with the pass bar's mask
keys zeroed.

What it does not cover stays with the real window (runbook §8): the live-config comparison, the security
checks and TG1, the GPU figures, the perf sets and the error budget's RAM and card rows.

## test_rb1_dryrun.py

The harness's tests: the happy path end to end on the fakes with a short soak (every step PASS, models
restored, no leftover pid, port or file), a planted failure (a stub binary that refuses to boot) exiting
non-zero with nothing left behind, SIGTERM during the soak running the cleanup and exiting non-zero, and two
unit tests pinning the reference-venv selection and the marker-only engine sweep (a process spawned after any
snapshot is found and ended; an unrelated pid is never signalled). The end-to-end tests need a flowtilla
binary — `$FLOWTILLA_BIN` or `target/release/flowtilla` — and skip without one.

```
python3 tools/cutover/test_rb1_dryrun.py
```