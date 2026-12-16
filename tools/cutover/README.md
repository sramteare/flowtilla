# tools/cutover

Tools for the MVP cutover documents ([docs/cutover/](../../docs/cutover/)).

## rb1_dryrun.py

The RB1 dry-run harness ([runbook.md](../../docs/cutover/runbook.md) §8): the runbook's spine — pre-checks,
switch in, a chat, the short soak, one forced rollback by a planted trigger, the teardown and the Python's
return — run end to end on one host with no GPU work. One `PASS`/`FAIL <step> <seconds>` line per step; exit 0
only when every step passed and nothing of Flowtilla or the Python remains.

```
python3 tools/cutover/rb1_dryrun.py [--flowtilla PATH] [--basalt-ref TREE]
                                    [--state-dir DIR] [--soak-secs N] [--json]
```

- `--flowtilla` (default `target/release/flowtilla`) names the release build; the log records the binary and
  the repository commit, so the dry run is run again whenever the commit moves.
- `--basalt-ref` (or the environment's `BASALT_REF`) runs the reference tree's `serve.server --mock-engine` as
  the live Python; with neither, the harness's stdlib stand-in runs (the dry run's default) and the log says
  which was used.
- `--state-dir` is the scratch state dir: created and removed by the run, absent or empty, and inside a git
  checkout only when git-ignored. The default is under the repository's ignored `logs/`; `/tmp` is never used
  unless the caller gives it here.
- `--soak-secs` is the short soak's length (0 skips it; 300 is the dry run's five minutes).
- `--json` prints the run as one compact document (steps with results and seconds, the port, the pids,
  `models_restored`). No request body, key or Authorization value is printed either way.

Rules of the run: no `pkill`/`pgrep`, no name-pattern killing — only the process groups the harness started,
by their pids, are ever signalled; every file lives under the scratch state dir; the baseline `/v1/models` is
compared after the rollback with the pass bar's mask keys zeroed.

What it does not cover stays with the real window (runbook §8): the live-config comparison, the GPU figures,
the perf sets and the error budget's RAM and card rows.

## test_rb1_dryrun.py

The harness's tests: the happy path end to end on the fakes (every step PASS, models restored, no leftover
pid, port or file) and a planted failure (a stub binary that refuses to boot) exiting non-zero with nothing
left behind. The happy path needs a flowtilla binary — `$FLOWTILLA_BIN` or `target/release/flowtilla` — and
skips without one.

```
python3 tools/cutover/test_rb1_dryrun.py
```