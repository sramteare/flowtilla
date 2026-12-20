# engine_delta

Reports what changed between two Basalt engine versions, so the Flowtilla port
knows what to port: which engine files carry a new wire protocol word, which
served model's dialect moved, and which golden generators now disagree.

Python standard library only. Every git call is read-only.

## Usage

```
python3 tools/engine_delta/engine_delta.py \
    --tree DIR --old REV --new REV \
    [--served NAMES] [--python PY] [--fixtures-dir DIR] [--repo DIR] \
    [--skip-goldens] --out REPORT.md [--json REPORT.json]
```

| option | meaning |
| --- | --- |
| `--tree DIR` | a Basalt git checkout holding both revisions; its `serve/` is compared |
| `--old REV`, `--new REV` | a commit or a tag in that tree (`0db0a4faa`, `v0.10.0`) |
| `--served NAMES` | the dialects we serve, comma separated (`deepseek41,qwen4`); default none |
| `--python PY` | the interpreter running the golden generators; default `<tree>/.venv/bin/python` |
| `--fixtures-dir DIR` | where the golden generators live; default `<repo>/tools` |
| `--repo DIR` | the Flowtilla repo root; default two levels above `engine_delta.py` |
| `--skip-goldens` | skip the golden re-check (and the HEAD check that goes with it) |
| `--out`, `--json` | the markdown report and the same data as JSON |

Exit 0 when the report was written, whatever it found. Exit 2 with a one-line
message on stderr for a usage error: a missing `--tree` directory, an unknown
revision, or a tree whose HEAD is not at `--new` while the goldens run.

Example:

```
python3 tools/engine_delta/engine_delta.py \
    --tree ../basalt --old 0db0a4faa --new v0.10.0 --served deepseek41,qwen4 \
    --out logs/engine-delta.md --json logs/engine-delta.json
```

## What the report says

- **Must port before use (wire/protocol)** — one `- [ ] TASK:` line per engine
  file whose changed lines carry a wire word (an upper-case token or a `:word`
  inside a string literal), with up to three example lines. The engine diff is
  move-aware: lines are compared as a multiset over every `serve/engine/*.py`
  of both revisions, so a file split between the two revisions (v0.10.0 split
  `serve/engine/process.py` into `process_*.py`) is not reported as a whole new
  file.
- **Changed goldens** — the generators whose `--check` now exits 1, crashed, or
  wrote files (`--check` must not write; the paths are listed, nothing is
  undone), with their last 20 lines of output.
- **Port soon (shared behaviour)** — every other changed `serve/` file, with
  its status and `--numstat` counts, plus the engine files whose changed lines
  carry no wire word.
- **Port for served models / Not served** — the changed `serve/models/` files,
  split by `--served`.
- **Moved, no change** — the engine files that only moved.
- **Golden generators** — every generator and its result.
- **Ignored** — a count per rule for `serve/tests/*` and `serve/web/*`.

## Files

- `engine_delta.py` — the CLI: the golden re-check, the classified diff and
  the report.
- `rules.py` — the ordered classification table, the dialect naming and the
  wire-word extraction (pure functions, no git).

## Tests

```
python3 -m unittest tools.tests.test_engine_delta -v
```

The tests build throwaway git repositories under `logs/tmp/` and never touch a
real tree, except for one opt-in row that runs the tool over a real Basalt
checkout when `BASALT_REF` names one (it skips otherwise).