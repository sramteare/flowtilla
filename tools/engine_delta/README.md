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
| `--pin-file FILE` | the `basalt-ref.toml` whose `[goldens.<stem>]` entries carry `python`/`rust` owners for symbols; default `<repo>/tools/basalt-ref.toml` |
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
- **Changed Python symbols** — the top-level functions, classes and
  `Class.method`s of `serve/**/*.py` (except the ignored `serve/tests/*` /
  `serve/web/*`) whose body changed, moved, was added or was removed between
  the two revisions, with the goldens and Rust files that own them from the
  pin file. See "Changed Python symbols" below for the hash and move rules.
  The JSON gains a `"symbols"` key: `changed`, `moved`, `added`, `removed`
  and `unparsable`, each item `{name, old_path, new_path, goldens, rust}`
  (`unparsable` items also carry `path`, `rev` and `error`).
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

## Changed Python symbols

A symbol is a top-level function or class, or a direct method
(`Class.method`), in a `serve/**/*.py` file at a revision. A file that will
not parse (or whose blob cannot be read) is listed under `unparsable` with
its error, never a crash; a path unparsable at either revision is dropped
from both tables, so it yields no `removed`/`added`/`moved` rows, only its
`unparsable` row(s), one per failing revision.

**Hash.** A symbol's body hash is the sha256 of
`ast.dump(node, include_attributes=False)` with the node's docstring
removed (and nested defs/classes' docstrings, which are prose). Only a
leading string statement of a Module, FunctionDef, AsyncFunctionDef or
ClassDef is a docstring: a leading string in an `if`/`for`/`while`/`try`/
`with` body is ordinary body. Comments and blank lines never reach the
AST, and `include_attributes=False` drops line numbers, so a
docstring-only, comment-only, blank-line or reformat-only edit is not a
change; a real body, decorator, default or annotation change is. A
class's hash covers its decorators, bases, keywords and non-def body
statements plus the ordered list of its method names, but not method
bodies (methods are their own symbols): a method-body change reports
`Class.method` only, while adding, removing or reordering a method
changes the class too.

**Move rule.** Symbols are keyed by qualified name without the path
(`Name`, `Class.method`). Matching is by `(name, path)` first (identical
hashes pair first, then the rest by source order), then by `(name, hash)`
for a unique remaining pair, then by name alone for a unique remaining
pair. Same name and hash at a different path is `moved`, not `changed`;
same name with a different hash is `changed` (with both paths when it
moved too); only-old is `removed`, only-new is `added`. The last step is
a heuristic: a lone removed symbol and a lone added symbol of the same
name in different files are reported as one `changed` row labelled
"(changed, moved from ...)", even though the evidence is only that the
old one vanished and a same-named one appeared. When a name is defined
in several files at one revision and the remaining pairs are ambiguous
(more than one old or new candidate), no pairing is guessed: the
leftovers are reported as `removed`/`added` by their full
`path::Name`, which is what distinguishes them.

**Owners.** Each `[goldens.<stem>]` entry of the pin file may carry
`python = ["serve/x.py::Symbol", "serve/x.py::Class.method", ...]` and
`rust = ["crates/.../file.rs", ...]`; a missing key is empty. A
changed/removed/moved symbol matches a `python` entry by name and by its
OLD path (the manifest is written against the old pin); a moved symbol
also matches by name alone, but only when that name belongs to exactly
one manifest path (otherwise no owner is guessed between paths). Added
symbols match by new path. The goldens are the stems, the rust files are
unioned and sorted. An explicitly given `--pin-file` that does not exist
or does not parse (including non-UTF-8) exits 2 with one line; the
default pin path missing stays empty owners.

There is no `--symbols-only` flag: the symbol pass is plain `git ls-tree`
plus `git show` per file, so it always runs; `--skip-goldens` still skips
only the golden re-check.

## Files

- `engine_delta.py` — the CLI: the golden re-check, the classified diff, the
  symbol table/delta and the report.
- `rules.py` — the ordered classification table, the dialect naming and the
  wire-word extraction (pure functions, no git).

## Tests

```
python3 -m unittest tools.tests.test_engine_delta -v
```

The tests build throwaway git repositories under `logs/tmp/` and never touch a
real tree, except for one opt-in row that runs the tool over a real Basalt
checkout when `BASALT_REF` names one (it skips otherwise).