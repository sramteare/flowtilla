# Golden generators

Every `tools/*_fixtures.py` generates a golden file from the real Basalt
Python. The one reference-pin file for all of them is
[`../basalt-ref.toml`](../basalt-ref.toml): `[refs]` names a Basalt
checkout by full commit, and each `[goldens.<script stem>]` entry names
the ref it needs, the files it writes, any extra arguments, and its
family. Each generator loads `pin.py` and calls `require_pin(__file__)`
at module top level, immediately after its stdlib imports and before any
`$BASALT_REF` check, `sys.path` change, `serve` import or load of another
generator, so a generator loaded by another (e.g. `le4_fixtures` from
`c1a_reply_fixtures`, `ld1`/`ld3` from `ld8_fixtures`) is pinned on load
too. It refuses (exit 2) when `$BASALT_REF` is unset, is not the checkout
root, or is not at the pinned commit. Override for delta runs at a new
ref with `FLOWTILLA_ALLOW_REF_MISMATCH=1` (warning instead of exit 2).
`ref = "none"` generators need no checkout.

## Regenerate / check

```sh
python3 tools/goldens/run.py --basalt-dir v0.7.1-70="$BASALT_OLD" \
                             --basalt-dir v0.10.0="$BASALT_NEW" --check
# drop --check to regenerate; add --ref <name> / --family <tag> to select
python3 tools/goldens/run.py --list
```

`--basalt-dir NAME=PATH` points a ref name at a checkout; the
generator runs with that checkout's `.venv/bin/python -I`. Generators
whose entry has pack arguments are skipped unless `--pack PATH` is
given (only a lone `--pack` entry receives it). `run.py` prints
`PASS`/`FAIL`/`SKIP` per script and exits non-zero on any `FAIL`.
Single generators still work directly:

```sh
BASALT_REF="$BASALT_OLD" "$BASALT_OLD/.venv/bin/python" -I tools/ld4_fixtures.py [--check]
```

## Python symbols and Rust owners (`python` / `rust`)

Each `[goldens.<stem>]` entry may also carry:

- `python`: the Basalt Python symbols the generator calls or whose
  behaviour its golden pins, as `"serve/x.py::name"` (a top-level
  function or class) or `"serve/x.py::Class.method"` (a method defined
  directly in that class) - exactly the names `tools/engine_delta`'s
  symbol table uses. Fill it from the generator's `from serve.x import
  a, b` lines (each imported function/class is a symbol at `serve/x.py`)
  plus the symbols its docstring cites; check whether a cited name is a
  top-level function, a class, or a method of a top-level class, and use
  the enclosing top-level function when the cited name is nested (e.g.
  a handler method defined inside `make_handler`). Keep the list to what
  the generator really exercises - typically 5-25 entries, never every
  symbol of a file, and omit symbols the docstring says are not
  generated.
- `rust`: the Rust source files that port that behaviour - the files
  the golden's Rust tests exercise. Find the tests with
  `grep -rln "<output file name>" crates/*/tests crates/*/src`, then map
  their `use flowtilla_...::` paths to the defining `src` files. List
  1-6 `src` files, never test files.

Verify the two keys against the pinned commits and this repo:

```sh
python3 tools/goldens/run.py --verify-manifest \
                             --basalt-dir v0.7.1-70="$BASALT_OLD" \
                             --basalt-dir v0.10.0="$BASALT_NEW"
```

It prints `OK <stem>` or `BAD <stem>: <reason>` per entry, and exits 1
on any `BAD`. Every entry's `rust` paths are checked against this repo
and every `python` spec's shape (`serve/...py::Name` or
`::Class.method`) is checked, whatever the ref. Only the
symbol-exists check needs a `--basalt-dir` for the entry's ref
(`git -C <checkout> show <pinned commit>:<path>`, parsed with `ast`):
without one it prints
`SKIP <stem>: python symbols not checked (no --basalt-dir for <ref>)`
instead of `OK`, and if no entry's python symbols could be checked it
ends with a line saying so. A `ref = "none"` entry with `python`
entries is `BAD`. `tools/check.sh fast` runs this manifest check (the `manifest` step, without `--basalt-dir`), and a code move must update the manifest in the same PR.

## Citing the Python reference in Rust code

New and touched Rust code cites Basalt Python by symbol, as
`serve/x.py::name` or `serve/x.py::Class.method` (the same form as the
`python` specs above), never by line numbers: line numbers rot on every
upstream release, so a moved file must not break the trail. The `cite`
step of `tools/check.sh` runs `tools/cite_check.py` over the diff of
`crates/**/*.rs` against the merge base with `origin/integration/2026-12-21`
(or `origin/main`, `main`, `$CITE_BASE`, or `--base REF`) and flags every
added line that cites a `serve/*.py` file by line number. An added line
whose whitespace-normalised text equals a removed line in the same diff
is a pure move, not a touched line, and is not flagged (pairing is
one-to-one); after move matching, an added line whose
whitespace-normalised text already exists anywhere in the base tree's
`crates/**/*.rs` is a copy of existing text, not a new citation, and is
not flagged either (the summary reports moved and copied counts
separately); `--range A..B` checks exactly `git diff A B` instead, so a
merge commit `M` can be checked with `--range M^1..M`. The existing
line citations stay until their line is touched.

## Moving a pin

1. Point a checkout at the new commit and confirm it runs.
2. Change the `[refs]` commit and/or the entry's `ref` in
   `tools/basalt-ref.toml`.
3. Regenerate (drop `--check`) and review the diff of every golden
   the entry lists.
4. Re-run the `--check` command above; it must be clean.

## Tests

```sh
python3 -m unittest discover -s tools/goldens/tests
```
