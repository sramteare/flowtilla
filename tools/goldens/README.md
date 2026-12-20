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
