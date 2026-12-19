# PYDIGITS goldens and plants

The golden `golden.json` records a real Python's own answers for the
`pydigits` helper (`crates/flowtilla-config/src/pydigits.rs`):

- `python_version`: `sys.version` as produced;
- `isdigit_ranges`: sorted inclusive `[start, end]` code point ranges of the
  code points whose `chr(cp).isdigit()` is true;
- `decimal_zero_cps`: the code points whose `int(chr(cp))` is 0 that start a
  run of ten (the generator asserts the next nine hold the values 1..9, so
  every run is exactly ten);
- `strings`: the hand-chosen cases with Python's own `isdigit` and `int` -
  the exact integer as a decimal STRING, `null` where `int` raises.

Surrogates `0xD800..=0xDFFF` are skipped; every other code point is scanned.

## Regenerating

`golden.json` is generated, never hand-edited. Run the generator with a real
Python; `BASALT_REF` must name the reference tree (the generator only needs a
Python, but it takes the tree the way every generator in this repo takes it):

```sh
BASALT_REF=$BASALT_REF $BASALT_REF/.venv/bin/python -I gen_pydigits.py
BASALT_REF=$BASALT_REF $BASALT_REF/.venv/bin/python -I gen_pydigits.py --check
```

A plain run writes `golden.json` next to the script and prints the module's
two const tables (decimal literals with `_` separators, one entry per line);
paste them under the doc comments in `src/pydigits.rs`. `--check` compares the golden byte for
byte and changes nothing.

## Plants

`plants.sh` breaks `src/pydigits.rs` once per assertion of
`tests/pydigits.rs`, runs `cargo nextest run --retries 0 -p
flowtilla-config -E 'binary(/pydigits/)'` plain (the whole script is run
through the guard and the test-slot token, rules file), requires the NAMED
test among the FAIL lines with N > 0 tests run, restores the file from the
copy in `target/plants/` and md5-checks it at the end.