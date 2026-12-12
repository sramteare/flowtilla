# The telemetry tool gate (TM13, layer 1)

The gate runs `llm-stats`' own parsing against Python Basalt's and Flowtilla's
`/metrics` JSON for every case of the TM10 corpus, and compares the parsed
fields field by field - without ever vendoring the tool.

## What the layer checks

`crates/flowtilla-server/tests/tool_gate_telemetry.rs` has two tests:

- `llm_stats_parses_python_and_flowtilla_metrics_alike`: for every corpus
  case, in sorted order, and every model key of its `expected.metrics`, it
  builds one pair - Python's expected block and Flowtilla's
  `assemble_metrics(&input, model, MetricsQuery { include_slots: false,
  model_queue: false })` - writes all pairs to one JSON file under
  `CARGO_TARGET_TMPDIR`, runs `tests/tool_gate_telemetry/drive_pairs.py` on
  them, and fails on any diff (naming case, model, family and field with both
  values), on any driver error, unless the pairs carry no Python non-finite
  floats at all (case 29-nan-and-inf carries some, so a count above zero is
  the M1 regression guard), unless an independent count of the corpus's
  `floats` pointers under `/metrics/<model>/` equals the pairs' python
  non-finite count, and unless the driver's pair count is above zero and
  equal to the number of (case, model) entries.
- `a_planted_field_breaks_the_diff`: the self-test. Seven plants, in-test
  only (never in the product): on the corpus case with a request record
  (`27-one-finished-request`), once per family - `totals.reused + 1`,
  `live.queued + 1`, `requests[0].ttft_s + 0.01`, `live.slots.active + 1` -
  plus one more, the round-3 proof: a record field that is null on both sides
  (`requests[0].draft_len`) dropped on the Flowtilla side only (absent must
  diff, never match null); on the corpus case with non-finite floats
  (`29-nan-and-inf`), twice more - the field where Python has NaN
  (`live.tok_s`) set to null with its `nonfinite` entry removed (the M1
  proof: the hole is then never restored), and a record field that is the
  number 1 on both sides (`requests[1].slot`) set to `true` (the M2 proof:
  the type-aware eq must reject a bool against a number). The driver runs on
  each planted pair, and the expected (family, field) must appear in its
  diffs.

The driver (`python3 -I tests/tool_gate_telemetry/drive_pairs.py --tools-dir
DIR --pairs FILE`) loads `$TOOLS_DIR/llm-stats` through the sibling gate's
`load_tool` (imported from `tests/tool_gate/drive.py`, never copied or
edited), restores each side's non-finite floats from its `nonfinite` pointer
list, and computes five families per side with the tool's OWN functions:

| family | the tool's call | what it parses |
| --- | --- | --- |
| `counters` | `basalt_counters(side)` (llm-stats ls:128-150) | the llama.cpp counter names the `totals`/`live` blocks map onto |
| `records` | every element of `side["requests"]` whole, each beside the tool's own `slot_last(rec)` line (ls:849-889) | the whole record dict over the union of both sides' keys - a key only one side has is a diff naming it - plus the slot line the tool renders from the record |
| `load` | `resident_load({model: side})` (llm-stats ls:204-217) | the `(active, queued)` pair the Load line shows |
| `live` | the whole `side["live"]` block | the fields the tool reads for the Live line and its neighbours (ls:1309-1370) |
| `engine` | the whole `side["engine"]` dict, beside `maya_figures(eng, m)` (ls:745-812) called the way ls:1428 calls it | every engine key over the union of both sides' keys, plus Maya's nine figures (`eng` is the body normalised as ls:169-175 does; `m` is the Prometheus counters, of which the corpus carries none, so `{}`) |

The comparison is type-aware, the way the tool sees values: a bool equals
only the same bool; two numbers (int or float, not bool) equal when their
values are, so `0 == 0.0` as the tool sees them; two NaNs are equal, and an
infinity equals only the same-signed infinity; None equals only None, a
string only an equal string; lists and tuples compare element by element and
length; dicts compare key by key over the union of keys, recursively - and a
key one side lacks is never equal to the other side's value: absent is not
null, and rides in a diff as the token `"<absent>"`. A function the tool
lacks or that raises is an error entry, not a crash. The driver prints one
JSON object `{"pairs": N, "diffs": [...], "errors": [...]}`; every diff names
case, model, family and field with both values (a non-finite value rides as
its `"NaN"`/`"Infinity"`/`"-Infinity"` token, since JSON cannot hold it).

## The fixture-pair source

The pairs are the TM10 golden corpus under
`crates/flowtilla-server/tests/data/metrics_tm10/`: each case's
`expected.metrics[model]` is Python Basalt's `/metrics` block for that model,
as `tools/metrics_fixtures.py` recorded it from the real Python reference
(basalt @ 0db0a4faa, `serve/service.py` 1196-1251 and `serve/router.py`
793-817), never edited by hand. The case's `input` + `input_floats` feed
`MetricsInput::from_json`, and the case's `floats` list plus
`MetricsJson.nonfinite` carry the non-finite floats as `null` holes with
their RFC 6901 pointers, so the pairs file stays JSON and the driver
restores both sides the same way.

## How to run it

The tool is never vendored: the gate reads it from the operator's tools dir
at run time. The integrator exports `FLOWTILLA_TOOLS_DIR` (the directory
holding `llm-stats`); unset or empty, both tests print
`skipped: FLOWTILLA_TOOLS_DIR is not set` and pass, as `tool_gate.rs` does.

```sh
FLOWTILLA_TOOLS_DIR=/path/to/llm-tools/bin \
  cargo nextest run -p flowtilla-server --test tool_gate_telemetry
```

No bytecode is written beside the tool (`sys.dont_write_bytecode`), and the
tool file is read from the tools dir at run time only.

## The plants

`tests/tool_gate_telemetry/plants.sh` plants five product-side changes in
`crates/flowtilla-server/src/telemetry/assemble.rs`, each caught by
`llm_stats_parses_python_and_flowtilla_metrics_alike` (the corpus test may
also fail; that is fine): P1 `totals.reused` off by one, P2 `live.queued` off
by one, P3 a record's `ttft_s` dropped, P4 `live.slots.active` off by one,
P5 a non-finite value comes out as `null` without its `nonfinite` entry
(put_float's record dropped; caught by the corpus test naming
`29-nan-and-inf`'s `live.tok_s`).

The round-2 rule: a plant counts as CAUGHT only when the failing test's
output names the planted field, not merely when the test fails. Each plant
carries its expected diff-line strings (`<family>.<field>: python`, the shape
the corpus test prints for every diff; P5 names the case too), checked in its
log; a failure without them is `NOT CAUGHT (wrong reason)`.

The script's python replacement runs `python3 -I -`. It exports
`FLOWTILLA_TOOLS_DIR` from its caller (unset is a SCRIPT ERROR), keeps its
snapshot and logs in `target/plants/tm13/` only, runs the baseline first,
judges each plant by the rule above, restores every file from the snapshot it
made in that run and checks each md5 against its starting value. Exit 0 when
all plants were caught, exit 1 when any was NOT CAUGHT, exit 2 on a SCRIPT
ERROR. Run it as a whole through the operator's token; its own cargo calls
stay plain.

## Later layers

Layer 1 is the corpus: fixtures Python already produced. Layer 2 - a live
run, a real Python capture against a running server - comes later.