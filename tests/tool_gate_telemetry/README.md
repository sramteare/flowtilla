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
  values), on any driver error, and unless the driver's pair count is above
  zero and equal to the number of (case, model) entries.
- `a_planted_field_breaks_the_diff`: the self-test. For the corpus case with
  a request record (`27-one-finished-request`), the Flowtilla side is mutated
  in-test (never in the product) once per family - `totals.reused + 1`,
  `live.queued + 1`, `requests[0].ttft_s + 0.01`, `live.slots.active + 1` -
  the driver runs on each planted pair, and the expected (family, field) must
  appear in its diffs.

The driver (`python3 -I tests/tool_gate_telemetry/drive_pairs.py --tools-dir
DIR --pairs FILE`) loads `$TOOLS_DIR/llm-stats` through the sibling gate's
`load_tool` (imported from `tests/tool_gate/drive.py`, never copied or
edited), restores each side's non-finite floats from its `nonfinite` pointer
list, and computes four families per side with the tool's OWN functions:

| family | the tool's call | what it parses |
| --- | --- | --- |
| `counters` | `basalt_counters(side)` (llm-stats ls:128-150) | the llama.cpp counter names the `totals`/`live` blocks map onto |
| `records` | every element of `side["requests"]` projected on the keys the tool reads from a record | `time` (rec_owner ls:841-843), `slot` (rec_owner ls:846), `prompt_tokens` (slot_last ls:859-866), `reused` (slot_last ls:859, 864-865), `output_tokens` (slot_last ls:874-878), `ttft_s` (slot_last ls:867-872), `duration_s` (total_sample ls:1048-1050), `prompt_ms` (total_sample ls:1053, 1070-1074), `decode_tok_s` (slot_last ls:879-883), `drafts_offered`/`drafts_accepted` (slot_last ls:884-887) |
| `load` | `resident_load({model: side})` (llm-stats ls:204-217) | the `(active, queued)` pair the Load line shows |
| `engine` | the engine keys the survey lists (ls:1265-1283, 1503-1507, 1540-1549) | `model`, `version`, `quant`, `kv`, `expert_total`, `slot_cards` |

The comparison is plain Python equality per field, so `0 == 0.0` as the tool
sees them; two NaNs compare equal. A function the tool lacks is an error
entry, not a crash. The driver prints one JSON object
`{"pairs": N, "diffs": [...], "errors": [...]}`; every diff names case,
model, family and field with both values (a non-finite value rides as its
`"NaN"`/`"Infinity"`/`"-Infinity"` token, since JSON cannot hold it).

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

`tests/tool_gate_telemetry/plants.sh` plants four product-side changes in
`crates/flowtilla-server/src/telemetry/assemble.rs`, each caught by
`llm_stats_parses_python_and_flowtilla_metrics_alike` (the corpus test may
also fail; that is fine): P1 `totals.reused` off by one, P2 `live.queued` off
by one, P3 a record's `ttft_s` dropped, P4 `live.slots.active` off by one.
It exports `FLOWTILLA_TOOLS_DIR` from its caller (unset is a SCRIPT ERROR),
keeps its snapshot and logs in `target/plants/tm13/` only, runs the baseline
first, judges each plant by the integrator's plant-judging rule, restores
every file from the snapshot it made in that run and checks each md5 against
its starting value. Exit 0 when all plants were caught, exit 1 when any was
NOT CAUGHT, exit 2 on a SCRIPT ERROR. Run it as a whole through the
operator's token; its own cargo calls stay plain.

## Later layers

Layer 1 is the corpus: fixtures Python already produced. Layer 2 - a live
run, a real Python capture against a running server - comes later.