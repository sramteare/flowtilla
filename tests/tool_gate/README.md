# The tool compatibility gate (TG1c, plan §10.2)

The gate runs the operator tools' OWN parsing against a running Flowtilla and
compares the parsed fields with Python Basalt's - without ever vendoring the
tools.

## What it checks

`crates/flowtilla-server/tests/tool_gate.rs` boots the real `flowtilla`
binary on a REAL Basalt model - the one loaded model alias `m`, no requests,
over the conformance fake engine - runs `tests/tool_gate/drive.py` against its
port, and compares the driver's JSON with
`tests/tool_gate/golden/flowtilla_vs_python.json`.

The state is a Basalt model, and not the `boot_openai_child.rs` fake child
this gate booted before, because the golden's `info.ctx` and `slots` figures
are the engine's own: `meta.n_ctx` is `engine.max_context or known_ctx or
configured_ctx` (`serve/service.py` 120-121) and every `/slots` row's `n_ctx`
is `engine.max_context` with `max(1, engine.batch)` rows (1080, 1086, 1148).
The `openai_child` fake child answers only `/health`: it has no context to
report and publishes no live facts, so those fields could never reach Python's
figures whatever the static engine facts carry. The test boots:

- ONE Basalt model (a config entry with no `"backend"` is Basalt), alias `m`,
  over the real minimal pack the test writes (`write_model_pack`, the
  `pk2_pack_boot` layout: a `qwen4exp`/`qwen4` meta plus the tiny qwen4
  tokenizer of `crates/flowtilla-server/tests/data/lc5b_tok/`), configured
  `--max-context` the fake's own READY context (4096) - the static facts'
  `n_ctx` before any start (`main.rs`' `configured_context`, the
  `serve/engine/process.py` 317-318 seed);
- the conformance fake engine (`conformance/fake-engine/fake_batch.py`, the
  Basalt test suite's own scripted engine) behind the raw-byte tee
  (`crates/flowtilla-engine/tests/basalt_la4/tee_engine.py`), at the same
  `--max-running 2` and `--ready 4096` the Python capture runs - the engine
  script the test writes (`engine_bin`) also answers the Python router's
  start-up probes (`--list-flags`, `--gpu-plan`), which the Flowtilla boot
  never sends;
- `HOME` pointed at the test's scratch dir (the pack's cache dir lands under
  `$HOME/.cache/basalt`, PK2's rule - never the real `$HOME`).

Both servers then read the same READY context and the same INFO words
(`engine=0.0.1`, `batch_slots=2`), so the parsed fields meet on the figures
both engines answered.

The driver (`python3 -I tests/tool_gate/drive.py --tools-dir DIR --port N
[--proc-root P]`) loads `$TOOLS_DIR/llm-stats` as a module
(`importlib.machinery.SourceFileLoader` - the file has no `.py` suffix),
points it at the port through the tool's own `configure()`, and runs the
tool's own functions:

| field | the tool's call | what it parses |
| --- | --- | --- |
| `engine` | `detect()` | the engine id from `/health` + `/v1/status` |
| `info` | `server_info()` | `model` and `ctx` from `/v1/models`, falling back to `/props` |
| `cards` | `server_cards()` | the `/v1/cards` map `{card: {reserved_by, residents}}` |
| `counters` | `basalt_counters(get("/metrics"))` | the llama.cpp counter names the Basalt JSON `/metrics` `totals`/`live` blocks map onto |
| `slots` | `get("/slots")`, then `model_groups(rows)` | every row projected on the keys `llm-stats` reads from one (`id`, `n_ctx`, `is_processing`, `state`, `ctx_used`, `tok_s`, `generated`, `max_tokens`, `prompt_tokens`, `prefill_done`, `reused`, `ttft_s`, `prompt_ms`, `started`, `drafts_offered`, `drafts_accepted`, `hit`), plus the group names the rows split into |

Each field runs under a `try` that records `{"error": "<type>: <msg>"}`
instead of crashing; a field the tool does not define is recorded the same
way. The tool file is read from the tools dir at run time only: it is never
edited, copied or vendored, and `sys.dont_write_bytecode` keeps the tools dir
free of caches.

The golden holds, per field, Python Basalt's parsed value for the same state
(one loaded model, alias `m`, no requests - the capture below), and a
`known_gaps` list: fields where Flowtilla is known to differ, each with the
plan item that closes it and Flowtilla's CURRENT value (`flowtilla`). The
list stands EMPTY since every planned item landed (ENGINE-FACTS P3 filled the
static facts; the state is now the Basalt one above); a gap that still differs
keeps its entry and a note, and the test FAILS on any difference not in
`known_gaps`; on a gap field that now matches Python (the list shrinks as the
items land); on a gap field that is neither its pinned value nor Python's; on
a driver error; and on a key missing from the driver's output or from the
golden. An unpinned golden value (`null`, "needs a Python capture") keeps the
pin rule alone; a `null` without a gap fails (no silent nulls). `cards` is
pinned and compared, on both sides, as the sorted residents of all cards (the
card numbers are the host's - the golden holds the projection, `["m"]`, not
the capture's raw card map).

## The golden's Python values

Python Basalt at `basalt-live-main 0db0a4faa`, as `llm-stats` parses it -
captured, not derived. The capture ran the SAME state the test boots above on
the reference side: one Basalt model, alias `m`, over the same minimal pack
and the same conformance fake at the same `--max-running 2` and `--ready
4096`, one loaded model, no requests. The exact invocation (the pack and the
engine script are the ones `crates/flowtilla-server/tests/tool_gate.rs`'s
`write_model_pack`/`engine_bin` write; `$BASALT_REF` is the Basalt checkout
with its `.venv`, `$TOOLS_DIR` the operator tools):

```sh
# the reference server, on a free loopback port (never the live :8000)
cd $BASALT_REF
HOME=<scratch>/home $BASALT_REF/.venv/bin/python -m serve.server \
  --model <scratch>/packs/fake.basalt --alias m \
  --engine-bin <scratch>/run_engine.sh \
  --host 127.0.0.1 --port <free>
# the capture: the tool's own parsing, as the gate runs it
FLOWTILLA_TOOLS_DIR=$TOOLS_DIR python3 -I tests/tool_gate/drive.py \
  --tools-dir $TOOLS_DIR --port <the reference server's port>
```

The capture's answer, field by field (all six checked fields):

| field | the captured value | where the Python answers it |
| --- | --- | --- |
| `engine` | `"basalt"` | `serve/handler.py` 559-568: `/health` 200 carries `"service": "basalt"` (L567); `llm-stats`' `detect()` returns `"basalt"` on it |
| `info.model` | `"m"` | `serve/handler.py` 586-589: `/v1/models` lists `router.models()` (`serve/router.py` 756), whose rows are `Service.model_entry()` (`serve/service.py` 114-127): `"id": self.model`, the configured alias - `m` here |
| `info.ctx` | `4096` | `serve/service.py` 120-121: `meta.n_ctx` = `engine.max_context or known_ctx or configured_ctx` - the fake's READY word, 4096; `llm-stats` reads it from `/v1/models` (`serve/handler.py` 586-589) |
| `cards` | `["m"]` (the projection of the capture's card map: the engine's one-card `--gpu-plan` answer is the card the model is resident on; the map also lists the host's other cards - NVML's `card_count()`, `serve/config.py` 171-179, unioned in at `serve/router.py` 1313 - with no residents) | `serve/handler.py` 607 answers `router.card_state()` (`serve/router.py` 1297): every card of the server, its residents and holder; the projection is the sorted residents of all cards |
| `counters` | the seven zeros below | `serve/handler.py` 542 answers `router.metrics(shown)`; `serve/service.py` 1206 builds `totals` from the accounting (L252: `prompt`/`reused`/`written`/`prompt_ms`/`decode_ms` all `0` with no request), 1225 builds `live` from `slot_stats()` (1078-1087: `active` 0, `queue_depth` 0); `llm-stats`' `basalt_counters()` maps them |
| `slots` | `max(1, engine.batch)` = 2 rows of 23 keys each, every figure the idle one, `n_ctx` 4096 | `serve/handler.py` 879-940 answers `slot_table()[0]`; `serve/service.py` 1080, 1086 give the row count (`max(1, engine.batch)` - the fake's `INFO batch_slots=2`), 1148-1155 the row's keys and their idle figures, `serve/console.py` 191-205 the three console `null`s; `llm-stats` reads the rows at 258-264, 960-1000, 1024-1140, 1580-1625 |

The seven zeros of `counters`, as `llm-stats` parsed Python's answer in that
state:

```json
{
  "prompt_tokens_total": 0,
  "prompt_tokens_cached_total": 0,
  "prompt_seconds_total": 0.0,
  "tokens_predicted_total": 0,
  "tokens_predicted_seconds_total": 0.0,
  "requests_processing": 0,
  "requests_deferred": 0
}
```

## How to run it

The tools are never vendored: the gate reads them from the operator's tools
dir at run time. The integrator exports `FLOWTILLA_TOOLS_DIR` in the trial
gate; unset or empty, the test prints
`skipped: FLOWTILLA_TOOLS_DIR is not set` and passes.

```sh
FLOWTILLA_TOOLS_DIR=/path/to/llm-tools/bin \
  cargo nextest run -E 'binary(tool_gate)'
```

The dir must contain the operator tools `llm-stats` and `llm-serve` (the
folder they are installed in on the operator's machine); the gate reads
`llm-stats` only. `python3` is required (the tee, the fake engine and the
driver are all Python): a missing one fails the test by name, never skips.
Every file the test writes lives under `logs/tmp/tool-gate` (no `/tmp`, no
`/dev/null`).

## The known_gaps table

The list stands empty: every field matches the captured Python value (the
table above), and the test prints `match` for each and fails on any
difference. The rule stays: `known_gaps` names a field Flowtilla is known to
differ on, each entry carrying the plan item that closes it (`closes`), a
note, and Flowtilla's current value (`flowtilla`). When an item lands and a
field starts matching, the test fails naming the field and both values until
the entry is removed - the list shrinks as the items land, and a gap that
still differs keeps its entry and a note. A checked path whose golden is
`null` must carry a gap (no silent nulls).
