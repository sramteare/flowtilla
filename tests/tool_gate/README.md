# The tool compatibility gate (TG1c, plan §10.2)

The gate runs the operator tools' OWN parsing against a running Flowtilla and
compares the parsed fields with Python Basalt's - without ever vendoring the
tools.

## What it checks

`crates/flowtilla-server/tests/tool_gate.rs` boots the real `flowtilla`
binary the way the LC5 boot tests do (the scripted fake behind a `socat`
forwarder, one model eager-loaded, no requests), runs `tests/tool_gate/drive.py`
against its port, and compares the driver's JSON with
`tests/tool_gate/golden/flowtilla_vs_python.json`.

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
(one loaded model, alias `m`, no requests), and a `known_gaps` list: fields
where Flowtilla is known to differ today, each with the plan item that closes
it and Flowtilla's CURRENT value (`flowtilla`). The test FAILS on any
difference not in `known_gaps`; on a gap field that now matches Python (the
list shrinks as the items land); on a gap field that is neither its pinned
value nor Python's; on a driver error; and on a key missing from the driver's
output or from the golden. An unpinned golden value (`null`, "needs a Python
capture") keeps the pin rule alone. `cards` is pinned and compared, on both
sides, as the sorted residents of all cards (the card numbers are the host's).
Every `known_gaps` key must name a checked path, and every checked path whose
golden is `null` must carry a gap. The whole test runs under ONE 100 s budget
(`TEST_BUDGET`, under nextest's 120 s): the boot, the load and the driver draw
on it less the teardown's reserve, so the Boot's drop always runs.

## The golden's Python values

Python Basalt at `basalt-live-main 0db0a4faa`, as `llm-stats` parses it:

| field | Python value | where the Python answers it | Flowtilla today | gap |
| --- | --- | --- | --- | --- |
| `engine` | `"basalt"` | `serve/handler.py` 559-568: `/health` 200 carries `"service": "basalt"` (L567); `llm-stats`' `detect()` returns `"basalt"` on it | `"basalt"` - `/health` carries `service: "basalt"` since TG1a | none (must match) |
| `info.model` | `"m"` | `serve/handler.py` 586-589: `/v1/models` lists `router.models()` (`serve/router.py` 756), whose rows are `Service.model_entry()` (`serve/service.py` 114-127): `"id": self.model`, the configured alias - `m` here | `"m"` - the same alias | none (must match) |
| `info.ctx` | the model's `max_context` - **needs a Python capture** | `serve/service.py` 120-121: `meta.n_ctx` = `engine.max_context or known_ctx or configured_ctx`; `llm-stats` reads it from `/v1/models` (`serve/handler.py` 586-589) or `/props`' `default_generation_settings.n_ctx` (`serve/handler.py` 945-980) | `null` - no engine facts in this build | LC5 facts (`max_context`/`n_ctx`) |
| `cards` | the machine's card map - **needs a Python capture** | `serve/handler.py` 607 answers `router.card_state()` (`serve/router.py` 1297): every card of the server, its residents and holder | pinned as the sorted residents of all cards (the card numbers are the host's) | TG1, the card view's parity |
| `counters` | the seven zeros below | `serve/handler.py` 542 answers `router.metrics(shown)`; `serve/service.py` 1206 builds `totals` from the accounting (L252: `prompt`/`reused`/`written`/`prompt_ms`/`decode_ms` all `0` with no request), 1225 builds `live` from `slot_stats()` (1078-1087: `active` 0, `queue_depth` 0); `llm-stats`' `basalt_counters()` maps them | `{}` - `/metrics` carries no `totals`/`live` blocks yet | TG1b, the `/metrics` `engine`/`live`/`totals`/`requests` blocks (and the `/slots` rows) |
| `slots` | `max(1, engine.batch)` rows of 23 keys each, every figure the idle one - **needs a Python capture** | `serve/handler.py` 879-940 answers `slot_table()[0]`; `serve/service.py` 1080, 1086 give the row count (`max(1, engine.batch)`), 1148-1155 the row's keys and their idle figures, `serve/console.py` 191-205 the three console `null`s; `llm-stats` reads the rows at 258-264, 960-1000, 1024-1140, 1580-1625 | TG1b-1's one idle row (`id` 0, `state` `"idle"`, every figure the idle one), untagged, in one `null` group - and its `n_ctx` is `0` while no engine facts are wired | LC5's engine facts (`n_ctx` = `max_context`, `serve/service.py` 1148) and a Python capture of the rows |

The seven zeros of `counters`, as `llm-stats` parses Python's answer in that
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

`known_gaps` is the table's gap column, one entry per field, each carrying the
plan item that closes it (`closes`) and a note. When an item lands and the
field starts matching, the test fails naming the field and both values until
the entry is removed - the list shrinks as the items land.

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
`llm-stats` only. `socat` is required, as in the boot tests: a missing one
fails the test by name, never skips. Every file the test writes lives under
`logs/tmp/tool-gate` (no `/tmp`, no `/dev/null`).

## The known_gaps table

| field | closes | note |
| --- | --- | --- |
| `info.ctx` | LC5 facts - the engine's `n_ctx` reaches `/v1/models` meta and `/props` | needs a Python capture: the value is the captured model's `max_context` (`serve/service.py` 120-121), which no handler line alone fixes |
| `cards` | TG1 - the card view's parity (the R2.9 rows against Python's `card_state`) | needs a Python capture: the rows name the machine's cards and the model's placement (`serve/router.py` 1297) |
| `counters` | TG1b - the `/metrics` `engine`/`live`/`totals`/`requests` blocks (and the `/slots` rows) | Flowtilla's `/metrics` carries no `totals`/`live` blocks yet, so `basalt_counters()` maps no counter |
| `slots` | a Python capture of the idle `/slots` rows (`n_ctx` = the engine's `max_context`, `serve/service.py` 1148; the row count `max(1, batch)`, :1080) | TG1b-1 made the route answer the row at all - it reads the replica's engine (`ReplicaBackend::slots_op`) and pads the one idle row Python's `max(1, batch)` owes when the engine reports no slot - but its `n_ctx` is `0` until LC5's facts are wired and the console figures (`hit`, `accept_pos`, `accept_hist`) stay `null` |
