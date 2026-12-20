#!/usr/bin/env python3
"""Golden fixtures for the JSON/Prometheus /metrics assembly (lane D, TM10 corpus).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/metrics_fixtures.py [--check]

Lane E writes the Rust `assemble_metrics()` against these files; nothing here is Rust. The
tool writes 106 case files plus `accept.json` into
`crates/flowtilla-server/tests/data/metrics_tm10/`:

    <NN>-<name>.json   {"name", "input", "input_floats", "expected", "floats"}   (that key
                       order; a case file may carry an optional top-level "note" right after
                       "name" - cases 13, 26 and 28 do today)
    accept.json        {"rows": [[accept_or_null, format_or_null, wants_prometheus(...)], ...]}

Every case file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False,
allow_nan=False` and NO key sorting: the key order of every mapping in `input` and `expected`
is part of the contract (lane E compares key order), and `-0.0` stays `-0.0` (json writes it
`-0.0`). A NaN or Inf anywhere would make `allow_nan=False` raise, so `input` and `expected`
are each sanitized the same way: the value is written as `null` and recorded in the matching
top-level list - `input_floats` for the input side, `floats` for the expected side - one
`[<JSON pointer into that side>, "NaN"|"Infinity"|"-Infinity"]` entry per value; both lists
are always present, empty when there is none. The pointer escapes `~` as `~0` and `/` as
`~1` (RFC 6901).

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.service.Service.metrics        basalt @ 0db0a4faa `serve/service.py` 1196-1251,
                                       called on a stub service object (never subclassed):
                                       the engine block (1232-1238), the live block (1225-1231),
                                       the state chain (1211-1222), the totals with prices
                                       (1206-1209, basalt @ 0db0a4faa `serve/totals.py` 122-132
                                       `totals_with_cost`), the REQUESTS_SHOWN=12 newest-first
                                       cut of the history (1246, the constant at `serve/service.py`
                                       79), and the hardware blocks (1239-1240, 1250).
  serve.service.Service.prom_snapshot  basalt @ 0db0a4faa `serve/service.py` 1253-1263, the same
                                       way: the accounting's PromStats snapshot plus
                                       `conversation_totals` from the engine when it is a dict.
  serve.service.Service.model_entry    basalt @ 0db0a4faa `serve/service.py` 114-124, bound onto
                                       the stub: every `models` row of a registered service.
  serve.service.Service._note_best     basalt @ 0db0a4faa `serve/service.py` 1272-1286, bound
                                       onto the stub and run once per history record, oldest
                                       first, before metrics runs (build_service): every `best`
                                       in the corpus is what the real function keeps.
  serve.service.Service._drop_stale_best  basalt @ 0db0a4faa `serve/service.py` 1265-1270, bound
                                       onto the stub with `types.MethodType` so `metrics` runs it
                                       for real (the stub engine carries the input's `gen` and
                                       `_best_gen` starts at the same value, so nothing is
                                       dropped unless the engine's gen moves: case 30).
  serve.router.Router.metrics          basalt @ 0db0a4faa `serve/router.py` 793-817, called
                                       UNBOUND on a stub router: the pool merge (803-809 - lead
                                       state, summed queued, merged queue, summed tok_s,
                                       `live.slots` the lead's alone), the router-queue waiting
                                       list (810-815), and the `models`/`swap`/`startup` keys
                                       (816-817).
  serve.router.Router.models           basalt @ 0db0a4faa `serve/router.py` 756-762 and
  serve.router.Router._row             764-777, bound onto the stub router: every `models` row
                                       comes from the real code (Service.model_entry, plus the
                                       pool status override and the `errors`/`cache` branches -
                                       the stub has no errors and no cache).
  serve.router.Router.prom_snapshot    basalt @ 0db0a4faa `serve/router.py` 819-842, called
                                       UNBOUND: the per-replica merge of `expert_lookups`,
                                       `accept_pos` and `conversation_totals`.
  serve.startup.Registry.status        basalt @ 0db0a4faa `serve/startup.py` 105-110 and
  serve.startup.Registry.placeholder   112-117, bound onto the registry stub (case 22): the
                                       `startup` key is the real status() over the real Slot
                                       objects, and the unregistered slot's models row is the
                                       real placeholder().
  serve.prometheus.render_prometheus   basalt @ 0db0a4faa `serve/prometheus.py` 170-358, over
                                       `(metrics, prom_snapshot)` pairs.
  serve.prometheus.wants_prometheus    basalt @ 0db0a4faa `serve/prometheus.py` 79-104, for
                                       every accept.json row.

`time.time` is patched (unittest.mock.patch on the `time.time` the two modules use,
`serve.service.time.time` and `serve.router.time.time`) to return the case's `now` for the
whole recording, so `elapsed_s`, `waited_s` and the swap's `elapsed_s` are pinned.

The stubs (module level, reusable by another tool - `import metrics_fixtures` from tools/
works without running main):

  build_service(inp)      one service stub from one service input. The stub is a plain object
                          (not a Service): `status_lock` a fresh `threading.Lock`; `accounting`
                          an object with `started_at`, `requests_done`, `totals`, the four
                          `cost_*_per_million` and a `.prom` whose `.snapshot()` answers the
                          input's `prom` (a `PromStats.snapshot()` value, basalt @ 0db0a4faa
                          `serve/prometheus.py` 68-76: the three histograms as
                          `[buckets, counts, sum, count]`, `finished` an object, the two draft
                          counters); `engine` an object with `max_context`, `known_ctx`,
                          `configured_ctx` (0), `gen` (the input's `gen`, 1 when absent),
                          `info`, `prefill_tok_s_mean`, `conversation`, `conversation_totals`,
                          `asleep` (from the service input's `asleep`) and `console = None` always
                          (the experts_map/gaps are non-goals; their keys still appear, as None);
                          `loaded()`, `slot_stats()`, `slot_table()` (a `(rows, queue)` tuple),
                          `load_progress()` and `_tok_s()` answer the input's values; `model`;
                          `started_at` (the accounting's `started_at` - the accounting IS the
                          service, service.py 262-267) and `vision = None` (what `model_entry`
                          reads); `best` and `_best_gen` (the input's `best_gen`, the engine's
                          `gen` when absent); `live_reqs` a dict `{i: (st, None)}` in the input's
                          insertion order; `history` the input's records; and `telemetry` an
                          object whose `.snapshot()` answers the input's `{now, history, static}`
                          - or NO `telemetry` attribute at all when the input's `telemetry` is
                          null (basalt @ 0db0a4faa `serve/service.py` 1239 falls back to
                          `{"now": {"gpus": []}, "history": {}, "static": {"gpus": []}}` then).
                          `Service.metrics`, `Service.prom_snapshot`, `Service._drop_stale_best`,
                          `Service._note_best` and `Service.model_entry` are attached with
                          `types.MethodType`. build_service then notes the history: the real
                          `_note_best` runs once per record, oldest first, under the generation
                          best was last synced to, and the engine's gen then stands at the
                          input's gen - a restart since the last finished request when the two
                          differ (case 30), so metrics' best comes out {} through the real
                          `_drop_stale_best`.
  build_router(inp, services)   a stub router for the whole case input plus the built stubs of
                                the `services` entries: `cv` a fresh `threading.Condition`,
                                `pools` Python's `{svc: [svc, *replica stubs]}` (the input's
                                `pools` maps a lead model to replica model names, the replicas
                                being the service inputs under `router.replicas`), `queue` a list
                                of turn objects (`.svc` the stub of that model, `.at`, `.holds`),
                                `services` the lead stubs, `created = NOW`, `errors` {} and
                                `cache` None (what `Router._row` reads), `registry` a stub holding
                                real `serve.startup.Slot` objects built from the input's
                                `registry` entries (present = a registry; each entry: `name`,
                                `file`, `state` starting/ready/failed, `max_context`, and `model`
                                naming the service a ready slot holds) with the real
                                `Registry.status`/`Registry.placeholder` bound, or `None` when
                                the input has no `registry` key - and `swap_status()` answering
                                the input's `swap`. `Router.models` and `Router._row` are
                                attached with `types.MethodType`, so the `models` rows come from
                                the real code, never hand-authored.
  run_case(inp) -> expected     pure: the input dict in, the expected dict out, `time.time`
                          patched inside, the input never mutated. Before every call the stubs
                          are rebuilt from the input (metrics may mutate dicts) so the calls do
                          not leak into each other.

The case file's `input` (hand-written in this tool as Python dicts, one function per case,
each a `copy.deepcopy` of `base()` changed only in what the case is about):

  now                 float; the patched `time.time`.
  services            list of service inputs, in router.services order. A service input:
                      `model`, `status` (dict), `live_reqs` (list of status dicts, insertion
                      order), `history` (list of request-record dicts oldest first - the keys a
                      real record has, basalt @ 0db0a4faa `serve/service.py` 2325-2336: id,
                      path, slot, time, duration_s, finish, prompt_tokens, reused,
                      output_tokens, prompt_ms, decode_tok_s, hit_rate, pcie_share, ssd_share,
                      drafts_offered, drafts_accepted, ttft_s, draft_len), `accounting`,
                      `loading`, `loaded`, `asleep`, `slot_stats`, `slot_table` ([rows, queue]),
                      `load_progress`, `tok_s`, `engine` (`max_context`, `known_ctx`, `gen` - the
                      engine generation, 1 when absent - `info`, `prefill_tok_s_mean`,
                      `conversation`, `conversation_totals`), `telemetry`
                      (`{now, history, static}` in the shape
                      basalt @ 0db0a4faa `serve/util/telemetry.py` 373-383 `snapshot` answers -
                      `now` without the SERIES keys and with `disk_read_mb` and `disk_hist`,
                      `history` with `tok_s`, `prefill_tok_s_mean`, `slot_tok_s`, `gpus`;
                      HISTORY = 60 samples, `serve/util/telemetry.py` 16 - or null = the service
                      has no telemetry attribute), `best_gen` (optional: the generation the best
                      was last noted under, the engine's `gen` when absent - case 30, whose
                      engine restarted since its last finished request, says otherwise),
                      `prom`, `gpu_index`. There is no `best` input: every `best` in the corpus
                      is what the real `Service._note_best` keeps from `history`.
  router              `pools`, `replicas`, `queue` (`[{"model", "at", "holds"}]`), `swap` (a
                      `Router.swap_status()` value, `serve/router.py` 784-791, or null), and
                      `registry` (a list of slot entries - `name`, `file`, `state`
                      starting/ready/failed, `max_context`, and `model` naming the service a
                      ready slot holds - or absent = registry None). There is no `models` input:
                      every `models` row is what the real `Router.models`/`Router._row` answer
                      (over `Service.model_entry`, basalt @ 0db0a4faa `serve/router.py` 756-777,
                      `serve/service.py` 114-124).

The case file's `expected`:

  metrics            {"<model>": Router.metrics(r, svc)} for every service in `services`
                     (router.py 793-817, no slots, no model_queue).
  metrics_slots      the same with `include_slots=True` (the `slots` rows from `slot_table`).
  metrics_queue      the same with `model_queue=True` (only this model's held turns).
  metrics_text       {"<model>": the JSON route's body for that model, Python's own
                     json.dumps(metrics[model], ensure_ascii=False) - basalt @ 0db0a4faa
                     `serve/handler.py` 434-439, called at 542 - with its ", " and ": "
                     separators, its float spelling and NaN/Infinity as bare tokens}.
  prometheus         {"all": render_prometheus([(Router.metrics(r, s, model_queue=True),
                     Router.prom_snapshot(r, s)) for s in services]), "<model>": the same for
                     that one service} - exactly the /metrics branch of basalt @ 0db0a4faa
                     `serve/handler.py` 514-542 (the entries at 529, the render at 530).

`accept.json` records `wants_prometheus(accept, format)` over the Accept matrix, including the
two scrape headers a stock Prometheus sends verbatim (as Prometheus sends them):

  Prometheus 2.x (prometheus/prometheus v2.53.0, the default scrape_protocols):
      application/openmetrics-text;version=1.0.0;q=0.5,application/openmetrics-text;version=0.0.1;q=0.4,text/plain;version=0.0.4;q=0.3,*/*;q=0.2
      prometheus @ v2.53.0 scrape/scrape.go 707-717 acceptHeader; config/config.go 469-482 ScrapeProtocolsHeaders, DefaultScrapeProtocols
  Prometheus 3.x (prometheus/prometheus v3.5.0, default scrape_protocols, default escaping allow-utf-8):
      application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,application/openmetrics-text;version=0.0.1;q=0.5,text/plain;version=1.0.0;escaping=allow-utf-8;q=0.4,text/plain;version=0.0.4;q=0.3,*/*;q=0.2
      prometheus @ v3.5.0 scrape/scrape.go 795-811 acceptHeader; config/config.go 539-553 ScrapeProtocolsHeaders, DefaultScrapeProtocols; 176 MetricNameEscapingScheme allow-utf-8

The 106 cases (NN in this order; each changes only what it is about from `base()`):

  01 idle                  the base as it is: state idle
  02 loading               loading, with a load progress
  03 reading               busy, no first_token: state reading
  04 generating            busy with a first_token: state generating, live.tok_s
  05 asleep                loaded but the engine asleep: state asleep
  06 unloaded              not loaded: state unloaded, and metrics_slots' slots are []
  07 parallel-live-reqs    two live_reqs, one decoding, the newest still reading: state
                           generating, the live fields from the newest
  08 history-0             no history: requests []
  09 history-5             five records: all five, newest first
  10 history-20            twenty records: the REQUESTS_SHOWN=12 cut, newest first
  11 totals-all-prices     all four prices set: the five cost keys
  12 totals-no-prices      no prices: the cost keys all 0
  13 info-extra-key-passthrough
                           an engine-reported extra key passes through `**info`
                           (basalt @ 0db0a4faa `serve/service.py` 1237): the info carries an
                           int `spill_total` (so `expert_total`, 1233/1238) plus an injected
                           `slot_cards` key that Python @ 0db0a4faa never produces itself -
                           it appears in no file of that tree. The case pins only the
                           passthrough; it does NOT mean Flowtilla must emit slot_cards. The
                           case file carries the optional top-level "note" saying which of the
                           two INFO keys is an injected fixture.
  14 info-spill-total-not-int
                           a non-int `spill_total`: `expert_total` None (1238 isinstance)
  15 no-info               info {}: the engine block without INFO words
  16 telemetry-null        no telemetry attribute: the 1239-1240 defaults
  17 telemetry-no-gpus     telemetry without GPUs: hardware gpus [], the series empty
  18 telemetry-two-gpus-history
                           telemetry with 2 GPUs and a 60-sample history, with the INFO `cards`
                           and `cpu_l3` words: per-card expert_slots/vram_parts and cpu_ccd
                           (basalt @ 0db0a4faa `serve/engine/console.py` 342-352 `engine_facts`,
                           355-383 `hardware_view`)
  19 pool-two-replicas     a pool of 2 replicas with the pooled service itself idle: the min()
                           lead (router.py 804) is then a replica (r1, generating), so live.state,
                           live.slots, live.load and live.phase come from r1, not the service.
                           The state is coherent: a generating replica has load_progress None
                           (the real state machine never combines a load with generation), so
                           live.load comes from the winner as None - case 02 pins a non-empty
                           load for the single-service shape. Both
                           replicas generate with different non-zero tok_s and a non-zero
                           slot_stats queue_depth, so the summed tok_s and queued (router.py
                           806, 809) differ from the max; merged queue; the prom
                           conversation_totals merge (router.py 835-841)
  20 router-queue-holds    router queue turns holds true and false for this model and another:
                           model_queue on/off differ (router.py 811-813)
  21 swap                  a swap under way: the swap key
  22 startup               the registry present, mid-start-up: model-a registered, model-b still
                           starting. The startup key is the real Registry.status() (startup.py
                           105-110) over the real Slot objects, and models carries the
                           config-only placeholder row for the unregistered slot (the real
                           Registry.placeholder, startup.py 112-117) beside model-a's real
                           model_entry row.
  23 two-services          two services: prometheus "all" has both, the host families once
  24 zero-edges            tok_s -0.0 and engine prefill_tok_s_mean -0.0: json keeps -0.0 in
                           both, prometheus prints "0" for both (the "or 0.0" turns -0.0 into
                           0.0 and _num's v == 0 branch prints "0"); a prom histogram with sum
                           0.0, an empty "finished", conversation_totals present
  25 record-time-equals-row-started
                           a record whose `time` equals its slot_table row's `started` float:
                           the same float through both echoes
  26 queue-waiter-other-model
                           a router-queue waiter for ANOTHER model: with model_queue false it
                           shows in EVERY model's live.queue (handler.py 542 / router.py
                           811-813); with model_queue true only in its own. The case file
                           carries the optional top-level "note" saying which branch a real
                           scrape uses and why both are kept
  27 one-finished-request  idle after exactly one finished request (for TM13's llm-stats
                           rows): one history record with fixed prompt_tokens, reused,
                           output_tokens, prompt_ms, decode_tok_s, time; accounting
                           totals/requests_done consistent with it (requests_done 1); the four
                           prices distinct and non-zero, so cost_usd carries the output-token
                           cost; now pinned
  28 spill-and-conversation
                           the INFO spill words (spill_experts/spill_total/spill_bytes, what
                           spill_of pops, service.py 2670-2674) reach the engine block and the
                           basalt_experts_spilled / basalt_experts_spilled_bytes lines
                           (prometheus.py 227-236); the engine's conversation dict with the four
                           keys prometheus.py 260-273 reads (parked/bytes/evictions/refused)
                           reaches the four conversation-cache lines; the best block is what the
                           real Service._note_best keeps from the base history (service.py
                           1272-1286) and is non-empty. The case file carries the optional
                           top-level "note" saying which input shapes are injected fixtures
                           rather than shapes Python produces
  29 nan-and-inf           NaN in the service's tok_s (state generating, service.py 1229), +Inf
                           in the engine's prefill_tok_s_mean (1231) and -Inf in one telemetry
                           GPU gauge (power, the hardware block render_prometheus prints): the
                           expected carries all three and the Prometheus text shows them NaN,
                           +Inf and -Inf (prometheus.py 122-125, the three _num branches); json
                           writes them null and records the pointers in floats (expected side)
                           and input_floats (input side)
  30 engine-restart-clears-best
                           the engine restarted since the last finished request: best is
                           non-empty from earlier records (noted under gen 1 through the real
                           _note_best), the engine's gen has advanced to 2 past _best_gen, and
                           metrics' best comes out {} through the real _drop_stale_best
                           (service.py 1269-1270)
  31 best-prefill-and-cap
                           the real _note_best's prefill branch and its cap (service.py
                           1272-1286, 81-83): a read of exactly BEST_MIN_READ 4096 new tokens
                           is kept until a faster one replaces it (case 32 pins that the
                           boundary is inclusive), a read over BEST_MAX_READ_TOK_S is not a record, a faster
                           read replaces the best and a slower one does not; a decode faster
                           than the best with 255 output tokens (< BEST_MIN_OUT) does not
                           replace it. best: decode r_0007, prefill r_0006 at 5120.0
  32 best-read-min-inclusive
                           one read of exactly BEST_MIN_READ 4096 new tokens and no faster
                           one: the prefill best IS that read (`>=` at service.py 1281)
  33 best-read-cap-inclusive
                           one read at exactly BEST_MAX_READ_TOK_S, 200000.0 tok/s: the
                           prefill best IS that read (`<=` at service.py 1285)
  34 best-decode-min-inclusive-and-tie
                           a decode of exactly BEST_MIN_OUT 256 output tokens that is faster
                           becomes the decode best (`>=` at service.py 1276), and a later
                           record at exactly the same rate does not replace it (`>` at 1277)
  35 best-skipped-records
                           records the real _note_best skips without failing: no decode rate
                           and no prompt count (None), prompt_ms 0.0 and None, a slower
                           decode, and a read one under BEST_MIN_READ (4095)
  36 best-prefill-rounding-and-tie
                           the prefill rate is rounded before the cap and the comparison: a
                           200000.04 read is AT the cap and kept, a tie at 200000.0 does not
                           replace it, a read rounded to 200000.1 is over the cap
  37 totals-reused-over-prompt
                           totals_cost clamps the reused count to the prompt count
                           (serve/totals.py 113); injected totals
  38 totals-zero-cache-price
                           a cache price of 0 is a price, not unset: only None falls back to
                           the input price (serve/totals.py 115-117); injected totals
  39 best-none-counts
                           None counts in records count as 0 (service.py 1276, 1279): output
                           None is under BEST_MIN_OUT, reused None reads the whole prompt, and
                           a record with prompt_tokens None is still noted for its decode
  40 best-prefill-round-half-even
                           round(x, 1) on the prefill rate is Python's (1024.25 -> 1024.2)
  41 totals-zero-cache-hit-price
                           a cache-hit price of 0 is kept (serve/totals.py 116, 129); injected
                           totals
  42 totals-cost-round-and-since
                           round(cost, 4) is Python's (0.03125 -> 0.0312) and since is
                           int(started_at), a truncation (service.py 1205); injected totals
  43 best-gen-bump-mid-history
                           the input's optional `history_gens` gives the engine's gen when each
                           record was noted: the gen moves before r_0004, so _note_best's own
                           _drop_stale_best (service.py 1275) clears the old best
  44 totals-none-input-price
                           an input price of None costs nothing (serve/totals.py 115); injected
                           totals
  45 totals-none-output-price
                           an output price of None costs nothing (serve/totals.py 119);
                           injected totals
  46 totals-none-counts
                           None prompt, reused and written counts count as 0 (serve/totals.py
                           113, 114, 119); injected totals
  47 best-prefill-rounds-up
                           round(x, 1) on the prefill rate rounds up at the second decimal
                           (1311.36 -> 1311.4)
  48 best-prefill-rate-operation-order
                           the prefill rate is read / (prompt_ms / 1000) in that order:
                           130239 tokens in 69600 ms give 1871.3 (read * 1000 / ms gives
                           1871.2)
  49 totals-cost-operation-order
                           the cost divides by 1e6 (x * 1e-6 differs: 6.0887 vs 6.0886);
                           injected totals
  50 totals-cost-single-division
                           the cost sums its three terms before one division by 1e6 (dividing
                           each term gives 34.3636, not 34.3635); injected totals
  51 totals-cost-term-order-a
                           the cost sums ((A + B) + C): adding C before B gives 0.7218, not
                           0.7219; injected totals
  52 totals-cost-term-order-b
                           grouping B + C first gives 0.6345, not 0.6344; injected totals
  53 totals-cost-term-order-c
                           distributing the write price gives 1.1751, not 1.175; injected
                           totals
  55 live-elapsed-and-waited-round
                           elapsed_s and waited_s are round(now - t, 1) on times that are not
                           whole tenths
  56 live-tok-s-round  the live tok_s is round(x, 1), half to even (25.66 -> 25.7,
                           25.25 -> 25.2)
  57 pool-no-rates     a pool where no member generates has tok_s None, not 0.0
  58 pool-lead-reading the pool's lead follows the full state order: a reading replica
                           leads a loading service
  59 max-context-zero  max_context 0 (a start under way) falls back to known_ctx in the
                           engine block and model_entry
  60 spill-experts-zero
                           spill_experts 0 gives spill None (`> 0`)
  61 pool-lookups-and-draft-positions
                           the pool merges expert_lookups per tier and accept_pos per
                           position, and the renderer prints both; injected snapshot keys
  62 gpu-util-ratio    GPU utilization prints as util / 100.0 (57 -> 0.57)
  63 cpu-ccd-round     cpu_ccd is round(mean, 1) per L3 group, skipping core indices
                           past the sampled list
  64 finished-sorted   finished reasons print in sorted order
  65 hardware-clamps   VRAM "other" is clamped at 0 and the RAM experts part at used RAM
  66 started-zero-and-bool-total
                           started 0 gives no elapsed_s; spill_total True is an int, so
                           expert_total is True; injected shapes
  67 pool-lead-generating-over-reading
                           a generating replica leads a reading service
  68 pool-lead-loading-and-row
                           a loading replica leads an idle service, and _row says "loading"
  69 pool-row-loaded   an unloaded service with a loaded replica: _row says "loaded"
  70 cards-unknown-fields
                           parse_cards reads "-" as unknown (h2d and kv None, other = used -
                           experts) and skips a malformed part
  71 peer-slots        parse_peer_slots joins card 0's peer slot counts
  72 l3-single-number  parse_l3 takes a single number as a group and skips a malformed part
  73 l3-one-group      one L3 group gives no cpu_ccd
  74 l3-group-past-cores
                           a group past the sampled cores gives None
  75 bus-by-address    cards map to GPUs by normalised PCI address, not position
  76 ram-parts-most-experts
                           the RAM breakdown is the entry with the most experts
  77 spill-no-bytes    no spill_bytes gives bytes None and no _bytes line; expert_lookups
                           without two tiers prints two lines; injected snapshot keys
  78 console-prom-totals
                           expert_lookups and accept_pos through the real console merge in
                           Service.prom_snapshot (input engine.console_prom_totals)
  79 gpu-name-fallback the sampled GPU name wins over the static one; a GPU with no static
                           entry is named gpu{i}
  80 render-int-truncation
                           the renderer int()s float spill and conversation values (a
                           truncation); injected float shapes
  81 pool-lead-idle-over-asleep
                           idle leads asleep in the pool's state order
  82 pool-lead-asleep-over-unloaded
                           asleep leads unloaded in the pool's state order
  83 ram-no-page-cache no ram_cached gives no RAM split; empty cpu_cores give no cpu_ccd;
                           spill_experts True is printed as 1; injected shapes
  84 gpu-no-mem-used   a card with no mem_used has no VRAM split; float conversation
                           totals are int()ed; injected floats
  85 l3-odd-forms      parse_l3 takes "7-" as core 7 and drops the empty range "7-3"
  86 ram-parts-tie     equal experts: the RAM breakdown keeps the first entry (`>`)
  87 prom-exponent-form
                           _num prints Python's repr: 5e-05 and 1e+16 seconds; injected totals
  88 label-escaping    a model name with a double quote, a backslash and a newline is
                           escaped in the labels
  89 cards-duplicate-bus
                           parse_cards keeps the last part for a repeated bus
  90 cards-empty-bus   an unparsable bus is "" on both sides, so the card joins the GPU
  91 l3-overlap        overlapping L3 ranges count a core in both groups
  92 l3-overlap-in-group
                           overlapping ranges inside one group count a core twice
  93 router-queue-order
                           live.queue lists the service's own queue before the router waiters
  94 row-failed-and-parked
                           _row says failed (with the reason) only for an unloaded model with
                           a recorded failure, and reports parked_mib from the model cache;
                           the router input's `errors` and `cache` drive it
  95 peer-slots-no-card
                           peer slots for a bus with no card are not joined to any GPU
  96 peer-slots-repeat parse_peer_slots keeps the last valid part for a repeated bus
  97 row-loading-with-error
                           a model loading again after a failed load stays "loading"
  98 row-pool-parked   a pool's parked_mib sums every member's cache share
  99 row-pool-before-failure
                           the pool's status override runs before the failure check
 100 cards-bad-part-first
                           a card part whose numbers don't parse is skipped even when first
 101 l3-bad-token      a bad token inside an L3 group is skipped, the group kept
 102 peer-slots-signs  peer-slot counts with a + or - sign are rejected
 103 row-empty-error   an empty recorded failure counts as none: the row stays unloaded
 104 cpu-ccd-float-sum cpu_ccd's sum() over the group's loads is Python's compensated float
                           sum: loads 0.1, 0.2, 0.3, 0.0 average to 0.1, not 0.2
 105 pool-restored-ms-sum
                           the pooled restored_ms (router.py 840) is a compensated sum():
                           0.1 + 0.2 + 0.3 ms is 0.6 ms, so the counter prints 0.0006
 106 pool-queued-mixed the pooled queued sum (router.py 806) of int and float depths keeps
                           the int part: 0 + 1 + 2.0 is 3.0
 107 cards-h2d-inf     a card's h2d rate "inf" parses to an infinite float and prints as
                           Infinity

No local paths and no pack bytes go into any output; the outputs carry only the case's own
values.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/metrics_fixtures.py

Check the files on disk against a fresh generation (exit 1 and name each differing file, and
each file the folder holds that generation would not write, by a path relative to the repo
root, otherwise): the same command with `--check`.
"""

import argparse
import copy
import json
import math
import os
import sys
import threading
import types
from pathlib import Path
from unittest import mock

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/metrics_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/metrics_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.service import Service  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.prometheus import render_prometheus, wants_prometheus  # noqa: E402
from serve.startup import FAILED, READY, Registry, Slot, STARTING  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/metrics_tm10"

NOW = 1765411200.0          # the patched time.time every case pins
STARTED_AT = 1765324800.0   # the accounting's started_at, one day before NOW


# ------------------------------------------------------------------------------------------------ the stubs

class _Prom:
    """The accounting's prom: `.snapshot()` answers the input's PromStats.snapshot() value."""

    def __init__(self, snap):
        self._snap = snap

    def snapshot(self):
        return copy.deepcopy(self._snap)


class _Accounting:
    """The accounting object Service.metrics and Service.prom_snapshot read (service.py 1198-1209, 1256)."""

    def __init__(self, a, prom):
        self.started_at = a["started_at"]
        self.requests_done = a["requests_done"]
        self.totals = dict(a["totals"])
        self.cost_input_per_million = a["cost_input_per_million"]
        self.cost_output_per_million = a["cost_output_per_million"]
        self.cost_cache_write_per_million = a["cost_cache_write_per_million"]
        self.cost_cache_hit_per_million = a["cost_cache_hit_per_million"]
        self.prom = _Prom(prom)


class _Engine:
    """The engine object: the attributes Service.metrics reads; `console` is None unless the
    input carries console_prom_totals (case 78)."""

    def __init__(self, e, asleep):
        self.max_context = e["max_context"]
        self.known_ctx = e["known_ctx"]
        self.configured_ctx = 0                   # model_entry's n_ctx chain reads it; the corpus engines set max_context
        self.gen = e.get("gen", 1)                # the engine generation, for _drop_stale_best
        self.info = dict(e["info"])
        self.prefill_tok_s_mean = e["prefill_tok_s_mean"]
        self.conversation = dict(e["conversation"])
        self.conversation_totals = e["conversation_totals"]
        self.asleep = asleep
        # no console, except case 78's console_prom_totals (the _Console below)
        totals = e.get("console_prom_totals")
        self.console = _Console(totals) if totals is not None else None


class _Console:
    """An engine console for case 78: prom_totals answers the input's console_prom_totals
    (Service.prom_snapshot merges it, service.py 1257-1259); expert_map and gaps answer None,
    as with no console."""

    def __init__(self, totals):
        self._totals = totals

    def prom_totals(self):
        return copy.deepcopy(self._totals)

    def expert_map(self):
        return None

    def gaps(self):
        return None




class _Telemetry:
    """The telemetry object: `.snapshot()` answers the input's {now, history, static}."""

    def __init__(self, snap):
        self._snap = snap

    def snapshot(self):
        return copy.deepcopy(self._snap)


class _ServiceStub:
    """A plain object with the attributes and methods the real Service.metrics/prom_snapshot and
    Service.model_entry touch; never a Service subclass."""

    def __init__(self, inp):
        inp = copy.deepcopy(inp)
        self.model = inp["model"]
        self.started_at = inp["accounting"]["started_at"]   # model_entry's created; the accounting IS the service (service.py 262-267)
        self.vision = None                     # no vision encoder: model_entry's architecture stays ["text"]
        self.status = dict(inp["status"])
        self.live_reqs = {i: (dict(st), None) for i, st in enumerate(inp["live_reqs"])}
        self.history = list(inp["history"])
        self.accounting = _Accounting(inp["accounting"], inp["prom"])
        self.loading = inp["loading"]
        self.engine = _Engine(inp["engine"], inp["asleep"])
        self.gpu_index = inp["gpu_index"]
        self.best = {}                         # filled by the real _note_best from the history (build_service)
        self._best_gen = inp.get("best_gen", inp["engine"].get("gen", 1))
        self.status_lock = threading.Lock()
        self._slot_stats = dict(inp["slot_stats"])
        self._slot_table = (list(inp["slot_table"][0]), list(inp["slot_table"][1]))
        self._load_progress = inp["load_progress"]
        self._tok_value = inp["tok_s"]
        self._loaded = inp["loaded"]
        if inp["telemetry"] is not None:
            self.telemetry = _Telemetry(inp["telemetry"])
        # the real functions, bound onto the stub (imported, never copied)
        self.metrics = types.MethodType(Service.metrics, self)
        self.prom_snapshot = types.MethodType(Service.prom_snapshot, self)
        self._drop_stale_best = types.MethodType(Service._drop_stale_best, self)
        self._note_best = types.MethodType(Service._note_best, self)
        self.model_entry = types.MethodType(Service.model_entry, self)

    def loaded(self):
        return self._loaded

    def slot_stats(self):
        return copy.deepcopy(self._slot_stats)

    def slot_table(self):
        return (copy.deepcopy(self._slot_table[0]), copy.deepcopy(self._slot_table[1]))

    def load_progress(self):
        return copy.deepcopy(self._load_progress)

    def _tok_s(self):
        return self._tok_value


class _RegistryStub:
    """The registry: real serve.startup.Slot objects (startup.py 38-45), with the real
    Registry.status (105-110) and Registry.placeholder (112-117) bound onto it - Router.models
    reads the slots and placeholder, Router.metrics reads status()."""

    def __init__(self, slots):
        self.slots = slots
        self.cv = threading.Condition()
        self.done = False                       # no case has the registration finished
        self.status = types.MethodType(Registry.status, self)
        self.placeholder = types.MethodType(Registry.placeholder, self)


class _RouterStub:
    """A plain object with what Router.metrics/prom_snapshot touch (router.py 793-842) plus what
    Router.models/_row read (756-777): services, created, errors, cache. The real Router.models
    and Router._row are bound with types.MethodType, so every `models` row comes from the real
    code (Service.model_entry through Router._row), never hand-authored."""

    def __init__(self, pools, queue, registry, services, swap, errors=None, cache=None):
        self.cv = threading.Condition()
        self.pools = pools
        self.queue = queue
        self.registry = registry
        self.services = services                # the configured (lead) services, router.py 332
        self.created = NOW                      # the router's start time, router.py 348, pinned like the rest
        self.errors = errors or {}              # id(service) -> its last load's failure, router.py 360
        self.cache = cache                      # None (no model cache) unless the input has one (case 94)
        self.park_lock = threading.Lock()       # _row takes it around the cache read, router.py 774
        self._swap = swap
        self.models = types.MethodType(Router.models, self)
        self._row = types.MethodType(Router._row, self)
        self.replicas_for = types.MethodType(Router.replicas_for, self)

    def swap_status(self):
        return copy.deepcopy(self._swap)


class _CacheStub:
    """The router's model cache, as _row reads it (router.py 773-776): `r in cache` and
    cache.held_mib(r), from the router input's `cache` {model: MiB held} (case 94)."""

    def __init__(self, held):
        self._held = held

    def __contains__(self, svc):
        return svc in self._held

    def held_mib(self, svc):
        return self._held[svc]


def _note_history(stub, gens=None):
    """The best of one service's history: the real Service._note_best once per record, oldest
    first (the order the router noted them in)."""
    for i, rec in enumerate(stub.history):
        if gens is not None:
            stub.engine.gen = gens[i]       # the engine's gen when this record finished (case 43)
        stub._note_best(rec)


def build_service(inp):
    """One service stub from one service input (the module docstring lists the keys), with its
    best noted through the real Service._note_best: the history is noted under the generation
    best was last synced to (`best_gen`, the engine's `gen` unless the case says otherwise), and
    the engine's gen then stands at the input's gen - a restart since the last finished request
    when the two differ (case 30)."""
    stub = _ServiceStub(inp)
    stub.engine.gen = stub._best_gen            # the history accumulated under the old gen
    _note_history(stub, inp.get("history_gens"))
    stub.engine.gen = inp["engine"].get("gen", 1)
    return stub


def build_router(inp, services):
    """A stub router for the whole case input plus the built stubs of the `services` entries."""
    r = copy.deepcopy(inp["router"])
    by_model = {s.model: s for s in services}
    replica_stubs = [build_service(rep) for rep in r["replicas"]]
    rep_by_model = {s.model: s for s in replica_stubs}
    pools = {}
    for lead_model, rep_models in r["pools"].items():
        lead = by_model.get(lead_model)
        if lead is None:
            sys.exit(f"metrics_fixtures: pools names {lead_model!r}, which is not one of the services")
        reps = []
        for m in rep_models:
            rep = rep_by_model.get(m)
            if rep is None:
                sys.exit(f"metrics_fixtures: pools names replica {m!r}, which is not one of the replicas")
            reps.append(rep)
        pools[lead] = [lead, *reps]
    turns = []
    for t in r["queue"]:
        svc = by_model.get(t["model"]) or rep_by_model.get(t["model"])
        if svc is None:
            sys.exit(f"metrics_fixtures: the queue names {t['model']!r}, which is neither a service nor a replica")
        turns.append(types.SimpleNamespace(svc=svc, at=t["at"], holds=t["holds"]))
    registry = None
    if "registry" in r:
        states = {"starting": STARTING, "ready": READY, "failed": FAILED}
        slots = []
        for sd in r["registry"]:
            state = states.get(sd["state"])
            if state is None:
                sys.exit(f"metrics_fixtures: the registry slot {sd['name']!r} has state {sd['state']!r}, "
                         "not starting/ready/failed")
            slot = Slot(sd["name"], sd["file"], state=state, error=sd.get("error"),
                        max_context=sd.get("max_context", 0))
            if state == READY:
                svc = by_model.get(sd.get("model"))
                if svc is None:
                    sys.exit(f"metrics_fixtures: the ready registry slot {sd['name']!r} names "
                             f"{sd.get('model')!r}, which is not one of the services")
                slot.svc = svc
            slots.append(slot)
        registry = _RegistryStub(slots)
    errors = {id(by_model[m]): why for m, why in r.get("errors", {}).items()}
    cache = None
    if "cache" in r:
        cache = _CacheStub({(by_model.get(m) or rep_by_model[m]): mib for m, mib in r["cache"].items()})
    return _RouterStub(pools, turns, registry, services, r["swap"], errors, cache)


def _router_call(inp, model, kwargs):
    """Router.metrics on freshly rebuilt stubs (the calls must not leak into each other)."""
    svcs = [build_service(s) for s in inp["services"]]
    router = build_router(inp, svcs)
    by_model = {s.model: s for s in svcs}
    return Router.metrics(router, by_model[model], **kwargs)


def _render_entries(inp, model):
    """render_prometheus over the handler's /metrics entries (handler.py 527-530), freshly built."""
    svcs = [build_service(s) for s in inp["services"]]
    router = build_router(inp, svcs)
    by_model = {s.model: s for s in svcs}
    picked = svcs if model is None else [by_model[model]]
    entries = [(Router.metrics(router, s, model_queue=True), Router.prom_snapshot(router, s)) for s in picked]
    return render_prometheus(entries)


def run_case(inp):
    """The expected dict for one case input: metrics, metrics_slots, metrics_queue, prometheus.

    Pure: the input is never mutated (the stubs copy what they take) and time.time is patched
    inside to the case's `now`.
    """
    expected = {"metrics": {}, "metrics_slots": {}, "metrics_queue": {}, "prometheus": {},
                "metrics_text": {}}
    with mock.patch("serve.service.time.time", return_value=inp["now"]), \
            mock.patch("serve.router.time.time", return_value=inp["now"]):
        for s_inp in inp["services"]:
            model = s_inp["model"]
            expected["metrics"][model] = _router_call(inp, model, {})
            expected["metrics_text"][model] = json.dumps(expected["metrics"][model], ensure_ascii=False)
            expected["metrics_slots"][model] = _router_call(inp, model, {"include_slots": True})
            expected["metrics_queue"][model] = _router_call(inp, model, {"model_queue": True})
        expected["prometheus"]["all"] = _render_entries(inp, None)
        for s_inp in inp["services"]:
            expected["prometheus"][s_inp["model"]] = _render_entries(inp, s_inp["model"])
    return expected


# ------------------------------------------------------------------------------------------------ the inputs

def _record(i):
    """One finished-request record, the keys and the order of service.py 2325-2336."""
    return {
        "id": f"r_{i:04d}",
        "path": "/v1/chat/completions",
        "slot": (i - 1) % 2,
        "time": round(NOW - (400.0 - 50.0 * i), 1),
        "duration_s": round(38.0 + 3.5 * i, 1),
        "finish": "stop",
        "prompt_tokens": 512 + 64 * i,
        "reused": 128 * i,
        "output_tokens": 256 + 32 * i,
        "prompt_ms": round(400.0 + 25.5 * i, 1),
        "decode_tok_s": round(28.0 + 1.5 * i, 1),
        "hit_rate": round(128 * i / (512 + 64 * i), 3),
        "pcie_share": None,
        "ssd_share": None,
        "drafts_offered": None,
        "drafts_accepted": None,
        "ttft_s": round(0.42 + 0.03 * i, 2),
        "draft_len": None,
    }


def _sum_totals(recs):
    """The accounting totals of a list of records (the keys service.py 1206 sums)."""
    return {
        "prompt": sum(r["prompt_tokens"] for r in recs),
        "reused": sum(r["reused"] for r in recs),
        "written": sum(r["output_tokens"] for r in recs),
        "prompt_ms": round(sum(r["prompt_ms"] for r in recs), 1),
        "decode_ms": round(sum(r["output_tokens"] / r["decode_tok_s"] * 1000.0 for r in recs), 1),
    }


def _idle_row(i):
    """An idle slot_table row, the keys and the order of service.py 1148-1155 (console None)."""
    return {
        "id": i, "n_ctx": 32768, "is_processing": False, "state": "idle", "api": None, "model": None,
        "tok_s": 0.0, "generated": 0, "max_tokens": None, "prompt_tokens": 0, "prefill_done": 0,
        "reused": None, "ttft_s": None, "draft_len": None, "ctx_used": 0, "drafts_offered": None,
        "drafts_accepted": None, "started": None, "path": None, "prompt_ms": None,
        "accept_pos": None, "accept_hist": None, "hit": None,
    }


def _decoding_row(tok_s, generated, started, ttft_s, prompt_tokens, reused, prompt_ms):
    """A decoding slot_table row (service.py 1166-1175), started the record's time."""
    return {
        "id": 0, "n_ctx": 32768, "is_processing": True, "state": "decoding", "api": "chat",
        "model": "model-a", "tok_s": tok_s, "generated": generated, "max_tokens": 256,
        "prompt_tokens": prompt_tokens, "prefill_done": prompt_tokens, "reused": reused,
        "ttft_s": ttft_s, "draft_len": None, "ctx_used": prompt_tokens + generated,
        "drafts_offered": None, "drafts_accepted": None, "started": started,
        "path": "/v1/chat/completions", "prompt_ms": prompt_ms,
        "accept_pos": None, "accept_hist": None, "hit": None,
    }


_TTFT_BUCKETS = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0]
_E2E_BUCKETS = [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0]
_TPOT_BUCKETS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]


def _base_prom():
    """A PromStats.snapshot() value (prometheus.py 68-76): observations 0.05/0.3/1.5 s ttft,
    2.0/30.0 s e2e, 0.02/0.05 s tpot, three finished stops."""
    return {
        "ttft": (_TTFT_BUCKETS, [0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3], 1.85, 3),
        "e2e": (_E2E_BUCKETS, [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2], 32.0, 2),
        "tpot": (_TPOT_BUCKETS, [0, 0, 0, 1, 2, 2, 2, 2, 2, 2], 0.07, 2),
        "finished": {"stop": 3},
        "drafts_offered": 0,
        "drafts_accepted": 0,
    }


def _base_telemetry():
    """One GPU, three samples: the snapshot() shape of util/telemetry.py 373-383 (now without
    the SERIES keys, with disk_read_mb and disk_hist; the history with the four keys; the
    static from __init__ 285-296)."""
    return {
        "now": {
            "gpus": [{"index": 0, "util": 42.0, "mem_used": 12000000000, "mem_total": 24000000000,
                      "temp": 55.0, "power": 120.0, "power_limit": 200.0, "pcie_gen": 4,
                      "pcie_gen_max": 4, "pcie_width": 16, "pcie_rx_mb": 0.0, "pcie_tx_mb": 0.0,
                      "sm_clock": 1500, "mem_clock": 5000, "throttle": 0}],
            "cpu": 12.5,
            "ram_used": 8000000000,
            "ram_total": 32000000000,
            "cpu_cores": [12.0, 10.5, 8.0, 9.5, 11.0, 7.5, 13.0, 10.0],
            "ram_cached": 2000000000,
            "disk_read_mb": 0.0,
            "disk_hist": [0.0, 0.0, 0.0],
        },
        "history": {
            "tok_s": [12.0, 13.0, 14.0],
            "prefill_tok_s_mean": [1500.0, 1500.0, 1500.0],
            "slot_tok_s": [[12.0], [13.0], [14.0]],
            "gpus": [{"index": 0, "util": [40.0, 41.0, 42.0], "power": [118.0, 119.0, 120.0],
                      "temp": [54.0, 54.5, 55.0]}],
        },
        "static": {
            "gpus": [{"index": 0, "name": "Test GPU", "bus": "0000:01:00.0"}],
            "cpu_name": "Test CPU",
            "cores": 8,
            "threads": 16,
            "driver": "550.54.15",
            "cuda": "12.4",
        },
    }


def base():
    """The shared base input: model-a idle, three finished requests, one GPU, no pool, no
    queue, no swap, no registry."""
    recs = [_record(i) for i in (1, 2, 3)]
    svc = {
        "model": "model-a",
        "status": {"busy": False, "queued": 0},
        "live_reqs": [],
        "history": recs,
        "accounting": {
            "started_at": STARTED_AT,
            "requests_done": 3,
            "totals": _sum_totals(recs),
            "cost_input_per_million": 2.5,
            "cost_output_per_million": 0.0,
            "cost_cache_write_per_million": None,
            "cost_cache_hit_per_million": None,
        },
        "loading": False,
        "loaded": True,
        "asleep": False,
        "slot_stats": {"total": 2, "active": 0, "queue_depth": 0},
        "slot_table": [[_idle_row(0), _idle_row(1)], []],
        "load_progress": None,
        "tok_s": 0.0,
        "engine": {
            "max_context": 32768,
            "known_ctx": 0,
            "gen": 1,
            "info": {"ram_experts_mib": 2048},
            "prefill_tok_s_mean": 1500.25,
            "conversation": {},
            "conversation_totals": None,
        },
        "telemetry": _base_telemetry(),
        "prom": _base_prom(),
        "gpu_index": 0,
    }
    return {
        "now": NOW,
        "services": [svc],
        "router": {
            "pools": {},
            "replicas": [],
            "queue": [],
            "swap": None,
        },
    }


def _second_service(inp, model, gpu):
    """The base service retargeted to another model, appended to `services`."""
    b = copy.deepcopy(inp["services"][0])
    b["model"] = model
    b["gpu_index"] = gpu
    inp["services"].append(b)


# ------------------------------------------------------------------------------------------------ the cases

def case_01():
    return copy.deepcopy(base())


def case_02():
    inp = copy.deepcopy(base())
    inp["services"][0]["loading"] = True
    inp["services"][0]["load_progress"] = {"kind": "weights", "percent": 42.5, "gib": 8.2}
    return inp


def case_03():
    inp = copy.deepcopy(base())
    inp["services"][0]["status"] = {"busy": True, "started": NOW - 12.5, "prompt_tokens": 512,
                                    "generated": 0, "queued": 0, "phase": "reading the prompt"}
    return inp


def case_04():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["status"] = {"busy": True, "started": NOW - 30.0, "prompt_tokens": 512, "generated": 256,
                   "first_token": NOW - 28.0, "queued": 0, "phase": "answering"}
    s["tok_s"] = 25.6
    return inp


def case_05():
    inp = copy.deepcopy(base())
    inp["services"][0]["asleep"] = True
    return inp


def case_06():
    inp = copy.deepcopy(base())
    inp["services"][0]["loaded"] = False
    return inp


def case_07():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["status"] = {"busy": True, "queued": 2}
    s["live_reqs"] = [
        {"busy": True, "started": NOW - 40.0, "prompt_tokens": 1024, "generated": 128,
         "first_token": NOW - 38.0, "queued": 0, "phase": "answering"},
        {"busy": True, "started": NOW - 5.0, "prompt_tokens": 256, "generated": 0,
         "queued": 0, "phase": "reading the prompt"},
    ]
    s["tok_s"] = 31.4
    s["slot_stats"] = {"total": 2, "active": 2, "queue_depth": 0}
    return inp


def case_08():
    inp = copy.deepcopy(base())
    inp["services"][0]["history"] = []
    return inp


def case_09():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    recs = [_record(i) for i in range(1, 6)]
    s["history"] = recs
    s["accounting"]["requests_done"] = 5
    s["accounting"]["totals"] = _sum_totals(recs)
    return inp


def case_10():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    recs = [_record(i) for i in range(1, 21)]
    s["history"] = recs
    s["accounting"]["requests_done"] = 20
    s["accounting"]["totals"] = _sum_totals(recs)
    return inp


def case_11():
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["cost_input_per_million"] = 2.5
    a["cost_output_per_million"] = 10.0
    a["cost_cache_write_per_million"] = 3.125
    a["cost_cache_hit_per_million"] = 0.3125
    return inp


def case_12():
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["cost_input_per_million"] = 0.0
    a["cost_output_per_million"] = 0.0
    a["cost_cache_write_per_million"] = None
    a["cost_cache_hit_per_million"] = None
    return inp


def case_13():
    inp = copy.deepcopy(base())
    # slot_cards is an injected extra key: Python @ 0db0a4faa never produces it (it appears in
    # no file of that tree). The case pins only that **info (service.py 1237) carries an
    # engine-reported extra key into the engine block; it does NOT mean Flowtilla must emit it.
    inp["services"][0]["engine"]["info"] = {"spill_total": 512, "slot_cards": {"0": 8, "1": 8}}
    return inp


def case_14():
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {"spill_total": "512"}
    return inp


def case_15():
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {}
    return inp


def case_16():
    inp = copy.deepcopy(base())
    inp["services"][0]["telemetry"] = None
    return inp


def case_17():
    inp = copy.deepcopy(base())
    inp["services"][0]["telemetry"] = {
        "now": {
            "gpus": [],
            "cpu": 8.0,
            "ram_used": 5000000000,
            "ram_total": 32000000000,
            "cpu_cores": None,
            "ram_cached": 1000000000,
            "disk_read_mb": None,
            "disk_hist": [None],
        },
        "history": {"tok_s": [], "prefill_tok_s_mean": [], "slot_tok_s": [], "gpus": []},
        "static": {"gpus": [], "cpu_name": "Test CPU", "cores": 8, "threads": 16,
                   "driver": None, "cuda": None},
    }
    return inp


def case_18():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["engine"]["info"] = {
        "ram_experts_mib": 2048,
        "cards": "0:1:0.0/8/12.5/2048/4096;0:2:0.0/8/12.0/2048/4096",
        "cpu_l3": "0-7,16-23;8-15,24-31",
    }
    s["telemetry"] = {
        "now": {
            "gpus": [
                {"index": 0, "util": 42.0, "mem_used": 12000000000, "mem_total": 24000000000,
                 "temp": 55.0, "power": 120.0, "power_limit": 200.0, "pcie_gen": 4,
                 "pcie_gen_max": 4, "pcie_width": 16, "pcie_rx_mb": 0.0, "pcie_tx_mb": 0.0,
                 "sm_clock": 1500, "mem_clock": 5000, "throttle": 0},
                {"index": 1, "util": 38.0, "mem_used": 11000000000, "mem_total": 24000000000,
                 "temp": 53.0, "power": 115.0, "power_limit": 200.0, "pcie_gen": 4,
                 "pcie_gen_max": 4, "pcie_width": 16, "pcie_rx_mb": 0.0, "pcie_tx_mb": 0.0,
                 "sm_clock": 1500, "mem_clock": 5000, "throttle": 0},
            ],
            "cpu": 20.0,
            "ram_used": 9000000000,
            "ram_total": 32000000000,
            "cpu_cores": [float(i) for i in range(32)],
            "ram_cached": 3000000000,
            "disk_read_mb": 1.5,
            "disk_hist": [0.0] * 60,
        },
        "history": {
            "tok_s": [round(10.0 + 0.5 * i, 1) for i in range(60)],
            "prefill_tok_s_mean": [1500.0] * 60,
            "slot_tok_s": [[round(10.0 + 0.5 * i, 1), round(5.0 + 0.25 * i, 1)] for i in range(60)],
            "gpus": [
                {"index": 0, "util": [42.0] * 60, "power": [120.0] * 60, "temp": [55.0] * 60},
                {"index": 1, "util": [38.0] * 60, "power": [115.0] * 60, "temp": [53.0] * 60},
            ],
        },
        "static": {
            "gpus": [{"index": 0, "name": "Test GPU A", "bus": "0000:01:00.0"},
                     {"index": 1, "name": "Test GPU B", "bus": "0000:02:00.0"}],
            "cpu_name": "Test CPU",
            "cores": 16,
            "threads": 32,
            "driver": "550.54.15",
            "cuda": "12.4",
        },
    }
    return inp


def case_19():
    inp = copy.deepcopy(base())
    # the pooled service stays idle, so the min() lead (router.py 804) is a replica and the
    # merge visibly replaces the service's own live block. The state is coherent: a generating
    # replica has load_progress None (the real state machine never combines a load with
    # generation), so live.load comes from the winner as None; case 02 pins a non-empty load
    # for the single-service shape. Both replicas generate with different non-zero tok_s and a
    # non-zero slot_stats queue_depth, so the summed tok_s/queued (router.py 806, 809) differ
    # from the max; a live.tok_s is only read in the generating state (service.py 1229), so
    # r2 generates too.
    lead = inp["services"][0]
    lead["engine"]["conversation_totals"] = {"restores": 2, "restored_tokens": 1024, "restored_ms": 50.0}
    r1 = copy.deepcopy(base()["services"][0])
    r1["model"] = "model-a-r1"
    r1["gpu_index"] = 1
    r1["status"] = {"busy": True, "started": NOW - 20.0, "prompt_tokens": 768, "generated": 64,
                    "first_token": NOW - 18.0, "queued": 0, "phase": "answering"}
    r1["tok_s"] = 4.7
    r1["slot_stats"] = {"total": 2, "active": 1, "queue_depth": 1}
    r1["slot_table"] = [[_decoding_row(4.7, 64, NOW - 20.0, 1.8, 768, 256, 431.0), _idle_row(1)],
                        [{"api": "chat", "model": "model-a-r1", "prompt_tokens": 300, "waited_s": 4.0}]]
    r1["engine"]["conversation_totals"] = {"restores": 1, "restored_tokens": 512, "restored_ms": 25.0}
    r2 = copy.deepcopy(base()["services"][0])
    r2["model"] = "model-a-r2"
    r2["gpu_index"] = 2
    r2["status"] = {"busy": True, "started": NOW - 8.0, "prompt_tokens": 256, "generated": 96,
                    "first_token": NOW - 6.0, "queued": 0, "phase": "answering"}
    r2["tok_s"] = 3.1
    r2["slot_stats"] = {"total": 2, "active": 1, "queue_depth": 2}
    r2["slot_table"] = [[_decoding_row(3.1, 96, NOW - 8.0, 2.0, 256, 64, 158.0), _idle_row(1)],
                        [{"api": "chat", "model": "model-a-r2", "prompt_tokens": 200, "waited_s": 6.0},
                         {"api": "chat", "model": "model-a-r2", "prompt_tokens": 350, "waited_s": 3.0}]]
    inp["router"]["pools"] = {"model-a": ["model-a-r1", "model-a-r2"]}
    inp["router"]["replicas"] = [r1, r2]
    return inp


def case_20():
    inp = copy.deepcopy(base())
    _second_service(inp, "model-b", 1)
    inp["router"]["queue"] = [
        {"model": "model-a", "at": NOW - 30.0, "holds": True},
        {"model": "model-a", "at": NOW - 20.0, "holds": False},
        {"model": "model-b", "at": NOW - 10.0, "holds": True},
    ]
    return inp


def case_21():
    inp = copy.deepcopy(base())
    inp["router"]["swap"] = {"from": "model-a", "to": "model-b", "phase": "loading",
                             "elapsed_s": 3.2, "waiting": 0}
    return inp


def case_22():
    inp = copy.deepcopy(base())
    # the registry is mid-start-up: model-a registered (its Service is on the router), model-b
    # still starting - Router.models answers the unregistered one from the config alone
    # (startup.py placeholder), and the real Registry.status answers the startup key.
    inp["router"]["registry"] = [
        {"name": "model-a", "file": "model-a", "state": "ready", "model": "model-a"},
        {"name": "model-b", "file": "model-b", "state": "starting", "max_context": 32768},
    ]
    # model-a's engine has no max_context yet, so model_entry's n_ctx falls back to known_ctx
    # (service.py 120-121)
    inp["services"][0]["engine"]["max_context"] = None
    inp["services"][0]["engine"]["known_ctx"] = 16384
    return inp


def case_23():
    inp = copy.deepcopy(base())
    _second_service(inp, "model-b", 1)
    return inp


def case_24():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["status"] = {"busy": True, "started": NOW - 15.0, "prompt_tokens": 512, "generated": 64,
                   "first_token": NOW - 14.0, "queued": 0, "phase": "answering"}
    s["tok_s"] = -0.0
    # -0.0 here too: json keeps it -0.0 in live.prefill_tok_s_mean, prometheus prints "0"
    # (render's "or 0.0" turns -0.0 into 0.0 and _num's v == 0 branch prints "0")
    s["engine"]["prefill_tok_s_mean"] = -0.0
    s["prom"] = {
        "ttft": (_TTFT_BUCKETS, [0] * 13, 0.0, 0),
        "e2e": (_E2E_BUCKETS, [0] * 12, 0.0, 0),
        "tpot": (_TPOT_BUCKETS, [0] * 10, 0.0, 0),
        "finished": {},
        "drafts_offered": 0,
        "drafts_accepted": 0,
    }
    s["engine"]["conversation_totals"] = {"restores": 2, "restored_tokens": 1024, "restored_ms": 51.5}
    return inp


def case_25():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    t = NOW - 30.0
    s["status"] = {"busy": True, "started": t, "prompt_tokens": 576, "generated": 64,
                   "first_token": t + 1.5, "queued": 0, "phase": "answering"}
    s["tok_s"] = 28.4
    s["slot_table"] = [[_decoding_row(28.4, 64, t, 1.5, 576, 128, 425.5), _idle_row(1)], []]
    s["history"] = [{
        "id": "r_0004", "path": "/v1/chat/completions", "slot": 0, "time": t,
        "duration_s": 36.0, "finish": "stop", "prompt_tokens": 576, "reused": 128,
        "output_tokens": 64, "prompt_ms": 425.5, "decode_tok_s": 28.4, "hit_rate": 0.222,
        "pcie_share": None, "ssd_share": None, "drafts_offered": None, "drafts_accepted": None,
        "ttft_s": 1.5, "draft_len": None,
    }]
    return inp


def case_26():
    inp = copy.deepcopy(base())
    _second_service(inp, "model-b", 1)
    inp["router"]["queue"] = [{"model": "model-b", "at": NOW - 15.0, "holds": True}]
    return inp


def case_27():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    rec = _record(1)
    s["history"] = [rec]
    s["accounting"]["requests_done"] = 1
    s["accounting"]["totals"] = _sum_totals([rec])
    a = s["accounting"]
    a["cost_input_per_million"] = 2.5
    a["cost_output_per_million"] = 10.0
    a["cost_cache_write_per_million"] = 3.125
    a["cost_cache_hit_per_million"] = 0.3125
    return inp


def case_28():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    # the three INFO words spill_of pops (service.py 2670-2674); an int spill_experts above 0
    # makes the spill block and the two basalt_experts_spilled* lines (prometheus.py 227-236)
    s["engine"]["info"] = {"ram_experts_mib": 2048, "spill_experts": 12, "spill_total": 512,
                           "spill_bytes": 3221225472}
    # the engine's conversation dict: the four keys prometheus.py 260-273 reads
    s["engine"]["conversation"] = {"parked": 2, "bytes": 1073741824, "evictions": 1, "refused": 3}
    # no hand-built best: the real Service._note_best notes the base history, and r_0003 is
    # the fastest decode (352 output tokens >= BEST_MIN_OUT 256); no read reaches BEST_MIN_READ
    # 4096, so there is no prefill entry
    return inp


def case_29():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    # generating so live.tok_s and live.prefill_tok_s_mean are read at all (service.py 1229,
    # 1231); round(nan, 1) stays nan, and the three values reach _num (prometheus.py 122-125),
    # which prints NaN, +Inf and -Inf. The JSON side cannot hold them (allow_nan=False): the
    # tool writes null and records the pointers in floats (expected) and input_floats (input).
    s["status"] = {"busy": True, "started": NOW - 30.0, "prompt_tokens": 512, "generated": 64,
                   "first_token": NOW - 28.0, "queued": 0, "phase": "answering"}
    s["tok_s"] = math.nan
    s["engine"]["prefill_tok_s_mean"] = math.inf
    # a GPU value in the telemetry snapshot that render_prometheus prints (the host/GPU block)
    s["telemetry"]["now"]["gpus"][0]["power"] = -math.inf
    return inp


def case_30():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    # the engine restarted since the last finished request: best was noted under gen 1 (the
    # base history, so the best block is non-empty before the restart), the engine's gen has
    # since advanced to 2, and metrics' best comes out {} through the real _drop_stale_best.
    s["engine"]["gen"] = 2
    s["best_gen"] = 1
    return inp


def case_31():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    # _note_best's prefill branch and its cap (service.py 1272-1286; BEST_MIN_OUT 256,
    # BEST_MIN_READ 4096, BEST_MAX_READ_TOK_S 200000 at service.py 81-83), noted oldest first
    # after the base history:
    #   r_0004 reads exactly 4096 new tokens (4224 - 128) in 1000 ms: 4096.0 tok/s, the first
    #          prefill best; r_0006 replaces it below, so case 32 is the one that pins that
    #          BEST_MIN_READ is inclusive
    #   r_0005 reads 16384 in 50 ms: 327680.0 tok/s, over the cap, so it is not a record
    #   r_0006 reads 8192 in 1600 ms: 5120.0 tok/s, faster, so it replaces r_0004
    #   r_0007 reads 6144 in 3000 ms: 2048.0 tok/s, slower, so r_0006 stays
    #   r_0001 to r_0007 keep _record's decode figures (all >= 256 output tokens), so the
    #          decode best is the fastest of them, r_0007 at 38.5 tok/s
    #   r_0008 decodes at 99.0 tok/s, faster than r_0007, but has 255 output tokens
    #          (< BEST_MIN_OUT), so the decode best stays r_0007
    edits = {
        4: {"prompt_tokens": 4224, "reused": 128, "prompt_ms": 1000.0},
        5: {"prompt_tokens": 16384, "reused": 0, "prompt_ms": 50.0},
        6: {"prompt_tokens": 8192, "reused": 0, "prompt_ms": 1600.0},
        7: {"prompt_tokens": 6144, "reused": 0, "prompt_ms": 3000.0},
        8: {"output_tokens": 255, "decode_tok_s": 99.0},
    }
    recs = [_record(i) for i in (1, 2, 3)]
    for i, fields in edits.items():
        rec = _record(i)
        rec.update(fields)
        rec["hit_rate"] = round(rec["reused"] / rec["prompt_tokens"], 3)
        recs.append(rec)
    s["history"] = recs
    s["accounting"]["requests_done"] = len(recs)
    s["accounting"]["totals"] = _sum_totals(recs)
    return inp


def _one_read_case(fields):
    """The base history plus one record r_0004 with the given read figures (cases 32 and 33)."""
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    recs = [_record(i) for i in (1, 2, 3)]
    rec = _record(4)
    rec.update(fields)
    rec["hit_rate"] = round(rec["reused"] / rec["prompt_tokens"], 3)
    recs.append(rec)
    s["history"] = recs
    s["accounting"]["requests_done"] = len(recs)
    s["accounting"]["totals"] = _sum_totals(recs)
    return inp


def case_32():
    # BEST_MIN_READ is inclusive (service.py 1281, `read >= BEST_MIN_READ`): r_0004 reads
    # exactly 4096 new tokens (4224 - 128) in 1000 ms, 4096.0 tok/s, and no later read beats
    # it, so the prefill best IS r_0004; a `>` would leave no prefill entry at all
    return _one_read_case({"prompt_tokens": 4224, "reused": 128, "prompt_ms": 1000.0})


def case_33():
    # BEST_MAX_READ_TOK_S is inclusive (service.py 1285, `rate <= BEST_MAX_READ_TOK_S`):
    # r_0004 reads 20000 new tokens in 100 ms, exactly 200000.0 tok/s, so the prefill best IS
    # r_0004 at the cap; a `<` would leave no prefill entry at all
    return _one_read_case({"prompt_tokens": 20000, "reused": 0, "prompt_ms": 100.0})


def case_34():
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    # the decode side of the real _note_best (service.py 1276-1278), after the base history
    # (whose decode best is r_0003, 32.5 tok/s, 352 output tokens):
    #   r_0004 decodes 256 output tokens, exactly BEST_MIN_OUT (inclusive, `>=`), at 40.0
    #          tok/s: faster, so it becomes the decode best
    #   r_0005 decodes 256 output tokens at exactly 40.0 tok/s too: a tie, and Python
    #          replaces only when strictly faster (`>`), so the best stays r_0004
    # a port with `>` at BEST_MIN_OUT keeps r_0003; one with `>=` on the rate moves to r_0005
    recs = [_record(i) for i in (1, 2, 3)]
    for i in (4, 5):
        rec = _record(i)
        rec.update({"output_tokens": 256, "decode_tok_s": 40.0})
        recs.append(rec)
    s["history"] = recs
    s["accounting"]["requests_done"] = len(recs)
    s["accounting"]["totals"] = _sum_totals(recs)
    return inp


def _history_case(edits, decode_floor=None):
    """The base history plus records r_0004.. with the given field overrides (cases 35, 36)."""
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    recs = [_record(i) for i in (1, 2, 3)]
    for i, fields in edits.items():
        rec = _record(i)
        if decode_floor is not None:
            rec["decode_tok_s"] = decode_floor
        rec.update(fields)
        if rec["prompt_tokens"]:
            rec["hit_rate"] = round((rec["reused"] or 0) / rec["prompt_tokens"], 3)
        recs.append(rec)
    s["history"] = recs
    s["accounting"]["requests_done"] = len(recs)
    # the accounting adds what a record carries; a None count or time adds nothing
    s["accounting"]["totals"] = _sum_totals([
        {**r, "prompt_tokens": r["prompt_tokens"] or 0, "reused": r["reused"] or 0,
         "prompt_ms": r["prompt_ms"] or 0.0,
         "output_tokens": (r["output_tokens"] or 0) if r["decode_tok_s"] else 0,
         "decode_tok_s": r["decode_tok_s"] or 1.0}
        for r in recs])
    return inp


def case_35():
    # the records the real _note_best must skip without failing (service.py 1276-1286), after
    # the base history (decode best r_0003, 32.5 tok/s; no prefill best). Every added record
    # decodes at 10.0 tok/s unless it says otherwise, slower than r_0003:
    #   r_0004 has no decode rate (decode_tok_s None) and no prompt count (prompt_tokens None)
    #   r_0005 reads 8192 new tokens with prompt_ms 0.0: falsy, so no prefill rate at all
    #   r_0006 reads 8192 new tokens with prompt_ms None: the same
    #   r_0007 decodes 300 tokens at 30.0 tok/s: slower than r_0003, so it does not replace it
    #   r_0008 reads 4095 new tokens, one under BEST_MIN_READ, in 1000 ms: not a record
    # best stays decode r_0003 and no prefill entry
    return _history_case({
        4: {"decode_tok_s": None, "prompt_tokens": None, "hit_rate": None},
        5: {"prompt_tokens": 8192, "reused": 0, "prompt_ms": 0.0},
        6: {"prompt_tokens": 8192, "reused": 0, "prompt_ms": None},
        7: {"output_tokens": 300, "decode_tok_s": 30.0},
        8: {"prompt_tokens": 4095, "reused": 0, "prompt_ms": 1000.0},
    }, decode_floor=10.0)


def case_36():
    # the prefill rate is ROUNDED to one decimal before the cap and the comparison
    # (service.py 1282-1285), and replacing needs a strictly faster rate:
    #   r_0004 reads 20000 tokens in 99.99998 ms: 200000.04 tok/s, rounded to 200000.0, so it
    #          is at the cap, not over it, and becomes the prefill best
    #   r_0005 reads 20000 tokens in 100.0 ms: exactly 200000.0, a tie, so r_0004 stays
    #   r_0006 reads 20000 tokens in 99.99995 ms: rounded to 200000.1, one step over the
    #          cap, so it is not a record
    # best prefill stays r_0004 at 200000.0
    return _history_case({
        4: {"prompt_tokens": 20000, "reused": 0, "prompt_ms": 99.99998},
        5: {"prompt_tokens": 20000, "reused": 0, "prompt_ms": 100.0},
        6: {"prompt_tokens": 20000, "reused": 0, "prompt_ms": 99.99995},
    }, decode_floor=10.0)


def case_37():
    # totals_cost clamps the reused count to the prompt count (basalt @ 0db0a4faa
    # serve/totals.py 113, `held = min(reused, given)`): the accounting totals here claim more
    # reused tokens than prompt tokens, so all 1000 prompt tokens bill at the cache-hit price
    # and none at the cache-write price. The totals are set directly (an injected shape: the
    # history is the base three records and does not add up to them).
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["totals"] = {"prompt": 1000, "reused": 1500, "written": 0, "prompt_ms": 100.0,
                   "decode_ms": 0.0}
    a["cost_input_per_million"] = 2.5
    a["cost_output_per_million"] = 10.0
    a["cost_cache_write_per_million"] = 3.125
    a["cost_cache_hit_per_million"] = 0.5
    return inp


def case_38():
    # a cache price of 0 is a price, not "unset" (serve/totals.py 115-117 and 127-128: only
    # None falls back to the input price): the cache-write price is 0, so the 800 new prompt
    # tokens cost nothing, while the unset cache-hit price takes the input price 2.5 for the
    # 200 reused ones. The totals are set directly, as in case 37.
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["totals"] = {"prompt": 1000, "reused": 200, "written": 0, "prompt_ms": 100.0,
                   "decode_ms": 0.0}
    a["cost_input_per_million"] = 2.5
    a["cost_output_per_million"] = 10.0
    a["cost_cache_write_per_million"] = 0
    a["cost_cache_hit_per_million"] = None
    return inp


def case_39():
    # None counts in a record (service.py 1276, 1279: `or 0`), after the base history (decode
    # best r_0003, 32.5 tok/s). Every added record decodes at 10.0 tok/s unless it says
    # otherwise:
    #   r_0004 has output_tokens None at 99.0 tok/s: None counts as 0 output tokens, under
    #          BEST_MIN_OUT, so it is not the decode best
    #   r_0005 has reused None: None counts as 0 reused, so it reads all 8192 prompt tokens in
    #          2000 ms, 4096.0 tok/s, and is the prefill best
    #   r_0006 has prompt_tokens None but a valid decode, 300 tokens at 50.0 tok/s: the record
    #          is still noted, so it is the final decode best
    return _history_case({
        4: {"output_tokens": None, "decode_tok_s": 99.0},
        5: {"prompt_tokens": 8192, "reused": None, "prompt_ms": 2000.0, "hit_rate": None},
        6: {"prompt_tokens": None, "reused": 0, "output_tokens": 300, "decode_tok_s": 50.0,
            "hit_rate": None},
    }, decode_floor=10.0)


def case_40():
    # the prefill rate's round(x, 1) is Python's round half to even on the exact binary
    # value (service.py 1282): r_0004 reads 4097 tokens in 4000 ms, 1024.25 tok/s, which
    # rounds to 1024.2 (half-up would give 1024.3); it is the final prefill best. Its
    # output_tokens is None, so it is no decode record, but it is still noted for its read: a
    # port that drops a record without an output count loses this prefill best
    return _history_case({
        4: {"prompt_tokens": 4097, "reused": 0, "prompt_ms": 4000.0, "output_tokens": None},
    }, decode_floor=10.0)


def case_41():
    # a cache-HIT price of 0 is a price, not unset (serve/totals.py 116 and 129: only None
    # falls back to the input price): the 200 reused tokens cost nothing, the 800 new ones
    # take the input price 2.5 (cache-write unset). Injected totals, as in case 37.
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["totals"] = {"prompt": 1000, "reused": 200, "written": 0, "prompt_ms": 100.0,
                   "decode_ms": 0.0}
    a["cost_input_per_million"] = 2.5
    a["cost_output_per_million"] = 10.0
    a["cost_cache_write_per_million"] = None
    a["cost_cache_hit_per_million"] = 0
    return inp


def case_42():
    # round(cost, 4) is Python's round on the exact binary value (serve/totals.py 131): 3125
    # output tokens at 10.0 per million cost exactly 0.03125 (1/32, exact in binary), a tie at
    # the fifth decimal, which Python rounds half to even, 0.0312 (half-up gives 0.0313). And
    # `since` is int(started_at), a
    # truncation (service.py 1205): started_at ends in .75, which rounding would carry up.
    # Injected totals, as in case 37.
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["started_at"] = STARTED_AT + 0.75
    a["totals"] = {"prompt": 0, "reused": 0, "written": 3125, "prompt_ms": 0.0,
                   "decode_ms": 1000.0}
    a["cost_input_per_million"] = 2.5
    a["cost_output_per_million"] = 10.0
    a["cost_cache_write_per_million"] = None
    a["cost_cache_hit_per_million"] = None
    return inp


def case_43():
    # the engine restarted in the MIDDLE of the history (service.py 1275: _note_best runs
    # _drop_stale_best first): r_0001 to r_0003 were noted under gen 1 (decode best r_0003,
    # 32.5 tok/s), r_0004 under gen 2, so _note_best's own drop clears the old best and
    # r_0004 (300 tokens, 20.0 tok/s, slower than r_0003) becomes the decode best. The engine
    # is still at gen 2 at the scrape, so metrics' drop keeps it.
    inp = _history_case({4: {"output_tokens": 300, "decode_tok_s": 20.0}})
    s = inp["services"][0]
    s["best_gen"] = 1
    s["engine"]["gen"] = 2
    s["history_gens"] = [1, 1, 1, 2]
    return inp


def _priced_totals_case(totals, prices):
    """The base input with injected accounting totals and prices (cases 44-46)."""
    inp = copy.deepcopy(base())
    a = inp["services"][0]["accounting"]
    a["totals"] = totals
    (a["cost_input_per_million"], a["cost_output_per_million"],
     a["cost_cache_write_per_million"], a["cost_cache_hit_per_million"]) = prices
    return inp


def case_44():
    # an input price of None (one can be cleared through /api/pricing) costs nothing:
    # float(in or 0) (serve/totals.py 115), and the unset cache prices take that 0 too; only
    # the 100 output tokens at 10.0 per million cost anything, 0.001. Injected totals.
    return _priced_totals_case(
        {"prompt": 1000, "reused": 200, "written": 100, "prompt_ms": 100.0, "decode_ms": 1000.0},
        (None, 10.0, None, None))


def case_45():
    # an output price of None costs nothing: float(out or 0) (serve/totals.py 119); only the
    # 1000 prompt tokens at the input price 2.5 cost anything, 0.0025. Injected totals.
    return _priced_totals_case(
        {"prompt": 1000, "reused": 0, "written": 100, "prompt_ms": 100.0, "decode_ms": 1000.0},
        (2.5, None, None, None))


def case_46():
    # None counts in the totals count as 0 (serve/totals.py 113, 114, 119: `or 0`), so the
    # cost is 0.0 even with every price set. Only a hand-edited totals file holds None here.
    # Injected totals.
    return _priced_totals_case(
        {"prompt": None, "reused": None, "written": None, "prompt_ms": 0.0, "decode_ms": 0.0},
        (2.5, 10.0, 3.125, 0.3125))


def case_47():
    # the prefill rate's round(x, 1) rounds UP at the second decimal (service.py 1282):
    # r_0004 reads 4098 tokens in 3125 ms, 1311.36 tok/s, which rounds to 1311.4 (truncation
    # would give 1311.3); it is the final prefill best
    return _history_case({
        4: {"prompt_tokens": 4098, "reused": 0, "prompt_ms": 3125.0},
    }, decode_floor=10.0)


def case_48():
    # the prefill rate is read / (prompt_ms / 1000) in that order (service.py 1282): r_0004
    # reads 130239 tokens in 69600 ms, which gives 1871.3 after round(x, 1), while
    # read * 1000 / prompt_ms gives 1871.2 on the same floats; it is the final prefill best
    return _history_case({
        4: {"prompt_tokens": 130239, "reused": 0, "prompt_ms": 69600.0},
    }, decode_floor=10.0)


def case_49():
    # the cost divides the summed terms by 1e6 (serve/totals.py 118-119): these counts at 2.5
    # and 10.0 per million give 6.0887 after round(x, 4), while multiplying by 1e-6 gives
    # 6.0886 on the same floats. Injected totals.
    return _priced_totals_case(
        {"prompt": 603568, "reused": 224683, "written": 457973, "prompt_ms": 100.0,
         "decode_ms": 1000.0},
        (2.5, 10.0, None, None))


def case_50():
    # the cost sums the three terms BEFORE the one division by 1e6 (serve/totals.py 118-119):
    # these counts give 34.3635, while dividing each term by 1e6 separately gives 34.3636.
    # Injected totals.
    return _priced_totals_case(
        {"prompt": 5430580, "reused": 7086, "written": 2078710, "prompt_ms": 100.0,
         "decode_ms": 1000.0},
        (2.5, 10.0, 2.5, 2.5))


def _cost_order_case(given, reused, written, write, hit, out):
    """Injected totals whose rounded cost depends on the order of the three cost terms
    (cases 51-53). A = new prompt tokens * write price, B = reused * hit price, C = written *
    output price; Python sums ((A + B) + C) / 1e6 (serve/totals.py 118-119)."""
    return _priced_totals_case(
        {"prompt": given, "reused": reused, "written": written, "prompt_ms": 100.0,
         "decode_ms": 1000.0},
        (1.0, out, write, hit))


def case_51():
    # ((A + B) + C) / 1e6 gives 0.7219; adding C before B, (A + C) + B, gives 0.7218.
    # Injected totals.
    return _cost_order_case(5691004, 1803596, 494099, 0.035, 0.27, 0.2)


def case_52():
    # ((A + B) + C) / 1e6 gives 0.6344; grouping B + C first, (B + C) + A, gives 0.6345.
    # Injected totals.
    return _cost_order_case(4123101, 2942875, 454136, 0.15, 0.14, 0.1)


def case_53():
    # ((A + B) + C) / 1e6 gives 1.175; distributing the write price, given * write -
    # reused * write + B + C, gives 1.1751. Injected totals.
    return _cost_order_case(9090701, 1456541, 200543, 0.1, 0.2, 0.6)


def _pool_case(lead_status, lead_loading, replica_statuses):
    """The base service pooled with replicas r1.. (router.py 793-809): `lead_status` and
    `lead_loading` set the pooled service's own state, each replica_statuses entry is
    (status, tok_s) for one replica (cases 57, 58)."""
    inp = copy.deepcopy(base())
    lead = inp["services"][0]
    lead["status"] = lead_status
    lead["loading"] = lead_loading
    reps = []
    for n, (status, tok_s) in enumerate(replica_statuses, start=1):
        r = copy.deepcopy(base()["services"][0])
        r["model"] = f"model-a-r{n}"
        r["gpu_index"] = n
        r["status"] = status
        r["tok_s"] = tok_s
        reps.append(r)
    inp["router"]["pools"] = {"model-a": [r["model"] for r in reps]}
    inp["router"]["replicas"] = reps
    return inp


def case_55():
    # elapsed_s and waited_s are round(now - t, 1) (service.py 1225, router.py 812): the
    # request started at 1765411187.43 and the router turn arrived at 1765411195.63, neither a
    # whole tenth before NOW, so the unrounded differences are 12.569999... and 4.369999...
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["status"] = {"busy": True, "started": 1765411187.43, "prompt_tokens": 512, "generated": 64,
                   "first_token": 1765411189.0, "queued": 0, "phase": "answering"}
    s["tok_s"] = 25.6
    inp["router"]["queue"] = [{"model": "model-a", "at": 1765411195.63, "holds": True}]
    return inp


def case_56():
    # the live tok_s is round(_tok_s(), 1) (service.py 1229) with Python's half to even:
    # model-a generates at 25.66 tok/s, shown as 25.7, and model-b at exactly 25.25, shown as
    # 25.2 (half-up would give 25.3)
    inp = copy.deepcopy(base())
    gen = {"busy": True, "started": NOW - 30.0, "prompt_tokens": 512, "generated": 256,
           "first_token": NOW - 28.0, "queued": 0, "phase": "answering"}
    s = inp["services"][0]
    s["status"] = dict(gen)
    s["tok_s"] = 25.66
    _second_service(inp, "model-b", 1)
    inp["services"][1]["tok_s"] = 25.25
    return inp


def case_57():
    # a pool where no member generates: every live tok_s is None, so the pool's tok_s is
    # None, not 0.0 (router.py 808-809: `round(sum(rates), 1) if rates else None`)
    idle = {"busy": False, "queued": 0}
    return _pool_case(dict(idle), False, [(dict(idle), 0.0), (dict(idle), 0.0)])


def case_58():
    # the pool's lead follows the full state order generating < reading < loading < idle
    # (router.py 803-804): the pooled service is loading, r1 reads its prompt, r2 is idle, so
    # live.state is r1's "reading", not the service's own "loading"
    reading = {"busy": True, "started": NOW - 5.0, "prompt_tokens": 2048, "generated": 0,
               "queued": 0, "phase": "reading the prompt"}
    return _pool_case({"busy": False, "queued": 0}, True,
                      [(reading, 0.0), ({"busy": False, "queued": 0}, 0.0)])


def case_59():
    # a start under way reads max_context 0 (service.py 1233 comment): 0 is falsy, so the
    # engine block and model_entry's n_ctx (service.py 120-121) take known_ctx, 16384
    inp = copy.deepcopy(base())
    e = inp["services"][0]["engine"]
    e["max_context"] = 0
    e["known_ctx"] = 16384
    return inp


def case_60():
    # spill_of needs spill_experts above 0 (service.py 2673, `experts > 0`): 0 spilled experts
    # give spill None; the three spill words are still popped from the engine block
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {"ram_experts_mib": 2048, "spill_experts": 0,
                                            "spill_total": 512, "spill_bytes": 0}
    return inp


def case_61():
    # the pool's prom_snapshot merges expert_lookups (summed per tier) and accept_pos
    # (summed per position, as long as the longest list) across members (router.py 826-835),
    # and the renderer prints both (prometheus.py 241-258). The real values come from the
    # engine console's prom_totals; the corpus's engines have no console, so they are injected
    # into the accounting snapshot here: model-a has [[3, 5]], r1 has [[1, 2], [4, 4]], so
    # position 1 is (4, 7) and position 2 is (4, 4)
    idle = {"busy": False, "queued": 0}
    inp = _pool_case(dict(idle), False, [(dict(idle), 0.0)])
    inp["services"][0]["prom"]["expert_lookups"] = {"vram": 100, "peer": 0, "ram": 20, "ssd": 5}
    inp["services"][0]["prom"]["accept_pos"] = [[3, 5]]
    r1 = inp["router"]["replicas"][0]
    r1["prom"]["expert_lookups"] = {"vram": 40, "ram": 7}
    r1["prom"]["accept_pos"] = [[1, 2], [4, 4]]
    return inp


def case_62():
    # GPU utilization is printed as util / 100.0 (prometheus.py 333): 57 gives 0.57, where
    # util * 0.01 gives 0.5700000000000001
    inp = copy.deepcopy(base())
    inp["services"][0]["telemetry"]["now"]["gpus"][0]["util"] = 57.0
    return inp


def case_63():
    # cpu_ccd is round(mean, 1) per L3 group (console.py 376-378), and a core index past the
    # sampled list is skipped (`i < len(cores)`): group 0 averages 11.4375, shown as 11.4;
    # group 1 lists cores 4-9 but only 4-7 were sampled
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["engine"]["info"] = {"ram_experts_mib": 2048, "cpu_l3": "0-3;4-9"}
    s["telemetry"]["now"]["cpu_cores"] = [11.0, 11.5, 11.25, 12.0, 20.0, 21.0, 22.0, 23.0]
    return inp


def case_64():
    # the finished reasons are printed in sorted order (prometheus.py 198): the snapshot
    # holds stop before length, the text prints length first
    inp = copy.deepcopy(base())
    inp["services"][0]["prom"]["finished"] = {"stop": 2, "length": 1}
    return inp


def case_65():
    # the two hardware clamps (console.py 368, 382): card 0's used VRAM (1000 bytes) is less
    # than its experts plus KV cache, so its "other" part is max(0, ...) = 0; used RAM (1 GiB)
    # is less than the engine's 2048 MiB expert tier, so the experts part is min(used, ...)
    inp = case_18()
    now = inp["services"][0]["telemetry"]["now"]
    now["gpus"][0]["mem_used"] = 1000
    now["ram_used"] = 1073741824
    return inp


def case_66():
    # two edges of the engine and live blocks: a busy status with started 0 has no
    # elapsed_s (service.py 1225, `s.get("started")` is falsy), and a spill_total of True
    # is an int to isinstance, so expert_total is True (service.py 1237). Both are injected
    # shapes the real engine never sends.
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["status"] = {"busy": True, "started": 0, "prompt_tokens": 512, "generated": 64,
                   "first_token": NOW - 1.0, "queued": 0, "phase": "answering"}
    s["tok_s"] = 20.0
    s["engine"]["info"] = {"ram_experts_mib": 2048, "spill_total": True}
    return inp


def _pool_states(lead_edit, replica_edits):
    """A pool of the base service and one replica per entry of `replica_edits`; each edit is a
    dict of service-input keys (status, loading, loaded, tok_s) laid over a copy of the base
    service (cases 67, 68, 69)."""
    inp = copy.deepcopy(base())
    inp["services"][0].update(copy.deepcopy(lead_edit))
    reps = []
    for n, edit in enumerate(replica_edits, start=1):
        r = copy.deepcopy(base()["services"][0])
        r["model"] = f"model-a-r{n}"
        r["gpu_index"] = n
        r.update(copy.deepcopy(edit))
        reps.append(r)
    inp["router"]["pools"] = {"model-a": [r["model"] for r in reps]}
    inp["router"]["replicas"] = reps
    return inp


_GENERATING = {"busy": True, "started": NOW - 10.0, "prompt_tokens": 512, "generated": 32,
               "first_token": NOW - 8.0, "queued": 0, "phase": "answering"}
_READING = {"busy": True, "started": NOW - 5.0, "prompt_tokens": 2048, "generated": 0,
            "queued": 0, "phase": "reading the prompt"}
_IDLE = {"busy": False, "queued": 0}


def case_67():
    # the pool's lead order puts generating before reading (router.py 803): the pooled
    # service reads its prompt, r1 generates, so live.state is r1's "generating"
    return _pool_states({"status": _READING}, [{"status": _GENERATING, "tok_s": 9.5}])


def case_68():
    # loading before idle in the lead order (router.py 803), and _row's pool override
    # (router.py 766-767): the pooled service is idle and loaded, r1 is loading, so live.state
    # is "loading" and the models row says "loading" although the service itself is loaded
    return _pool_states({"status": _IDLE}, [{"status": _IDLE, "loading": True,
                                            "load_progress": {"kind": "weights", "percent": 10.0,
                                                              "gib": 2.0}}])


def case_69():
    # _row's second pool override (router.py 768-769): the pooled service is unloaded, r1 is
    # loaded and idle, so the models row says "loaded"; the lead order puts idle before
    # unloaded, so live.state is r1's "idle"
    return _pool_states({"status": _IDLE, "loaded": False}, [{"status": _IDLE}])


def case_70():
    # parse_cards reads "-" as unknown (console.py 305-306): card 0 has no measured link
    # (h2d_gbps None) and no KV size, so vram_parts has kv None and other = used - experts
    # (console.py 366-368); a malformed second part is skipped
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {"ram_experts_mib": 2048,
                                            "cards": "garbage/1;0:1:0.0/8/-/2048/-;0:1:0.0/x/1.0/1/1"}
    return inp


def case_71():
    # parse_peer_slots (console.py 312-325): the INFO peer_slots words for card 0's bus join
    # that card (engine_facts, console.py 346-348): four slot counts, five skipped-refill
    # reasons and a signed unaccounted count
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {
        "ram_experts_mib": 2048,
        "cards": "0:1:0.0/8/12.5/2048/4096",
        "peer_slots": "0:1:0.0/9/9/x/9/9/9/9/9/9/9;0:1:0.0/1/2/3/4/5/6/7/8/9/-1;0:1:0.0/9/9/x/9/9/9/9/9/9/9",
    }
    return inp


def _l3_case(words):
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["engine"]["info"] = {"ram_experts_mib": 2048, "cpu_l3": words}
    s["telemetry"]["now"]["cpu_cores"] = [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0]
    return inp


def case_72():
    # parse_l3 forms (console.py 328-339): "0-3;x-y;4" has a malformed part (skipped) and a
    # single-number group [4], so cpu_ccd is [11.5, 20.0]
    return _l3_case("0-3;x-y;4")


def case_73():
    # one L3 group gives no cpu_ccd (console.py 375, `len(l3) > 1`)
    return _l3_case("0-7")


def case_74():
    # a group wholly past the 8 sampled cores is empty, so its entry is None (console.py
    # 378, `if v else None`): cpu_ccd is [11.5, None]
    return _l3_case("0-3;8-11")


def case_75():
    # cards map to GPUs by PCI address, normalised to plain lower-case hex (norm_bus,
    # console.py 290-293), not by position: the static list names index 1 first, and index 0's
    # bus is spelt 00000000:C1:00.0 while the INFO card says 0:c1:0.0; GPU 0 gets 8 expert slots
    # and GPU 1 gets 4
    inp = case_18()
    s = inp["services"][0]
    s["engine"]["info"]["cards"] = "0:2:0.0/4/12.0/1024/2048;0:c1:0.0/8/12.5/2048/4096"
    s["telemetry"]["static"]["gpus"] = [
        {"index": 1, "name": "Test GPU B", "bus": "0000:02:00.0"},
        {"index": 0, "name": "Test GPU A", "bus": "00000000:C1:00.0"},
    ]
    return inp


def case_76():
    # the host RAM breakdown takes the entry with the most experts (prometheus.py 345-350):
    # model-a holds 1024 MiB of experts in RAM and model-b 2048 MiB, so the printed
    # basalt_ram_part_bytes are model-b's, although model-a comes first
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {"ram_experts_mib": 1024}
    _second_service(inp, "model-b", 1)
    inp["services"][1]["engine"]["info"] = {"ram_experts_mib": 2048}
    return inp


def case_77():
    # spill_of with no spill_bytes word (service.py 2672): bytes is None, and the renderer
    # prints no basalt_experts_spilled_bytes line; the accounting snapshot also carries
    # expert_lookups without the peer and ssd tiers, which print no line (prometheus.py
    # 241-246; injected, as in case 61)
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["engine"]["info"] = {"ram_experts_mib": 2048, "spill_experts": 12, "spill_total": 512}
    s["prom"]["expert_lookups"] = {"vram": 5, "ram": 2}
    return inp


def case_78():
    # Service.prom_snapshot merges the engine console's prom_totals into the snapshot
    # (service.py 1257-1259); this case drives that path (the input's console_prom_totals
    # makes the stub engine carry a console whose prom_totals answers it), so expert_lookups
    # and accept_pos reach the renderer through the real merge, not injected into the
    # accounting snapshot as in case 61
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["console_prom_totals"] = {
        "expert_lookups": {"vram": 50, "peer": 3, "ram": 9, "ssd": 1},
        "accept_pos": [[2, 3], [1, 1]],
    }
    return inp


def case_79():
    # the GPU name in the Prometheus labels (prometheus.py 311, 325): GPU 0's sampled reading
    # carries its own name, which wins over the static name; GPU 1 has no static entry, so its
    # name falls back to "gpu1"
    inp = copy.deepcopy(base())
    now = inp["services"][0]["telemetry"]["now"]
    now["gpus"][0]["name"] = "Sampled GPU"
    second = copy.deepcopy(now["gpus"][0])
    del second["name"]
    second["index"] = 1
    now["gpus"].append(second)
    return inp


def case_80():
    # the renderer int()s the spill and conversation-cache values (prometheus.py 228-236,
    # 260-273), a truncation: 3221225472.75 spilled bytes print as 3221225472, and the float
    # conversation figures 2.7 / 1024.9 / 1.5 / 0.99 print as 2 / 1024 / 1 / 0. Float values
    # here are injected shapes; the engine reports integers.
    inp = copy.deepcopy(base())
    e = inp["services"][0]["engine"]
    e["info"] = {"ram_experts_mib": 2048, "spill_experts": 12, "spill_total": 512,
                 "spill_bytes": 3221225472.75}
    e["conversation"] = {"parked": 2.7, "bytes": 1024.9, "evictions": 1.5, "refused": 0.99}
    return inp


def case_81():
    # the tail of the pool's lead order (router.py 803): idle before asleep; the pooled
    # service is idle, r1 is asleep, so live.state is the service's "idle"
    return _pool_states({"status": _IDLE}, [{"status": _IDLE, "asleep": True}])


def case_82():
    # asleep before unloaded (router.py 803): the pooled service is unloaded, r1 is asleep,
    # so live.state is r1's "asleep"
    return _pool_states({"status": _IDLE, "loaded": False}, [{"status": _IDLE, "asleep": True}])


def case_83():
    # host RAM is split only when the sampler reports the page cache too (console.py
    # 380-381): ram_cached None (the sampler's fallback without psutil) gives ram_parts None
    # and no basalt_ram_part_bytes lines. Two cheap edges ride along: empty cpu_cores give no
    # cpu_ccd although cpu_l3 has two groups (console.py 375, `if cores`), and a spill_experts
    # of True is an int above 0 to spill_of (service.py 2673), printed as 1; both injected.
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["engine"]["info"] = {"ram_experts_mib": 2048, "cpu_l3": "0-3;4-7", "spill_experts": True,
                           "spill_total": 512, "spill_bytes": 1024}
    now = s["telemetry"]["now"]
    now["ram_cached"] = None
    now["cpu_cores"] = []
    return inp


def case_84():
    # a card whose memory query failed (mem_used None) has no VRAM split (console.py 365-366,
    # `isinstance(used, int)`); the conversation totals' float figures are int()ed by the
    # renderer (prometheus.py 276-284), 2.9 restores print as 2 and 1024.7 tokens as 1024
    # (injected floats)
    inp = case_18()
    s = inp["services"][0]
    s["telemetry"]["now"]["gpus"][0]["mem_used"] = None
    s["engine"]["conversation_totals"] = {"restores": 2.9, "restored_tokens": 1024.7,
                                          "restored_ms": 50.0}
    return inp


def case_85():
    # parse_l3's odd forms (console.py 332-338): "7-" is the single core 7 (an empty upper
    # bound counts as none), and "7-3" is an empty range, so its group is dropped. The groups
    # are [0-3] and [4, 5, 7], so cpu_ccd is [11.5, 21.3].
    return _l3_case("0-3;7-3;4-5,7-")


def case_86():
    # the RAM breakdown's `>` keeps the FIRST of entries with equal experts (prometheus.py
    # 349): model-a and model-b both hold 2048 MiB of experts in RAM but report different page
    # caches, so the printed page_cache is model-a's 2000000000, not model-b's
    inp = copy.deepcopy(base())
    _second_service(inp, "model-b", 1)
    inp["services"][1]["telemetry"]["now"]["ram_cached"] = 3000000000
    return inp


def case_87():
    # _num prints a float in Python's repr, exponent form included (prometheus.py 125-128):
    # 0.05 ms of prompt time is 5e-05 prompt seconds, and 1e19 ms of decode time is 1e+16
    # decode seconds; a plain-decimal formatter differs. Injected totals.
    return _priced_totals_case(
        {"prompt": 1000, "reused": 0, "written": 100, "prompt_ms": 0.05, "decode_ms": 1e19},
        (2.5, 10.0, None, None))


def case_88():
    # label values are escaped in the assembled output too (prometheus.py, the label
    # escaping of `"`, `\` and newline): model-b's name holds all three
    inp = copy.deepcopy(base())
    _second_service(inp, 'model \"b\" \\ with\nnewline', 1)
    return inp


def _cards_case(cards, static_bus=None):
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["engine"]["info"] = {"ram_experts_mib": 2048, "cards": cards}
    if static_bus is not None:
        s["telemetry"]["static"]["gpus"][0]["bus"] = static_bus
    return inp


def case_89():
    # parse_cards keeps the LAST part for a bus it sees twice (console.py 305, a dict
    # assignment): card 0 has 8 then 6 expert slots, so it shows 6
    return _cards_case("0:1:0.0/8/12.5/2048/4096;0:1:0.0/6/12.5/1024/4096")


def case_90():
    # an unparsable bus is "" to norm_bus (console.py 293), on both sides: the static list's
    # "bogus" bus and the card's "zz" bus both become "", so the card joins GPU 0 (7 slots)
    return _cards_case("zz/7/1.0/1024/2048", static_bus="bogus")


def case_91():
    # overlapping L3 ranges count a core in both groups (console.py 377): "0-3;2-5" averages
    # cores 0-3 and 2-5, [11.5, 16.5]
    return _l3_case("0-3;2-5")


def case_92():
    # overlapping ranges INSIDE one L3 group count a core twice too (console.py 333-337 extend,
    # 377 average): group 0 "0-3,2-5" lists cores 2 and 3 twice, so its mean is over 8 entries,
    # 14.0 (deduplicating would give 14.5); group 1 is "6-7"
    return _l3_case("0-3,2-5;6-7")


def case_93():
    # Router.metrics puts the service's own queue first and the router's waiters after it
    # (router.py 814-815): model-a has one request queued in its slots and one turn waiting at
    # the router, so live.queue is [the slot's entry, the router waiter]
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["slot_stats"] = {"total": 2, "active": 2, "queue_depth": 1}
    s["slot_table"] = [[_idle_row(0), _idle_row(1)],
                       [{"api": "chat", "model": "model-a", "prompt_tokens": 300, "waited_s": 2.0}]]
    inp["router"]["queue"] = [{"model": "model-a", "at": NOW - 4.0, "holds": True}]
    return inp


def case_94():
    # _row's failed status and parked_mib (router.py 770-776): model-a is unloaded and its last
    # load failed, so its row says failed with the reason, and it holds 1024 MiB parked in the
    # model cache; model-b also has a recorded failure but is loaded, so it stays "loaded", and
    # has nothing parked (parked_mib None)
    inp = copy.deepcopy(base())
    inp["services"][0]["loaded"] = False
    _second_service(inp, "model-b", 1)
    inp["services"][1]["loaded"] = True
    inp["router"]["errors"] = {"model-a": "out of memory on card 0", "model-b": "an old failure"}
    inp["router"]["cache"] = {"model-a": 1024}
    return inp


def case_95():
    # engine_facts joins peer slots only to a bus that has a card (console.py 346-348): the
    # INFO cards list only GPU 0's bus, and peer_slots names GPU 1's bus, so neither GPU shows
    # peer_slots
    inp = case_18()
    info = inp["services"][0]["engine"]["info"]
    info["cards"] = "0:1:0.0/8/12.5/2048/4096"
    info["peer_slots"] = "0:2:0.0/1/2/3/4/5/6/7/8/9/0"
    return inp


def case_96():
    # parse_peer_slots keeps the last valid part for a repeated bus (console.py 323, a dict
    # assignment): GPU 0's peer slots are given twice, so its allocated count is the second's 7
    inp = copy.deepcopy(base())
    inp["services"][0]["engine"]["info"] = {
        "ram_experts_mib": 2048,
        "cards": "0:1:0.0/8/12.5/2048/4096",
        "peer_slots": "0:1:0.0/1/2/3/4/5/6/7/8/9/0;0:1:0.0/7/2/3/4/5/6/7/8/9/0",
    }
    return inp


def case_97():
    # a model whose last load failed and that is loading again stays "loading" in its row
    # (router.py 770-771: the failure shows only for an unloaded model, and the error is kept
    # until a load succeeds); model-a is loading with its old failure still recorded
    inp = copy.deepcopy(base())
    s = inp["services"][0]
    s["loading"] = True
    s["loaded"] = False
    s["load_progress"] = {"kind": "weights", "percent": 20.0, "gib": 4.0}
    inp["router"]["errors"] = {"model-a": "out of memory on card 0"}
    return inp


def case_98():
    # a pooled model's parked_mib sums every member's cache share (router.py 775,
    # replicas_for): model-a holds 1024 MiB and its replica model-a-r1 512, so 1536
    inp = _pool_states({"status": _IDLE}, [{"status": _IDLE}])
    inp["router"]["cache"] = {"model-a": 1024, "model-a-r1": 512}
    return inp


def case_99():
    # _row applies the pool's status override BEFORE the failure check (router.py 766-771):
    # the pooled service is unloaded with a recorded failure while its replica r1 stays loaded
    # (a replica can stay up when its cleanup swap-out fails), so the row says "loaded", not
    # "failed"
    inp = case_69()
    inp["router"]["errors"] = {"model-a": "boom"}
    return inp


def case_100():
    # parse_cards skips a part whose numbers don't parse and goes on, even when it comes FIRST
    # (console.py 302-308): GPU 0's card part "x" slots is skipped, GPU 1's card still joins
    # (8 slots), so a parser that stops at the first bad part shows neither
    inp = case_18()
    inp["services"][0]["engine"]["info"]["cards"] = "0:1:0.0/x/1/1/1;0:2:0.0/8/-/2048/-"
    return inp


def case_101():
    # parse_l3 skips a bad token INSIDE a group and keeps the rest of it (console.py 333-337):
    # "0-3,x,4-5;6-7" gives groups [0..5] and [6, 7], so cpu_ccd is [14.5, 22.5]
    return _l3_case("0-3,x,4-5;6-7")


def case_102():
    # parse_peer_slots wants plain decimal counts, and only the last field may carry a "-"
    # (console.py 319-321): GPU 0's part has "+1" as its unaccounted count, GPU 1's parts have
    # "+1" and "-1" as allocated counts; all three are skipped, so neither GPU shows peer_slots
    inp = case_18()
    inp["services"][0]["engine"]["info"]["peer_slots"] = (
        "0:1:0.0/1/2/3/4/5/6/7/8/9/+1;0:2:0.0/+1/2/3/4/5/6/7/8/9/0;0:2:0.0/-1/2/3/4/5/6/7/8/9/0")
    return inp


def case_103():
    # an empty recorded failure counts as none (router.py 770, `if why and ...`): the router
    # stores str(e) (router.py 1568, 1610), which is "" for an exception raised without a
    # message, so model-a, unloaded with error "", stays "unloaded" rather than "failed"
    inp = copy.deepcopy(base())
    inp["services"][0]["loaded"] = False
    inp["router"]["errors"] = {"model-a": ""}
    return inp


def case_104():
    # cpu_ccd averages each L3 group with sum() (console.py 377); Python 3.12+ sums floats with
    # compensation, so loads 0.1, 0.2, 0.3, 0.0 sum to exactly 0.6 and the mean 0.15 (just below
    # the tie) rounds to 0.1, where a plain left-to-right sum gives 0.6000000000000001 and 0.2
    inp = case_18()
    s = inp["services"][0]
    s["engine"]["info"]["cpu_l3"] = "0-3;4-7"
    s["telemetry"]["now"]["cpu_cores"] = [0.1, 0.2, 0.3, 0.0, 1.0, 2.0, 3.0, 4.0]
    return inp


def case_105():
    # the pooled conversation_totals restored_ms is sum() over the members (router.py 840), a
    # compensated float sum: 0.1 + 0.2 + 0.3 is 0.6, so the scrape prints 0.0006 seconds, where a
    # plain left-to-right sum prints 0.0006000000000000001
    inp = case_19()
    inp["services"][0]["engine"]["conversation_totals"]["restored_ms"] = 0.1
    inp["router"]["replicas"][0]["engine"]["conversation_totals"]["restored_ms"] = 0.2
    inp["router"]["replicas"][1]["engine"]["conversation_totals"] = {
        "restores": 1, "restored_tokens": 256, "restored_ms": 0.3}
    return inp


def case_106():
    # the pooled queued is sum() over the members' queue_depth (router.py 806): the lead's 0 and
    # r1's 1 are ints, r2's 2.0 a float, so the sum is the float 3.0 - the int part is kept
    inp = case_19()
    inp["router"]["replicas"][1]["slot_stats"]["queue_depth"] = 2.0
    return inp


def case_107():
    # parse_cards reads the h2d rate with float() (console.py 305), which takes "inf": GPU 0's
    # h2d_gbps is an infinite float, and json.dumps writes it as Infinity
    inp = case_18()
    inp["services"][0]["engine"]["info"]["cards"] = "0:1:0.0/8/inf/2048/4096;0:2:0.0/8/12.0/2048/4096"
    return inp


# ------------------------------------------------------------------------------------------------ the summaries

def _state(exp, model="model-a", key="metrics"):
    return exp[key][model]["live"]["state"]


def _costs(exp, model="model-a"):
    t = exp["metrics"][model]["totals"]
    return (f"cost_input_per_million={t['cost_input_per_million']}, "
            f"cost_output_per_million={t['cost_output_per_million']}, "
            f"cost_cache_write_per_million={t['cost_cache_write_per_million']}, "
            f"cost_cache_hit_per_million={t['cost_cache_hit_per_million']}, "
            f"cost_usd={t['cost_usd']}")


def _summarize(nn, inp, exp, floats=None, input_floats=None):
    m = exp["metrics"]["model-a"]
    live = m["live"]
    if nn == "01":
        return f"state={live['state']}"
    if nn == "02":
        return f"state={live['state']}, load={live['load']}"
    if nn == "03":
        return f"state={live['state']}, elapsed_s={live['elapsed_s']}, phase={live['phase']}"
    if nn == "04":
        return f"state={live['state']}, tok_s={live['tok_s']}, elapsed_s={live['elapsed_s']}"
    if nn == "05":
        return f"state={live['state']}"
    if nn == "06":
        return f"state={live['state']}, metrics_slots slots={exp['metrics_slots']['model-a']['slots']}"
    if nn == "07":
        return (f"state={live['state']} (one decoding, the newest still reading): "
                f"prompt_tokens={live['prompt_tokens']}, elapsed_s={live['elapsed_s']}, "
                f"tok_s={live['tok_s']}")
    if nn in ("08", "09", "10"):
        reqs = m["requests"]
        first = reqs[0]["id"] if reqs else None
        return f"requests length {len(reqs)}" + (f", newest first: {first}" if reqs else "")
    if nn in ("11", "12"):
        return _costs(exp)
    if nn == "13":
        e = m["engine"]
        return (f"engine slot_cards={e['slot_cards']} passed through **info; expert_total={e['expert_total']}; "
                f"spill={e['spill']}; spill_total popped from the block")
    if nn == "14":
        e = m["engine"]
        return f"expert_total={e['expert_total']} (spill_total '512' is not an int); spill={e['spill']}"
    if nn == "15":
        return f"engine block keys {list(m['engine'])} (info {{}})"
    if nn == "16":
        return (f"hardware={m['hardware']}, hardware_static={m['hardware_static']}, "
                f"history={m['history']} (no telemetry attribute)")
    if nn == "17":
        return (f"hardware gpus={m['hardware']['gpus']}, ram_parts={m['hardware']['ram_parts']}, "
                f"history={m['history']}")
    if nn == "18":
        hw = m["hardware"]
        return (f"hardware gpus={[g['expert_slots'] for g in hw['gpus']]}, "
                f"cpu_ccd={hw['cpu_ccd']}, ram_parts={hw['ram_parts']}, "
                f"history tok_s length {len(m['history']['tok_s'])}")
    if nn == "19":
        own = inp["services"][0]["slot_stats"]
        reps = m["replicas"]
        queueds = [r["queued"] for r in reps]
        rates = [r["tok_s"] for r in reps if r["tok_s"] is not None]
        return (f"lead idle, r1 and r2 generating (r1 the min() lead): live.state={live['state']!r} (r1's), "
                f"live.slots={live['slots']} (r1's, the service's own is {own}), "
                f"live.load={live['load']!r}, live.phase={live['phase']!r}, "
                f"live.queued={live['queued']} (summed {'+'.join(str(q) for q in queueds)}, "
                f"the max would be {max(queueds)}), "
                f"live.tok_s={live['tok_s']} (summed {'+'.join(str(t) for t in rates)}, "
                f"the max would be {max(rates)}), "
                f"live.queue {len(live['queue'])} rows")
    if nn == "20":
        q = exp["metrics_queue"]["model-a"]["live"]["queue"]
        off = m["live"]["queue"]
        return (f"queue off: model-a {len(off)} waiters, model-b {len(exp['metrics']['model-b']['live']['queue'])}; "
                f"on: model-a {len(q)} (its own only)")
    if nn == "21":
        return f"swap={m['swap']}"
    if nn == "22":
        return f"startup={m['startup']}"
    if nn == "23":
        text = exp["prometheus"]["all"]
        samples = sum(1 for line in text.splitlines() if line.startswith("basalt_ram_used_bytes "))
        return (f"prometheus all: model-a x{text.count('model_name=\"model-a\"')}, "
                f"model-b x{text.count('model_name=\"model-b\"')}, "
                f"basalt_ram_used_bytes x{samples}")
    if nn == "24":
        text = exp["prometheus"]["all"]
        lines = [ln for ln in text.splitlines()
                 if ln.startswith(("basalt_decode_tokens_per_second", "basalt_prefill_tokens_per_second"))]
        return (f"json keeps -0.0: live.tok_s={live['tok_s']!r}, prefill_tok_s_mean={live['prefill_tok_s_mean']!r}; "
                f"prometheus prints {' and '.join(lines)} "
                f"(the 'or 0.0' turns -0.0 into 0.0 and _num's v == 0 branch prints '0'), finished empty, "
                f"conversation_totals in prom: {'basalt_conversation_cache_restores_total' in text}")
    if nn == "25":
        row = exp["metrics_slots"]["model-a"]["slots"][0]
        return f"requests[0].time={m['requests'][0]['time']} == slots[0].started={row['started']}"
    if nn == "26":
        a = m["live"]["queue"]
        b = exp["metrics"]["model-b"]["live"]["queue"]
        qa = exp["metrics_queue"]["model-a"]["live"]["queue"]
        qb = exp["metrics_queue"]["model-b"]["live"]["queue"]
        return (f"off: model-a queue {len(a)}, model-b queue {len(b)} (the waiter in every model); "
                f"on: model-a {len(qa)}, model-b {len(qb)} (its own only)")
    if nn == "27":
        t = m["totals"]
        return (f"requests length {len(m['requests'])}, requests_done={t['requests']}, "
                f"totals prompt={t['prompt']}, reused={t['reused']}, written={t['written']}, "
                f"prompt_ms={t['prompt_ms']}, decode_ms={t['decode_ms']}; {_costs(exp)}")
    if nn == "28":
        text = exp["prometheus"]["all"]
        fams = ("basalt_experts_spilled{", "basalt_experts_spilled_bytes{",
                "basalt_conversation_cache_parked{", "basalt_conversation_cache_bytes{",
                "basalt_conversation_cache_evictions_total{", "basalt_conversation_parking_refused_total{")
        return (f"engine spill={m['engine']['spill']}, expert_total={m['engine']['expert_total']}, "
                f"conversation={m['conversation']}, prometheus all: "
                f"{sum(f in text for f in fams)}/{len(fams)} families "
                f"({', '.join(f[:-1] for f in fams if f in text)}), best={m['best']}")
    if nn == "29":
        text = exp["prometheus"]["all"]
        lines = [ln for ln in text.splitlines()
                 if not ln.startswith("#") and ln.rsplit(" ", 1)[-1] in ("NaN", "+Inf", "-Inf")]
        return (f"prometheus text {lines}; floats={floats}; input_floats={input_floats}")
    if nn == "30":
        stub = _ServiceStub(inp["services"][0])
        stub.engine.gen = stub._best_gen          # the best before the restart: noted under the old gen
        _note_history(stub)
        return (f"best before the restart: {stub.best} (the real _note_best over the history, under gen "
                f"{stub._best_gen}); after the engine's gen advanced to {inp['services'][0]['engine']['gen']}: "
                f"{exp['metrics']['model-a']['best']} - the real _drop_stale_best cleared it")
    if nn == "31":
        return f"best={exp['metrics']['model-a']['best']} (the real _note_best over 8 records)"
    if nn in ("32", "33"):
        return f"prefill best={exp['metrics']['model-a']['best'].get('prefill')} (the boundary read)"
    if nn == "34":
        return f"decode best={exp['metrics']['model-a']['best'].get('decode')} (r_0004: 256 tokens kept, the tie r_0005 not)"
    if nn in ("35", "36"):
        return f"best={exp['metrics']['model-a']['best']}"
    if nn in ("39", "40", "43"):
        return f"best={exp['metrics']['model-a']['best']}"
    if nn == "42":
        t = exp["metrics"]["model-a"]["totals"]
        return f"cost_usd={t['cost_usd']}, since={t['since']}"
    if nn in ("37", "38", "41"):
        t = exp["metrics"]["model-a"]["totals"]
        return (f"cost_usd={t['cost_usd']}, cache write {t['cost_cache_write_per_million']}, "
                f"cache hit {t['cost_cache_hit_per_million']}")
    if nn in ("44", "45", "46"):
        t = exp["metrics"]["model-a"]["totals"]
        return (f"cost_usd={t['cost_usd']}, input {t['cost_input_per_million']}, "
                f"output {t['cost_output_per_million']}")
    if nn in ("47", "48"):
        return f"prefill best={exp['metrics']['model-a']['best'].get('prefill')}"
    if nn in ("49", "50", "51", "52", "53"):
        return f"cost_usd={exp['metrics']['model-a']['totals']['cost_usd']}"
    if nn in ("55", "56", "57", "58", "59", "60", "62", "63", "65", "66"):
        live, eng, hw = m["live"], m["engine"], m["hardware"]
        return {"55": lambda: f"elapsed_s={live['elapsed_s']}, waited_s={live['queue'][-1]['waited_s']}",
                "56": lambda: f"tok_s={live['tok_s']}, model-b {exp['metrics']['model-b']['live']['tok_s']}",
                "57": lambda: f"state={live['state']}, tok_s={live['tok_s']}",
                "58": lambda: f"state={live['state']}",
                "59": lambda: f"max_context={eng['max_context']}, n_ctx={m['models'][0]['meta']['n_ctx']}",
                "60": lambda: f"spill={eng.get('spill')}",
                "62": lambda: f"util={hw['gpus'][0]['util']}",
                "63": lambda: f"cpu_ccd={hw['cpu_ccd']}",
                "65": lambda: f"vram_parts={hw['gpus'][0]['vram_parts']}, ram_parts={hw['ram_parts']}",
                "66": lambda: f"elapsed_s={live['elapsed_s']}, expert_total={eng['expert_total']}"}[nn]()
    if nn in ("61", "64"):
        return "; ".join(ln for ln in exp["prometheus"]["all"].splitlines()
                         if not ln.startswith("#") and ("position" in ln or "finished_reason" in ln))
    if nn in ("67", "68", "69", "70", "71", "72", "73", "74", "75", "77"):
        live, hw = m["live"], m["hardware"]
        return {"67": lambda: f"state={live['state']}",
                "68": lambda: f"state={live['state']}, models={[r['status'] for r in m['models']]}",
                "69": lambda: f"state={live['state']}, models={[r['status'] for r in m['models']]}",
                "70": lambda: f"h2d={hw['gpus'][0]['h2d_gbps']}, vram_parts={hw['gpus'][0]['vram_parts']}",
                "71": lambda: f"peer_slots={hw['gpus'][0].get('peer_slots')}",
                "72": lambda: f"cpu_ccd={hw['cpu_ccd']}",
                "73": lambda: f"cpu_ccd={hw['cpu_ccd']}",
                "74": lambda: f"cpu_ccd={hw['cpu_ccd']}",
                "75": lambda: f"expert_slots={[g['expert_slots'] for g in hw['gpus']]}",
                "77": lambda: f"spill={m['engine']['spill']}"}[nn]()
    if nn == "76":
        return "; ".join(ln for ln in exp["prometheus"]["all"].splitlines()
                         if ln.startswith("basalt_ram_part_bytes"))
    if nn in ("78", "79", "80"):
        keys = {"78": ("position", "lookups"), "79": ("utilization_ratio",),
                "80": ("spilled", "conversation", "parking")}[nn]
        return "; ".join(ln for ln in exp["prometheus"]["all"].splitlines()
                         if not ln.startswith("#") and any(k in ln for k in keys))
    if nn in ("81", "82", "83", "84", "85"):
        live, hw = m["live"], m["hardware"]
        return {"81": lambda: f"state={live['state']}",
                "82": lambda: f"state={live['state']}",
                "83": lambda: f"ram_parts={hw['ram_parts']}, cpu_ccd={hw['cpu_ccd']}, spill={m['engine']['spill']}",
                "84": lambda: f"vram_parts={hw['gpus'][0]['vram_parts']}",
                "85": lambda: f"cpu_ccd={hw['cpu_ccd']}"}[nn]()
    if nn == "86":
        return "; ".join(ln for ln in exp["prometheus"]["all"].splitlines()
                         if ln.startswith("basalt_ram_part_bytes"))
    if nn in ("87", "88"):
        key = "seconds_total" if nn == "87" else "newline"
        return "; ".join(ln for ln in exp["prometheus"]["all"].splitlines()
                         if not ln.startswith("#") and key in ln)[:300]
    if nn in ("89", "90", "91", "92"):
        hw = m["hardware"]
        return (f"cpu_ccd={hw['cpu_ccd']}" if nn in ("91", "92")
                else f"expert_slots={hw['gpus'][0]['expert_slots']}")
    if nn == "93":
        return f"queue waited_s={[q.get('waited_s') for q in m['live']['queue']]}"
    if nn in ("100", "101", "102"):
        hw = m["hardware"]
        return {"100": lambda: f"expert_slots={[g['expert_slots'] for g in hw['gpus']]}",
                "101": lambda: f"cpu_ccd={hw['cpu_ccd']}",
                "102": lambda: f"peer_slots={[g.get('peer_slots') for g in hw['gpus']]}"}[nn]()
    if nn in ("94", "97", "98", "99", "103"):
        return f"models={[(r['id'], r['status'], r.get('parked_mib')) for r in m['models']]}"
    if nn in ("95", "96"):
        return f"peer_slots={[g.get('peer_slots') for g in m['hardware']['gpus']]}"
    if nn == "104":
        return f"cpu_ccd={m['hardware']['cpu_ccd']}"
    if nn == "105":
        text = exp["prometheus"]["all"]
        return f"restore_seconds lines={[ln for ln in text.splitlines() if 'restore_seconds_total{' in ln and not ln.startswith('#')]}"
    if nn == "106":
        return f"queued={live['queued']!r}"
    if nn == "107":
        return f"h2d_gbps={[g.get('h2d_gbps') for g in m['hardware']['gpus']]}, floats={floats}"
    return ""


# ------------------------------------------------------------------------------------------------ the json

def _ptr(part):
    return str(part).replace("~", "~0").replace("/", "~1")


def _sanitize(obj, pointer, floats):
    """One side of a case file (input or expected) with every NaN/Inf float replaced by null;
    each one recorded as [pointer into that side, "NaN"|"Infinity"|"-Infinity"]."""
    if isinstance(obj, dict):
        return {k: _sanitize(v, pointer + "/" + _ptr(k), floats) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, pointer + "/" + _ptr(i), floats) for i, v in enumerate(obj)]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        floats.append([pointer, "NaN" if math.isnan(obj) else ("Infinity" if obj > 0 else "-Infinity")])
        return None
    return obj


def _render(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


# The two scrape headers a stock Prometheus sends, verbatim (as Prometheus sends them).
# prometheus @ v2.53.0 scrape/scrape.go 707-717 acceptHeader; config/config.go 469-482
# ScrapeProtocolsHeaders, DefaultScrapeProtocols
PROMETHEUS_2X_ACCEPT = (
    "application/openmetrics-text;version=1.0.0;q=0.5,"
    "application/openmetrics-text;version=0.0.1;q=0.4,"
    "text/plain;version=0.0.4;q=0.3,*/*;q=0.2"
)
# prometheus @ v3.5.0 scrape/scrape.go 795-811 acceptHeader; config/config.go 539-553
# ScrapeProtocolsHeaders, DefaultScrapeProtocols; 176 MetricNameEscapingScheme allow-utf-8
PROMETHEUS_3X_ACCEPT = (
    "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,"
    "application/openmetrics-text;version=0.0.1;q=0.5,"
    "text/plain;version=1.0.0;escaping=allow-utf-8;q=0.4,"
    "text/plain;version=0.0.4;q=0.3,*/*;q=0.2"
)

ACCEPT_CASES = [
    (None, None),
    ("", None),
    ("application/json", None),
    ("text/plain", None),
    ("application/openmetrics-text", None),
    ("text/plain;q=0", None),
    ("application/json;q=0.5,text/plain;q=0.5", None),
    ("application/json;q=0.9,text/plain;q=0.5", None),
    ("text/plain;q=0.5,application/json;q=0.9", None),
    ("application/json;q=0.5,text/plain;q=0.9", None),
    ("text/plain;q=abc", None),
    ("*/*", None),
    (None, "prometheus"),
    (None, "prom"),
    (None, "openmetrics"),
    (None, "PROM"),
    (None, "json"),
    (None, ""),
    (PROMETHEUS_2X_ACCEPT, None),
    (PROMETHEUS_3X_ACCEPT, None),
    ("TEXT/PLAIN", None),
    ("text/plain;Q=0.5,application/json;Q=0.9", None),
    ("text/plain;q=1.5,application/json;q=2", None),
    ("text/plain;q=0.9;q=0.1,application/json;q=0.5", None),
    ("application/json;q=0.5, text/plain", None),
    ("text/plain; q=0", None),
    (",text/plain", None),
    ("text/plain;q=0,application/openmetrics-text", None),
]


def build_accept():
    """accept.json's rows: the real wants_prometheus over every accept/format pair."""
    return {"rows": [[accept, fmt, wants_prometheus(accept, fmt)] for accept, fmt in ACCEPT_CASES]}


CASES = [
    ("01", "idle", case_01),
    ("02", "loading", case_02),
    ("03", "reading", case_03),
    ("04", "generating", case_04),
    ("05", "asleep", case_05),
    ("06", "unloaded", case_06),
    ("07", "parallel-live-reqs", case_07),
    ("08", "history-0", case_08),
    ("09", "history-5", case_09),
    ("10", "history-20", case_10),
    ("11", "totals-all-prices", case_11),
    ("12", "totals-no-prices", case_12),
    ("13", "info-extra-key-passthrough", case_13),
    ("14", "info-spill-total-not-int", case_14),
    ("15", "no-info", case_15),
    ("16", "telemetry-null", case_16),
    ("17", "telemetry-no-gpus", case_17),
    ("18", "telemetry-two-gpus-history", case_18),
    ("19", "pool-two-replicas", case_19),
    ("20", "router-queue-holds", case_20),
    ("21", "swap", case_21),
    ("22", "startup", case_22),
    ("23", "two-services", case_23),
    ("24", "zero-edges", case_24),
    ("25", "record-time-equals-row-started", case_25),
    ("26", "queue-waiter-other-model", case_26),
    ("27", "one-finished-request", case_27),
    ("28", "spill-and-conversation", case_28),
    ("29", "nan-and-inf", case_29),
    ("30", "engine-restart-clears-best", case_30),
    ("31", "best-prefill-and-cap", case_31),
    ("32", "best-read-min-inclusive", case_32),
    ("33", "best-read-cap-inclusive", case_33),
    ("34", "best-decode-min-inclusive-and-tie", case_34),
    ("35", "best-skipped-records", case_35),
    ("36", "best-prefill-rounding-and-tie", case_36),
    ("37", "totals-reused-over-prompt", case_37),
    ("38", "totals-zero-cache-price", case_38),
    ("39", "best-none-counts", case_39),
    ("40", "best-prefill-round-half-even", case_40),
    ("41", "totals-zero-cache-hit-price", case_41),
    ("42", "totals-cost-round-and-since", case_42),
    ("43", "best-gen-bump-mid-history", case_43),
    ("44", "totals-none-input-price", case_44),
    ("45", "totals-none-output-price", case_45),
    ("46", "totals-none-counts", case_46),
    ("47", "best-prefill-rounds-up", case_47),
    ("48", "best-prefill-rate-operation-order", case_48),
    ("49", "totals-cost-operation-order", case_49),
    ("50", "totals-cost-single-division", case_50),
    ("51", "totals-cost-term-order-a", case_51),
    ("52", "totals-cost-term-order-b", case_52),
    ("53", "totals-cost-term-order-c", case_53),
    ("55", "live-elapsed-and-waited-round", case_55),
    ("56", "live-tok-s-round", case_56),
    ("57", "pool-no-rates", case_57),
    ("58", "pool-lead-reading", case_58),
    ("59", "max-context-zero", case_59),
    ("60", "spill-experts-zero", case_60),
    ("61", "pool-lookups-and-draft-positions", case_61),
    ("62", "gpu-util-ratio", case_62),
    ("63", "cpu-ccd-round", case_63),
    ("64", "finished-sorted", case_64),
    ("65", "hardware-clamps", case_65),
    ("66", "started-zero-and-bool-total", case_66),
    ("67", "pool-lead-generating-over-reading", case_67),
    ("68", "pool-lead-loading-and-row", case_68),
    ("69", "pool-row-loaded", case_69),
    ("70", "cards-unknown-fields", case_70),
    ("71", "peer-slots", case_71),
    ("72", "l3-single-number", case_72),
    ("73", "l3-one-group", case_73),
    ("74", "l3-group-past-cores", case_74),
    ("75", "bus-by-address", case_75),
    ("76", "ram-parts-most-experts", case_76),
    ("77", "spill-no-bytes", case_77),
    ("78", "console-prom-totals", case_78),
    ("79", "gpu-name-fallback", case_79),
    ("80", "render-int-truncation", case_80),
    ("81", "pool-lead-idle-over-asleep", case_81),
    ("82", "pool-lead-asleep-over-unloaded", case_82),
    ("83", "ram-no-page-cache", case_83),
    ("84", "gpu-no-mem-used", case_84),
    ("85", "l3-odd-forms", case_85),
    ("86", "ram-parts-tie", case_86),
    ("87", "prom-exponent-form", case_87),
    ("88", "label-escaping", case_88),
    ("89", "cards-duplicate-bus", case_89),
    ("90", "cards-empty-bus", case_90),
    ("91", "l3-overlap", case_91),
    ("92", "l3-overlap-in-group", case_92),
    ("93", "router-queue-order", case_93),
    ("94", "row-failed-and-parked", case_94),
    ("95", "peer-slots-no-card", case_95),
    ("96", "peer-slots-repeat", case_96),
    ("97", "row-loading-with-error", case_97),
    ("98", "row-pool-parked", case_98),
    ("99", "row-pool-before-failure", case_99),
    ("100", "cards-bad-part-first", case_100),
    ("101", "l3-bad-token", case_101),
    ("102", "peer-slots-signs", case_102),
    ("103", "row-empty-error", case_103),
    ("104", "cpu-ccd-float-sum", case_104),
    ("105", "pool-restored-ms-sum", case_105),
    ("106", "pool-queued-mixed", case_106),
    ("107", "cards-h2d-inf", case_107),
]

# A case file may carry a top-level "note" right after "name" (the cases keyed below).
NOTES = {
    "13": ("slot_cards is an injected fixture INFO key - Python @ 0db0a4faa never produces it, it "
           "appears in no file of that tree - while spill_total is a real one the tree reads "
           "(service.py 1237-1238, spill_of); the case only shows that **info passes extra keys "
           "through, not that Flowtilla must emit slot_cards"),
    "26": ("a real Prometheus scrape uses model_queue=True (handler.py 529: entries = "
           "[(router.metrics(s, model_queue=True), ...)]); the JSON /metrics branch calls "
           "router.metrics(shown) with the default False (handler.py 542). Both shapes are kept: "
           "metrics_queue is the scrape one, metrics the JSON one"),
    "28": ("the INFO spill words (spill_experts/spill_total/spill_bytes) and the engine "
           "conversation dict (parked/bytes/evictions/refused) are injected fixtures: the serve "
           "tree @ 0db0a4faa only reads them (spill_of, service.py 2670-2674; prometheus.py "
           "260-273) - no serve code produces them, the engine does"),
    "37": ("the accounting totals are injected: reused (1500) above prompt (1000) is a shape the "
           "real accounting does not build from its history; the case pins totals_cost's clamp "
           "(serve/totals.py 113)"),
    "38": ("the accounting totals are injected and do not add up from the history; the case pins "
           "that a cache price of 0 is kept and only None falls back (serve/totals.py 115-117)"),
    "35": ("r_0005's prompt_ms 0.0 is skipped by the falsy guard (service.py 1281, `and "
           "r[\"prompt_ms\"]`) before any division: Python neither divides nor raises, and a port "
           "must skip it the same way rather than divide by zero"),
    "41": ("the accounting totals are injected and do not add up from the history; the case pins "
           "that a cache-hit price of 0 is kept and only None falls back (serve/totals.py 116, 129)"),
    "42": ("the accounting totals and the fractional started_at are injected; the case pins "
           "Python's round(cost, 4) on the binary value and int() truncation of started_at"),
    "44": ("the accounting totals and the None input price are injected (a price can be cleared "
           "through /api/pricing); the case pins float(in or 0) (serve/totals.py 115)"),
    "45": ("the accounting totals and the None output price are injected; the case pins "
           "float(out or 0) (serve/totals.py 119)"),
    "46": ("the None counts in the accounting totals are injected (only a hand-edited totals "
           "file holds them); the case pins `or 0` on the counts (serve/totals.py 113, 114, 119)"),
    "39": ("the None output, reused and prompt counts in r_0004 to r_0006 are injected record "
           "shapes; the case pins service.py 1276 and 1279's `or 0` and that such a record is "
           "still noted"),
    "40": ("r_0004's None output count is an injected record shape; the case pins round(x, 1) on "
           "the prefill rate and that a record without an output count is still noted for its read"),
    "49": ("the accounting totals are injected; the case pins the cost's division by 1e6 "
           "(serve/totals.py 118-119) on these floats"),
    "50": ("the accounting totals are injected; the case pins that the cost's three terms are "
           "summed before the one division by 1e6 (serve/totals.py 118-119)"),
    "51": ("the accounting totals are injected; the case pins the cost's term order "
           "((A + B) + C) / 1e6 (serve/totals.py 118-119) against (A + C) + B"),
    "52": ("the accounting totals are injected; the case pins the cost's term order "
           "((A + B) + C) / 1e6 (serve/totals.py 118-119) against (B + C) + A"),
    "53": ("the accounting totals are injected; the case pins (given - held) * write as one "
           "term (serve/totals.py 118) against given * write - held * write"),
    "61": ("expert_lookups and accept_pos are injected into the accounting snapshot: in Python "
           "they come from the engine console's prom_totals (service.py 1257-1259), and the "
           "corpus's engines have no console; the case pins the pool merge (router.py 826-835) "
           "and the render"),
    "66": ("a busy status with started 0 and a spill_total of True are injected shapes the real "
           "engine never sends; the case pins the truthy started test and isinstance on a bool"),
    "70": ("the malformed cards part is an injected shape; the case pins that parse_cards skips "
           "it and reads \"-\" as unknown"),
    "77": ("expert_lookups without the peer and ssd tiers is injected into the accounting "
           "snapshot (in Python it comes from the engine console); the case pins the renderer "
           "skipping a missing tier and spill_of with no spill_bytes"),
    "78": ("console_prom_totals is the value the stub engine's console answers to prom_totals; "
           "the merge into the snapshot is the real Service.prom_snapshot (service.py 1257-1259). "
           "The stub console's expert_map and gaps answer None: the engine-console figures "
           "experts_map and gaps and their Prometheus families are a TM10 non-goal until an "
           "adapter reports them (docs/plan.md 505-508)"),
    "80": ("the float spill_bytes and conversation values are injected shapes (the engine reports "
           "integers); the case pins the renderer's int() truncation"),
    "83": ("ram_cached None, empty cpu_cores and a spill_experts of True are injected shapes; the "
           "case pins the RAM split's page-cache gate, the `if cores` gate and spill_of's int test"),
    "84": ("mem_used None (NVML's memory query failed) and the float conversation totals are "
           "injected shapes; the case pins the VRAM split's isinstance gate and int() truncation"),
    "87": ("the accounting totals' prompt_ms 0.05 and decode_ms 1e19 are injected; the case pins "
           "_num's repr form, exponent included"),
    "90": ("the unparsable buses (static \"bogus\", card \"zz\") are injected shapes; the case pins "
           "norm_bus answering \"\" on both sides"),
    "94": ("the router input's errors (model -> its last load's failure) and cache (model -> MiB "
           "parked) are fixture inputs: the stub router maps them to Router.errors (by service) and "
           "a cache answering `in` and held_mib; the rows come from the real Router._row"),
    "106": ("r2's float queue_depth 2.0 is an injected shape: Basalt's slot_stats reports an int depth "
            "(serve/service.py 1083-1087), but Flowtilla serves other engines' figures too, so the case pins Python's "
            "sum() over an int/float mix (serve/router.py 806)"),
    "107": ("the \"inf\" h2d rate is an injected shape, not a figure taken from a Basalt run; "
            "Flowtilla serves other engines' figures too, so the case pins "
            "float(\"inf\") (serve/engine/console.py 305) and the Infinity token"),
}


def build_files():
    """Every output file as text: the 102 case files plus accept.json, in order."""
    files = {}
    for nn, slug, build in CASES:
        name = f"{nn}-{slug}"
        inp = build()
        expected = run_case(inp)
        input_floats = []
        floats = []
        clean_inp = _sanitize(inp, "", input_floats)
        clean = _sanitize(expected, "", floats)
        doc = {"name": name}
        if nn in NOTES:
            doc["note"] = NOTES[nn]
        doc.update({"input": clean_inp, "input_floats": input_floats,
                    "expected": clean, "floats": floats})
        files[f"{name}.json"] = _render(doc)
    files["accept.json"] = _render(build_accept())
    return files


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the JSON/Prometheus /metrics assembly (TM10 corpus).")
    ap.add_argument("--check", action="store_true",
                    help="compare the files on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    files = build_files()
    for nn, slug, _ in CASES:
        name = f"{nn}-{slug}"
        case = json.loads(files[f"{name}.json"])
        print(f"{name}: {_summarize(nn, case['input'], case['expected'], case['floats'], case['input_floats'])}")

    if args.check:
        bad = []
        for rel, text in files.items():
            path = OUT / rel
            try:
                got = path.read_text(encoding="utf-8")
            except OSError:
                got = None
            if got != text:
                bad.append((path, "differs"))
        if OUT.is_dir():
            for path in sorted(OUT.iterdir()):
                if path.name not in files:
                    bad.append((path, "unexpected"))
        if bad:
            for path, why in bad:
                print(f"{why}: {path.relative_to(REPO_ROOT)}")
            return 1
        print(f"check ok: {len(files)} files match a fresh generation, nothing extra in the folder")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (OUT / rel).write_text(text, encoding="utf-8")
    print(f"wrote {len(files)} files into {OUT.name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
