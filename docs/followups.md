# Follow-ups

LOW review findings that did not block a commit. Newest first.

## Conversation save (2026-12-22, P6.11)

- Beyond parity: Basalt v0.10.0 has no generic-engine conversation save; P6.11 saves llama-server slots through
  its own API before every stop and restores them at the next start (docs/design.md §5.6).
- LOW: llama-server reports a slot's token count only while it is busy, so min_tokens is judged from the save
  reply: an under-minimum slot's file is written by the engine and then deleted.
- LOW: the restore runs before the start reports ready, so a start with saved slots takes up to bound_s longer.
- LOW: save files of a model that is removed from the config stay in its folder; only the next start of the same
  model removes other save identities' files.
- LOW: the tests stand in for llama-server's own file write (the fake engine does not write the file); the live
  check is a llama-server restart with a long conversation whose next turn reads its cache.
- LOW: a save reply with no token count is kept as saved with 0 tokens (an engine that reports none would otherwise keep nothing).
- LOW: a failed delete of an under-minimum file is ignored; the file stays and may be restored.
- LOW: the crate-private SaveOutcome remains in flowtilla-engine's backend.rs beside SaveTotals; `SaveTotals::add`
  in openai_child/save.rs is the edge the module cycle check counts back to backend.rs.

## Divergences from Python: totals reset that cannot move the file (2026-12-22)

- Deliberate (`rust_differs`): when `--totals-reset` (or `"totals-reset": true` in the `server` block) cannot move a model's totals file to `.prev.json`, Python v0.10.0's start-up fails: `serve/server.py::main` calls `serve/totals.py::totals_reset_file` outside its `except ModelError`, so the `OSError` ends the process. Flowtilla refuses that one model's books instead (`TotalsRegistry::spawn`: `could not reset <path>: <error>`, logged at start-up as a refusal) and serves on, the model's file left where it was; the other models reset as usual. Pinned by `crates/flowtilla-server/tests/totals_reset_v010.rs::a_reset_that_cannot_move_the_file_refuses_only_that_models_books`.
- Note for operators: like Python's, the switch resets on EVERY start it is given; leave it out of a config that restarts on its own.

## Services: speech-to-text (2026-12-22, P6.10 slice 2b)

- Beyond parity: Python answers 501 for every /v1/audio path (`serve/handler.py::NOT_IMPLEMENTED_FAMILIES`).
  With an asr service booked, `POST /v1/audio/transcriptions` forwards the multipart body to whisper-server; the
  other /v1/audio paths keep the 501.
- LOW: whisper-server's `/health` statuses and per-format Content-Types are unverified on a real binary (none
  built here); they live in the profile or pass through.
- LOW: the upload is buffered up to `--audio-max-mib` before it is forwarded (the router needs the `model`
  field to choose a service); a streamed pass-through with the model from the query or the single service is a
  later option.
- LOW: a chat, messages or responses request with no `model` on a server whose only shown model is a
  service falls back to that model (the no-model arm skips the service refusal `await_generation_name` applies);
  this predates slice 2b (embeddings had it) and asr models now reach it too.
- LOW: the upload is held in memory for the whole turn, queue wait included (up to `--audio-max-mib` per
  waiting request).
- LOW: `/v1/audio/translations` is not routed; whisper-server translates with `translate=true` on the same
  route, so a later slice could set that field.
- LOW: `--audio-max-mib` and `--max-payload-mib` shift a whole MiB count left by 20 without an overflow
  check; a value near usize::MAX >> 20 would wrap (debug builds panic).

## Services: embeddings (2026-12-21, P6.10 slice 2a)

- Beyond parity: Python answers 501 for `/v1/embeddings` (`serve/handler.py::NOT_IMPLEMENTED_FAMILIES`). With
  `--services` and a model entry `"kind": "embeddings"` (an `openai_child` model, e.g. the `llama_server` profile
  with `--embedding` in its engine words), the router places it only on a free card, beside a budgeted LLM when the
  card-share fit allows, or on cards whose residents are all idle; it never evicts or drains a busy LLM, and a
  request that finds none waits to its queue deadline. `POST /v1/embeddings` is forwarded to the child unchanged.
  Without a booked service the 501 is unchanged.
- LOW: the route writes no mid-request death line of its own (the chat routes do); the engine's exit watcher still
  logs the death.
- LOW: the child's path is now the profile's `service_path` (slice 2b); the reply is read up to 64 MiB.
- LOW: the forwarded JSON body is re-serialized from the parsed object, so key order may change (the content is
  the same).
- LOW: a client that disconnects after the grant ends its turn at once while the child may still compute, so the
  router may count the card idle a little early.
- LOW: with the route mounted, GET /v1/embeddings answers 405 instead of 501, and /v1/embeddings/ (trailing slash)
  still answers 501.

## Control POST peer gate (2026-12-21, P7.6)

- With no API key, a control POST from a non-loopback socket peer now answers 403 before the route; a loopback peer is served as today, and setting an API key leaves the existing key gate unchanged. This goes beyond Basalt v0.10.0's `serve/handler.py::make_handler` `Handler._authorized`, which lets every peer through with no key. Behind a reverse proxy on the same host every peer is loopback, so set an API key in that setup. Live binds remain `127.0.0.1`, so no live bind changes.

## Placed holds (2026-12-21)

- Beyond parity (P6.10 slice 1): Python has no placed reserve. A placed hold takes only free or idle cards, never
  evicts a busy model, waits FIFO (`wait-s`; 3600 s by default when no pid is given), and `max-s` releases a granted
  hold without killing its holder.
- LOW: a `"place"` that is not an object (e.g. `"place": 5`) is read as
  the defaults instead of a 400.
- LOW (P6.10 review): With `--placed-holds` off, a `POST /v1/cards` body that carries a `place` key beside `release` or
  `reserve` is now a 400 ("give reserve or place, not both" / one-of), where before the `place` key was ignored.
- LOW (P6.10 review): `place_errors` (shown in `GET /v1/cards`) is keyed by holder name and never pruned; a later
  successful named reserve by the same holder does not clear it.
- LOW (P6.10 review): A placed hold with no pid and no `max-s` keeps its card until it is released: a client that left
  after its 202 leaves an orphan hold once the place books.
- LOW (P6.10 review): No test covers `max-s` together with a pid (the provisional booking does get `until`, since
  `booking::book` inserts the hold at once).

## Glimmer forced call after thinking: deliberate Python divergence (2026-12-21, T4.5)

- With thinking on and a forced choice, Python's `serve/service_think.py::ServiceThink._continuation` writes the opening inside the reply message the model opened (for example ` to=user<|message|>`); the call comes back as content and the finish is `stop`.
- Rust instead uses `DialectTexts::call_closes_message`, for Muse Glimmer only: a forced opening written in content first writes `reasoning_close`, ending that reply message before the call's own message opens.
- **Report upstream to Basalt**: reproduce with Python's `serve/service.py::Service.run` and `serve/engine/mock.py::MockEngine`, the Glimmer pack's tokenizer, and the `serve/models/museglimmer.py::MuseGlimmer` dialect, thinking on. Use `serve/tool_calls.py::forced_call` to make
  `force = forced_call({"type": "function", "function": {"name": "get_weather"}}, tools, dialect.forced_opening)[1]`,
  and script the reply ` to=self<|message|>Need get_weather.<|eom|><|start|>assistant to=user<|message|>Paris is sunny.<|eot|>`; Python's events show the opening as content.

## Divergences from Python: graceful-stop drain (2026-12-21)

- The graceful-stop drain goes beyond basalt v0.10.0: on the first SIGTERM/SIGINT the server enters a `Settling` phase, stops admitting turn requests and waits up to `--stop-drain-s` seconds (default 300) for admitted ones to finish before the router stop. Python (`serve/server.py::main`) runs `serve/router.py::Router.stop` at once on the first signal, which cuts running replies. The bound is new (no Python option); a second signal during `Settling` skips the wait. While draining, `/health` reports `"draining": true` (with `draining_active`).

## Drain, then re-place (2026-12-21)

- after Drain becomes Grow with queued turns, the next `reload` drops the entry; if those turns leave before the replicas are Cold, no preload is queued (the model reloads on its next request);
- a Shrink entry now stays while a replica is Stuck or the set is mixed Cold/Resident with a queued turn; it blocks grow and drain machine-wide (the no-queued-turn case already did);
- if `begin_grow` fails in `drain_check`, the Drain entry is restored silently (looks unreachable);
- an unload that keeps failing restarts the drain each round (turns are served between rounds).
- (DeepSeek) the `reload` Shrink fix applies with the switch off too (intended: it is the live log-spam fix); a stalled ending keeps the Shrink entry, as above.
- LOW (Opus re-review): `replace.rs::drain_check`: if `begin_grow` keeps returning false with no turn running, the drain is re-booked each pass and the wait bound never fires (it only fires while turns run); `open_unload` refusing there looks unreachable.
- LOW (Opus re-review): `drain_check` never re-arms the wake at `since + replace_drain_wait`; if an earlier deadline consumes the wake, the drain's own is lost - harmless today only because a non-empty queue re-arms the 50 ms beat.
- LOW (Opus re-review): startup refuses a `--replace-drain-wait-s` of 900 s or more even when `--replace-drain` is off.
- LOW (Opus re-review): a `--replace-drain-wait-s` of 0 is accepted and cancels every drain the moment it starts.

## Named flakes (2026-12-21)

- `flowtilla-engine::process_p1_stop::a_leader_reaped_before_the_ladder_still_loses_its_worker` - parked, pre-existing
  (the stop code and this test last changed 2026-12-19; #333 changed no engine source). One failure in one full gate on
  2026-12-21: `stop` answered `StopOutcome::Stuck` and the test failed after 0.041 s. For the engine-stop owner.
  - Not reproduced: 0 of 300 runs of the test alone under 32 CPU burners, and 0 failures in 9 full
    `cargo nextest run -p flowtilla-engine` runs (12,708 tests).
  - 0.041 s is a normal run's length (about 0.05 s), not a cut-short one: on this path the leader is already reaped when
    `stop` starts, and the ladder normally skips both rungs and answers `Killed`.
  - Hypothesis: `stop` (`crates/flowtilla-engine/src/process/stop.rs::stop`) answers `Stuck` that fast only through a
    non-empty `refused` list; `gone()` cannot flip back to false (start times are checked and a zombie counts as dead),
    and a slow path would take the 2 s / 5 s bounds. So a member was still alive at the TERM check (the group `KILL` sent
    at the leader's exit had not landed yet), the TERM rung ran, the worker was gone by the KILL check, and one signal of
    that TERM rung (`crates/flowtilla-engine/src/process/signal.rs::rung`) returned an error other than the "gone" errors
    `is_gone` accepts. Which errno, and on which target (the member's pidfd or the leader's), is unknown; the failing log
    was overwritten.
  - Next step when it recurs: keep the gate's test log; log the refused pid and errno in `stop` before answering `Stuck`.
  - Python: `serve/engine/process.py::ProcessEngine.close` only signals the leader (QUIT, terminate, kill) and has no
    process-tree logic or matching test: this guards a Rust-only rule (review R3).

## Engine-death lines (2026-12-21)

- Intentional divergence from Python: the actor logs an engine death at once, when the process exit arrives unasked (`crates/flowtilla-router/src/actor/core_task.rs::Actor::log_unplanned_exit`: `[server] warning: {model}: its engine ended: {note} (the next request restarts it, log {path})`). Python notices a death only at the next request or load, through `serve/service_load.py::ServiceLoad._say_died` and the restart branch of `serve/service_load.py::ServiceLoad.load`; the Rust restart line at the load and the mid-request line in `crates/flowtilla-server/src/routes/turn.rs::log_engine_death` are those Python lines, and the immediate line is beyond Python. A planned end (unload, stop, re-place, park, sleep) logs no death line.
- LOW: the VRAM give-up skip in `schedule/fail.rs::fail_head` matches the text `(min_free_vram_mib)`; a typed flag would be safer.
- LOW: `asked_pids` (actor): an entry whose `ProcessExited` never arrives stays; a reused pid could mute a later death.
- LOW: `asked_end` (actor): an entry stays when the replica is `Cold` with its tree cleared at exit time; the set grows.
- LOW: the restart line's fallback text when no death note: Python's `ServiceLoad.load` prints `the engine stopped (exit code {code})`; check ours matches.
- LOW: `a_planned_unload_logs_no_death_line` would also pass if the exit report never arrived.

## Router keeps a live resident on a held card (2026-12-21)

- `crates/flowtilla-router/src/choice.rs::place` keeps a model whose engine is live (`Resident`, `Loading` or `Parked`) on its active placement, even when its pick went stale and its active card became held. This diverges from `serve/router.py::Router._place`'s code (not its docstring, which says a model whose active placement is live keeps what it has): the Python code re-picks in R1.7 step 2 and ends the engine synchronously through `serve/service.py::Service.use` into `swap_out`, which the Rust core cannot do synchronously, so moving `active` first would meet the replica mid-unload. The hold on that card instead ends the resident through the hold's drain (rule R2.4, a graceful unload), after which the model picks again. A parity sweep must not change this back. — open (by design; revisit only with a synchronous move)
- LOW (Opus review of stability (a)): a card "held" only by an outside process (rule R1.1(b), over `outside_mib`, no card hold) has no drain, so a live resident with a stale pick now stays on that busy card, where `serve/router.py::Router._placement_of` step 2 would move it. Not starvation (no holder waits). — open
- LOW (same review): the live check in `choice::place` counts a `Parked` replica of the model wherever it is parked; it matters only if a parked copy can stand outside the model cache, which no path does today. — open
- LOW (same review): the `end_with_flush.rs` core-level stop tests assert only that no kill is emitted; the positive "the engine is closed" checks live in the actor-level tests of the same file. `engine/tests/disk_tier_unload.rs` runs about 25 s of real time. — open

## Python's other per-route socket timeouts are not ported (2026-12-21, STABILITY)

- The two UI streams now arm Python's 5 s `handler.connection.settimeout(5)`
  (`serve/util/ui_state.py::stream_state`, `serve/api/logs.py`) as
  `TCP_USER_TIMEOUT` on the stream's own socket. Python's other per-route
  socket timeouts are not ported: the 2 s control-body read
  (`serve/handler_pages.py`, the control routes' body read) and the body
  drain (`serve/handler.py`, `DRAIN_BODY_S`); they bound reads, and a slow
  body sender holds a handler task until the client gives up.

## Stats frame model order (2026-12-21, P4.8 combined console metrics)

- Stats frame model order: Python orders `live.models` and `loaded_models` by last grant (`Router.active` is an
  OrderedDict, `move_to_end` on every granted turn: least recently used first); Rust uses the input's order (config
  order of the loaded models), because Flowtilla's router keeps `residents` in load order (design rule T12) and the
  server has no view of it. True parity needs a router last-granted view. Display only; equal-time ties in
  `loaded_requests` follow the same order.
- Pool slot numbering (DeepSeek review of the same PR): v0.10.0 numbers a pool's slots across the pool
  (`serve/router_status.py::RouterStatus._pool_slots` and `_slot_offsets`: a replica's request and slot rows get
  the replica's offset added), in `requests`, `slots` and the combined `loaded_requests`. The Rust pool merge was
  ported from basalt @ 0db0a4faa, before that renumbering, so pooled inputs keep each replica's own slot numbers.
  The live input never builds pools (`router_object` writes `pools: {}`), so the live server is not affected;
  port `_pool_slots`/`_slot_offsets` into the pool merge with a pooled golden when pools go live.

## swap_log task id under plain cargo test (2026-12-21, found while testing #319)

- `crates/flowtilla-router/tests/swap_log.rs` `a_dead_effect_task_leaves_its_start_saying_the_lost_end` (line 1045) asserts the tokio task id in the text (`task 2`, lines 1077 and 1109); tokio task ids come from one process-wide counter, so under plain `cargo test` (all tests in one process) it reads `task 12`-`task 27` and fails; it passes only under nextest (one process per test). Match the id as any number, or read it from the panicking task's `JoinError::id()`.

## Durable traces with OpenTelemetry (the user, 2026-12-17)

- Spans per request (TM11, `telemetry/spans.rs`) and the OTLP exporter (`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, server
  feature `otel`, on by default) exist, but nothing collects them: run a local trace store (an OTLP collector into
  Jaeger or Grafana Tempo, with retention) and set the endpoint on the live server.
- Add spans for the router's engine ops (load, unload, park, evict, sleep, wake) and link a request's span to the swap
  it waited on, so a slow request shows the swap that delayed it. Today the swaps are only in the `flowtilla::swap`
  log events and their JSONL file (SWAPLOG).
- Do it after the cutover sign-off (B8); it touches the request path and adds a service.


## TM10b-1 review LOWs (lane A, 2026-12-11, agent review of 231618b)

- TM10b-2a, REQUIRED (not deferrable; a /metrics parity gap): a card hold never opens a Rust `Swap`, so `views::telemetry_of` answers `swap: None` during a hold's drain; Python
  sets `self.swap` with the CardHold as `svc`, so `swap_status` shows `{"to": "hold:<holder>", "phase": "unloading"}`
  (basalt @ 0db0a4faa serve/router.py 293, 1552). The TM10b-2a view must report the hold drain as Python's swap block does.
- `EngineView`'s maps are JSON `Value`s, so a non-finite conversation float is `null` there; Python's `/metrics` writes
  `Infinity`/`NaN`. TM10b-2 carries non-finite floats in its pointer list and must take them from the figures, not
  from the view's nulls.
- `tests/data/views_tm10b/plants.sh` has no plant on `SwapPhase::half()` itself: lane D planted its `Failing` arm ->
  `Loading` by hand in core/types.rs and golden 04 caught it (the failed marker reaches the Failing path). Add that
  plant to the script (it needs a types.rs backup beside the views.rs one). (lane D, 2026-12-11)
- flowtilla-engine relies on serde_json `preserve_order` arriving through flowtilla-config/flowtilla-models for its
  key-order behaviour (INFO words, conversation figures); it does not enable the feature itself.
- `tests/data/basalt_tm10b_engine_view/gen.py` retypes the pump's inline 6-line merge (process.py 532-541): it has no
  callable entry point; the golden would not follow a change to it.

## TM10b-1 SwapHalf (lane A, 2026-12-11)

- `schedule/fail.rs` `cleanup_opened`'s Failing->Failing branch (the `answered` keep and the `during` carry-over) and
  a standing `Failing { during: Unloading }` are unreachable at the event level today: every entry into `Failing`
  releases the target's load claims (`release_load_claims`), a standing `Failing` swap is held by its cleanup op
  (`FailingSwapIdle`), and `Unloading` has no `Resident` target. Kept as defensive (it matches Python if a second
  end ever opens). Its 3 plants (always-`Loading` at the `fail_swap` and `cleanup_opened` writes, `answered=false`
  in `cleanup_opened`) are uncaught by construction (`tests/swap_half_tm10b.rs`). Revisit if a path ever opens a
  second end on a `Failing` swap.

## IR-11 GenEvent::Counted (2026-12-09, agent review)

- `tests/basalt_la4_fix_la4_fb1_solo_die.rs` `terminal()` returns any non-Delta event, so a Basalt engine that
  sends Counted (LE1b/LE4) would hand it back as the end and `died()` would panic: skip Counted there when Basalt
  starts sending it.
- `Producer::counted` checks and sends in two steps and does not look at a requested cancel: a Counted can follow a
  cancel (consumers ignore it). Fine for one producer per request; revisit if a Producer is ever shared.

## IR-1 / IR-2 / IR-9 (2026-12-09, agent review)

- DONE: Anthropic `stop_reason: "stop_sequence"` (LD5, #54) and Responses `output_tokens_details.reasoning_tokens`
  (LD6b, #53) now carry the engine's values; the IR-1/IR-2 marks are gone.
- The openai_child path sets `reasoning_tokens: 0` and no stop string: a child engine that reports either loses it.
- DONE: the Anthropic mapper sets `stream_tools` = `bool(stream)` (LD-IR129, #49).
- `tests/basalt_le1_hooks.rs` is 437 lines after the LE1 r5 + IR-1/2 merge: split the sink-stop tests out.
- An engine DONE "error"/"room" now ends as `EngineError::Failed { status: None, .. }` (service.py 2130-2137). The
  API maps that to 503 `server_error` (flowtilla-api errors.rs, LB3); Python's handler answers an `EngineError`
  with 500 `server_error` (handler.py 852-856). SETTLED: LB3b (#55) answers 500 for a live engine's failure, as Python; the conformance fake cannot write a
  DONE "error"/"room", so the session wiring is pinned at the unit level only (`engine_end_error`).

## LE1 ShaperSink (2026-12-09, agent review + DeepSeek ds-le1a/b)

- **ShapeDialect gaps (one row for all three; IR-6's `minimal_off` and LD-IR6 point here):** `ShapeDialect` has no
  `forced_opening`, `none_effort` or `minimal_effort`. So the sink's forced call opens with the Qwen default
  (`forced_call(.., None)`; Python passes `dialect.forced_opening`, serve/handler.py 1091), a template with its own
  `none` level does not still open a block (service.py 1388-1389), and `minimal` is not turned off for a template
  without that level (service.py 1391-1395). Pinned by `le1_gap_dialect_effort_levels_are_not_applied`. Correct
  today for the Qwen family only.
  Update 2026-12-26 (gprompt lane): `minimal` is now turned off by the sink too (`ShapeModel::minimal_off`, set per
  family to its `RenderModel::minimal_off`, applied in `thinking_of`); the gap test's own kit leaves it off.
- `has_grammar` is `is_some()` of the grammar the thinking-off guard leaves (`serve/service.py` 113 reads it after the
  guard, 57-64): Python also requires a JSON object (`isinstance(dict)`), so a request grammar that is not one differs.
  The first-pass offset gate (`shaping/gprompt0.rs::forced_under_grammar`) does check for an object, as Python does.
- SETTLED (2026-12-26, gprompt lane): the first-pass grammar offset (`gprompt0` of
  `serve/service.py::Service.run`, goldens `tools/first_pass_gprompt_fixtures.py`). `request_shape` sets
  `grammar_at0` for an ids prompt; the Basalt session resolves a rendered text prompt that ends with the forced
  opening to ids first (`session_run_forced.rs`, Python's `PromptText.resolve`), on a blocking thread, and the
  request re-enters admission as an ids prompt. The thinking-off guard is no longer held back for a forced call.
  Known differences: Rust settles against the READY context at park time, Python after `ensure_loaded` (the same
  value unless the engine restarts with another context while the request waits); and a resolve that the settle
  refuses counts the not-sent prompt as 0 tokens (`note_not_sent` on the message list), where Python's `finally`
  counts the encoded prompt (`PromptText.ids()` set its `n` before `settle` raised).
- Unannounced `tool_args` (no `tool_start` first) open a new call index; Python raises KeyError (openai.py 137).
- An engine error before the first token drops a forced call's held opening; Python yields it before the error.
- The raw path reports the engine's own Stop when no stop string or stop id ended it; run_raw keeps "length"
  (S2399) unless one did - unreachable while the engine's stop ids are the dialect's.
- Logprobs are not carried into `Delta.logprobs` (no `wire::Logprobs` -> `TokenLogprob` conversion yet).
- Text prompts reach the sink with `prompt_len` 0 (IR-8), pinned by `le1_gap_text_prompt_has_no_prompt_length`.
- The sink-stop tests (`basalt_le1_hooks.rs`) run the fake with no `--max-running`, so only the solo core is
  exercised; the batch core shares `Task::finish` but has no test of its own for the sink-stop tail.

## Static checks (2026-12-07, Claude + DeepSeek reviews of tools/check.sh)

- `clippy.toml` bans `std`/`tokio`/`parking_lot` Mutex workspace-wide; plan §7 scopes the ban to the router, and
  `parking_lot::RwLock`, `futures`/`async_lock` mutexes are not listed. Decide the scope when the router crate exists. — scope DONE: the per-crate `clippy.toml` files set it (hw lifts the ban; `docs/checks.md` clippy row), and `parking_lot::RwLock` is listed now; the `futures`/`async_lock` mutexes are still not listed
- `cargo deny` fetches the advisory database on every fast run (network, no bound); consider `--disable-fetch` in
  the fast tier and a fetching run in the slow tier. — DONE p1-checks2
- The deps test reads `cargo metadata --no-deps`: a `flowtilla-*` path dependency outside the workspace members is
  neither checked nor reported missing. — DONE p1-checks2
- `read_crates` returns non-zero on a trailing blank or comment line (harmless: callers ignore it); use `if`. — DONE p1-tooling
- `MUTANTS_BUDGET_S=0` means an immediate timeout, not "no bound"; document or reject it. — DONE p1-tooling
- `{port}`/`{args}` and `${VAR}` substitution in conformance targets only work on whole words or leading `~/`.
- The plan names `cargo modules` and "selected nursery lints"; neither runs in `check.sh` yet (`cargo modules` is
  for reviews, not a gate).
- The conformance harness's own fix round (12 items from the prototype reviews) is still open; it is re-briefed when
  the harness becomes flowtilla-conformance.

## Batch A review (Claude, 2026-12-07 01:40), LOW items not in a fix round
- engine: dispatch over several backends will be an enum over concrete backends (doc note in backend.rs; enum lands with the second adapter, phase 2).
- hw: snapshot producer on a blocking task with a deadline belongs to the actor (task 12a).
- hw tests/procfs.rs:123 writes its fixture under the repo logs/tmp; use env!("CARGO_TARGET_TMPDIR") (LOW, hw fix1). — DONE p1-tooling

## Deferred ported tests (track for the parity table, task 15)
- 5a deferred 10 Routing/Turns tests: name resolution (12c), routes without a turn / methods / keep-alives (HTTP task 6b), views (13), F11 stop (5e), post-swap grant (5b). See logs/run-p1-5a.txt report.
- 5a open needs for the interface: op deadline bound, tombstone expiry bound, RequestEnded replica+generation (I-A M5), who stamps Model.last_request_at (grant time; F10).
- config fix1: cargo-mutants still MISSES 10 mutants in cli.rs word classifiers (negative_number, looks_like_option, normalise guard, is_value). The list was in the fix1 run's mutants log. The run ended without a final report (output cut); items 1-6 verified by its plant script + check.sh. — DONE p1-lows
- tooling: `cargo mutants` run in a worktree leaves mutants.out/ in the tree, which typos then scans: add `mutants.out*` to .gitignore and the typos/taplo excludes. — DONE p1-tooling
- parity.sh: summary names basalt-slots-live as 1d031074e but that tree's HEAD is ccf8e80fb (plan §1a): check how the script reads the commit. — DONE p1-tooling
- parity.sh: learn a 'dropped:' vocabulary so a dropped row's note is its reason, not the next bullet's 'phase 2' (6b-3 report). — DONE p1-tooling
- fuzz.rs allows clippy::wildcard_enum_match_arm (a workspace deny) and 13 other lints at file level: narrow to the lines that need them. — DONE p1-lows
- 14fix: unstamp clears a hold that held the same unverified pid before the booking (prior stamp lost) — LOW — DONE p1-lows2
- fuzz seed 2824 (overlap exposure on in fuzz.rs reserve()): RunningTurnNotResident in park/evict path, pre-existing (14fix report) — MEDIUM, goes to the sched run or a later fuzz round — DONE p1-s2824 (drain waited only on running_by, which counts no preload turn)
- chat collect path (pre-existing): a client that disconnects drops the handler future before request_ended / unsubmitted run; if hyper drops it, the turn leaks. Needs a drop-guard (an end-of-turn guard owned by the request) + a disconnect test — MEDIUM, verify first — DONE p1-guard (leak confirmed: 409 busy before the fix)
- sched r1 review LOW 4: cleanup_answered -> fail_end -> release -> end_placement re-kills pool replicas still_up just made Resident/current and resets `active` (pids already killed by the first release; comment "release is a no-op here" is wrong). — promoted to MEDIUM by the r2 check, in sched r3
- sched r1 review LOW 5: F9 /v1/load failure + its RAM refusal (schedule.rs ~740-765, placements.rs refuse_load_engine) still clean up by hand outside fail_end; the F9 overrun arm skips on_failed_load (placement stays active). Pre-existing. — DONE p1-slows
- sched r1 review LOW 6: a restart through the no-olds swap counts core.swaps += 1; Python's ensure_loaded restart counts no swap. — DONE p1-slows
- config cli.rs:156 mutant `i += 1 -> i *= 1` loops with unbounded Vec growth: a full-file mutants run aborts under the memory cap (safe now). Consider a bound in the loop or an `--exclude-re` for that line (LOW). — DONE p1/a3 (the CLI loops are bounded; `tests/cli_no_runaway.rs`)
- clippy.toml (router, api): `tokio::process::Command::new` is not a reachable path (warning on every clippy run); fix the path or add allow-invalid (LOW, pre-existing) — DONE p1-lows2
- sched r3 check MEDIUM (pre-existing, own item): a pool load failure `release` -> `end_placement` (schedule/fail.rs ~484-492 via schedule.rs ~712) KILLS every pid of the model, including replicas that loaded fine, then `cleanup_opened` starts graceful Unloads on them; a Busy answer keeps a killed replica Resident/current (probe zr_primary_pid_at_failure). Python swaps out gracefully (router.py L1497-1520). — DONE p1-poolkill (Qwen4 r1-r2 + Claude step-in, merged 09:40)
- sched r3 check LOW: an overran pool cleanup fails the batch with the sweep's "op ran out its deadline" instead of the swap's own load error (schedule.rs ~1045-1049). — DONE p1-slows
- fuzz seed 8839: a swap parks/unloads an old while a preload turn (counted in no running total) still runs on it; gate is schedule.rs ~1196 (core.running == 0) and ~1258 (co-res running_by), plus swap.rs endings; same hole in sleep/check.rs idle_blocked. Diagnosed, 2 red regression tests in p1/s8839; fix after poolkill2 merges (schedule.rs busy) — DONE p1-s8839 (swap gate waits for any running turn on an old; option A, Python-faithful for swaps since a granted Python preload never runs on the engine)
- router-layers.toml: `schedule::fail -> schedule::swap` (poolkill r2) closes a cycle with `swap -> schedule::fail` (and fail -> swap -> vram/placements -> fail). Move the op opener (`open_op`, `open_unload_of`, `opening_state`) into a leaf `schedule::ops` that both reach; and make `flowtilla-workspace-checks/tests/layers.rs` check acyclicity of the allowed-edge graph, not only per-edge membership (LOW, gate gap). — acyclicity check DONE p1-acyclic (edge waived); the ops-module refactor that removes the waiver is still open
- invariants.rs OrphanResident exempts single-engine models only because two hand-built fixtures (views metrics row, grant::running_by_follows_the_turns) build a Resident engine on an uncounted model; fix the fixtures and drop the exemption (LOW). — DONE p1-orphan
- fuzz.rs never calls on_worker_error (nor does src outside schedule.rs:584): add a drawn worker-error action so the F5 guard is fuzzed (MEDIUM gap in coverage; poolkill step-in review). — DONE p1-fuzzwe; its 10k soak found seeds 3240, 4063 (RunningTurnNotResident with a preload + worker error): both pass after the 8839 fix; full 10k soak with worker errors green
- F10 /v1/unload (schedule.rs unload_resident ~444) ends a resident under a running Rust preload turn (RunningTurnNotResident, probe in the 8839 report). The Python does the same (router.py:853, a granted preload holds neither the counter nor the fifo), but in the Python a granted preload does no engine work, so it is harmless there; in Rust it breaks the invariant. Decide: end a preload turn at its grant (Python's shape), or make unload_resident wait/refuse like the swap gate (LOW-MEDIUM, morning). — DONE p1-slows
- fuzz 50k seeds (17661, 24413, 36901, 44413): `REF: card N shows None but holder hX (pid None) still expects it` — the harness's reference model of holds disagrees with the core for a pid-less holder; pre-existing (fails the same before p1-slows). Triage: harness bug or core bug (MEDIUM until triaged). — DONE p1/a2 (d05f6ce: 17661, 36901, 44413 were harness bugs, 24413 does not reproduce)
- DeepSeek holds HIGH 1 (parked as #[ignore] test ds_holds_fixes::a_repeat_with_a_dead_pid_is_refused_and_the_hold_remains): a repeat reserve naming a dead pid answers ok and the hold is reaped later; the Python answers 400 "pid N is not running" (router.py:980-981). Fix = defer the repeat's reply until the pid reading; two tests pin the immediate ok (holds_booking::a_repeat_reserve_takes_the_pid_and_answers_ok, holds_review::an_overlapping_reserve_is_refused_and_a_repeat_returns_its_status). DONE p1-repeat (repeat parks for its reading; Reply::Reserved carries its turn and is routed by it).
- pools: with the cache on and TWO olds, `out_old`'s `.find()` keeps returning the already-retired first old, so a second fully parked old is never retired (pre-existing). Probed by the ds review: HIGH — DONE p1/twoolds (each fully parked old retires; invariant SwapUnloadingIdle).
- DeepSeek LOWs not taken: chat stream truthiness/404 shape are in p1-ds-chat2; holds L (reads answer without reaping, 50 ms window); core L1 (busy park re-issued at once instead of every 100 ms).
- holds LOW: the UNVERIFIABLE_START sentinel is permanent (pid_liveness only updates start 0; the beat skips the sentinel): one failed read leaves the hold never re-read, so a reused pid is missed. Re-probe sentinel holds on the holder beat.
- holds LOW: a pid booking whose 1 s answer window runs out before the reading stands 202 pending and step_ten (card errors, picks) and the held/clash/stuck re-checks never run (PID_PROBE_WAIT 500 ms makes it unlikely).
- ram room: a ram::room -> park edge in tools/router-layers.toml would let book_evict call park/evict.rs's booking instead of writing the two steps out (ds-ram round 1 note; LOW)
- actor/channel.rs: the ReplyOwner::Reserve doc comment still describes hold-keyed routing; replies are routed by turn since p1-repeat (LOW, docs).

## integration-todo.md triage (A8, 2026-12-07)

- integration-todo: park/wake.rs:72 a failed Wake from `Waking` re-parks with held_mib 0 (the cache book holds 0 MiB); read the figure from `Swap::waking` or the claim, or guard it — MEDIUM — DONE p1/a9 (the branch was unreachable and is removed)
- integration-todo: the VRAM reserve (`Core::vram_reserve`, /vram) reaches no engine: core/transitions.rs:154 `reserve_note` only logs "applying/re-applying", no Effect or Backend call carries it (start, restart, wake) — MEDIUM — DONE p1/a10 (`Backend::vram`)
- integration-todo: RAM-needs ledger start-up wiring: nothing calls `ram::load_ledger` at start and the only persist hook is `LogPersist` (actor/backend.rs:166), so ram-needs.json is never read or written; belongs to LC5 wiring — LOW — DONE LC5a (`startup::read_ledger` at start, `startup::production_hooks` persists via `LedgerFile`); CORRECTED 2026-12-23: the write half never runs, because nothing calls `ram::save_measured_need` (plan P6.14)
- integration-todo: `Capabilities::can_unload` has no Core home; holds/booking.rs:665-669 reads `ReplicaState::Stuck` as its proxy; add a capability field on Replica — LOW
- integration-todo: the single-model half of F10 /v1/unload (Python keeps the model resident, clears `active` only) has no Core path (no multi flag); tests/placements.rs:399 `emulate_single_unload` still moves state by hand — LOW
- integration-todo: flowtilla-api openai.rs `prompt_of` (moved from server routes/chat.rs by C3) is a placeholder for the chat template (phase 2, Basalt adapter) — LOW
- DONE (p1/flaky): flaky: actor_pid::a_reused_holder_pid_counts_as_an_exit failed once in a full workspace run (11:46, after the A4 merge), then passed 6 runs alone and 3 full runs. Likely a timing assumption around the 50 ms holder beat under load; make it drive time explicitly (MEDIUM: a flaky gate).
- dup in tests: ~54 jscpd clones between router test files (common/mod.rs vs holds_review/holds_booking/failed_loads/swap/grant/ram_room...; list in the C4 run's jscpd report). Tests are out of the 0% dup gate until a test-dedup task moves the shared setup into tests/common (LOW).
- OpKind::Wake is never opened by the core (A9): park::on_op_done now answers it with nothing, so a Wake op opened by future code or a test helper (ram_room.rs claim_replica) would sit in core.ops until its deadline, and the deadline path (dispatch.rs ~252) routes it to the same no-op. Remove the variant (actor core_task.rs ~1116, fuzz.rs ~2192, test helpers) or make the arm drop the op (LOW; with A5's 'fuzz draws every Event variant').
- fuzz.rs stale citations (A7 found, for A5): :1 '§6, task 14', :355/:1463 '(task 5a)', :370 '(S1, task 6b-3)', :1857 'supervision's unfinished step (task 12b)' - 12b landed in actor_supervision.rs, so that claim is false; fuzz.rs names no RouterFuzz:: test, so the two fuzz parity rows stay deferred until it cites its port (LOW, ride with A5).
- DONE (p1/flaky2): ds_holds_fixes.rs:329 a_parked_repeat_with_a_dead_pid_is_refused_at_its_own_waiter has the same paused-clock exposure as the fixed actor_pid tests (a dead-pid probe on spawn_blocking + a parked settle lets tokio jump the clock over PID_PROBE_WAIT): move it to actor_pid.rs's spin helpers (settle_reading / beat_reading), or move those helpers into tests/common (MEDIUM: can flake the gate).
- lane-a prep (LOW): sampling_keys.json header says 'the reference converts' logit_bias keys; it is the generator that converts {int(k): float(v)}. Fix the wording with LA1.
- DONE (p1/lintreason): lint_allows.py crashes on an attribute with `reason = "..."` (e.g. #[expect(dead_code, reason = "...")]), reported by lane-bc: the lint list parser must skip key = value items (MEDIUM: the gate crashes instead of judging; blocks #[expect(.., reason)] use).
- LC3 LOWs (lane-bc review, merged 7ed32d1): (1) gates.rs own_page/same_host read Origin/Host with to_str - a non-ASCII Origin skips the own-page check on /load,/unload,/sleep,/wake (read lossily like foreign_page); (2) trim_ascii_whitespace doc claims VT trimming it does not do, and differs from Python .strip() over Latin-1 (fails closed; fix doc, record the deviation); (3) an empty Origin gives 403 on /v1 POSTs where Python skips the check (handler.py:304); (4) 'Content-Length: 5, 5' skips the pre-check where Python answers 400 'invalid Content-Length'; (5) absolute-form targets are routed with CORS where Python 404s (not a bypass); (6) lan_addresses gives only the default-route IPv4 (security.py:71-75 resolves the hostname; fails closed); (8) cors_is_off_by_default's /health assertion cannot fail; (9) cors_rejects_control_chars's first loop only exercises hyper; (10) no tests pin bearer case-insensitivity, the x-api-key fallback, Bearer trimming, OPTIONS to an unknown non-/v1 path; (11) chat.rs Content-Length pre-check builds its 413 inline instead of body_too_large(cap); (12) a lone 
 in a key file is not a line end (Python universal newlines).
- LC5 brief MUST compute ServerConfig.host_names with security::host_names_for at start-up from allowed_hosts and trusted_origins (LC3 LOW 7: nothing keeps them in step otherwise), and drop the security.rs dead_code entry from tools/lint-allows.toml when it wires the start-up helpers. — DONE LC5a (`startup::host_names_of` over `security::host_names_for`; the dead_code allows are gone)
- LC3 needs a DeepSeek review in the next review window (lane-bc: independent Claude review found no HIGH/MEDIUM).
- LB0 LOWs (lane-bc, merged caa96e1): the vLLM fixtures are unchecked (no vLLM source on this machine; the README says so) - record real payloads in a GPU window; a huge chunk-size line in a request body makes the fake allocate it (the client is our own adapter); Step::Close sends FIN with no RST option; the fake has no write timeout on a client that stops reading.
- P1 (merged 76e5d01): `a_child_that_ignores_term_is_killed` waits the real TERM_S+KILL_S (~20 s) and is now the slowest test in the fast gate (test step 30 s): give the stop ladder injectable bounds so the test runs on short ones (LOW).
- LA5 part 1 LOWs (lane-a, merged 4658c88): split emits gap pieces where Python's findall drops them (unreachable: the pattern covers every character); Python's isdigit/int accept non-ASCII digits, the port does not; corpus case pc_span_negative maps a negative code-point offset to a misleading plain_bytes (fix the generator with LA5 part 2). Claude reran both corpus tests on phase1 with the pack (14:45): tokenizer_corpus and plain_cut_corpus PASS, 13/13.
- LB3 LOWs (lane-bc, merged 89f9ee8): SSE CR-only line ends are not split; the SSE decoder rescans its buffer (quadratic up to 16 MiB); a 200 non-SSE body (engine ignored stream:true) ends as 'ended before it finished'; SGLang 'abort'/'server_interrupted' finishes map to done(Error) rather than an error; logprobs:0 gives nothing on llama.cpp, and llama.cpp refuses logprobs+tools+stream (surfaces as its 400); seed u64 vs llama.cpp's u32; top_logprobs > 20 (vLLM limit); an assistant tool-call-only message sends content: [] where OpenAI uses null; end() is reported before the aborted connection task has closed the socket; stream.rs is ~640 code lines, over lane-bc's own ~400 target (fold the head-bound helpers). LB3 needs a DeepSeek review in the next window.
- C1 (merged 880c1d8): a build with the router's `internals` feature OFF (how the server binary builds) gives 42 warnings (module-root re-exports and items only the router's tests reach); no check.sh step compiles that configuration with -D warnings. Add a fast step `cargo check -p flowtilla-server` (internals off) and clear the warnings with pub(crate)/cfg(test) moves or listed allows (MEDIUM: production build hygiene).
- LA1 LOWs (lane-a, merged 98e07e5): fields() does not split on 
 and U+001C-001F as Python's split() does (the prototype's choice: CR is data); the wire parser accepts some lines Python raises on (`T 5 junk`, `BADM 0 01`, bad optional DONE fields); split_err turns an i64 overflow into 0 and keeps duplicate keys; strip_prefix("ERR") vs Python's line[4:] for `ERR:x`; duplicate logit_bias ids are all sent; PMATCH keeps pairs past the batch size where Python ignores them; the wire-codec fuzz target waits for morning question 15.
- LB1 LOWs (lane-bc, merged 1e65551): llama-server's default split mode is layer, so its caps.multi_card 'tensor_parallel' is really pipeline-style; SGLang's /health runs a 1-token generation per poll and its 503 also means unhealthy/exiting; Maya's /health answers 200 while reloading or unloaded; vLLM, SGLang and Maya are multi-process, so P1/LB4 must signal the process group (P1 does); config gpu_shares accepts nan/inf/negatives silently; llama-server --alias splits on commas. Pending: append spec.engine_words and render the profile's cwd once P0a round 4 lands.
- PRE-PR check.sh all at phase1-close (41b2076): every step PASS except mutants: the 1200 s budget covered only flowtilla-config and flowtilla-api (alphabetical), and 149 mutants survived there (config/cli.rs 59, api/openai.rs 43, config/sampling.rs 11, api/affinity.rs 11, config/schema.rs 8, config/placements.rs 8, config/profile.rs 7, api/errors.rs 2). Test-strength gap, not a behaviour bug: a hardening task per crate (config cli/schema first; api/openai after LC1 rewrites it), each run with MUTANTS_BUDGET_S raised and the crate filtered, every surviving mutant killed by a test or listed with a reason (MEDIUM). The other crates were not reached by the budget at all.
- Docs review E-25 (LOW): rustdoc comments still name old paths or the pre-P0a design in `engine/src/backend.rs` (around lines 67-69) and `engine/src/openai_child/profile.rs` (lines 122 and 156); fix in the next round that touches those files.
- LA5 encoder JSON fidelity (LOW, lane-a 93c61b5; documented in qwen4_encoding's module doc): (1) serde_json without `arbitrary_precision` reads `-0` as -0.0 (Python: int 0) and integers past u64::MAX as f64 (Python: exact), so tool schemas/arguments re-dumped by the encoder differ (`-0` -> `-0.0`, 123456789012345678901234567890 -> `1.2345678901234568e+29`); the api request parser has the same limit, and the feature would unify workspace-wide, so decide it once for api + engine. (2) Python's json.loads accepts NaN, Infinity, -Infinity and 1e400 in tool-call `arguments` and json.dumps writes them back; serde_json refuses, so such a request is refused where Python renders it (rare: model-generated NaN).
- LB2 review (lane-bc) for LB4/P1 (MEDIUM, goes into LB4's brief): SGLang answers 503 while starting and also once its health generation timed out (UnHealthy) or it is exiting, with empty bodies, so a wedged SGLang reads Loading for ever. The supervisor needs a deadline for "Loading after having been Ready" (and a startup deadline), after which the replica is failed. Likewise a health timeout or a broken probe maps to Loading, not Failed, so only that deadline ends it.
- LB2 review: vLLM `POST /sleep` with no query sleeps at level 1 in mode "abort", aborting in-flight requests; vllm.json's sleep_path becomes `/sleep?level=1&mode=wait` (LB1 follow-up, lane-bc). Parking is not guaranteed idle-only, so wait is the safe default.
- LA2 LOWs (lane-a, merged 0c971fd): a non-string plan error prints as JSON, not Python repr; py_lines splits on fewer separators than splitlines; isdigit/float accept ASCII only; launch() does not run check_gpu (the caller must); the `[disk]` debug line and the more-samplers ModelError (server.py:460-462, 474-476) are not ported (config/startup); in-engine vision appends --vision only when absent, Python's arch path unconditionally; after a probe timeout the reader threads stay blocked until a pipe-holding grandchild exits (std cannot close inherited ends); probes are synchronous, so async callers must use spawn_blocking.
- LA1 from_gen LOWs (lane-a, merged ef62457; independent review found no HIGH/MEDIUM): a key both named in Sampling and in `extra` lets `extra` win silently (generate.rs forbids it, nothing enforces it; e.g. temperature 0.7 + extra temperature 0 is greedy) - enforce at the api translation or in GenRequest construction; duplicate logit_bias ids pass through where a Python dict keeps the last; untested edges: -0.0 greedy, Whole(0) via extra greedy, a request Flag over a numeric default, the named+extra collision, presence/frequency dropped when greedy, a number under experimental_speed_projection vs a Projection default; gprompt/reply always None (LA3 adds gprompt, noted on its row).
- LB2 LOWs (lane-bc, merged 7a4ef69): EngineError::TimedOut has no ms field, so a sub-second bound reports after_s 1; SGLang's tp_rank 0 filter miscounts under --enable-dp-attention or PP (key on dp_rank + pp_rank 0 too); the vLLM metrics fixture does not match vLLM 0.33's exposition (engine label, counter TYPE names without _total, HELP texts) - re-record it; Maya's /health answers 200 while reloading, and its /slots and /metrics need its API key (no Authorization header is sent); parser edges no engine emits (whitespace before `{`, unknown escapes).
- LB4 (LOW, decide later): the generic adapter passes an empty cuda_order and lets the profile's env carry CUDA_* (Maya's profile sets none and takes NVML numbers in --gpus). A CUDA_VISIBLE_DEVICES in the router's own environment is then inherited by such a child and narrows its view under NVML numbers. Decide whether the supervisor clears an inherited CUDA_VISIBLE_DEVICES for profiles whose card_index is nvml.
- LC1 review LOWs (p2/lc1 3235f95): F8 `response_format` with a missing/non-string `type` is taken as text (Python 400, api/structured.py:12-18); F10 chat_template_kwargs.reasoning_effort numbers skip the 1..100 check, `true`/`false` mishandled, `thinking` does not beat `enable_thinking` (frontend.py:110-112, 725-731); F11 effort/reasoning_budget errors come later than Python's order, and reasoning_budget is unchecked when reasoning_budget_tokens wins; F12 `stop_sequences` ignored (util/text.py:89-92); F13 seed above i64::MAX refused (Python accepts to 2^64); F14 non-number `mirostat` refused with an extra suffix (Python ignores it); F15 logit_bias ids with leading zeros refused, ids above u64 get the wrong text; F16 falsy non-null `tools` ({} or "") refused (Python: no tools). Also: ChatDefaults::default() is used at the route - the server's sampling defaults and default effort reach the chat path only when LC5 wires config into the route state.
- RV proc review residuals (p2/rvproc): R5 (MEDIUM, design) a double-forked or setsid daemon whose middle parent exited, or one forked during teardown, escapes both the tree snapshot and the group; the real fix is PR_SET_CHILD_SUBREAPER on the router or one cgroup per replica - decide before LB4/LA4 ship (name it in the PR text). R6 setsid tree members get KILL with no TERM first; R8 Drop can block a tokio worker up to 1 s on the async start-failure path; R9 the spawner anchor is a single point of failure (an exec stuck in D-state blocks all spawns; a dead anchor stays cached); R10 a timed-out QUIT write leaves its thread behind; R11 nothing in src calls rotate_running or stop_async yet (the adapters must wire them).
- LA6 / pyfmt (LOW): `py_repr_str` (moving to flowtilla_models::pyfmt) escapes Cc, Zl, Zp, Zs-but-space and U+00AD as Python's repr does, but not the rest of !str.isprintable() (other Cf, Cn, Co, Cs) - needs Unicode category data. minijinja pycompat lacks startswith/endswith start/end arguments; `~` on an unusual float uses minijinja's Display (the template only concatenates ints, None and strings).
- RV exit (LOW): `fail::running_on` and `registry::turn_running_on` are the same scan, duplicated because of the layer table (registry has no schedule::fail edge); `end_corpse` no longer clears the model's `active` or its pick (F7: the placement stands, per the ported tests) - confirm restart_dead_engine never reads a stale `active`. `tests/common::resident_with_pid` does not populate `Core::pids`; tests that need a live tree insert it themselves.
- LA6 LOWs (lane-a/la6, review of jinja.rs + mock): undefined `x|length` / `x|items` error where jinja2 gives 0 / []; dict literals written in a template come out key-sorted (minijinja has no preserve_order; request maps keep their order); integers past i64/u64 become f64 (the JSON number gap); kwargs named messages/tools/add_generation_prompt silently override where Python raises TypeError; `tojson(indent=true)` errors where Python treats it as 1; mock `queue_depth` has no drop guard when a task is dropped, and an out-of-range route ends the stream silently; weak mock tests (queue_depth checked only at 0; the FIFO check can pass under a non-FIFO order); two test comments are wrong (assertions right).
- RV proc re-check LOWs: N2 `gone()` no longer checks the group, so a member forked after the last snapshot (250 ms refresh) is missed and no group KILL goes out when every snapshot member is dead; N3 the member list only grows (O(n^2) merge, one /proc read per member per 25 ms poll); a zombie member whose parent never reaps it answers Stuck; `signal::to_process`, `to_group` and `tree::read_tree` are `pub`, so an adapter could signal by `pid()` after a reap and bypass the guards - make them pub(crate). No test can force pid reuse for N1 (fixed by Claude step-in 4b0eab0, verified by independent re-check).
- LC1 re-check LOWs: `{"reasoning_effort": false}` turns thinking off where Python's `or` treats false as absent (request.rs:1592-1596); a reasoning_budget above i64::MAX is refused where Python maps it to high; a template `thinking: true` should beat `enable_thinking: false` (F10). Known gaps for the PR text: logprobs are requested but not written back (F2: the engine's Delta carries no token text yet); a distinct reasoning "off" needs an engine-crate ReasoningSpec field (F5b, LA7); gbnf_grammar has no CLI/config option yet (always off until LC5).
- Mutants (rv-mutants, merged): cli.rs/errors.rs survivors 61 -> 28; 27 shown equivalent (unreachable no-progress guards, a dead store in parse_server_cli `words`, keep_known/last_wins arms) - drop the dead code; 1 finding (LOW): `parse_server_args` accepts `--api-key --api-key k` as api_key "k" where argparse refuses "expected one argument" (cli.rs:291 last_wins). The other 88 survivors at phase1-close (api/openai.rs, config sampling/schema/placements/profile, api/affinity) and the crates the budget never reached stay a known gap for the PR text.
- RV server r1 (merged C5): the drained /load and /unload 408 carries the chat body's sentence, not Python's "control request: ..." prefix (handler.py:950-952); the json control bodies' 60 s bound has no test seam.
- LB4 LOWs (lane-bc, merged 9762692): L3 the wake timeout's error kind; L4 lease.replica is not checked; L5 unload while streaming has no test; L6 the router must track sleep state itself (vLLM /health answers 200 while asleep); L7 Maya's served name; L8 a relative cwd, or a relative argv[0] together with a cwd; L9 KillGuard pid reuse and a sleeping grandchild; L10 a mode=wait sleep still draining when the recovery wake arrives can complete after it (engine asleep while we answer "woken"; Starlette's disconnect behaviour unchecked). Test hygiene: earlier LB4 test runs left ~70 `sleep 600` grandchildren (own process groups, reparented to the user manager); the merged code's gate run left none - add a post-suite orphan check to the engine tests.
- RV server r3 (merged e7b767c): the chat route no longer bounds engine silence; each engine adapter must bound it itself - openai_child does (STREAM_STALL_S 300 per frame, FIRST_TOKEN_S 900); LA4's Basalt backend must too (add to its brief).
- LA5 part 3 LOWs (lane-a/la5: OutputParser 4fb3815, Qwen4 dialect ce4f368; independent review): Python's strip/isspace/regex `\s` include U+001C-U+001F where Rust's trim/`\s` do not (call_end, track, quoted_open, parse_tool_call: `<tool_call>\x1c<function=w>` is a call in Python, content in Rust) - reuse the encoder's Python whitespace set; scan_raw with a null property schema (Python: `prop is None` is a text kind; parse.rs:2088); decode_param numbers -0/NaN/1E400/big ints (the JSON number gap); Qwen4 `_event_text` renames `scall` in place so `finish` looks the schema up by the converted name (only for a function name containing a mark); test reader: argument key order not compared (tool_args texts are byte-compared), a "b" call of any length / a missing session name / unknown session keys accepted, dedup ignores buffer-set values; the scaling test checks streamed arguments only against the parser's own tool_call and its <8x ratio may flake under load; JsonPrefix has ASCII-only unit tests, and plant (e)'s name says JsonPrefix but it changes scan_str's hold_back.
- DeepSeek review of LC3 (window 2026-12-07 17:48-18:07) LOWs: S2 the key file splits only on `\n` (Python's universal newlines also end a line at a lone `\r`); S3 key `trim()` vs Python `strip()` (U+001C-U+001F); S4 Host ports `is_ascii_digit` vs Python `isdigit()` (Unicode decimal digits); S5 `bare_name` `is_alphanumeric` vs Python `isalnum` (OtherAlphabetic marks); S6 `lan_addresses` returns only the default-route IPv4, Python adds every getaddrinfo(gethostname()) IPv4; S7 the key compare returns early on a length mismatch (a key-length timing oracle; hmac.compare_digest folds min(len)); LC3-5 `own_page` reads a non-UTF-8 Origin as absent (Python decodes latin-1 and refuses); LC3-6 a negative/invalid Content-Length gets hyper's empty 400 before routing, not Python's JSON body after the Host gate.
- DeepSeek review of LB3 LOWs: any chunk with an "error" key is fatal, even `"error": null`; a connection drop after the finish_reason chunk but before the usage chunk ends as Done with zero usage (Python raises a mid-stream death). The SSE-decoder half of the LB3 review (ds-lb3a) produced no report (the model's output ended in malformed tool-call markup); covered by an independent Claude review instead.
- LB3 SSE decoder (independent Claude review, covering the DeepSeek half that produced no report; nothing HIGH/MEDIUM): L1 an empty `reasoning_content` hides a non-empty `reasoning`; L2 a non-string tool-call `arguments` (a JSON object) silently becomes ""; L3 a blank `data:` event ends the stream as malformed JSON (a proxy keep-alive written as `data:`); L4 a final finish chunk without its blank line then a clean EOF reads as "ended before it finished"; L5 SGLang's `finish_reason: "abort"` (also sent for graceful aborts) maps to Error. vLLM's wire format was not checked against source (none local).
- RV ws (merged 3b548ac) LOWs: a `type E = Effect;` alias is not a `use`, so `E::Kill` still passes single_owner; a match arm inside a macro_rules! body is now flagged (no position exemptions there); a workspace-level router rename adds a token to every crate (a crate with a local `mod router` would see `crate::router::x` as a reach-in); children of a `#[path]` module resolve only through module_file (fails closed with "cannot locate"); R9 `Self::Unload` in any impl is flagged (DrainReason has an Unload variant); R10 `use crate::holds::{*};` yields no path; R12 `'\x22'`/`'\u{..}'` char literals and `cr"..."` C strings; R14 construction through FromStr/serde is invisible.
- DeepSeek LB3 item 2 (kept, LOW, deliberate): a mid-stream SSE error whose body carries `"code": 400` (vLLM/SGLang `BadRequestError`) is passed through as the engine's own 4xx on a non-streaming request; Python's own engine path writes a server_error event into the already-200 stream. Pinned by the recorded fixtures (openai_child_lb3.rs:543, :848). The "transport status over body code" half is unobservable on every recorded fixture (body code == status).
- RV lc3 (merged f2cd6c0) observations, LOW: the S1 FIFO key-file test sits in security.rs's in-crate tests (mod security is private until LC5); a malformed CHUNKED body answers the short-Content-Length sentence where Python says "malformed chunked request body" (status and shape match); the fallback's /v1/ 404 body lacks `"param": null` and `"code": "unknown_url"` (conformance golden 023-unknown-v1.json); a stalled /load body answers 408 (pinned by rv_server.rs) where Python's rfile timeout gives 400 "incomplete control request body" (handler.py:954-955); LC3-1's non-numeric/negative Content-Length 400 arms are wire-unreachable (hyper answers first).
- RV c2b (merged): `grant_stream`'s queue-beat loop has the same unread-client gap S4 closed for the driver (64 comments at QUEUE_BEAT_S, control_wait 3600 s) - a queued stream whose client stops reading holds its turn until control_wait; cut it as Grant::Gone. DeepSeek re-review S1 (streamed tool_calls/logprobs never written to the client) stays the LC1 known gap; S5 (quadratic rescan) is the logged LOW.
- RV c2b review LOWs: R4 a head that arrives just before head_deadline and a first frame just after it times out as first_token (no grace after the head); R6 `stalled()` loads `last` before sent/pulled (a stale true needs >60 s anyway); R7 any data: event, an empty delta included, restarts the gap (an engine streaming empty deltas forever is never ended; same before).
- LB4 leak fix (merged 3f503a1): the suite leaves one short `sleep 30` that ends on its own: LA2 basalt_probe.rs:297-303 runs fake_basalt_grandchild, whose `( sleep 30 ) &` holds stdout to test the probe deadline and is never killed (lane A: kill it after the assertion, or run the fake in its own group and KILL the group); the M1 try_wait race has no deterministic test (plant p2 not caught); the setsid/double-fork escape stays R5.
- DeepSeek short check of the final SSE + leak diffs (window 19:59-20:07, no HIGH): S1 any `data:` frame (an empty `data: {}` heartbeat included) restarts the gap and the ping-only cap, so an engine sending empty-data heartbeats is held until the client leaves; C1 a failed content send after a sent reasoning frame leaves the keep-alive timer one frame behind (one extra comment, no cut); T1 the slow-reader test passes on the pre-Reading code too (12 pulls never fill the 64-frame channel) - pin last-pull semantics; T2 the LB4 tests' KillGuard checks identity then kills by pid (TOCTOU) and adopts an identity read from a file - use a pidfd.
- RV e1 (merged 4443df0, process supervisor E1/E2/F1/E3/Q1; every round reviewed by an independent agent, DeepSeek window 4 found Q1 and re-checked it closed). LOWs:
  - (agent review of ad15cca): F2 group_holds_members zombie-leader blind spot - closed by E3 (shared alive_in); F3 LOW no stop()-level test that zombie members end the ladder quickly without Stuck.
  - (agent review of leak fix 3f503a1): F2 LOW LB4 tests usually pass on pre-fix code (reap tick refreshes the snapshot); F3 LOW p1_spawn test member pid has no KillGuard; F4 LOW TERM landing before `trap - TERM` makes by_kill true on old code too.
  - E2 not deterministically testable (EPERM needs cross-uid); positive path pinned by a_leader_that_ends_on_term_kills_the_member_that_outlived_it.
  - (agent review of F1 aa3f5fa, no open HIGH/MEDIUM): L1 LOW a crashed leader's setsid member is now KILLed by Drop just after Exited is published (was before); doc note on the owner crash path; L2 LOW reap() doc should say out-of-group members are ended by stop() or Drop; L3 LOW the new test's fixed 3 s window.
  - (agent review of E3 5b8f9e8, no open HIGH/MEDIUM): L1 LOW task walk not tied to the start time (zombie reaped + pid wrap between stat read and readdir; same shape as the still_there->kill gap); L2 LOW same race in group_holds_members (label only); L3 LOW python helper not killed when an assert panics (bounded 60 s); L4 LOW process_p1_spawn.rs alive_as still uses the E1-only Z rule.
  - (DeepSeek window 4 on 5b8f9e8; Q1 HIGH fixed in round q1): E2-SNAP rated LOW by integrator (DeepSeek said MEDIUM): needs an other-uid process inside the engine's own pgid that no snapshot recorded; gone() checks the snapshot only, so stop answers Exited while it lives - a group-level liveness check (scan /proc for the pgid while the zombie pins it) would close it. E2-ESRCH LOW to_group maps ESRCH to Ok, flag can claim a KILL that reached nobody (Killed vs Exited label). F1-DROP LOW natural exit path: Drop KILLs setsid members with no TERM grace (same as agent L1). E3-TEST LOW the real-thread test passes on pre-E1 code (it guards E1's over-correction); no test pins group_holds_members' E3 path or the EPERM flag. E3-X LOW state X/x counted alive (bounded by the ladder).
  - (agent review of Q1 5cdcbe3, Q1 closed, no open HIGH/MEDIUM): L1 LOW no test pins that alive_in calls confirm_after_walk (removing the call keeps every test green; needs a re-read seam); L2 LOW pre-existing still_there->kill TOCTOU (R3 limit, pidfd per member would close it).
  - (DeepSeek Q1 re-check, Q1 closed): F1 LOW confirm re-read maps any io error to gone (transient EIO/ENOMEM on a Z-leader-with-threads member reads gone); F2 LOW alive_in's confirm wiring untested (= agent L1); F3 rated MEDIUM by DeepSeek, pre-existing R3 limit: still_there() then to_process(pid) is check-then-signal by number - a pidfd per member (with T2 KillGuard) closes it; listed in the PR known gaps.
  - RV c2c (agent review of c2c 44e12b6, no open HIGH/MEDIUM): N1 LOW ping-only cap also caps the inter-event gap when LifeBounds.first < stall (public fields; add debug_assert or doc first >= stall); N2 LOW WRITE_STALL doc (chat.rs:70,1225,1497) and rv_c2b.rs:86-87,320-327 still say "client reading"; N3 LOW slow-steady-reader test passes on pre-fix 846c648 and runs through oneshot (R2 partly closed: S4 test proves only the model; docs admit it).
  - (E2-SNAP review (3aab491): S1 MEDIUM open -> round s1 (stop() checks a stale members copy). LOWs: T1 precondition 'worker in no snapshot' races spawn's read_members (spurious fail only); D1 contains() compares the whole Member, same pid with another pgid adds a second entry (harmless); C1 the scan walks all of /proc once per exit.
  - (F3 review (c79e795): F3-1 MEDIUM -> round prune; F3-2 -> prune round; LOWs: F3-3 signal.rs:92 doc says pidfd_open is 5.1 (it is 5.3); F3-4 record_member's re-read (recycled before open) has no test.
  - (S1 review (c5e0d06, S1 closed, no open HIGH/MEDIUM): L1 LOW the new stop test has no KillGuard (a panic before the worker is recorded leaves a TERM-ignoring sleep 300 up to 5 min); L2 LOW timing margin ~3 s (worker forks at 2 s inside a 5 s QUIT wait; can only fail falsely).
  - (prune review (471c123, F3-1/F3-2 closed, no open HIGH/MEDIUM): P1 LOW hidepid=2 + a member turning non-dumpable reads ENOENT while alive -> pruned (non-default mount); could keep members whose pidfd still answers (pidfd_send_signal 0); P2 LOW a tree read that always fails leaves the snapshot growing; P3 LOW the ESRCH branch of record_member has no test.
  - (DeepSeek window 5 (471c123): F3-2-R MEDIUM + R3-REM MEDIUM -> round w5; F3-1-R rated LOW by integrator (DS MEDIUM): zombie members' pidfds held from the reap until Drop, bounded by the worker count at exit, freed at Drop (not the unbounded growth of F3-1) - in morning question 18; F3-DUP LOW setpgid between refreshes -> two records for one pid (duplicate signal only); TEST LOW in-file tests do not exercise harvest/pidfd/record_member branches (integration tests in process_p1_* do).
  - (w5 review (1fbce5b, R3-REM + F3-2-R closed, no open HIGH/MEDIUM): L1 LOW stop.rs:39,209-212 and spawn.rs:610,803 docs still say the KILL rung signals the group after the reap; L2 LOW group_is_ours keeps unused _members/_pgid, Member::still_in now test-only; L3 LOW pre-existing: a failed waitid falls back to try_wait, which can reap without the exit scan + group KILL (practically unreachable).
  - (DS w5 re-check (1fbce5b): R3-REM-1 MEDIUM -> round w5b; LOWs: R3-REM-2 a worker forked between the exit scan and the group KILL, or by a refused-KILL survivor, is in no snapshot (R5 class, documented); R3-REM-3 test checks group_is_ours only, not that rung skips kill(-pgid); F3-2-R-1 test drives confirm_open, not record_member's use of it.
  - (w5b review (7645679, R3-REM-1 closed, no open HIGH/MEDIUM): W1 LOW a non-ECHILD waitid error that repeats forever leaves reap() at Ok(None) (only ECHILD is real with these flags; stop answers Stuck, Drop reaps); W2 LOW the test checks the predicate only, not reap()'s guard.
  - (DeepSeek w5b re-check, R3-REM-1 closed): NO-HANG LOW a hypothetical persistent non-ECHILD waitid error loops Ok(None), bounded by wait_bounded's deadline; TEST-GAP LOW the R3-REM-1 test covers only the predicate waitid_falls_through, not reap()'s match arm (reverting the arm keeps tests green) - add a reap()-level test.
  - lb4 flake (openai_child_lb4_data, member forked before the spawn's tree read under load): fixed by 3f520ef (the member forks only after a release file the test writes after start()).
  - T2 (tests' KillGuard via pidfd, lane-bc/t2 f323fea): not yet reviewed; next PR.

## LA4 (Basalt backend), open items (2026-12-09, lane-a/la4 at a572664)

Open LOWs and notes only; every confirmed HIGH/MEDIUM is fixed (each with a red-first test) and the DeepSeek
re-checks on 90f90cb and 8286921 found no open HIGH/MEDIUM. Python is basalt @ 0db0a4faa, `serve/`; P<n> are its lines.

Known gaps and intentional divergences
- LA4-G1 (gap, open until LC5): a request to an asleep or going-to-sleep engine answers `EngineError::Asleep`
  (client 503, `GpuBusy{engine_refused:false}`); Python holds it in its FIFO and wakes the engine (service.py 489-490).
  LC5 wiring: catch Asleep, wake, retry.
- LA4-G2 (gap, open): `answer_now` stays Unsupported: a Lease names a replica and a generation, not a request. The
  router/LC5 needs a request handle (or answer_now on the GenStream) to wire /v1/answer_now.
- LA4-D1 (intentional divergence): a deleted conversation folder heals (recursive `DirBuilder`, 0o700, never chmods an
  existing dir, a named error for a non-dir); modelfile.py:107 does not heal.
- LA4-D2 (intentional divergence, LOW): an unknown free VRAM counts as short (refuse a wake rather than risk OOM);
  service.py:853-855 treats None as not short. The trait has no "unknown" value; add an Option if parity is wanted.
- LA4-D3 (intentional divergence, LOW): READY 0 runs the stop ladder; Python waits 5 s for the exit, closes the
  streams and kills only on a timeout (P409-421).
- LA4-D4 (intentional divergence, LOW): when the engine log holds nothing, the start-failure text falls back to the
  stdout ERR; Python reads only the log (P431-435).

Open LOWs
- LA4-L1 (r1b): the death note splits the log tail with `str::lines`; Python's `splitlines()` also splits on
  \v, \f, \x1c-\x1e, \x85 and U+2028/2029 (P645). Differs only for logs with those bytes.
- LA4-L2 (r3a): a core dropped at its End (not at finished()) has no end-to-end test; it is observable through LA3's
  slot release (SlotReleaseBg). Needs a stub that delays the BDONE past 2 s and a consumer that leaves mid-stream.
- LA4-L3 (la4a-6): `RunState::Down` maps to `Health::Loading` (openai_child maps it to Failed).
- LA4-L4 (la4a-7): start error texts and types differ from Python (EngineStartError vs TimedOut; nested texts).
- LA4-L5 (la4d-2): `take_stdout` has no drain guarantee; a Piped spawn whose pipe is not read wedges the child.
- LA4-L6 (la4d-4): `leave()` also sets STOP_CANCEL, so a `cancelled()`-only reader sees a consumer that left as a cancel.
- LA4-L7 (la4d-6): `kill_bounded` computes `until` before the leader's KILL wait; forked workers get no grace; no
  Stuck test.
- LA4-L8 (L15): post-READY INFO lines are drained, not merged into info (P523-526).
- LA4-L9 (fb1): at the task exit a core that was mid-stream ends with the not-sent text, not a death note
  (session_run_teardown.rs end_core).
- LA4-L10 (fb2): since the S2 gate, the wake_over path (WAKE answered by a non-VRAM line -> silent -> KILL -> Died)
  has no test of its own. Test it with a stub that answers WAKE with a stray line, or document it as defensive.
- LA4-L11 (fa3): the trailing ERR reaches the owner as `Command::LastErr` after the pump's EOF; the reap tick can
  reap first, and the death note then misses "after it reported: ..." (Python reads `last_err` lazily, P657).
- LA4-L12 (fa3): the start-failure text reads the whole engine log (no per-start offset), where Python reads from
  `log_start`; the log rotates at start, so the two agree in practice.
- LA4-L13 (DS re-check 1, a): the writer thread's stdin dup keeps stdin open, so QUIT's EOF waits for the queued Close
  to reach the writer; the reap publishes `Exited` before it drains `LastErr`/`LogUnparsed` (see LA4-L11).
- LA4-L14 (DS re-check 1, b): teardown ends streamed cores as "not sent" `Died`, though they already streamed tokens.
- LA4-L15 (DS re-check 1, c): two stale comments in the sleep family.
- LA4-L16 (DS re-check 1, d): a stale test doc; errors.rs's per-variant table has no `Asleep` row; the router's
  `Asleep` arm is unreachable until LC5 wires the wake.
- LA4-L17 (DS re-check 2, sa F1): when `pids.first()` is None the `Running` publish is skipped but the `Lines` still go
  out, so a child left in `Starting` gets no session (the owner never answers `Spawned{pids:[]}` today).
- LA4-L18 (DS re-check 2, sa F2): write_stub.rs's temp path is a fixed `<name>.tmp`; two writers to one dir/name would
  clobber each other (no tests share one today).
- LA4-L19 (DS re-check 2, sa F3): an unreadable or non-UTF-8 engine log becomes "" in the start-failure message (use
  a lossy read).
- LA4-L20 (DS re-check 2, sa F4/F5, sb F3): review-only claims with no red test: fe1's publish that loses to `Exited`
  and a drop during the STATS write; fe3's queued SLEEP answering `Busy`; an abandoned WAKE's armed drop; a failed
  bare kill landing `Asleep` and its retry re-sending the bare kill.
- LA4-L21 (DS re-check 2, sb F1): `arm_end` is set just before the SLEEP/WAKE write, while `Drop` reads "armed" as
  "the command went out": a panic in that window bare-kills an untouched awake engine and lands `Asleep`.
- LA4-L22 (DS re-check 2, sb F2): after an armed drop lands `Asleep` with its kill still in flight, a concurrent
  sleep/park sees `Asleep` and answers `Slept`/`Parked` for a process being killed.
- LA4-L23 (DS re-check 2, sb F4): evict publishes `Awake` before its `stop_engine`, close after: harmless today (the
  `Exited` branch has no await) but asymmetric.

Test flake
- LA4-F1 (open, cause unknown): `basalt_la4_fix_la4_fa3_stdout_log::a_non_protocol_line_after_ready_reaches_the_log`
  failed 1 in 301 runs ("the engine exited before it was ready", empty log), 0 in the 300 runs since. ETXTBSY, the
  process_p1 sweep and a thread-exit PDEATHSIG are ruled out; fl1 (atomic stub writer) makes the next failure print
  the exit status or signal and the engine log.
## Engine-interface requests from lane D (2026-12-08, for the engine interface owner)

Found while designing the phase-3 Anthropic messages and Responses APIs (plan §6, lane D). Reference:
basalt @ 0db0a4faa. Each is a change to `flowtilla-engine`'s `generate.rs` types and their producers.

- IR-1: `GenEvent::Done` carries the matched stop string (`stop_sequence: Option<String>`); the stop matcher in
  `shaping/stops.rs` already knows the hit. Needed for Anthropic `stop_reason: "stop_sequence"` with its
  `stop_sequence` (serve/api/anthropic.py 96-98) and for the OpenAI `stop_reason` LC2 leaves null. Wanted before cutover.
- IR-2: `Usage.reasoning_tokens`: Responses `usage.output_tokens_details.reasoning_tokens`
  (serve/api/responses.py 622-625). DONE: #48 (the field), #53 (the Responses route).
- IR-3: `ChatMessage.reasoning_content: Option<String>`: Anthropic `thinking` blocks and Responses `reasoning` items go back
  into the template as `reasoning_content` (serve/frontend.py 803-817, serve/api/responses.py 178-183). Without it the
  re-rendered prompt differs from the Python's and the conversation cache misses on Claude Code and Codex turns.
  DONE in the tree: the field and hook (cf0b71c), the three translators (OpenAI: e6f10c5 and 00a75af; Anthropic and
  Responses: f2d483d, TR1) and the render emitting it (00a75af); what remains is LE4c's golden TR1 group un-excluded
  (plan TR1's done-when).
- IR-4: an early prompt-count event (`GenEvent::Counted(u32)` or a count before the first delta): Anthropic
  `message_start` carries `usage.input_tokens` and the Python delays it until the prompt is counted
  (serve/api/anthropic.py 22-26). Until then lane D counts with the model's `ModelText` port where there is one, and
  sends 0 at the start (the real count in `message_delta`) where there is none.
- IR-5: a per-call "closed" mark on `Delta` (Python's `tool_call` event). Filed with its details in lane D's LD4
  section; listed here so the engine-interface list is whole.
- IR-6: an explicit reasoning "off" in `ReasoningSpec` (generate.rs: today `effort: Option<String>`, where `None`
  means the template default). Python turns thinking off for `enable_thinking: false`, `reasoning.enabled: false`
  and `chat_template_kwargs` `enable_thinking`/`thinking` false
  (serve/frontend.py 730-742), and for grammar or structured completions (`dict(spec, think=False)`, serve/handler.py 1408, 1497). Without it a
  thinking model still thinks on every route that asks for off (same item as F5b/LA7). Wanted before real engines
  serve (LC5).
- IR-7: the engine's timings dict passed through as reported. `Timings` holds `{prompt_ms, generate_ms}` (LC1's
  shape); Python copies the engine's `timings` object as it comes (llama.cpp's field, serve/api/anthropic.py 104-105,
  161-162), and a whole float prints `12.0` there, `12` here. Clients that show speed read this field.
- IR-8: a text prompt that carries a tail (or cut points). `Prompt::Text(String)` is one string, so completions'
  `suffix` is tokenized together with the prompt; Python encodes the two apart (`encode(prompt) + encode(suffix)`,
  serve/prompt.py 32-52, `PromptText(tail=..., cuts=...)`; serve/handler.py 1421), and the tokens at the seam can differ (LC2 F3). Needs a
  tail or cut field on the API-level text prompt plus the adapter glue.

## Lane D LD1 (Anthropic request), LOW review items (2026-12-09)

- `reasoning_budget` that is not a whole number: the error names `reasoning_budget`; Python's only check on this path
  (basalt @ 0db0a4faa serve/service.py 364-365) names `reasoning_budget_tokens` (LC1 `budget_tokens`).
- Thinking `budget_tokens` level: Python's `int()` takes `1e30` (big int) and `"1_0000"`; the Rust parse falls back to
  the server default for both.
- `developer` role maps to System (LC1 `role_of`); Python keeps the role for the template.
- Unknown `tool_choice` error text: LC1's JSON writer omits Python's `json.dumps` spacing and `\uXXXX` escapes (fix in
  LC1).
- A text part without a `text` key beside an image is kept as an empty text part (LC1 `parts_of`; Python drops it,
  serve/frontend.py 236).
- `file`/`input_file` blocks in a message's own content are refused (400); Python drops them silently (it collects only
  `document` there, serve/frontend.py 801). Documents as a whole are refused until ported (serve/api/documents.py 52-70).
- Generator: `budget_step` copies `Service.reasoning_budget` instead of calling it; the `disable_parallel_tool_use`
  case sits at the top level, not inside `tool_choice`; the `rust_differs` case is skipped whole (it could compare with
  the tool messages sorted by `tool_call_id`).

## Lane D LD2 (Anthropic events), LOW review items (2026-12-09)

- `message_start` with an unknown prompt count writes `input_tokens: 0`; Python waits until the prompt is counted
  (basalt @ 0db0a4faa serve/api/anthropic.py 22-25; IR-4).
- Timings: Rust writes `{prompt_ms, generate_ms}` (LC1's shape) where Python passes the engine's timings dict through;
  a whole float prints `12` where Python's `json.dumps` writes `12.0`.
- Collected tool input numbers: `1e16` vs Python `1e+16`, `1.5e-7` vs `1.5e-07`; integers beyond u64 become floats.
- `NaN`/`Infinity` in tool input: Python's `json.loads` keeps the block, serde drops it as unparsable.
- Empty argument pieces: the writer skips an empty `input_json_delta` (Python sends it).
- Tool fragments are matched by id, then by index (a nameless late id adopts the id-less call open at its index; a
  call with no id gets a minted `toolu_` id). An index-less upstream with two id-less calls can still attach a late id
  to the wrong one (ds-ld2r2 E2). Python cannot produce these; worth a debug_assert once IR-5 lands.
- Collect without a `message_delta` ignores `message_start`'s usage and always writes the cache key.

## Lane D LD3 (Responses request), LOW review items (2026-12-09)

- `decode_reasoning` is stricter than Python's `b64decode(validate=True)` + `json.loads`: non-canonical trailing bits,
  lone surrogates and `NaN` in the payload are refused as damaged where Python accepts them.
- An item with a falsy `type` and no role reports the raw value; Python reports `type None`.
- Duplicate flat tool names: Python's dict keeps the last entry at the first one's position; Rust's lookup finds the
  first.
- Floats in re-dumped JSON render serde-style (`1e100`, Python `1e+100`), the LA5 class.
- `stable_tool_order` (cross-request state in Python) is left out of this pure translation; route-level later. It only
  affects prompt-cache prefixes.
- Inherited from LC1: `truncate_json` spacing and `\uXXXX` escapes; `require_more_samplers` not enforced.
- Reasoning text was decoded for turn grouping but not carried when this section was written (IR-3: `ChatMessage` had
  no reasoning field). Superseded by TR1: the field exists and the translation carries the joined text as
  `reasoning_content`.
- Tests: `check_text_format` skips any request with a `tools` key. (The generator's `_order_spy` now runs the real
  `_order_tool_results` and only restores the ids around it, so the old copy's drift risk is gone.)

## Lane D: IR-5 and LD4 (Responses assembler) LOW review items (2026-12-09)

- IR-5 (engine interface, for its owner): a per-call "closed" mark on `Delta` (Python's `tool_call` event, basalt @
  0db0a4faa serve/api/responses.py 577-584, serve/api/anthropic.py 96-98). Until then LD4 and LD2 read a call still
  open at the end as whole when its arguments parse as a JSON object, or are empty under `FinishReason::ToolCalls`;
  the cases marked IR-5 list where Python differs.
- Floats in echoed request fields and re-dumped custom input render as serde_json writes them (`1e30`, not `1e+30`).
- `echoed()` treats `0.0` as present; Python's `0.0 or []` falls back.
- A reported `prompt_tokens` of 0 is read as missing (Python falls back only when the key is absent,
  serve/api/responses.py 617).
- Fragments are keyed by the open call's index: an out-of-order fragment opens a new empty call where Python drops
  it (responses.py 566-567).
- `FinishReason::Error` ends in `response.completed`; the route (LD6) sends every event of `failed()` (a `Vec`) on its
  error path, as Python's handler does.

### LE1b stop path (r1c4/r1d reviews, LOW)

- A slow consumer whose full channel raises the cancel bit on the very token that hits the stop string reports
  finish `cancel` instead of `stop` (session_run_live.rs `reported`); Rust needs a client-cancel bit apart from the
  full-channel cancel (`la4_fb5`) - then F2's override can follow Python's unconditional `if cancel.is_set()`
  (serve/service.py 2273-2274) for every client cancel, not only after a sink stop.
- A client cancel without a sink stop keeps the request's stall bound armed through the stop drain (F1 covers the
  sink stop only).
- A solo run that goes silent while still running with cancel set ends cancelled; Python raises from `next()`
  (narrow race, stop table S16).
- A Token/Progress output re-arms `Bound::Stall` after F1 set `Over` (session_run_steps.rs 235, 270-279); no drain
  state emits either today.
- `Ended` (tests/basalt_le1b_passes/helpers.rs) drops `stop_sequence`, so "stop_sequence kept under F2" is untested.
- stop_bound.rs solo tests: the stop must reach the fake within its ~160 ms run (sleep 200-300 ms margins); poll
  instead of fixed sleeps.
- interleave.rs runs with the production stall bound (never exercises F1); dropped streams have no own assertion.
- stop_release.rs `pfree_before_late_bdone`: 1 s margin (2 s wait vs the 3 s held BDONE); can only fail falsely.
- F4 (stop table B11): a next pass after a slot EOF but before the ctl EOF writes its PROMPT to a dead door and ends
  `Died`, not NOT_SENT; `start_next_pass` should treat the slot's EOF as "not alive" (serve/engine/process.py
  2020-2025).
- Stop table T2/T6 cells have no test.
## LC5a (start-up wiring, generic arm), open items (2026-12-09, lane-bc/lc5)

LC5 is split into LC5a (this PR), LE1 (`ShaperSink: TokenSink`), LE3 (`mock::MockBackend`), LS1 (the llama-server GPU
smoke script) and LC5b (main.rs Basalt and mock arms, boot tests, IR-6 pins); lane A does LE2 (`basalt::served`) and
LA8. Python is basalt @ 0db0a4faa, `serve/`.

Closed by LC5a
- The RAM-needs ledger start-up wiring (the integration-todo item above): `startup::read_ledger` reads
  `ram-needs.json` at start and `startup::production_hooks` persists it through `LedgerFile` (atomic temp + rename). Corrected
  2026-12-23: no production code emits the persist effect, so the file is never written (plan P6.14).
- `ServerConfig.host_names` is computed at start with `security::host_names_for` (the LC5 brief item above, LC3 LOW 7),
  and the security.rs start-up helpers lost their `dead_code` allows.

Known gaps and intentional divergences
- LC5-G1 (gap, until LC5b): `--mock-engine` and `"backend": "basalt"` model entries are refused at start with a named
  error; only `openai_child` entries run.
- LC5-G2 (gap): the LAN address lines Python prints for a non-loopback bind (server.py:693-701) are skipped:
  `security::lan_addresses` is private. The open-server-without-a-key warning is printed.
- LC5-D1 (intentional divergence): the ledger lives at `$XDG_CACHE_HOME/flowtilla/ram-needs.json` (absolute values
  only), else `$HOME/.cache/flowtilla/ram-needs.json`; Python uses `cache_root()/ram-needs.json`.
- LC5-D2 (intentional divergence): Basalt's `[server]` console lines are not kept; every start-up line is a `tracing`
  event (docs/design.md line 87).
- LC5-D3 (intentional divergence): a negative `--outside-mib` (command line or the config's `"server"` section) is a
  refused start. Python keeps outside-process detection on with every outside process counting (router.py:451-454);
  the router's `Config.outside_mib` is a `u64` where 0 means off, so a clamp would invert it. Followup: give the
  router an "on, every process counts" form, then accept negatives.
- LC5-G3 (gap, IR-6): `openai_child` does not forward `ReasoningSpec.thinking == false` to a generic engine as
  `chat_template_kwargs.enable_thinking: false`.
- LC5-G4 (gap, chat-route grammar pass-through): Python passes each chat tool into the grammar as received
  (serve/api/grammar.py:31, 49, 54); Rust rebuilds it. Differences left: extra keys such as `strict` are dropped; a
  missing `parameters` is written as `{}`; an explicit `"description": null` or a non-string description is dropped; a
  flat `{"type": "function", "name": ...}` tool is rebuilt instead of wrapped whole; a named `tool_choice` is rebuilt
  instead of passed raw. (The `description: null` for an absent description is fixed on lane-bc/gdesc.)
- LC5-L1 (LOW, KillTree): the group kill still acts on a number; a process that joined the engine's group is killed
  with it. The single-process kill goes through a pidfd. Stale-pid signalling in tools/smoke cleanup has no starttime
  check either.
- LC5-F1 (owner integrator + engine, before the cutover): the force and KillTree act through the
  handles the supervisor holds, or the router's pid snapshot, via a C1/engine API: pass
  `ChildId { pid, start_time }` through C1's `KillHook` and the backend's pid report, and give the
  stop's force the engines' handles (or the snapshot) instead of `/proc` direct children; KillTree
  compares /proc/<pid>/stat field 22 through the pidfd and refuses on a mismatch or a missing
  record. Until then a server that is pid 1 (a container entrypoint) refuses every KillTree kill, so
  a forced stop kills nothing there (pdeathsig is the backstop), and pid reuse under our own tree is
  the listed LOW. The live router runs as a systemd unit, not pid 1. The handles also close the
  `/proc` heuristic's two gaps (DeepSeek ds-lc5r4b P1/P3): "engine" today means a direct child
  that leads its own process group, so (P1) an engine worker that daemonized or was reparented to
  init after its leader died is invisible to the force and the reap, and its GPU stays held until
  pdeathsig or the operator ends it; and (P3) a non-engine child that makes its own process group
  (a helper spawned during shutdown) is SIGKILLed with the engines. Selecting by provenance (the
  supervisor's handles) instead of by pgid fixes both.

Test dependencies
- `socat` (openai_child start-up and boot tests) and `python3`, standard library only (conformance tests). A missing
  one fails the test with an install hint and never skips (README "Running the tests").

## IR-12 (SinkEnd.completion_tokens) - review LOWs

- Citations: `n += 1` on the raw path is S2497 (raw.rs comments say S2498); the chat count's increment is S1980
  (the SinkEnd doc says S2002).
- No test pins that a raw stop string's own tokens are counted, nor the raw Length cap's count.
- The session test (basalt_ir12_usage.rs) drives a hand-written sink: ShaperSink/RawSink's count is tested at unit
  level only, not end to end through the session.
- ShaperSink's error branch returns Some(n) but is unreachable (an engine error becomes the Error terminal first).

## LE4b render (lane A, review LOWs, 2026-12-10)
- Tool-call arguments with non-standard JSON (NaN, Infinity, integers past u64) are kept as text where Python's
  json.loads parses them (serve/frontend.py 700-706); same gap as the encoder's own follow-up.
- The whitespace-only test uses `str::trim`; Python's `str.strip()` also strips \x1c-\x1f: reuse the encoder's
  `py_strip` in render/messages.rs.
- flowtilla-engine relies on serde_json `preserve_order` through feature unification (argument key order decides
  parameter order): enable it explicitly in its Cargo.toml.
- `RenderModel::effort_level` takes `&str`: LC5b's Qwen4 wiring should map a digit level to `EffortInput::Int` so a
  numeric effort is Python's ValueError text (serve/models/qwen4.py 131), not the encoder's refusal.
- render keeps an effort when thinking is off (the API clears it today, serve/frontend.py 741-742); clear it in
  render too for other GenRequest producers.
- Tests: label `checked == 42` as a regression pin; pin the Qwen4 effort text literally; add an object case to the
  Qwen4 arguments table.
- reasoning_content and the request's preserve_reasoning were not carried to the template when this was written
  (ChatMessage/GenRequest had no field; serve/frontend.py 688-693, 155-161). Superseded: TR1 gave `ChatMessage`
  `reasoning_content` and the three translators carry it; `preserve_reasoning` reaches the engine as
  `ReasoningSpec.preserve` (e6f10c5).

## PK1a pack reader (lane A, review LOWs, 2026-12-10)
- A non-string `general.architecture`, a non-object meta or `gguf_kv` read as absent/empty where Python raises
  (serve/engine/modelfile.py 101-111): refuse instead.
- Meta with NaN/Infinity (Python's json.loads takes them; the converters write them with allow_nan) is BadMeta here.
- Integers above u64 in meta become f64 (no serde_json arbitrary_precision); negligible for sampling keys.
- `usize::try_from(size).unwrap_or_default()` in `Pack::read` reads 0 bytes on a 32-bit target instead of refusing.
- `Pack.path`/`Pack.version` are pub where the shape lists them private; `names()` is sorted, not index order.
- Tests: take the synthetic dialect templates' expected answers from Python's is_qwen4_template in the fixture;
  `pack_api_creates_nothing` should also run `with_conversation_dir` with a budget; temp dirs are on tmpfs; a
  set-but-empty FLOWTILLA_QWEN*_PACK fails instead of skipping.

## PK1b live-folder check (lane A, review LOWs, 2026-12-10)
- tests/basalt_pk1b_live_folder.rs is 753 lines: split it under the 400-line cap (fake-tree tests / real-holder tests).
- The scan blocks the async start for the length of a /proc walk (milliseconds); move it to spawn_blocking if it grows.
- A process run under a wrapper whose argv carries the flag as separate words (env, timeout, a launcher) is an
  ancestor, not a descendant, and is refused as a holder: document or skip ancestors.
- An orphaned grandchild of a previous engine (reparented to init) still counts as a holder while it lives.
- `--conversation-cache-disk-mib 0` still refuses on a shared folder although the engine does not use it then. —
  DONE P4.7: `folders::refuse_live_folder` and `folders::check_conversation_folders` share `folders::disk_tier`
  (the rule of `serve/server.py::check_models`), and `state.rs::Bounds::production` uses it for the QUIT rung;
  `a_folder_without_a_disk_tier_is_never_refused` and `a_held_folder_with_a_zero_budget_is_not_refused` pin it.
- /proc/<pid>/cwd of a process in another mount namespace names a path in that namespace.
- The scan and the start race: a holder found by the scan may have exited before the refusal reaches the client (the message names a dead pid), and a holder may start right after a clean scan (TOCTOU; ds-pk1b #3).
- LE1b race (ds-le1b-race2 N1): fake_ext logs a stdin line after its readline returns and the BDONE release just before the write, both under one lock; the event order is that lock order, the receipt order only up to the reader thread taking the lock. The test does not depend on it (it releases only after PFREE 1 is logged).

## LA4-FA2b fork-to-READY window (lane A, 2026-12-11)
- sleep_end.rs unload, the `None` branch (the owner thread gone or never answered): no test covers it for any state; Running, Starting and Forked answer TimedOut by construction only. Needs a test with an owner that does not answer a Stop (a fake owner or a held owner thread).
- served.rs `runs_generation`'s Forked arm is unreachable today (a failed attach runs only after `start` promoted Forked to Running); it is kept defensively, with no test and no plant.
- LA4-FA2b agent review LOWs: the fork-window test hard-codes the golden's values (golden.json is checked by gen.py --check but not read by the Rust test); a start answers Ok for an engine that died after READY and before the promotion (pre-existing, matches Python's READY-clears-ended); the test's KillGuard is armed only after the window signal.
- Flake candidate basalt_la4_silent::the_fatal_line_is_the_death_note (2026-12-11, load 31): fatal_after_ready.sh prints READY and the fatal ERR at once; the backend ends the engine on the ERR, and when that lands before the test helper's spawn_session_with, the attach is refused ("the task attaches to the running process"). Test-only fix: print the ERR after the first stdin line, or skip the attach in that test. Not the fork-window race.
- Flake candidate basalt_la4_quit::a_quit_past_its_rung_reaches_the_term_rung (2026-12-11, load 45): the 12 s ladder timing under load; passes alone.
- ds-la4-fa2b LOW: gen.py takes the before-READY snapshot once the stub's pid file exists, which can precede `ProcessEngine` setting `self.proc` (process.py 356-357); a regeneration on a loaded host could record `proc_set: false`. Poll until `engine.proc` is set instead (`--check` would catch the drift; the committed golden is right).

## PK2 (lane A, LOW)

- `flowtilla_families::qwen4::engines::basalt::shape_model` refuses any tokenizer `pre` other than `qwen4`; Python picks the Qwen4 dialect by protocol or template (basalt @ 0db0a4faa, serve/server.py 495-498), so a qwen4-protocol pack with another `pre` boots in Python and is refused here.
- A pack whose `chat_template.jinja` is not UTF-8 boots as Qwen here (the bytes become `None`); Python's `.decode("utf-8")` raises and refuses that model.
- `tests/pk2_pack_boot/support.rs` `Boot`: the doc promises a guard that ends the child if the test ends first, but `Boot` has no `Drop` (every test calls `wait` straight after `start` today).
- Effort hook: the LE4d render path arrived with the phase1 merge - `basalt_backend` builds the `RenderModel` through `basalt_kit::qwen4_render_of` and attaches it with `ServedBasalt::with_render`, and the Qwen4 effort level rides on it (`basalt_kit::qwen4_effort` in the render model).
- `tests/pk2_pack_boot.rs` live-folder test: it checks the refusal line contains `model lf`; matching `for model lf:` would be stricter.
- main.rs: the boot `tracing::error!` wraps the row failure, so the line reads "the eager start-up load failed (the eager start-up load failed for model lf: ...)".
- PL1b review LOW: the booked placements do not carry `from_shape` - the router's `core::state::Placement` and `Setup::placement` have no field for it, and adding one ripples through every `Placement { .. }` construction in the router's tests. The future per-placement engine-refusal/shape-drop path (Python `shape_stands`, `check_placements`) cannot tell a shape card from a user-named card from the booked state until it lands. — open
- PL1b review LOW: per-placement vision facts - the ENGINE-FACTS vision table is model-wide (`main.rs`'s `checked_books`; a placed model reads its front placement's vision, `s = replicas[0]`), and per-placement facts wait on ENGINE-FACTS P3's real sources. — open
- WC1 LOW: `schedule.rs` `attach_or_push_record` logs a dropped duplicate summary with `tracing::debug!` from the pure core; return an `Effect::Log` (or drop the line) and lower `tools/router-purity.toml`'s `schedule.rs`/`tracing::` count to 0.
- WC1 LOW: `tests/router_purity.rs` is a text scan: file-system calls through `std::path` methods (`Path::exists`, `.metadata()`, `.canonicalize()`, `.read_dir()`) need no banned token and pass, as do effects reached through a re-export or a macro defined elsewhere. A typed check (rustdoc JSON or a `syn` pass) would close them.
- WC1 LOW (review of rounds 2-3): crate prefixes are exact names - `futures_*` crates and a fully qualified `crossbeam_channel::...` call (no `use`) pass; unreachable today because the router's direct dependencies are tokio, tracing, serde_json, sha2 and ours, and a new one shows in Cargo.toml review. Loud false positives (none in today's tree): a pure field named `elapsed`, and a local module path such as `use crate::log::Entry` once its import is plain-scanned; `use std::sync::{self, *}` counts twice.

## P6.1 card sharing, follow-up (2026-12-20, #298 reviews)

- Pre-existing recursion path, not introduced by #298 (Opus and DeepSeek reviews): `choice::cards_of` for a resident
  goes to `placement_of`, whose step 2 re-picks (`chosen` -> `pick` -> `free_key` -> `free_of`) when the resident has
  a recorded pick (`core.choice`) and its active placement is held. `free_of` and `load_of` then call `cards_of` on
  the other residents, so two such residents can recurse until the stack overflows. The state is narrow: a load that
  succeeds ends its pick (`end_choice`), and the invariants do not forbid a resident keeping one. #298's
  `third_on_card` reads residents from their standing cards and never picks, but `cards_of`, `free_of` and `load_of`
  still can. Fix: read a resident's standing cards (active placement, else replica cards) in those readers, or
  thread a visited set through the pick. Test: two residents with stale picks and held active placements on one card.
  — done (residents with an active placement are read on its cards in `cards_of`; tests/cards_of_recursion.rs)

## Python-JSON value type for tool-call arguments (2026-12-21, T2.7 reviews)

- Shared-layer gap, found porting ERNIE 5.5 Flash (T2.7) and present in every family: `ToolCall.arguments` is a
  `serde_json::Value` (`crates/flowtilla-models/src/parse.rs`), and request arguments and tools are parsed into
  `serde_json::Value` before any dialect sees them. Python's `json.loads` gives values that type cannot hold:
  `NaN`/`Infinity`/`-Infinity` (nested too), overflowing floats (`1e400` is `inf`), integers outside i64/u64 (exact
  digits), and `-0` (the int 0; serde reads `-0.0`). Affected:
  - finished tool calls in every ported family (`deepseek41`, `gemma4`, `museglimmer`, `qwen`, `qwen4`, `ernie55`);
  - the chat shaping sinks that print `arguments` (`flowtilla-engine/src/shaping/sink/deltas.rs`);
  - template `str()`/`_json` of request arguments.
- ERNIE's family-private `PyJson` (`ernie55/pyjson.rs`) fixes the streamed text and string arguments only. Its goldens
  test names the remaining cases in `SHARED_ARGUMENTS_DEVIATIONS` and `RENDER_DEVIATIONS`.
- Fix: a Python-JSON value type (non-finite floats, big ints, int-versus-float) for `ToolCall.arguments` and request
  arguments, serialised as Python's `json.dumps` spells them. Then shrink the ERNIE deviation lists and add the same
  cases to the other families' goldens. Not stability work; after checkpoint 12.
  — open

## Profile `caps` keys unread (2026-12-21, T3.2)
- The openai_child profile's `caps` keys `vision`, `tools`, `logprobs`, `grammar` (`crates/flowtilla-config/src/profile.rs`)
  are parsed but nothing reads them since T3.2 deleted the engine `Capabilities` fields they fed (production never read
  those). Config-schema lane: delete the keys (with a deprecation warning for files that set them), or give them a reader.
  — open

## answer_now by /api/monitor id: beyond parity (2026-12-21, P7.6)

- The web Cards page's Answer now names a request by the `id` it reads from `/api/monitor`. Basalt v0.10.0 (0db0a4faa) never does this: its console sends no answer_now, its monitor ids are `uuid4().hex[:12]`, and `LiveRequests._find` (`serve/live.py`) matches only the response id, then the newest client id.
- Flowtilla's live registry also keeps the monitor row id (`LiveRegistry::set_monitor_id`, `routes/live.rs`). A lookup that matches a monitor id and more than one live request by any key answers 409 `ambiguous_request`. Lookups no monitor id matches keep Python's rule exactly.
- Open: if Basalt adds a console answer_now, check which id it sends and align.
- The config's shared `engine` section is handed to every model, `openai_child` models included: with `"engine": {"vram-reserve-mib": ...}` a llama-server child exits at once on `--vram-reserve-mib` (seen 2026-12-31 in the P6.11 live check). Basalt-only words should not reach a profile-driven child, or the loader should refuse the mix. Worked around in the live config by moving the words onto the Basalt models.
