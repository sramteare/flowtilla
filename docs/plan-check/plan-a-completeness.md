# Plan check (a): completeness

Checked: docs/plan.md (216 lines), docs/design.md (624 lines) against serve/ of basalt-slots-live (live, ccf8e80fb),
basalt-card-choice (9cf54085b), basalt-ram-room (612bd0dd3), and ~/dev/engines/bin/{llm-serve,llm-stats}.
Paths below: CC = basalt-card-choice/serve, RR = basalt-ram-room/serve, LIVE = basalt-slots-live/serve.
Read only; inventory.md not used.

## HIGH

H1. Reference set misses live-only router behaviour (core, phase 1/2). Neither pinned commit is an ancestor of the
live tree (`git merge-base --is-ancestor` fails for both 9cf54085b and 612bd0dd3). LIVE carries card choice as a squashed
"trial diff as live" (a1565c8db) plus 13 tests that exist in neither pinned tree:
- multi-resident `/slots`: LIVE tests/test_router.py:1382-1442 (CoResident: every resident's rows tagged with resident
  and cards, `?model=` filter, unknown model 404, unknown cards null, split vs single gpu-mode tag), :1471 (CoResidentOff),
  :1575-1611 (new class CoResidentPoolSlots: every pool replica listed with its own cards; a pool stays in /slots while
  its primary was idle-unloaded), :1835 (Placements: active placement's gpu-mode), :2597 (a resident hold is left out
  of the rows), :2538 (overlapping reserves each keep their cards);
- LIVE tests/test_startup.py: `/slots` answers 503 + Retry-After while no model is registered.
In CC, `/slots` shows only the front model (CC handler.py:597-601). Plan §1 goal 2 says "the Python router as it is
now" but pins only CC and RR; §12 Q1 asks about merging those two only. Fix: add LIVE as the third reference, list
these tests in task 9 (or a /slots task), widen Q1 to a three-way merge.

H2. ~50 test_router.py tests map to no task (core, phase 1). Task acceptances name CardChoice, OutsideCards, sticky,
CardReserve, CardHold*, ReserveNonCoResident, "scheduling, swap, co-resident, pool". Unnamed classes in CC
tests/test_router.py: Placements :1595 (26 tests: placement survives other loads, failed load ends its placement and
its encoder, dead engine lets the next load pick again, `/v1/load` places and does not move a resident, a placement that
cannot be ended stays counted, the sampler watches the right cards), FailedLoad :688 (4: waiters get the error in their
own form, batch fails once and the queue goes on, a start that cannot end the old engine keeps it current), Turns :498
(10), Routing :300 (9), Preload :762 (2), LonePlaced :3045 (2), Cards :1020 (4: model's card set incl. vision card,
pool union), Residents :1055, ThirdModel :804, OneModel :815 (a lone service never queues), Names :968, CoResidentOption
:1000, CoResidentRoutes :1417 (HTTP: unload one resident, sleep_control busy with two residents, stop closes every
resident), Page :784, Startup :827 (8, server start-up). Task 2's "placement tests of test_config.py" is a different
class (CC tests/test_config.py:286). Fix: assign each class to a task (Placements/LonePlaced/Cards -> 6 or 9;
FailedLoad/Turns/Routing/OneModel/Preload -> 9 or 11; Startup/Names -> a registry task; CoResidentRoutes/Page -> phase 2).

H3. Phase numbering in design.md contradicts plan.md (both docs). design.md §7 (lines 582-610): phase 1 = engine +
OpenAI chat with the actor on one model, phase 2 = router. plan.md §5: phase 1 = router port, phase 2 = backends + chat.
design.md §5a route tags ([1] health/status/props/tokenize/chat, [2] /slots, /v1/cards, /load, /sleep) and §6 ("Engine-
wire parity (phase 1)", "Router parity (phase 2)") use the design numbering, and design §7 line 605 assigns
registry/gpu-plan/before_load/min-free-vram/restart tries/boot_error/VRAM reserve to "[1-2]" / "[2]". A brief written from
design.md targets the wrong phase. Fix: renumber design.md §5a/§6/§7 to the plan's phases, or delete design §7.

H4. Phase 2's Basalt smoke run cannot pass with the plan's phase-2 scope (Basalt-specific). Plan §5 phase 2 "done when"
requires a real-GPU smoke run per adapter, but tokenizer, chat template and dialect (reasoning split, tool-call parse)
are phase 4 ("model-family encodings") and the prototype's basalt-models are "phase 2/4 material". Basalt takes token
ids (design §5.2 GENT/PROMPT), so no request runs without the Qwen4 tokenizer+template+dialect (CC models/qwen4.py,
qwen4_encoding.py; tests test_qwen4_dialect.py, test_qwen4_encoder.py, test_spm_tokenizer.py, test_tokenize.py).
design.md §7 had this in its phase 1. Fix: put one family (Qwen4-35B-A3B, text only) + BPE/SPM tokenizer + jinja
template parity corpus in phase 2.

## MEDIUM

M1. Start-up registry has no task (core, phase 1 router or 2). CC server.py:658-662 Registry built before the HTTP
server; models registered on a background thread (:843 register_guarded) after the port listens; per-model refusal
(:812-815), give_up/abort (:817-820); requests for an unregistered model wait, bounded, then 503 + Retry-After
(Router.await_model router.py:567); single-model server exits rc 1 when the start-up load fails (server.py:843-850
boot_error loop). Tests: CC tests/test_startup.py Up/Loading/Waiting/RegistryRules (:35-181), test_router.py Startup.

M2. Service-level load path behaviours named only in design §7, not in any plan task (core unless noted):
- `min-free-vram-mib` wait, 15 s at 0.5 s steps, then GpuBusy naming holders (CC service.py:485-495);
- restart tries: start-up load tries once, later loads SWAP_START_TRIES (server.py:516), engine retries every 15 s
  (engine/process.py:713-738) - Basalt adapter + core policy;
- `boot_error` replay to queued requests (service.py:445, 455-457);
- VRAM reserve re-applied after every restart (service.py:521-526) and POST /v1/vram queued until a gap
  (service.py:529-660; tests/test_vram_queue.py, 9 tests) - Basalt-specific capability;
- reap of a dead engine's children before the VRAM check (service.py:479-484);
- `external_sleep` refuses with GpuBusy until /wake (service.py:443).
Tests: test_server.py SharingTheGpu :2879 (10), RestartWindow :3716 (4), test_restart_waiters.py (11),
test_fatal_recovery.py (8). Fix: task 11 (actor) or a new task for the load path; vram/restart-tries to the adapter.

M3. `before_load` has no config surface (LOW-impact but design §7 lists it as a behaviour to port). CC service.py:248
sets it to None and nothing in config.py/server.py assigns it; only tests (test_server.py
SharingTheGpu.test_before_load_runs_first) set it. Decide: drop, or add a config key - not "carry over".

M4. Idle sleep tests not in task 10 (core + Basalt sleep capability). CC tests/test_sleep.py IdleSleep (9 tests): stays
awake when the GPU state would not fit in RAM (service.py:906 _sleep_fits), a wake into a card someone else filled
names the holder and stays asleep, per card (service.py:814 _wake_vram_check), unload does not wake it, no sleep while
stopping. Design §4.1 has no "wake refused for VRAM" transition (Asleep -> Waking only). Fix: add test_sleep.py to task
10 and a `Waking -> Asleep (card filled)` edge to design §4.1.

M5. Periodic RAM-floor guard missing from design and plan (core, task 8/10). CC/RR router.py:1617-1632 guard_once every
GUARD_BEAT_S = 2 s (router.py:35): prune parked engines that ended by themselves, end the LRU parked model when available
RAM < floor. design §4.6 only describes the check before a load. Tests: RR test_parking.py
test_low_ram_ends_the_least_recently_used_parked_model, test_a_parked_engine_that_ended_by_itself_leaves_the_books.

M6. Config file format maps to no task (core, phase 1 task 2). Task 2 covers placements/shapes only. CC config.py:20-31
(CONFIG_VERSION, CONFIG_PATHS relative to the file, ENTRY_OPTIONS, MODEL_OPTIONS, "server" vs "engine" sections,
config.py:309), duplicate alias (server.py:600-603), RR `ram-reserve-mib` (RR server.py:507-525, tests/test_config.py
test_the_ram_reserve, test_router.py test_the_floor_reaches_the_router_with_the_cache_off), `--outside-mib` (CC only,
config.py:824). Uncovered test_config classes: ConfigFile :93, Precedence :518, EveryOption :792, SlotContext :710,
SamplingOptions :626, ThinkingBudget :697, ApiKey :869, Startup :897. Router-relevant: ConfigFile, Precedence,
EveryOption. Also MODEL_OPTIONS is Basalt-shaped (kv-pool, fit-max-tokens, answer-room); the schema for another
backend's launch args/env is unspecified.

M7. Engine flag probing at start-up and per-placement engine plans (Basalt-specific, phase 2). CC config.py:34-46
`--list-flags`, server.py:705 per-(model, flag group) refusal probes run in parallel, server.py:246-258 `--gpu-plan`
per placement, server.py:149-165 pool plans (distinct physical GPUs check), server.py:316 check_placements dropping
placements the engine refuses. tests/test_shape_drop.py (4) tests check_placements with a refusing engine - it is not
"config-level" as plan task 2 says (WRONG, see W1). Generic analogue needed: a Backend `validate(placement)` step at
start that drops refused placements.

M8. Card identity: NVML index vs CUDA visible index (core, flowtilla-hw, phase 1). CC server.py:160-181 keys replicas by
`smi` index or `token`, gives each pool replica its own CUDA view; vram.py works on NVML indices. Plan §2 `Card` says
"index" only; every backend launch sets CUDA_VISIBLE_DEVICES, so the hw trait must map NVML index <-> CUDA ordinal
(CUDA_DEVICE_ORDER=PCI_BUS_ID) and identify cards by UUID.

M9. Session key and prefix derivation for pool affinity is HTTP-side and unplanned (core, phase 2). CC handler.py:172-184
header precedence list + `--session-headers` + body `session_id`; prefix = per-message JSON chunks up to
POOL_PREFIX_CHARS (handler.py:340-352; router.py:59-61). Tests in CC tests/test_parallel.py
(the_session_headers_a_load_balancer_sends_all_count, opencode_and_custom_session_headers_take_precedence,
a_per_request_id_is_not_a_session, x_session_conversations_1_pins...). Task 9 ports affinity but not its inputs.

M10. Plan phase mapping leaves routes unassigned (core, phase 2). Plan §5 phase 2 names `/v1/cards`, `/slots`,
`/v1/load`, health/status; the closing map adds "models". Not named anywhere in plan.md: `/sleep`, `/wake`
(handler.py:661-664), `/v1/unload`, `/load`, `/unload`, `/models/load|unload` (:635-681; llama protocol compat,
test_lifecycle.py test_llama_protocol_load_and_unload_match_the_v1_routes), `/props`, `/v1/status`, `/v1/models/{id}`,
`/tokenize`, `/detokenize`, `/apply-template`, `/v1/completions`, POST `/v1/responses/{id}` (:669), the
NOT_IMPLEMENTED_FAMILIES 501 list (:54-69).

M11. Security has no phase in plan.md (core, phase 2). CC security.py: API key / key file (:26-48), Host-header DNS
rebinding check with `--allowed-host` (handler.py:204-215, security.py:109-159), Origin checks and `--cors-origin`
(:159-176, :224), remote_reason/forwarding headers (:13-19, :201), `--max-payload-mib` and chunked bodies
(handler.py:220-283), control routes need JSON (handler.py:631). design §5a covers key/origin/CORS but not
allowed-host, session headers or chunked bodies. Tests: test_security.py, test_chunked_body.py, test_body_timeout.py,
test_lifecycle.py test_busy_auth_and_foreign_origin_cannot_unload.

M12. Shutdown sequence (core, phase 1 actor / phase 2 server). CC server.py:851-868: SIGTERM ignored after the first,
router.stop then httpd.shutdown then each engine close and vision close, second Ctrl+C kills; router.stop ends the
loaded model before parked ones (RR test_parking.py test_stopping_ends_the_loaded_model_before_the_parked_ones).
design §4.5 has "shutdown | fixed" only.

M13. llm-stats compatibility at cutover (ui-ops, phase 4/5). llm-stats detects the engine from `/health` and
`/v1/status` (`service` field, llm-stats:104-116) and reads Basalt's JSON `/metrics`, `/slots`, `/props`, `/models`
(llm-stats:128-188, 408, 510, 706, 782, 856, 926). design §6 compares `/metrics` "by shape only". Plan §10 cutover has no
check that llm-stats/llm-serve --status still work. Add a phase-5 gate.

M14. Non-Basalt backend needs the plan does not state (engine-agnostic goal; core in flowtilla-engine):
- launch args computed from run-time free VRAM: llm-serve sizes `-fitt $VRAM_RESERVE_MIB` and the MoE cache from
  `nvidia-smi memory.free` at launch (llm-serve:1250-1290); the Backend trait needs a launch-time hw snapshot;
- served name: llama-server `--alias` (llm-serve:1260, 1296) - Flowtilla model name <-> backend model name mapping;
- private port allocation and its race (no port-0 handoff to llama-server), never 8000/8013, port reuse after death;
- readiness: `/health` 503 while loading, plus process-death and log-tail death note before READY (llm-serve logs to a
  file, setsid process group, llm-serve:2069-2088); `--metrics` must be passed for `/metrics` (llm-serve:2029);
- per-backend error translation into Flowtilla errors (context overflow, 503 loading, connection reset mid-stream)
  - plan §3 errors.rs only maps Flowtilla errors to HTTP;
- streaming: SSE pass-through vs re-framing, keep-alive while queued, usage/`timings`/`cached_tokens` differences,
  cancel = close the upstream connection; Anthropic/Responses on an OpenAI-only backend;
- RAM model for mmap backends: DeepSeek GGUF larger than VRAM+RAM is paged from disk (llm-serve:1272-1274), so
  RSS and "pack minus VRAM" mislead the RAM guard; design §4.6 is Basalt-shaped;
- metrics per kind: llama.cpp Prometheus `llamacpp:*`, Maya JSON `/metrics` with live/engine/totals blocks
  (llm-stats:19-75); `/slots` shapes differ;
- multi-card modes per backend (llama-server split/tensor-split, vLLM tensor-parallel) mapped from `gpu-mode`;
- vLLM/SGLang do have sleep/offload modes (plan §4 says "same shape as llama-server"; capability flag needed).

## LOW

L1. answer_now / live registry (Basalt-specific, phase 4): CC live.py, handler.py:745, test_answer_now.py (11, incl.
LiveRegistry :298); plan.md never names it (design §5a tags it [4]).
L2. Totals/pricing (ui-ops, phase 4): `--totals-file`, `--totals-reset`, `--cost-*` (config.py:879-891), per-model
totals file clash check (server.py:752-760), `/api/pricing`, `/api/totals-reset`; tests test_totals_paths.py,
test_billing_stamp.py. Plan phase 4 lists telemetry/Prometheus/monitor only.
L3. `/v1/trace` and `--trace-ring` (Basalt-specific, phase 4), handler.py:789; test_trace.py.
L4. `--lazy` drops a sidecar encoder (server.py:367-372), `--open` (open_when_ready server.py:104), `--mock-engine`
(needed by the conformance harness), `--image-url-host/--image-dir/--image-remote-only` checks (server.py:605-611):
no phase in plan.md.
L5. Telemetry sampler watches the union of every model's cards (router.py:1218-1226; test_router.py Placements
test_the_sampler_watches_the_cards_a_plain_model_always_used) - a phase-1 router test that needs a telemetry hook.
L6. Vision sidecar inside router tests: several Placements tests end/restart "the placement's encoder" (test_router.py
Placements) and Cards counts the vision card; FakeBackend (task 4) must model a sidecar in phase 1 though vision is
phase 4.
L7. Console line formats (`[server]` tags) are parsed by tests (test_console_lines.py, test_start_lines.py) and by the
user's tools; plan §12 Q3 is open but parity tests asserting log text (e.g. RR test_parking "RAM need not measured
yet") need the decision before task 8.

## WRONG (plan/design statements contradicted by the source)

W1 (MEDIUM). plan.md:127 task 2: "shape cases of test_shape_drop.py that are config-level". CC tests/test_shape_drop.py
:52-60 drives server.check_placements with a fake engine that refuses cards; no case is config-only.
W2 (MEDIUM). design.md §4.6: an unmeasured model "does enter the room-making (parked models are ended to make room for
it)". RR router.py:1081-1083, 1114-1115: an unmeasured replica "adds nothing"; with no known need `_make_room` returns;
test RR tests/test_parking.py:427 test_a_load_with_no_measured_need_ends_nothing_parked.
W3 (MEDIUM). design.md §4.6: "parked models are ended LRU first ... if it still does not fit, the load is refused".
RR router.py:1124-1126: when ending every parked model could not fit, it refuses having ended nothing; test
test_a_load_that_cannot_fit_is_refused_before_any_parked_model_is_ended.
W4 (MEDIUM). design.md §4.6: no snapshot -> wait for a fresh one, then refuse. RR router.py:1122: `avail is None` ->
the load proceeds (fails open). If the Rust change is deliberate, list it in design §8.
W5 (MEDIUM). design.md §5a: route phase tags ([1]/[2]/[4]) follow design §7, not plan §5 (see H3).
W6 (LOW). plan.md:10-11/104: "every Python router test" vs task acceptances that cite only CC/RR tests (see H1, H2);
test_router_fuzz.py and test_shape_drop.py exist only in CC, not LIVE or RR.
W7 (LOW). design.md §7 line 605 lists `before_load` as a behaviour to carry; it is unreachable from config (M3).

## Uncovered router-related test classes (no task names them)

test_router.py (CC): Placements, FailedLoad, Turns, Routing, Preload, LonePlaced, Cards, Residents, ThirdModel, OneModel,
Names, CoResidentOption, CoResidentRoutes, Page, Startup; LIVE-only: CoResidentPoolSlots + the /slots tests of H1.
test_sleep.py IdleSleep; test_startup.py Up, Loading, Waiting, RegistryRules, BackgroundChecks, Lazily, Probes, ListFlags;
test_vram_queue.py VramQueue; test_restart_waiters.py RestartWaiters; test_fatal_recovery.py FatalRecovery;
test_server.py SharingTheGpu, RestartWindow, StatusHandover; test_parallel.py SessionAffinity (engine slots) and the
session-header tests, RestartRaces, ConcurrencyLifecycleResources; test_lifecycle.py Lifecycle; test_queue_keepalive.py;
test_concurrency.py SlotRows/Admission (/slots rows, max-running); test_config.py ConfigFile/Precedence/EveryOption;
RR test_parking.py OneModel, OneModelSaved, MakeRoomPool (only "test_parking.py RAM cases" is named - acceptable if
the parity table lists them).

## Summary
Biggest gaps: the live tree's /slots and hold tests are outside the pinned references, ~50 test_router.py tests and the
registry/load-path/idle-sleep tests map to no task, and design.md's phase numbers contradict plan.md's.
Phase 2 cannot meet its own Basalt smoke-run criterion without a tokenizer/template/dialect, which the plan puts in phase 4.
Non-Basalt backends need launch-time VRAM sizing, name/port/readiness/error/metrics translation and a mmap-aware RAM model.
