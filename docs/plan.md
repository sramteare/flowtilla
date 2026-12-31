# Flowtilla: plan

Status 2026-12-10: phase 1 is merged into `main` (#2); phase-2, phase-3 MVP API and MVP-cutover work lands as one PR
per item into `phase1` (§6 "Status (2026-12-10)"). The user asked (2026-12-10) to run as much of it in parallel as
possible: every task starts as soon as its own depends are merged. One ready queue runs across the phases, and each task waits only for its
own `depends` (§6 "Ready queue"). The plan was checked by four reviewers before any code (§13) and reviewed again
after phase 1 (§14).

Flowtilla is an engine-agnostic, multi-GPU inference router and API server. It places models of any engine on GPUs,
schedules requests across them, lets other GPU work hold cards, guards host RAM before every load, and serves the
OpenAI, Anthropic and Responses APIs. Basalt is one backend among several. Basalt's Python `serve/` is the reference
for the router's behaviour, for the API behaviour and for the Basalt adapter; it is credited in NOTICE, and it is not
the identity of the project.

The first work is a port of the router, behaviour for behaviour, with its tests: the Python router's tests must pass
as Rust tests before anything else is built on it. **The Python tests are the specification**: where
`docs/design.md` describes a state machine differently from what a Python test expects, the test wins and the design
is corrected (§13 lists the corrections already found).

## 1. Goals and non-goals

Goals
1. Serve several models on several GPUs, each on the engine that suits it (Basalt, llama.cpp `llama-server`, vLLM,
   SGLang, Maya), behind one OpenAI/Anthropic/Responses endpoint.
2. Router behaviour equal to the Python router (§1a): co-resident models, placements and shapes, card choice, card
   holds (`/v1/cards`), outside processes, the RAM guard, parking, idle sleep/unload, pools, `/slots`, the start-up
   registry and the load path (restart tries, min-free-VRAM wait, boot errors).
3. No bug classes of the Python router: one owner task for all router state, states as enums with exhaustive
   transitions, an invariant checker in debug and test builds, every wait bounded (design.md §1, §3).
4. Generic: no card numbers, card counts or machine sizes in defaults; everything derived at run time.
5. Measured parity: every Python router test ported and passing (parity table); HTTP conformance scenarios compared
   response for response against the Python server.
6. Replace the live Python router on :8000 only after a shadow phase and the user's decision.

Non-goals
- Flowtilla contains no inference kernels; it launches and drives engines.
- Engine-side changes are allowed when a measurement shows the gain. Examples: streaming handoff without
  re-encoding, shared-memory or zero-copy prompt and result transfer, a versioned wire handshake,
  conversation-cache export/import for moving a model, engine-reported fit and slot state.
- Each engine change lands in the engine's own repository; for Basalt, as small upstream PRs through the fork (the
  PR-ladder rule).
- Flowtilla uses an engine change only behind a capability flag, with the plain path kept as the fallback, so stock
  engines and other engines keep working.
- Hot paths on Flowtilla's side (handoff buffers, wire codecs) may be low-level modules under the existing rule
  (§7): a safe API, a fallback, tests and fuzzing, and a benchmark recording the gain.
- Mirroring the Python's file structure (handler.py mixes HTTP and routing; Flowtilla separates them).
- Multi-host clusters. Windows (Linux first; nothing Linux-only leaks out of the hw and engine-process modules).
- New API features beyond what the Python serves, until parity is reached.
- `before_load` (a Service hook no flag or config key sets; tests only) is not carried.

## 1a. Reference trees

Pin (since the plan review of 2026-12-07, §14 B2): **`basalt-live-main` at 0db0a4faa**, the tree live on :8000. It is
upstream main plus our router work: card choice and shapes (7d6646663) and the RAM room and guard (5e7a2f200,
953669712) on top of ccf8e80fb; `server.py`:686-687 wires `outside_mib` and `ram-needs.json`. Its router tests:
test_router.py 230, test_parking.py 46, test_router_fuzz.py 2, test_shape_drop.py 4. So one live Python tree now has
card choice, holds, the RAM guard and `/slots` together, and the decision shadow (§10) can cover holds, parking and
the RAM guard. The parity table is re-synced to this pin (§11); decision 12.1 below keeps its text with a dated note that it is superseded.

History: phase 1 was ported from the union of the three trees below, before the live tree had them all.

| Tree | Commit | Contributes | Router tests |
| --- | --- | --- | --- |
| `basalt-card-choice` | 9cf54085b | step 5 final: shapes, card choice, holds as states, outside processes, fuzz | test_router.py 217, test_router_fuzz.py 2, test_shape_drop.py 4 |
| `basalt-ram-room` | 612bd0dd3 | step 2 + RAM guard: room making, refuse-first, `ram-needs.json`, floor guard | test_router.py 111 (+1 RAM), test_parking.py 46 (+21 RAM) |
| `basalt-slots-live` (live on :8000 until basalt-live-main) | ccf8e80fb | the trial card choice as live, plus live-only tests: multi-resident `/slots` (tags, `?model=`, 404), CoResidentPoolSlots, overlapping reserves, a resident hold left out of rows, `/slots` 503 at start-up | test_router.py 184 (13 not in the others) |

All three branch from 51d68801f; the ported test set is the union, de-duplicated by behaviour, each row of the parity
table naming its tree. Where two trees disagree, the newest commit wins and the row says so. There was to be no
merged Python reference (the user, 2026-12-07, §12.1): for phase 1 the Rust port was the first place the live tree,
the final card choice and the RAM guard met, and the union of the three trees' tests was the oracle. The live tree
has since taken that work in, which is why it is the pin above.

## 2. Abstractions

| Abstraction | What it is | Owner crate |
| --- | --- | --- |
| `Backend` (trait) | one replica's engine. As built (`backend.rs`): `start` (a `LaunchSpec` of model, path, cards and flags, plus the router's `Generation`; reports the pid tree through a spawn callback, then waits for readiness; `Ready` carries the slot count, context size and INFO map), `unload`, `park` and `sleep` with a RAM check (`ParkCheck`; a park reports held RAM and the per-card VRAM it gave back), `wake` (given free MiB per card; `WakeBlocked` leaves it parked), `wake_from_sleep`, `evict`, `exited` (pid, generation, death note), `generate` (default `Unsupported`; streams with cancel on drop), `capabilities`, `death_note`, `weights_bytes`, `launch_fingerprint`; with P0a (§6) also `vram`, running `health`, `slots`, `metrics`, `tokenize`, `detokenize` and the soft stops `answer_now` and `wrap_up`, each defaulting to `Unsupported`. There is no engine-side kill request: an engine that ends reports it through `exited`, whose `Exit` carries the death note (the Python has no such class either) | flowtilla-engine |
| `Capabilities` | per backend. As built: can unload, can park, can sleep, vision, memory model (anonymous RSS vs mmap'd weights), multi-card modes. P0a added VRAM resize, tools, logprobs, grammar/structured output, prompt cache and token prompts, and made the struct `#[non_exhaustive]`; capabilities an engine reports at start (Basalt's `--list-flags` and INFO) come in `Ready` | flowtilla-engine |
| `ModelSpec` | a configured model: name, backend kind, engine profile, files, launch options, placements. As built (P0b, `schema.rs`): `ModelSpec` wraps the parsed `ModelEntry` with its backend kind, its profile (none for Basalt), its name, launch options and card index space | flowtilla-config |
| `Placement` | cards (or a shape `any`/`all`), mode and shares, in preference groups | flowtilla-config (parsed), flowtilla-router (chosen) |
| `Card` | a GPU at run time: NVML index, the CUDA index it maps to, free VRAM, processes | flowtilla-hw |
| `Replica` | one running engine instance on its cards, with a generation and a state | flowtilla-router |
| `Hold` | cards kept for outside work (`/v1/cards`), with its own states | flowtilla-router |
| `Turn` | one request's right to run on a replica | flowtilla-router |
| `Core` | the router's whole state and its pure `handle(event, now) -> effects` | flowtilla-router |
| Router actor | the one tokio task owning `Core`, running effects, feeding results back | flowtilla-router |
| Outcome | the router's typed answer to a request (granted, refused with reason, busy, pending...) | flowtilla-router |
| API layer | request/response types per API, translation to a backend request, outcome -> HTTP status/body | flowtilla-api |

The hardware snapshot the core reads carries, per card: NVML and CUDA index, total and free VRAM, GPU processes; for
the host: available RAM; per own pid: anonymous memory (RssAnon + RssShmem); and the liveness (with start time) of
every pid a hold names. Readings are reused for 2 s (`FREE_CACHE_S`, pinned by a test); an op finishing does not force
a re-read inside that window.

Memory has one home: flowtilla-hw reads per-pid memory (RssAnon + RssShmem, as Basalt measures it, process.py:693-702)
and card usage; the backend only says which pids are its own and which memory model it has (an mmap'd GGUF is paged
from disk, so its RSS and "file minus VRAM" mislead the RAM guard; such a backend reports its need differently).

Only the router actor kills processes. An engine session that sees a fatal line, a silence timeout or a drain timeout
sends `KillRequested {replica, generation, why}` to the actor; for HTTP backends, `RequestEnded` is the end of the
upstream stream (or its error), and an HTTP error that arrives before the process exit waits a bounded moment for the
death note. As built, the router core has `Event::KillRequested { pid }`, handled by the load path; no engine-side
kill request was added with P0a: an engine that ends reports it through `Backend::exited`, and the `Exit` carries the
death note.

Dispatch as built: `Backend` methods return `impl Future`, so the trait is not object-safe. The router's actor holds
each replica's backend as `Arc<dyn ReplicaBackend>`, an object-safe wrapper with boxed futures and a blanket
implementation for every `Backend` (`router/src/actor/backend.rs`).

## 3. Separation of concerns

One concern per crate. Dependencies only point down this list; anything else is a build error, checked by
`tests/deps.rs` (reads `cargo metadata`) and `cargo deny` bans.

| Crate | Concern | May depend on |
| --- | --- | --- |
| flowtilla-config | CLI and config file parsing, validation, the one config schema | (none of ours) |
| flowtilla-hw | reading the machine: cards, NVML-to-CUDA index map, free VRAM, GPU processes, available RAM, per-pid memory, pid liveness (with start time, against pid reuse); trait + NVML/procfs impl + fake | (none of ours) |
| flowtilla-engine | the `Backend` trait, capabilities, outcome types, `FakeBackend` and its test API (built); process launch/health/readiness and two adapters (`basalt`, and the config-driven `openai_child` for every OpenAI-compatible engine), phase 2; model-family encodings live in the adapter that needs them, or in flowtilla-models if several share them | config, models (both used: the Basalt adapter's sampling takes `flowtilla_models::pyfmt`) |
| flowtilla-models (only if shared) | chat templates, tokenizers, dialect output parsers shared by several adapters. As built: `pyfmt` (Python float formatting) and `bpe` (the Qwen4-35B-A3B BPE tokenizer, LA5 part 1) | (none of ours) |
| flowtilla-families | each model family's code (dialect, renderer, kit), one directory per family; see modular-plan.md | config, engine, models |
| flowtilla-router | the single-owner state: placements, card choice, holds, RAM guard, scheduling, parking, start-up registry; no HTTP, no engine specifics; talks to engines only through the `Backend` trait. Other crates reach it only through its narrow public API, `flowtilla_router::api`; every other module is `pub` only under the `internals` feature, for the router's own tests (closing task C1, §7.13) | config, hw (trait), engine (trait) |
| flowtilla-api | API types and translation, outcome -> HTTP status/body; no router state. The OpenAI translation is `openai.rs` and the outcome mapping `errors.rs`; `server/routes/chat.rs` calls them (closing task C3) | engine (request/response types), router (outcome types) |
| flowtilla-server | wiring, HTTP (axum), the `flowtilla` binary, security, telemetry, web UI, shutdown | all of the above |
| flowtilla-conformance | tests only: the parity harness against the Python reference. Not created yet; the material is in `prototype/basalt-conformance` (phase 2 task LC4) | (none of ours; talks HTTP) |
| flowtilla-workspace-checks | tests only: the workspace self-checks (`tests/deps.rs` crate edges against `tools/deps-allowed.toml`, the router module layers, module cycles, crate-name rules for external crates, stale machete ignores; `docs/checks.md`) | (none of ours) |

Single sources: each rule has exactly one implementation, and every task names the ones it touches.

| Rule | Single source |
| --- | --- |
| config schema, defaults, precedence | flowtilla-config `schema.rs` |
| placement shapes expansion | flowtilla-config `placements.rs` |
| card usability (holds, outside processes, Stuck: decides refusal and whether a choice survives) | flowtilla-router `choice.rs` `usable()` |
| card choice ranking (groups, free, 8 GiB steps, round-robin, least load) and the sticky/committed choice | flowtilla-router `choice.rs` |
| state transition tables (replica, turn, hold) | flowtilla-router `core/transitions.rs` |
| RAM check (need, estimate, ledger, floor, refuse-first, room making, floor guard) | flowtilla-router `ram.rs`; the RAM floor rule is config `cli.rs` `ram_floor_of`, which the router calls (one copy, constants once; closing task A6, done) |
| may this replica be ended, parked, slept or unloaded (every running turn on it counts, preload turns included) | `core::transitions::may_end` (one replica) and `may_end_model` (closing task A4, done; design.md §8) |
| ending a replica (every kill and unload) | flowtilla-router `schedule::fail::fail_end` (closing task A5) |
| invariants | flowtilla-router `core/invariants.rs` |
| bounds (every timeout value) | flowtilla-router `bounds.rs`, flowtilla-engine `bounds.rs` |
| backend capabilities | flowtilla-engine `capabilities.rs` |
| outcome/error -> HTTP status and body, the error body and Retry-After | flowtilla-api `errors.rs` (closing task C3 removed the copies in server `routes/body.rs` and `routes/chat.rs`) |
| OpenAI request/response translation and SSE chunks | flowtilla-api `openai.rs` (closing task C3 moved it from server `routes/chat.rs`) |
| session key and prompt prefix (pool affinity inputs) | flowtilla-api `affinity.rs` |
| Python float formatting (Basalt protocol, templates) | flowtilla-models `pyfmt.rs` |

Port behaviour, not structure.

## 4. Backends

Few adapters, no bloat (the user: "reduce bloat as much as possible"). Inference engines share one pattern: spawn on
given cards, wait for a health endpoint, serve OpenAI HTTP, expose slots and metrics, stop to unload. So there are two
adapters, and a new engine plugs in by configuration:

| Adapter | Engines | How Flowtilla drives it |
| --- | --- | --- |
| Basalt (code) | Basalt | launches `bin/basalt --serve` and speaks its stdin/stdout protocol (design.md §5); engine flag probes (`--list-flags`, per-placement `--gpu-plan`, pool plans, refused placements). Not a proxy to `basalt serve`: that would put the Python front end back in the path and hide per-slot control, checkpoint sleep/park with a wake check, VRAM resize, death notes and per-process RAM |
| Generic OpenAI-HTTP child (config-driven) | llama.cpp `llama-server`, vLLM, SGLang, Maya, any OpenAI-compatible server | an engine profile in config: the launch command template (cards, port, model name/alias, extra flags, launch values computed from the snapshot such as free VRAM), the health URL and the status it answers while loading, the slots and metrics URLs and their formats, the stop method, and capability flags (sleep/offload, logprobs, grammar, vision, multi-card modes). Requests are forwarded over its OpenAI HTTP API, SSE re-framed so usage, timings and finish reasons match Flowtilla's; cancel closes the upstream connection; the death note is its log tail |

A code adapter is written only when an engine needs behaviour a profile cannot describe (as Basalt's slots, holds and
checkpoint sleep do). The API layer translates each request to what the backend can do; a request needing a
capability the backend lacks gets a clear 400. Each adapter maps its errors to Flowtilla's outcome types and its
multi-card words (split, peer, tensor, pool) to its own options or a refusal.

## 5. Phases

| Phase | Scope | Done when |
| --- | --- | --- |
| 0. Plan | this plan, design.md, inventory.md, the plan check | the user has seen the checked plan |
| 1. Router port | config (whole file format), hw (trait + fake), engine (`Backend` trait, capabilities, `FakeBackend` with every fake-engine behaviour the Python tests use), router (core, choice, holds, RAM guard, scheduling, parking, sleep, start-up registry, load path, actor), and the HTTP surface the router tests drive: outcome -> status mapping, router routes (`/v1/chat/completions` on the fake, `/v1/models`, `/health`, `/v1/cards`, `/slots`, `/v1/load`, `/v1/unload`, `/load`, `/unload`, `/models/load|unload`, `/sleep`, `/wake`), the session-key/prefix extraction, shutdown | every Python router test (§1a union) is ported, adapted or replaced with a passing Rust twin in `docs/parity/router.csv` (dropped only with a reviewed reason), one planted bug per behaviour shown to fail them; fuzz clean over 10k seeds and failing on planted bugs; clippy pedantic + rustfmt clean |
| 2. Basalt + the generic adapter + OpenAI | first the interface freeze (P0a engine interface, P0b config profile schema) and the process supervisor (P1); then the Basalt adapter (wire codec and session core; Qwen4-35B-A3B text: its BPE tokenizer, its encoding with parity against `qwen4_encoding.py` including the plain/cut spans (it has no Jinja template), and its dialect; engine flag probes; the conversation-cache wiring), the generic OpenAI-HTTP-child adapter with profiles for the engines the router serves, OpenAI chat/completions including tool calls and grammar (opencode uses tool calls through the OpenAI-compatible API, and `--grammar` is on by default), the per-request defaults the live config uses (reasoning effort, answer room, the thinking-loop guard), JSON `/metrics` and `/metrics?model=`, `/props`, `/v1/status`, `/tokenize`, `/detokenize`, `/apply-template`, the 501 family list, security (keys, key file, Host check, Origin/CORS, payload cap, chunked bodies). Task table: §6 "Phase-2 task table" | conformance scenarios match the Python goldens (mock mode); Basalt adapter passes against `fake_batch.py`; the generic adapter against a scripted HTTP fake; one real-GPU smoke run per adapter via GPU-QUEUE |
| 3. APIs | Anthropic messages and count_tokens, Responses (and `POST /v1/responses/{id}` 404), structured output, logprobs, logit_bias, documents, KoboldCpp and llama.cpp-compatible routes, per-backend translation. The items the MVP cutover needs come first; the rest follows the cutover | scenarios match; a capability-matrix test per backend |
| MVP cutover (milestone) | the cutover target (§10): phases 1-2; tools and grammar; Anthropic messages and count_tokens; the Responses API (Codex traffic is live); vision for the 3 vision models of the live config; the Qwen3.8 and DeepSeek chat formats; the conversation cache; security; the tool gate (§10.2); telemetry (TM1-TM13, first since 2026-12-11). Vision, the two chat formats and telemetry come forward from phase 4 for it | the shadow and the real-GPU window of §10 pass on this set; the user decides the switch |
| 4. The rest | vision beyond the MVP set, the other model families (Basalt adapter), disk parking, the web UI pages; `/v1/vram`, `/v1/trace`, `/v1/answer_now`; more engine profiles for the generic adapter. After the MVP cutover | scenarios match; real-model dialect checks via the queue |
| 5. Shadow and cutover | §10, run against the MVP cutover milestone, not after phase 4 | the user decides the switch |
| 6. Beyond parity | the old router plan's steps 6-8, which no phase held until now: the cold-start split; grow/shrink a loaded model without a reload (with the cache rule: the KV of the conversations on a card moves or is dropped in a stated order); a job kind for non-LLM GPU work placed by the same card choice. This row summarizes the router plan's steps 6-8: step 6 splits a cold start across free cards, step 7 adds or drops cards of a loaded model in place under the cache rule, step 8 places non-LLM GPU work with the same card choice. Plus the measured engine handoff optimizations of §1 (non-goals), with their upstream Basalt PRs. Does not block the MVP cutover; low-risk pieces behind flags may start earlier without delaying it | each piece ships behind a capability flag with the plain path as fallback, a benchmark records its gain, and for an engine change its upstream PR is merged |
| 7. Web UI overhaul | Flowtilla's own web UI, beyond the v0.10.0 pages P4.8 ports: its own look and assistant persona (Basalt's brand stays out), and pages for what Flowtilla adds over Basalt: cards and placements, card sharing and budgets, swaps, shrinks, grows and the DeepSeek boost, engine versions and rollback signals, model controls. Reads the existing APIs; a new server field only where a row says so. After P4.8 | each row's gate; the user accepts the design (P7.1) before the pages are built |
| EU. Engine upgrades (track, interleaved) | a pipeline that moves a live model onto a newer Basalt engine without breaking it: detect what changed (golden re-check and a classified `serve/` diff), port the must-port changes first, refuse an unverified engine at launch, canary on a spare card against the current engine, then promote one model at a time with a one-step rollback. Runs alongside phase 4 and before phase 6; phase 6's versioned wire handshake later replaces its version gate. Task table: §6 "Engine upgrade track" | a release goes from tag to one promoted model through every stage, with its delta report, canary report and rollback tested; the 0.10.0 catch-up (EU6) is its first run |
| MA. Modular engine architecture (own plan) | a family registry mirroring Basalt's Python `Dialect` class, with each model's code in one directory of a new `flowtilla-families` crate (shared code stays in `flowtilla-models`), so a new model family is a local change; the Basalt launch code moved out of `main.rs`. Its own plan: [modular-plan.md](modular-plan.md) (revision 4, 2026-12-20). It takes over phase 4's per-family rows (P4.3-P4.6) and tracks the engine updates as its phase E, built on the EU track (EU1-EU11) | the command gates in modular-plan.md; its tasks T2.1-T2.6 and phase 3 change no behaviour (goldens unchanged) |

Feature inventory with each item's scope (core / basalt / ui-ops): [inventory.md](inventory.md). Mapping: core router
items -> 1; core OpenAI chat (with tools and grammar), the live per-request defaults, JSON `/metrics`, health, models,
cards, slots, load -> 1-2 as above; other APIs and request features -> 3; the MVP set as listed; other basalt vision,
caches and encodings, and the web UI -> 4; telemetry (Prometheus, monitor, totals/pricing, logs, hardware, records, traces) -> the MVP cutover set (lane F). Logging is `tracing` with OpenTelemetry (OTLP export) from phase 1; Basalt's
`[server]` console lines are not copied, and no tool parses them (§10.2).

What of the prototype is kept (the material is in `prototype/`; the commit f19690b named here before does not
resolve):
- the conformance harness -> flowtilla-conformance, after its open fix round (12 items from two reviews);
- `basalt-pyfmt` -> `flowtilla_models::pyfmt`;
- the wire codec and `sampling_keys` port -> `flowtilla-engine::basalt::wire` (phase 2);
- `fake_batch.py` (extracted verbatim) -> the Basalt adapter's test fake;
- `basalt-models` (byte tokenizer, unfinished template) and the unfinished session core -> phase 2 material,
  re-briefed then.

## 6. Phase 1 task list (router port)

Each task: one run of a local model in its own git worktree with its own `CARGO_TARGET_DIR`, owned files, one
concern, tests first. Acceptance = its ported tests green; one representative planted bug per behaviour shown to make
them fail (a per-task mutation list), plus a time-boxed `cargo-mutants` pass on the functions it changed; clippy and
rustfmt clean. A task above ~25 ported tests or ~400 new lines is split. Phase 1 was planned at about 34 runs; it took
74, because this list had no lines for the integration and fix rounds (M-B1/B2, M-C1..C4, F9,
6b-1..3, 15a-d, HS and about 20 fix runs). Budget about one integration or fix run per port run. Python classes are
from CC tests/test_router.py unless a file is named.

Shared interface files have one owner each: `core/state.rs` (the `Core` fields), `core/dispatch.rs` (the event match),
`bounds.rs`, `driver.rs` (the Core-level test driver), `testing.rs` (the HTTP `TestServer`) and the `FakeBackend` test
API. Only the interface task of the current batch edits them, as small reviewed patches; a task that needs a new
field, event or bound asks for it before the batch starts. After each batch an integration task merges the worktrees,
runs the whole suite and the invariant checker, and fixes conflicts. From the plan review on, ownership is written
down in `tools/owners.toml`; the `owners` step of `tools/check.sh` checks it (closing task C6, §8a).

**One PR per item (the user, 2026-12-08).** From phase 1's close on, every handed-over item lands in its own small
pull request: each lane task, fix round, mutants round and review fix. Phase-sized PRs are not used again. The
integrator may merge an item's PR once it has (1) an independent Claude agent review and a DeepSeek review (short or
split by area) with no open HIGH or MEDIUM, (2) a passing `tools/check.sh` gate, and (3) a body that lists its known
LOW gaps, names any item it depends on, and ends with the Claude Code line. Item PRs targeted `phase1` until
`phase1` merged into `main` for the last time on 2026-12-19 (#225, e9d4e7fe); the `phase1` branch was then deleted.
From then on item PRs target `main` (the first was #226). A branch someone has reviewed is never force-pushed.

### Batch A (foundations, parallel)

| # | Task | Ported tests / acceptance | Single source |
| --- | --- | --- | --- |
| 0 | design.md §4 rewritten from the Python router and tests (grant/swap algorithm, holds Waiting/Draining with queue position and drain bound, extending reserves, failed unload keeps the model resident, pool load transaction, wake check, RAM refuse-first and ledger slots, floor guard, `Backend` signatures, snapshot fields), each rule citing Python lines and tests; reviewed | Claude; a short review | spec text |
| 1 | workspace, crate rename map, `tests/deps.rs`, clippy (deny `wildcard_enum_match_arm`, `unwrap_used`, `expect_used`, `await_holding_lock`, `disallowed-types` Mutex/RwLock in the router), rustfmt, `cargo deny`, `tools/check.sh`, the task template (port 0, per-worktree target) | deps test fails on a planted edge | dependency rules |
| 2a | config: placement shapes (`any`/`all`), expansion, refusal of a shape a card cannot take (from test_shape_drop.py, the config part) | test_config shape classes, test_shape_drop config cases | shapes |
| 2b | config: placements as written, groups, `gpu-mode`/`gpu-share`/`vision` words | test_config placement classes | config schema |
| 2c | config: file format, sections, version, relative paths, aliases, refused keys | ConfigFile | config schema |
| 2d | config: MODEL_OPTIONS (generic vs backend-specific), precedence, sampling/thinking/key options | Precedence, EveryOption, SamplingOptions, ThinkingBudget, ApiKey | config schema |
| 3 | hw: trait, `FakeHardware` (scripted readings, failures), NVML/procfs (feature-gated), NVML-to-CUDA index map, total/free VRAM, per-pid anonymous memory, pid liveness with start time, the 2 s reading reuse | unit; pid-reuse test; 2 s reuse test | hardware reads |
| 4a | engine: `Backend` trait, `Capabilities`, outcome/error types | unit | capabilities |
| 4b | engine: `FakeBackend` production behaviours (gated load/unload/park/sleep/wake, failures, no-unload, EngineStuck, WakeBlocked, pid trees, slot counts, death notes) | fake's own tests | - |
| 4c | engine: `FakeBackend` test API (hold and release a reply, event log `start/end/gen`, `generating` count, vram/load-status/progress hooks, one-shot faults) | fake's own tests | FakeBackend test API |
| I-A | interface: ids, state enums, `Event`/`Effect`/`Outcome`, `core/state.rs` with the scheduling state only, `core/dispatch.rs` with stubbed arms, `driver.rs` (an ordered script of Commands/Events with clock jumps), `check_invariants` skeleton | each invariant fails on a hand-built bad state | transitions, invariants |
| M-A | integration of batch A | whole suite green | - |

### Batch B (scheduling, the centre; sequential)

| # | Task | Ported tests | Single source |
| --- | --- | --- | --- |
| 5a | grant, leave, turns, Unsubmitted, tombstones | Routing, Turns, OneModel, Residents, ThirdModel (Core level) | grant rule |
| 5b | swap, waiting_before, no overtaking a waiting swap, starvation | Swap (10), conflicting-residents tests | grant rule |
| 5c | co-resident admit, load beside | CoResident, CoResidentOff, CoResidentOption | grant rule |
| 5d | pools, replica affinity, preload | pool tests, PoolRouting, Preload | grant rule |
| 5e | failed loads, partial pool loads (transaction) | FailedLoad, pool failure tests | grant rule |
| 6 | HTTP test surface: flowtilla-api `errors.rs` (outcome -> the Python's statuses and texts), `affinity.rs` (session key headers, `--session-headers`, body `session_id`, prompt prefix), minimal axum app with the router routes, `TestServer` | Names, Page; test_parallel session-header tests | error mapping, affinity |
| M-B | integration of batch B | whole suite green | - |

### Batch C (parallel after B)

| # | Task | Ported tests | Single source |
| --- | --- | --- | --- |
| 7a | card choice: ranking, groups, 8 GiB steps, round-robin, sticky and committed choice | CardChoice, sticky-choice tests | card choice |
| 7b | outside processes, card usability | OutsideCards | card usability |
| 8a | placements on the router: lifecycle (survives other loads; failed load ends placement and encoder; dead engine re-picks) | Placements lifecycle half | - |
| 8b | `/v1/load` places without moving a resident, lone placed, model card sets | Placements rest, LonePlaced, Cards | - |
| 9a | holds: booking checks (all-or-nothing, holder, pid, co-resident, stuck, sleep gate) | CardReserve booking half, ReserveNonCoResident | - |
| 9b | holds: Waiting/Draining/Resident/terminal, drain bound, overlapping reserves | CardReserve states half, live overlap test | - |
| 9c | holds: replies (202/200/409), extending reserves, repeats | CardHoldReview replies half | - |
| 9d | holds: partial release, reap, pid reuse, parked copies | CardHoldReview rest, CardHoldParked | - |
| 10a | RAM: per-replica needs, estimate (log only), ledger slots, `ram-needs.json` | RAM needs and store tests | RAM check |
| 10b | RAM: refuse-first, room making after the olds are Cold, floor guard every 2 s | RAM room and guard tests, Books | RAM check |
| 11a | parking: model cache, park, wake with the wake check, evict | test_parking non-RAM (25) | - |
| 11b | idle sleep and idle unload | test_sleep.py IdleSleep (9) | - |
| 11c | external sleep, sleep_control, `/sleep` busy rules | test_sleep_control.py (13), CoResidentRoutes | - |
| M-C | integration of batch C | whole suite green, invariants after every event | - |

### Batch D (actor, registry, views, fuzz)

| # | Task | Ported tests | Single source |
| --- | --- | --- | --- |
| 12a | actor: tokio task, effect runner, two channels, back-pressure bound | actor tests (new rows) | bounds |
| 12b | actor: deadlines, supervision (panicked and timed-out ops, stale OpDone), shutdown order | test_loading.py (14), supervision tests (new rows) | bounds |
| 12c | start-up registry: register after listen, per-model refusal, unregistered model waits then 503, exit on start-up load failure | test_startup.py registry classes, Startup | - |
| 12d | load path: restart tries, min-free-VRAM wait, boot_error replay, VRAM reserve re-applied | test_restart_waiters.py, test_fatal_recovery.py, SharingTheGpu, RestartWindow | - |
| 13 | `/slots` for several residents, pools and holds, `?model=`, 404, 503 at start-up | live /slots tests, CoResidentPoolSlots | - |
| 14a | fuzz: reference model and answer-consistency oracle | oracle unit tests | - |
| 14b | fuzz: seeded action generator over the Core (liveness as bounded Tick deadlines, no worker oracle) | 10k proptest cases clean | - |
| 14c | fuzz: planted-bug proof (the twelve review rounds' bugs, one each) and an actor stress test (panics, stale ops) | fails on each planted bug | - |
| 15 | parity table complete | every row ported/adapted/replaced/dropped, `dropped` with a reviewed reason; new Rust-only rows (generations, stale OpDone, Unsubmitted, supervision, back-pressure, release-build violations, pool rollback, shutdown, wake-blocked) green | Claude |

Engine flag probes (`--list-flags`, `--gpu-plan`, `check_placements`) and the probe tests of test_startup.py move to the
Basalt adapter in phase 2.

### Phase-1 closing tasks

From the plan review of 2026-12-07 (§14, items A and C). **Phase 1 closes when every task below is done.** Phase-2
work does not wait for that (user, 2026-12-07: "execute in parallel with all the work that are not dependent on
anything and then down as the dependencies are complete"): see "Ready queue" below. Line numbers are at f16bb81.

| id | task | owner | done when |
| --- | --- | --- | --- |
| A1 | finish the DeepSeek-review fixes in flight: 6 HIGH, about 9 MEDIUM | the in-flight fix runs (Qwen4-35B-A3B and Qwen3.8); Claude integrates | each fix merged with a test that failed before it; the short check finds no HIGH or MEDIUM left; fast tier green DONE (every DeepSeek-review fix merged with a failing-first test: ds-pools, ds-core, ds-holds, ds-chat2, ds-ram, repeat, twoolds) |
| A2 | triage the four 50k-seed fuzz findings (seeds 17661, 24413, 36901, 44413: "REF ... holder (pid None)", `docs/followups.md`) | Qwen3.8 | each is fixed (harness or core, with its seed as a regression) or recorded as known with its reason; a 50k soak shows nothing else  DONE (p1/a2: harness reference fixed, core right; plant in stamp_covers caught) |
| A3 | find why a `config_file` test binary grew to 90-221 GB; it caused the three OOM kills on the live router (01:26, 01:53, 08:08) | Qwen3.8: diagnosis, then the fix | the cause is written down and fixed as a test bug; test runs carry a test-time memory cap (G2, §8a). Fix DONE (p1/a3: CLI loops bounded; the i*=1 mutant now fails in <0.01 s at 4 MB); the cap on test, doctest and fuzz DONE (p1/testcap, merged 59cf066). A3 DONE |
| A4 | one gate for "may this replica be ended", replacing the four copies of the running-turn check (schedule.rs:192 and :1251, sleep/check.rs:210, holds/drain.rs:309); record the preload deviation | Qwen4-35B-A3B | one function, named in §3, that every end/park/sleep/unload path asks; the four copies are gone; the tests of the four earlier fixes still pass; design.md §8 has the deviation. DONE (p1/a4) |
| A5 | one owner for every kill or unload (`schedule::fail::fail_end`); `on_worker_error` becomes an `Event` | Qwen4-35B-A3B | no kill or unload outside `fail_end`; a test shows that the fuzz draws every `Event` variant DONE (a4fb72c: single_owner gate, Event::WorkerError, every-variant fuzz, dead resident under a hold ended at once) |
| A6 | one RAM floor rule: `config/cli.rs:858 ram_floor_of` and `router/ram/room.rs:300 floor_of` disagree when every reserve is under 2048, and the constants are defined twice | Qwen3.8 | one copy (config's `ram_floor_of`, called by the router); the constants are defined once; a test covers all reserves under 2048. DONE (p1/a6) |
| A7 | parity table hygiene: fuzz rows still cite "task 14"; `before_load` dropped as a non-goal (§1); vision sidecar rows marked phase 4; the 11 deferred restart/vram rows (test_restart_waiters 6, RestartWindow 2, ProcessMemory 3) each get a plan line or are done; the 13 Rust references naming no Python test resolved | Qwen3.8 | `tools/parity.sh` shows every deferred row with a current reason and a plan line, and no unresolved names  DONE (p1/a7) |
| A8 | `logs/integration-todo.md`: mark done items done, move the rest to `docs/followups.md` or this plan | Claude | the file has no unmarked item DONE (integration-todo triaged; its 4 LOWs are in docs/followups.md) |
| A9 | a failed wake re-parks the replica with 0 MiB held (`park/wake.rs` ~72), so the cache under-counts what it holds (A8 sweep, MEDIUM) | Qwen3.8 | a failed wake re-parks with the MiB the replica held (or the branch is proven unreachable and removed); a test fails before the fix  DONE (p1/a9: branch unreachable, removed; followup: drop OpKind::Wake) |
| A11 | liveness: with co-residency off, a model whose engine exited is never restarted after a worker error cleared the restart's swap - `restart_dead_engine` opens the restart, `Event::WorkerError` clears the swap, and `restartable_head` stays false, so the turns queue forever (fuzz seed 10543 at 20k, found by A5's every-variant fuzz; the only failing seed of 20000) | Qwen4-35B-A3B (two A5 rounds stalled on it: Claude may step in) | a router test of the sequence fails before the fix; the shrunk seed is in fuzz_regressions.rs; the 20k soak is clean DONE (a1e22f4: worker_error reads the engines before skipping release; invariant RoomHoldWaitUnarmed; 20k soak clean on phase1) |
| A10 | the per-model VRAM reserve from `/vram` never reaches an engine: `core/transitions.rs` ~154 only logs it; no effect or backend call carries it at start, restart or wake (A8 sweep, MEDIUM) | Qwen4-35B-A3B | the reserve rides the start/restart/wake effect to the backend (or the route answers 501 with a plan line if the backend interface lands in P0a); a test shows the figure reaches the fake backend  DONE (p1/a10, two rounds) |
| C1 | REQUIRED GATE before phase 2 (user, 2026-12-07). The router gets a narrow public API, `pub(crate)` everywhere else; `server/testing.rs` and `api/errors.rs` stop reaching router internals (`core::types`, building `Core` directly); the layer check extends across crates, so a new reach-in from another crate fails | Qwen4-35B-A3B | internals are `pub(crate)` behind the API; the gate fails on a planted reach into an internal module from server and from api DONE (880c1d8: flowtilla_router::api + Setup builder, internals feature for the router's own tests, router_api gate over every other crate) |
| C2 | gate lint suppressions; `#![forbid(unsafe_code)]` in every crate except future low-level modules, which carry their own documented allow | Qwen3.8 | an unlisted `allow`/`expect`/`unsafe` fails the gate; the engine fakes' `Mutex` allows are removed or listed with a reason  DONE (p1/c2) |
| C3 | move the OpenAI translation out of `server/routes/chat.rs`:393-500 into flowtilla-api; one error-body source and one Retry-After source | Qwen3.8 | chat.rs calls flowtilla-api; `err_body` and the second Retry-After insertion are gone; the HTTP tests pass unchanged  DONE (p1/c3, 022e52c) |
| C4 | jscpd's 1000-line limit raised or removed; the nvml feature compiled in the gates; the fuzz step under the memory cap | Qwen3.8 for the jscpd, nvml and fuzz-cap changes; Claude for the gate config | the 19 large files are in the jscpd report; clippy and tests build `hw` with nvml; the fuzz step runs under the cap (`docs/checks.md`)  DONE (p1/c4 4b4ef5c; dup clean after p1/dedup2) |
| C5 | REQUIRED GATE before phase 2 (user, 2026-12-07). Layer tables for flowtilla-api and flowtilla-server, like `tools/router-layers.toml`: routes reach the actor only through the router's public API; api holds translation, server holds HTTP; checked by the same test, acyclic | Qwen3.8 (after C1) | `tools/api-layers.toml` and `tools/server-layers.toml` exist and are checked; the gate fails on a planted route that reaches router internals and on a planted cycle DONE (cffd6b9: tools/{api,server}-layers.toml, one parameterized layers test for router/api/server, 3 plants) |
| C6 | REQUIRED GATE before phase 2 (user, 2026-12-07). The file-ownership gate: a `tools/check.sh` step reads `tools/owners.toml` and fails when a branch's diff against its merge base touches files its task does not own; only the integrator may touch the shared files (`Cargo.lock`, `tools/deps-allowed.toml`, the layer tables). Phase-2 workers depend on it | Qwen3.8 | the step fails on a planted out-of-ownership edit and on a worker edit to `Cargo.lock`; passes on the integrator's branch  DONE (p1/c6 29c9abd; step wired) |

The miri, loom and fuzz wiring of §7.11 (B3) did not ride with C4: it is planned for phase 2 (decision 2026-12-07).

### Ready queue (user, 2026-12-07)

One queue across phases 1 and 2. A task starts as soon as every task in its `depends` column (and in the table below)
is merged into `phase1` and none of its owned files overlaps a running task's (`tools/owners.toml`). The rule "phase 2
waits for phase 1 to close" is replaced by: each task waits for its own depends, and C1, C5 and C6 block only the lane
tasks that touch router, api or server internals. Concurrency (§8a): at most 6 opencode runs machine-wide; while the
two lane workers run, the integrator keeps at most 4 of its own.

Closing tasks that block phase-2 tasks (the closing tasks not listed block nothing in phase 2):

| closing task | blocks | why |
| --- | --- | --- |
| A10 | P0a | file overlap: A10 adds `Backend::vram` to `engine/backend.rs`, which P0a freezes; P0a starts when A10 merges  DONE (p1/a10, two rounds) |
| C1 (narrow router API) | LC1, LC2, LC5 | they reach the router from server and api; they build on the public API, not internals  DONE (880c1d8) |
| C3 (done) | LC1 | LC1 grows the translation C3 moved into flowtilla-api |
| C5 (api and server layer tables) | LC1, LC2, LC5 | the routes they add are checked against the server and api layer tables  DONE (cffd6b9) |
| C6 (ownership gate) | the first merge of any lane branch (not its start) | workers branch freely; a lane branch merges only through the ownership gate  DONE (p1/c6 29c9abd; step wired) |

Not blocked by any closing task (P0b, the first of these, is DONE): lane-a's test-data prep (wire goldens, DONE/BDONE transcripts,
the Qwen4-35B-A3B tokenizer and encoding corpora); lane-bc's LC3 and its generic-adapter fixtures (scripted HTTP fake,
recorded payloads marked "unverified" until a GPU window records real ones). P0a follows A10; P1, LA1, LA5, LA6, LB3
follow P0a; LA2 and LB1 follow P0b.

Prep ownership in `tools/owners.toml`: lane-a's test data is owned by the tasks that use it (LA1:
`engine/tests/data/basalt/**`; LA5: `models/tests/data/qwen4/**`); LB0 = lane-bc's generic-adapter fixtures (`engine/tests/fake_openai/**`,
`engine/tests/data/openai_child/**`). The integrator hands `tests/fake_openai/**` to LB4 when LB4 starts.

### Status (2026-12-19)

Phase 1: merged into `main` on 2026-12-09 (#2, 696303b), and again through #217 and #219. The last `phase1` -> `main`
merge was #225 (2026-12-19, e9d4e7fe: #191, #220-#224, i.e. re-place, the Muse Glimmer 1.5 dialect and the Basalt
0.10.0 PMATCH `:turn` port); the `phase1` branch is closed and item PRs now target `main`. Phase 4 work integrates on
the `phase4` branch (not yet merged into `main`).

Since then, one PR per item into `phase1`, each merged after an independent agent review, a DeepSeek check (every
change, no exceptions; #41, #46, #49 and #50 got theirs after the merge) and a green trial gate on the current
`phase1` tip: #26-#91; since #67 every merge is a local `--no-ff` merge as sramteare (GitHub's merge button authors with the account's full display name).
- Phase 2 done: LA4 (#26), LC4 (#29), LC2 (#30), LE2 (#36), LA8 (#38), IR-6 (#42), gdesc (#43), IE-1 (#46), LE1 (#47),
  IR-1/IR-2/IR-9 (#48), IR-11a (#50), IR-11b (#52), LB3b (#55); docs and ownership rows #27, #31, #35, #44, #56; MVP cutover: PB1 (#57).
- Phase 3, lane D (MVP APIs) done: H1 and LD1 (#28), LD2 (#32), LD3 (#33), LD4 (#34), LD0 (#37), LD7 (#39), LD8 (#40),
  LD1b (#41), LD-IR6 (#45), LD-IR129 (#49), LD6 (#51), LD6b (#53), LD5 (#54).
- Phase 3 re-checked against the code (2026-12-23), replacing the list in the next bullet. In place: structured output (`response_format`; #334, #335 for the prompt), `logit_bias` (#386), documents (#314), and the llama.cpp-compatible `/props`, `/slots`, `/tokenize`, `/detokenize` and `/apply-template`. The three gaps found then are closed (2026-12-24):
    - logprobs end to end on Basalt (#420): chat, responses and messages, streamed and collected. A generic OpenAI child's reply still carries no logprobs; that is a follow-up.
    - the KoboldCpp routes (#419): `POST /api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount` and `GET /api/extra/version`, tested against `tools/kobold_fixtures.py`'s goldens. Named gaps: the horde samplers and the `--more-samplers` gate are not carried (as on `/v1/completions`), and a bad stop item is a 400 before the stream, where Python answers a 200 with an error frame.
    - the per-backend capability matrix and the child gate (#421): `crates/flowtilla-server/tests/capability_matrix.rs` runs real chat bodies against Basalt and the four built-in child profiles. The child adapter now refuses with a 400 what its profile's `caps` do not offer (`openai_child::caps`; design.md "Capability gate") and forwards `response_format` to profiles with structured output.
- Open rows (2026-12-19): Phase 2 closeout is complete; the MVP cutover rows are closed too. Phase 3 is complete (2026-12-24; the closed gaps are in the Phase 3 bullet above). Phase 4: P4.1–P4.12 (the Phase-4 task table below), with vision/P4.1, Gemma 4/P4.2, web UI/P4.8 and API ops/P4.9–P4.11 in progress.
- Done since #60: LB3c (#62), SH1's design (#63), PB1 vision (#64), IR-12 (#65), the telemetry skeleton (#66), MV1a images and IR-13 (#67, #70), LE1b's session pass loop (#69), DL1 (#71), LE3 (#73), MV1a video (#74), MF1 (#75), MF1b (#76), LD0b (#77), LB5 (#78), LE4b (#80), PK1a (#81), LE1b r2 (#82), PK1b (#83), plan rows (#84), LC5b (#85), the stop-bound test redesign (#86), LC5-F1 (#87), LS1's script (#88), the public-path gate `paths` (#89, a DL1 follow-up; it runs in every trial gate since), LC5c (#90), plan rows (#91).
- TELEMETRY FIRST; NON-TELEMETRY PAUSED (user, 2026-12-11): "finishing telemetry before anything", because telemetry is what we debug and decide with. Until TM1-TM13 are merged, the trial gate, DeepSeek windows and merges take telemetry PRs (and the hook commits they need) only. Telemetry's own dependencies count as telemetry: TG1b (TM10), TG1c (TM13) and TG1d, whose proc_guard helper TG1c uses. Non-telemetry runs already going finish and are committed on their lane branches but do not merge; nothing new starts. Lane F may run 6 Qwen4 sessions at once and the other lanes take telemetry items: lane F TM1-TM6, TM8, TM9, TM11; lane E TM7, TM10, TM12; lane D TM10's Python golden corpus and reviews of lane F's diffs; lane B/C TM13; lane A reviews of lane F's diffs (TM9's Basalt backend hooks first).
- GPU priority (user, 2026-12-11): going live outranks other GPU work; the film upscale (GPU-QUEUE row 24) is on hold until cutover.
- Telemetry: moved up as a priority by the user (2026-12-10), first since 2026-12-11; TM1-TM13 ("Telemetry" below, owners in each row); the user's answers are recorded there, and no question stays open.
- Status 2026-12-14: #159–#168 merged (Unicode engine, OpenAI tool calls, API Unicode, Qwen3.8, P3a, PK3a, MF2b, MF2, PK3b); canary CN1 is live on :8020 (Qwen4-35B, card 0, 6 engine slots) and was regrounded to phase1 after PK3b (rebuilt + restarted). PK3b merged #168; qwen3.8 SOUND WITH NOTES (LOW comments/test tautology; `/props` caps and effort identity wait on lane E's DeepSeek RenderModel). Next: PL1a/PL1b placements, lane E's DeepSeek RenderModel, TR1–TR4, CC1, RB1/SH1, pass bar.
- Status 2026-12-18 (GPU window results): LS1b row 26b PASS 12/12 (llama-server; first live card reservation cleared 5 s after reserving); LC5 row 30 PASS 12/12 (Basalt checklist); MV1b rows 29/32/33 DONE (Qwen3.8-vision, DeepSeek-V4.1-Flash-1214 and Qwen4-35B-A3B: status, codes, ENC OK figures and reply shape; DeepSeek reply variation shown to be engine-side); row 31 DeepSeek --spec 3/6/8: live default 6 kept (~139 t/s one stream, 138 t/s three), spec 8 within 1% with one stream and slower with three (133 t/s), spec 3 ~10% slower with one stream, no live change. Phase 2's real-GPU smoke requirement is met; MV1b DONE; RC1 DONE (#197 RC1a, #205 RC1b, #206 R2; replay tested on synthetic sessions, no real recording replayed); SH1 DONE (#199–#202, #207; superseded by the cutover, G1 recording replay not run); RB1 DONE (dry run 17/17 on e3c3780a, 300 s soak; superseded by the cutover; no separate user read).
- Phase state (2026-12-19): Phase 1 complete; Phase 2 complete (closeout rows LE4, BP1, BP2, P1-F1, TR2–TR4 closed); Phase 3 complete (lane D first, the rest closed 2026-12-24 by #419-#421); the MVP cutover is live and its rows are closed; Phase 4 is active (P4.1–P4.12 in the table below).
- Cutover critical path (closed by the 2026-12-16 live cutover): the live cutover is done; the open rows above are the remaining closeout work.
- Working rules (user, 2026-12-10): review-fix rounds 1-3 run as briefed (Qwen4-35B-A3B, or the lane's Claude under the step-in rule); from round 4 an item's review fixes go to Qwen3.8 as exact-edit briefs (old and new text per change, plants spelled out); reviews, the DeepSeek check and the mistake ledger are unchanged. A HIGH or MEDIUM blocks a merge; the user waived that twice, each for one item only and recorded in its PR body: LS1 (#88, MEDIUMs confined to the script's own `--self-test`) and the paths gate (#89, the documented ordinary-word-username limit).
- Cancelled: IR-10 (the chat render moved into the Basalt adapter as LE4; GenRequest does not change).
- Checkpoints 14 and 15 (2026-12-21/22, into `main`). Checkpoint 14 (#370): the request monitor (#354, #359), Glimmer's forced call with thinking on (#355, #364), the empty-reply trace (#363), P7.2 and the new Overview and Timeline (#360, #365, #366), and P6.12 grow-evict (#367, turned on live). Checkpoint 15 (#387): live fixes #386 (`logit_bias` at `%.9g`) and #381 (open non-strict tool parameters), parity P4.7 (#371, #372), P4.16 (#369, #374, #377, #379), #383 (DeepSeek orphan DSML parameters) and #385 (MCP `inputSchema` accepted on chat and Anthropic, Python's `serve/frontend.py::_tool_list`), beyond parity P6.10 slice 1 (#373) and the no-key loopback gate (#375), and the web UI pages (#368, #376, #378, #380, #382, #384). Checkpoint 15's integration-only items (#389, #390, #391, #392) went into `main` with checkpoint 16.
- Checkpoint 16 (2026-12-22, into `main`, #398, merge commit 76d23386): P6.10 slice 2a (#391, embeddings services) and slice 2b (#397, speech-to-text services through whisper-server), both behind `--services` and off by default; #392 (built-in engine profiles named from config, LB1); P7.8, the browser harness (#389, #390) and the gallery fixes (#395); #394 (socat test proxies die with their test); #388 (renderer goldens pinned to v0.10.0, data identical) and #396 (the replace.rs cache-rule comment, P6.8). In integration since checkpoint 16: #399 (the socat no-orphan check scoped to the test's own proxies).
- Checkpoint 17 (2026-12-22, into `main`, #409, merge commit a22dc594): P6.11 (#407), the GLM-5.3-Flash family (T4.2: #403, #408), lifetime totals (#402, #405, #406), #399 and #401 (socat checks). DeepSeek has run on stock Basalt 0.10.0 since the same day.
- Checkpoint 18 (2026-12-24, into `main`, #414, merge commit ea907482; the live build, rolled 06:57Z with the cp17 config): #410 (the fake engine's sleep dies with its shell), #411 (the canary's tool probe gets its own token budget), P6.13 (#412) and P6.15 (#413). Full `tools/check.sh fast` passed on the integration tip 3a656be2.
- Checkpoint 19 (2026-12-24, into `main`, #417, merge commit e59edb12; the live build, rolled 05:09Z with the cp17 config): P6.14 (#416, measured RAM needs saved to `ram-needs.json`; the first live load wrote DeepSeek's entry) and the Glimmer peer-beside measurement (#415). Full `tools/check.sh fast` passed on the integration tip 9a8c2db1.
- Checkpoint 20 (2026-12-24, into `main`, #422, merge commit 11f5d840; the live build, rolled 13:29Z with the cp17 config): T4.5's soft-stop fix (#418: a reader 64 events behind was cancelled silently and the client saw an empty `stop`; the channel holds 4096 and a cut-off now ends as a 503), the KoboldCpp routes (#419), logprobs on Basalt (#420) and the capability matrix with the OpenAI-child caps gate (#421). Full `tools/check.sh fast` passed on the integration tip 6f91ae7e. Live smoke: chat, `logprobs` with `top_logprobs` 2, `/api/extra/version`, `/api/extra/tokencount` and `/api/v1/generate` answer. T4.5's box waits for a day with no `flowtilla::empty_written` line whose `engine_finish` is `stop`.
- Checkpoint 21 (2026-12-25, into `main`, #427, merge commit a3bbf063; the live build, rolled 11:22Z with the cp17 config): the Inkling 2 family (#423, #425) and the Hy4-flash family (#424, #426), each with Python goldens and a release tokenizer corpus, and each GPU-checked on its real pack (modular-plan T4.3, T4.4). Full `tools/check.sh fast` passed on the integration tip 91f3559b. The live config serves neither model; this adds support only. Live smoke: DeepSeek and NemoChonk chat, UI 200, no errors. T4.5 so far: about 8,650 NemoChonk requests on checkpoint 20 with no `flowtilla::empty_written` or `flowtilla::too_slow` line. P6.14: this restart loaded DeepSeek on card 0 alone, a card set with no saved need, so it measured and saved one; the read-back of a saved need is still to be seen on live.
- Checkpoint 22 (2026-12-25, into `main`, #429, merge commit 4472aab3; the live build, rolled 17:07Z with the cp17 config): the Gemma 4 SentencePiece tokenizer path (#428, modular-plan T4.0), with Python goldens over synthetic vocabularies. Full `tools/check.sh fast` passed on the integration tip beb61135. No live model uses it; T4.0 stays open until a real Gemma 4 vocabulary is checked. Live smoke: DeepSeek and NemoChonk chat, UI 200, no errors.
- Checkpoint 23 (2026-12-26, into `main`, #432, merge commit ede58d43; the live build, rolled 23:22Z with the cp17 config): the RAM-need WARN once per load, and a saved need used and logged once (#430, P6.14); the thinking-off grammar guard from `Service.run` (#431), held back for forced calls until the first-pass grammar offset is ported. Full `tools/check.sh fast` passed on the integration tip 9c24f277. Live smoke: DeepSeek, NemoChonk and Qwen4 chat, UI 200, no errors. P6.14 read-back seen on live: three loads logged their saved need (DeepSeek on card 0 ~117852 MiB) and one unmeasured load warned once.
- Checkpoint 24 (2026-12-30, into `main`, #434, merge commit 474dd203; the live build, rolled 11:10Z with the cp17 config): Python's first-pass grammar offset for a forced call under a grammar (#433), so the thinking-off guard from #431 now also covers forced calls, as in Python; those requests reach the engine as `PROMPTI` ids. Full `tools/check.sh fast` passed on the integration tip c8e6bbd6. Live smoke: DeepSeek, NemoChonk and Qwen4 chat, a Qwen4 named forced call with effort `none` (a clean `get_weather` call, no reasoning), UI 200, no errors.
- Checkpoint 25 (2026-12-31, into `main`, #438, merge commit 0c2ecbb8; the live build, rolled 12:22Z): the Gemma 4 real-vocabulary tokenizer check (#435), Basalt 0.11-0.12 wire profile (#436; 0.13+ still refused) and the 0.11+ `WAIT` heartbeat (#437). Full `tools/check.sh fast` passed on the integration tip c6406d17. Qwen4 moved to Basalt 0.12.0 in the same restart after its canary passed (decode 455 to 466 tok/s, all correctness rows, rollback rehearsal); the live config keeps P6.11's llama-server Glimmer and placed holds. Live smoke: Qwen4 (engine 0.12.0) and NemoChonk chat, UI 200, no errors; NemoChonk and DeepSeek followed on Basalt 0.12.0 at 13:11Z after their canaries passed (#439, `docs/cutover/eu-0120-nemo-ds.md`): NemoChonk decode about 30-40% faster, DeepSeek decode about 4% faster with short split-mode prompts 0.1 s slower to the first token; 30-minute rollback watches clean for all three. The 0.12.0 engines pick 23 CPU pool workers against 15 on 0.10.0 (watch item).

The last open item of phase 2's "done when" (§5), the real-GPU smoke run per adapter via GPU-QUEUE, PASSED on 2026-12-18, built
from phase1 590572ff (llama-server through the generic adapter = LS1b, GPU-QUEUE row 26b, 12/12; Basalt with Qwen4-35B-A3B MXFP8 =
LC5b's checklist, `tools/smoke/basalt_smoke.sh`, row 30, 12/12; row 26b was also the first card reservation on the live Flowtilla, the card cleared for the job 5 s after the
reservation and given back after the run; row 30 reused the freed card). Earlier: LS1's first real-GPU run (GPU-QUEUE row 26, 2026-12-10) passed 11 of 13 checks: chat needed a reasoning budget of 0 and the VRAM-back check a poll, both fixed in LS1b (PR #142); the run also found P1-F1.

Lanes (2026-12-10): A Basalt adapter; B/C generic adapter, server wiring, security; D the MVP APIs and chat formats;
E the cutover tooling and docs; F (new) telemetry.

### Phase-2 task table (proposed)

Done-when met 2026-12-18; closeout rows LE4, BP1, BP2, P1-F1, TR2, TR3, TR4 closed 2026-12-19.

Proposed by the plan review (§14 E, from review 2). Each line of work owns its files; the interface freeze comes
first so workers do not churn on `backend.rs`, `generate.rs`, `schema.rs` and `routes/chat.rs`. Lane task ids carry
an L (LA1 is the review's A1) to keep them apart from the closing tasks' ids. Model per task follows §8a.

Order: P0a and P0b (the interface freeze) first. P1 (the supervisor) goes to the first free lane; a lane task starts
as soon as the tasks in its `depends` column are merged, so most lane tasks do not wait for P1. LC5 is last.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| P0a | engine interface freeze (D1): a normalized `ChatRequest` going down (messages, tools, sampling, stop, logprobs, session, max_new); a neutral `Delta` coming back (content, reasoning, tool calls, logprobs) and `Done` with usage (cached included) and timings; `Backend` gains health, slot rows, metrics, tokenize, soft stop (`answer_now` and the thinking-budget wrap-up), with `Unsupported` defaults (no engine-side kill request was added: the death note on `Exit` carries an engine's end, and the Python has no such class); `Capabilities` becomes `#[non_exhaustive]` and gains tools, logprobs, grammar, prompt cache and token prompts; Basalt's capabilities come in `Ready` (from `--list-flags` and INFO). It also names the home of Service.py's generation logic (D4, LA7). The `LaunchSpec` fields P0b specifies land here (one owner per file) | engine/{backend,generate,capabilities,outcome,fake}.rs, router/actor/backend.rs | - | the whole suite green  DONE: round 1 c528db7 (request/delta/usage types, Backend methods, Capabilities, shaping home), round 2 1567082 (LaunchSpec fields, from_model_spec), round 3 5cb148b (f64 Sampling), round 4 884eafd (Sampling carries what Python forwards: i64 top_k/seed, penalty_last_n, extra samplers), round 5 bb280f2 (LaunchSpec.engine_words, profile cwd); 19a07d9 adds `SamplingValue::Flag` |
| P0b | config profile schema freeze (D2): a real `ModelSpec` with backend kind and profile; the profile as data only; the `LaunchSpec` contents: path, flags, GPU mode, shares, vision, and which index space card numbers use (NVML or CUDA); free VRAM passed in by the router, since engine cannot depend on hw | config/{schema,profile}.rs | - | parse and refusal tests; Basalt v2 config files unchanged  DONE (54287b5) |
| P1 | shared process supervisor (D3): spawn, process group and parent-death signal, env (`CUDA_VISIBLE_DEVICES`), log rotation, death note from the log tail, stop ladder (QUIT optional, TERM, KILL), the pid tree including forked workers (vLLM and SGLang fork VRAM-holding workers; missing them, the router sees its own children as outside processes and refuses its own cards), child port choice (never 8000/8013, retry on EADDRINUSE) | engine/process/*.rs | P0a | scripted shell children: one that ignores TERM, one that forks, one that exits early  DONE (76e5d01) |
| LA1 | Basalt: pyfmt, wire codec and sampling keys, from `prototype/` (D7) | engine/basalt/{wire,sampling}.rs, models/pyfmt.rs | P0a | GEN-line golden table; captured DONE/BDONE lines, full and short; a cargo-fuzz target for the wire codec (§7.11)  DONE (98e07e5; pyfmt in flowtilla-models; the fuzz target waits for morning question 15) |
| LA2 | Basalt: engine flag probes and argv | engine/basalt/{probe,argv}.rs | P0b | fake engine-bin scripts for `--list-flags`, `--gpu-plan`, a refused placement  DONE (9b71af2, with its review fixes) |
| LA3 | Basalt: SessionCore (pure), solo then batch (PROMPT/PMATCH/BGEN/BWAIT/BYIELD/BSTOP) | engine/basalt/session/*.rs | LA1 | 5 invariants; a property test with planted bugs; split in two above 400 lines; note (lane-a LA1 review): on BGEN continuations the session core appends ` gprompt=N` AFTER the whole key string, only when tokens already came out, a grammar is present and no gprompt is in the keys (Python process.py:1464-1465 gen_keys) - not through WireSampling.gprompt, whose solo-path place is before reply/logprobs  DONE (PR #11, merged into phase1 2026-12-08) |
| LA4 | Basalt: `BasaltBackend` glue (reader and session task, checkpoint sleep) and the conversation-cache wiring (per-replica `gpu-N` dirs, the clash check, spill at QUIT) | engine/basalt/{backend,suspend}.rs | LA2, LA3, P1 | end to end against `fake_batch.py`; then a byte diff of the engine's stdin against the Python's  DONE (PR #26, merged into phase1 2026-12-09) |
| LA5 | Qwen4-35B-A3B (D6): BPE tokenizer (pack vocab, merges, types, pre-tokenizer), encoding with the plain/cut spans, dialect and output parser. It has no Jinja template: parity is with `qwen4_encoding.py` | models/{bpe,qwen4_encoding,qwen4_dialect,parse}.rs | P0a | corpora generated from `tools/tokenizer.py` and `qwen4_encoding.py`, byte-equal, never hand-edited  DONE parts 1-3 (4658c88 BPE tokenizer; 9e1db53 chat encoder; 0f9e8a3 output parser and dialect) |
| LA6 | Rust mock engine for mock-mode conformance (D5), the Jinja subset it needs and the byte tokenizer | engine/mock.rs, models/{jinja,byte_tok}.rs | P0a | mock token streams equal the Python `MockEngine`'s  DONE (813d7d2, with its review fixes) |
| LA7 | Service.py's generation logic (D4, about 2.7k lines): stop strings, answer room, thinking budget and its wrap-up, the thinking-loop guard; the output parser (frontend.py:846-1405) goes with LA5 | the home P0a names | P0a, LA5 | the Python behaviours as Rust tests, each citing its Python lines  DONE (PR #10, merged into phase1 2026-12-08) |
| LA8 | Basalt: the tool-call closed signal: `DoneInfo.tool_calls_whole` + `ends_on_tool_calls()` (Python `whole`, serve/api/openai.py L148-150), so LE1's ShaperSink reports FinishReason::ToolCalls | engine/shaping/{tool_calls,shaper,shaper_pass,shaper_token,shaper_end}.rs | LA7 | red tests with plants per assertion: whole calls + stop, streamed call never closed, a stop cutting the close, length/cancel finish  DONE (PR #38) |
| LB0 | generic adapter test fixtures, built early by worker lane-bc (ready queue): the scripted HTTP fake and recorded-payload fixtures, from engine docs and code (SGLang's source), marked "unverified" until a GPU window records real ones | engine/tests/fake_openai/**, engine/tests/data/openai_child/** | - | the fake answers the scripted stall, mid-stream error and disconnect cases its own tests pin  DONE (caa96e1) |
| LB1 | generic adapter: profiles as pure data, their rendering and the built-in profiles (argv template, env, readiness, slots, metrics, stop, sleep, tokenizer, memory model, multi-card words). An `if` in a profile means a code adapter; LB1 and LB2 together about 600 lines at most | engine/openai_child/profile.rs, engine/profiles/*.json | P0b | argv and env goldens per engine  DONE (1e65551). Since #392 (2026-12-22, in integration) the four built-ins live in `flowtilla-config`'s `profiles/` and a config's model entry may name one without a `"profiles"` section, the file's own profile winning on a clash (`docs/design.md` §5.6) |
| LB2 | generic adapter: health and readiness poll, slots and metrics parsers, sleep calls | engine/openai_child/{probe,metrics}.rs | LB1 | real engine payloads recorded once per engine  DONE (72e6bc4, with its review fixes) |
| LB3 | generic adapter: forwarding and SSE to `Delta`, cancel by dropping the connection, error map | engine/openai_child/stream.rs | P0a | a scripted HTTP fake: mid-stream error, stall, disconnect  DONE (89f9ee8) |
| LB4 | generic adapter: the backend | engine/openai_child/backend.rs, tests/fake_openai/* | LB2, LB3, P1 | the full lifecycle on a scripted fake replaying the recorded payloads; a deadline for Loading after Ready and for startup (SGLang 503 also means wedged; see followups)  DONE (leak and race fixes merged with p2/rve1, 5fc7d3a) |
| LC1 | OpenAI chat request, response and SSE in flowtilla-api, with tool calls and grammar (F1) and the live per-request defaults (F2); chat.rs calls it | api/openai/*.rs, server/routes/chat.rs | P0a, closing C3 | Python mock-mode goldens 010-015  DONE (f73e189) |
| LC2 | completions, tokenize/detokenize/apply-template, `/props`, `/v1/status`, JSON `/metrics` and `?model=` (F2), the 501 list | server/routes/{util,status}.rs | LC1 | scenarios 030-040  DONE (PR #30) |
| LC3 | security: keys, key file, Host, Origin/CORS, payload cap, chunked bodies | server/{security.rs,routes/gates.rs} | - | the inventory's security rows as tests  DONE (7ed32d1) |
| LC4 | the conformance crate: the prototype harness and its 12 open fixes | crates/flowtilla-conformance/* | LA6, LC1 | its self-test fails on a planted golden  DONE (PR #29) |
| LC5 | last: wiring (`main.rs`, backend dispatch, OTel init) and one real-GPU smoke test per adapter via GPU-QUEUE (Basalt with Qwen4-35B-A3B; llama-server through the generic adapter) | server/{main,lib}.rs | LA4, LB4 | `flowtilla` boots on the mock, the Basalt fake and the HTTP fake; smoke checklist: load, stream, cancel, unload, VRAM back  DONE (2026-12-18): the code is DONE (PR #58 LC5a, #85 LC5b, #145 PK2a; llama-server smoke LS1 #88) and Flowtilla serves the live Basalt models since the 2026-12-16 cutover; the Basalt smoke checklist (cancel, unload, VRAM back) PASSED 12/12 on 2026-12-18 (GPU-QUEUE row 30, `tools/smoke/basalt_smoke.sh` from PR #208, phase1 590572ff); the llama-server smoke PASSED 12/12 the same day (row 26b, see LS1b); earlier note: was in progress: LC5a DONE (PR #58: main.rs wiring, the openai_child arm, the stop as Python's state machine, KillTree via pidfd); LC5b (the Basalt arm: the Qwen4 kit from --tokenizer, book_models, the --list-flags probe as Python does, boot tests on fake_batch, the IR-6 pins, the Basalt GPU-QUEUE row) DONE (PR #85), with an interim cache dir and tokenizer until PK2 |
| LE1 | the production TokenSink: ShaperSink over LA7's Shaper (single pass; LE1b adds the pass loop), ShapeModel, shaper_sinks; session hooks SinkFacts, wants_stop, finish(engine) -> (Delta, FinishReason) | engine/shaping/sink{.rs,/**} | LA7, LA8, LE2 | LA7 corpora goldens; a zero-arg call ends on ToolCalls; the every-event precondition; a sink stop is not a client cancel; le1b_* gap tests  DONE (PR #47) |
| LE1b | the Shaper's pass loop in the session (next_pass/first_pass): thinking-budget wrap-up, forced call after the thinking, answer_now/wrap_up and call-open continuations, per-pass ban ids and grammar offset. BLOCKS CUTOVER | engine/basalt/backend/session_*, LA3 cores (hooks) | LE1 | budget wrap-up and forced call after thinking end to end on the Basalt fake  DONE (PR #69: the session pass loop; PR #82: the sink's first_pass/next_pass hooks) |
| LE2 | Basalt: `basalt::served`, the production Backend wrapper: start, take Lines from the LinesInbox on Ready, `spawn_session(lines, &ready, replica, sinks)` with a caller's SinkMaker | engine/basalt/served{.rs,/**} | LA4 | ByteSink + basalt_la4 fakes: generate streams, cancel, unload, wake, restart after a crash, no NOT_SENT after Ready  DONE (PR #36) |
| LE3 | MockBackend: the Rust mock engine as a Backend over the LE1 sink, for `--mock-engine` | engine/mock/** | LA6, LE1 | the Python MockEngine's streams through the sink  DONE (PR #73): completion_tokens from the sink (IR-12), falling back to the loop count; SinkFacts filled as the session fills them |
| LS1 | smoke: `tools/smoke/openai_child_llama.sh`, the LC5 checklist (load, stream, cancel, unload, VRAM back per card) against a real llama-server through the generic adapter, run by the GPU session via GPU-QUEUE | tools/smoke/** | LC5a | the checklist passes on a free loopback port picked at run time  SCRIPT DONE (PR #88: Flowtilla runs in a systemd user scope, and cleanup stops the scope by name); the real-GPU run (GPU-QUEUE row 26) is the phase-2 "done when" item |
| IR-6 | an explicit thinking off in the engine request: `ReasoningSpec.thinking` (Python `thinking_on`), set by the OpenAI mappers | engine/generate.rs, api/openai/request.rs | LC1 | precedence and truthiness of the off switches, each with a plant  DONE (PR #42) |
| gdesc | the chat route's grammar tools leave out `description` when none was sent, as the Python does | api/openai/request.rs (LC1), api/tests/openai_gdesc*.rs | LC1 | red first; the Anthropic and Responses routes unchanged  DONE (PR #43) |
| IE-1 | engine-interface test literals use `..Default::default()` or one constructor (`GenRequest::new`, `ChatMessage::new`, `ToolSpec::new`), so a new field is no longer a cross-lane merge break; production literals stay explicit | engine/generate.rs (constructors), test files only | IR-6 | no field value changed (agent review); every corpus regenerates byte-identically  DONE (PR #46) |
| IR-1/IR-2/IR-9 | `GenEvent::Done.stop_sequence`, `Usage.reasoning_tokens`, `GenRequest.stream_tools`, filled by the LE1 sink from the Shaper (`SinkEnd`) | engine/generate.rs, engine/session_task.rs, engine/shaping/sink/** | LE1, IE-1 | lane D's IR-1 and IR-2 marks come off; non-streamed chat with tools as in Python  DONE (PR #48) |
| IR-11 | `GenEvent::Counted { prompt_tokens }` with a once-before-any-Delta guard, the fake engine as a sender; Producer `!Sync` so the guard cannot race | engine/generate.rs, engine/fake.rs | LE1 | the guard's three races impossible by type (compile_fail test)  DONE (PR #50, #52) |
| IR-10 | (cancelled) the chat render's prompt spans and ids in `GenRequest` | - | - | CANCELLED: the render belongs to the Basalt adapter (LE4), as Python's service does it |
| LE4 | the chat render in the Basalt adapter: `Prompt::Messages` -> the model's template (LA5's qwen4_encoding; jinja for the rest) -> the session's TextPrompt (body, plain spans, cuts, clip) for pass 1's GENT, and the locally encoded ids (PromptText.ids()) for later passes; the id fallback when the engine has no text prompt. BLOCKS CUTOVER | engine/basalt/render.rs, basalt/render/**, tests/basalt_le4*.rs, tests/data/basalt_le4/**, tools/le4_fixtures.py; hooks: session_map, ServedBasalt::with_render | LA5, LE2 | GENT byte-diff against the Python render on the LD/LC request corpora; ids == PromptText.ids() DONE (2026-12-19): the production `flowtilla_engine::basalt::render::qwen4_effort_hook` is shared by the server and both render paths, and the two `qwen4_effort` test helpers are deleted; the render path serves live since 2026-12-16. |
| LB3b | an engine failure answers 500 (handler.py 852-856); a child's own 503 stays 503; a child dying mid-request is a death (503 + hint) | api/errors.rs, engine/openai_child | LB3 | per-status tests, the death map  DONE (PR #55) |
| LB3c | the chat and completions routes drop the restart hint while the router is stopping (`_died`, handler.py 449-451), via `RouterHandle::stopping()` | server/routes/{chat,util}.rs | LB3b, LD5 | hint while running, none while stopping  DONE (PR #62) |
| LC5-F1 | the forced stop and KillTree act through the handles the supervisor holds (or the router's pid snapshot) via a C1/engine API, not the pgid heuristic: a reparented engine worker is never missed and a non-engine group leader never killed | router C1 API (integrator), engine supervisor, server/startup/hooks.rs | LC5a | a reparented worker is ended; a non-engine child survives  DONE (PR #87: a reap/kill gate, one std Mutex under an approved lint allow, holding the spawned leaders' (pid, start time); its main.rs hunk is folded in) |
| LB5 | openai_child fills the launch alias where it fills the port (`plan_launch`), defaulting to the model name as the served name does (backend.rs ~530), so a profile with `{alias}` (llama-server's `--alias {alias}`) launches; the stale `from_model_spec` comment ("the router assigns ... the alias") is corrected. Found by LS1's real-GPU run (GPU-QUEUE row 26) | engine/openai_child/backend.rs | LC5a | `{alias}` with no alias renders the model name; an explicit alias wins; a boot test whose profile carries `--alias {alias}`  DONE (PR #78): `{alias}` renders spec.alias, else the model name, in the argv/env and the fingerprint |
| IR-12 | `SinkEnd.completion_tokens`: the sink reports Python's count n (chat counts the stop token, minus 1 when quoted; raw checks the stop id before counting, service.py 2494-2497); MockBackend and the Basalt tally read it | shaping/sink.rs, shaping/sink/raw.rs, tests/shaping_ir12_*.rs, tests/basalt_ir12_*.rs; hooks: engine/generate.rs, basalt session_task.rs, session_run_steps.rs | LE1 | n != generated on both paths, a plant per assertion  DONE (PR #65) |
| PK1 | the Basalt pack reader: `Pack::open` and `pack_info` as Python's ModelFile (meta, arch, chat protocol, model name, sampling, tokenizer sections), the cache dir name from the pack's stored meta digest, `dialect_for`; never creates or deletes a folder; a live process already using a conversation folder refuses that model (a /proc check in LA4's folders.rs). BLOCKS CUTOVER | engine/basalt/pack.rs, basalt/pack/**, tests/basalt_pk1*.rs, tests/data/basalt_pk1/**, tools/pk1_fixtures.py; PK1b hooks: LA4's folders.rs and start.rs (the live-folder refusal) | LA4, LA5, LA6 | every field equal to Python's on the local packs (FLOWTILLA_QWEN4_PACK, FLOWTILLA_QWEN38_PACK), synthetic packs for each refusal  DONE (PR #81: the pack reader; PR #83: the live-folder refusal) |
| PK2 | main.rs takes each Basalt model's tokenizer, dialect and cache dir from PackInfo, replacing LC5b's interim `--tokenizer` option and Flowtilla-only cache dir, so the conversation cache carries over at cutover. BLOCKS CUTOVER | server main.rs (LC5) | PK1, LC5b | a Qwen4 and a Qwen3.8 pack boot with Python's dialect and cache dir  DONE (PR #145 PK2a; status audit 2026-12-17); earlier note: was in progress (lane A; the Qwen4 effort hook lands with LE4d's render path) |
| BP1 | boot tests bind `--port 0`: main.rs takes the bound port from the listener for the ready line (unchanged for a nonzero port), and the boot tests read it from `ready http://127.0.0.1:N/v1` instead of picking a free port and dropping it (the race that failed gates 2026-12-10); the tests' teardown is TG1d's proc_guard (the test process is a child subreaper and ends only its own process tree; it refuses to run outside nextest's process-per-test mode); the failed-load line waits are 30 s | server main.rs (LC5), tests/boot_*.rs | LC5 | a taken port is refused and `--port 0` still boots; the ready-port parser; boot tests green three times in a row DONE (2026-12-19): main.rs reports the listener-bound port; boot tests bind `--port 0`, read the bound `ready http://127.0.0.1:N/v1` port, use the shared `proc_guard`, and bound failed-load waits; the boot suite passed three runs. |
| BP2 | the openai_child start retries a taken child port: plan P1's EADDRINUSE retry, which was never wired (backend.rs 364-366). At most 3 tries, each a fresh `pick_port`, only on an address-in-use death; the failed child is reaped first; `SpawnReport` becomes FnMut and each relaunch re-reports its tree under the same generation; readiness also requires that the port's listener belongs to our child's tree. Python has no TCP child port (its engine child speaks stdio) | engine/openai_child, engine backend.rs (SpawnReport, a hook) | P1, LB5 | a forced collision boots on the next port; three collisions fail naming the ports; a non-port failure is not retried; a stranger on the port never gives Ready; one live pid in the registry after a relaunch DONE (2026-12-19): openai_child retries only address-in-use deaths, at most three fresh ports, reaps the failed child first, re-reports the spawn tree as FnMut, cancels a stop/unload in the reclaim gap, and requires `port_is_ours` even for a fixed port; tests cover collision, stranger, reload-gap and post-relaunch death. |
| LC5c | a sidecar vision encoder is dropped under lazy loading, dynamic is kept (Python `drop_sidecar_vision`, basalt @ 0db0a4faa serve/server.py 369-375) | server main.rs (LC5) | LC5b | a lazy-loading config with a sidecar vision launches without it; dynamic stays; Python drops it only under lazy loading with a single placement (server.py 441)  DONE (PR #90; the placements half of `multi` joins with PL1b) |
| PL1a | placements reach the launch (router side): `place()` calls `use_placement` after recording its choice, as Python's `_place` calls `svc.use` (router.py, service.py 721-739; R1.7, R1.8), so a fresh load takes the placement's cards; `Setup::placement_launch_spec(model, placement, spec)` (a hook) keys launch specs by (model, placement), and `CoreTask::launch_spec` looks there first, then the model-wide spec. A split placement is one engine (config.py 183-200), not a pool. CUTOVER CRITICAL: every model in the live config uses placements | router choice.rs, placements.rs, api.rs (hook), actor core_task.rs | 8a, 8b | a load on each of two placements launches with its own words and cards; use_placement then a reload gives the other; a resident replica is not moved (no Kill, no encoder change); split then any on the live DeepSeek shape  DONE (PR #170, #171; status audit 2026-12-17); earlier note: was in progress (lane D) |
| PL1b | placements booked (server side): `book_models` registers one router placement per variant (shapes any/all expanded with `from_shape`, gpu-mode split), books the model with those PlacementIds and gives each its `placement_launch_spec` with that variant's cards, gpu-mode, vision and other words (Python one Service per placement, server.py 765-776; vision per variant 441-453); LC5b's refusal of placements is removed. Found 2026-12-10: the server booked one replica from the top-level words and dropped every placement. CUTOVER CRITICAL | server main.rs (LC5) | PL1a, LC5b | a two-placement config books two placements and a load on the second launches with its cards and vision; the live config's four entries boot  DONE (PR #176; the live config's entries boot since the 2026-12-16 cutover; status audit 2026-12-17); earlier note: was planned (lane B/C, after LC5b) |
| PK3a | DeepSeek-V4.1's pack is recognized: `DialectKind::DeepSeek41` and the `deepseek41` arm in `dialect_for` (checked first, as Python does), the packs.json DeepSeek entry via tools/pk1_fixtures.py, an env-gated real-pack test (FLOWTILLA_DEEPSEEK41_PACK) and a synthetic-pack test; main.rs refuses a DeepSeek41 model with "the deepseek41 shaping kit is not ported yet (PK3b)", so nothing half-works; the packs.json lookup fails with a clear message for an unlisted pack. CUTOVER CRITICAL: the live config runs DeepSeek-V4.1, which Flowtilla cannot load today (found by ds-pk2, 2026-12-10) | engine/basalt/pack/dialect.rs, server main.rs (LC5), tests/data/basalt_pk1/packs.json | PK2 | the real pack reads as DeepSeek41, its cache folder name equals packs.json, and it is refused with that text  DONE (#164): `DialectKind::DeepSeek41`, `dialect_for` by arch, packs.json record; `render_of` stays None and main.rs refuses the model for PK3b. |
| PK3b | DeepSeek-V4.1 boots: DeepSeek's `DialectTexts` (shaping/close.rs: the reasoning close, wrap-up, answer lead, call newlines, thinks-in-blocks) and its `ShapeDialect` values (shaping/shaper.rs: stop ids, reasoning ban, forced_call_ends_reply, no_think_lead) built from MF2's constants, a DeepSeek ShapeModel kit over MF2's parser in the server's basalt_kit.rs, main.rs's arm (PK3a's refusal removed), the DeepSeek effort identity and `/props` `chat_template_caps` belong to lane E's DeepSeek RenderModel (there is no `render/effort.rs`). Other unported architectures (gemma4) are not in the live config and stay a follow-up. CUTOVER CRITICAL | engine shaping/close.rs (DialectTexts), shaping/shaper.rs (ShapeDialect), shaping/parse_seam.rs (the `ShapeParser` seam), server basalt_kit.rs, main.rs (LC5); lane E's DeepSeek RenderModel for effort/caps | PK3a, MF2, MF2b, LE4 (LE4d) | a deepseek41 synthetic pack boots as DeepSeek41 and generates through the fake; the env-gated real pack boots  DONE (#168): kit, `DialectTexts`, `ShapeDialect`, the `ShapeParser` seam, main.rs arm, boot/generate tests; `render_of` stayed None; lane E's DeepSeek RenderModel (branch `lane-e/ds-render`) lands its DeepSeek41 arm, the effort identity and the `/props` caps. qwen3.8 SOUND WITH NOTES: LOW stale comments/docs and a tautological kit assertion; no HIGH/MEDIUM. |
| LC5-F2 | the main.rs stop tests that raise a real signal under `start_paused` bound their wait in real time (std Instant + yield_now), not in virtual time: with the clock paused and the runtime idle, tokio auto-advances, so a 2 s virtual bound could expire before the kernel delivered the signal (after_the_failed_start_wait_the_rc_is_1_and_a_ctrl_c_forces failed in 0.07 s, 2026-12-10). Test-only | server main.rs tests (LC5) | LC5a | the test 200 times green; a plant restoring the virtual bound reported with its failure count  DONE (PR #104; status audit 2026-12-17); earlier note: was in progress (lane B/C) |
| P1-F1 | the stop ladder signals each process at most once per rung: `rung()` sends TERM to the leader's pidfd and to its process group, and the member loop sends it again, so the leader gets TERM three times and each group worker twice; llama-server takes a second interrupt as "terminate immediately" and skipped its graceful shutdown on GPU-QUEUE row 26. A pure `targets()` decides each rung's sends: a non-KILL signal goes to the group alone (plus setsid members) while the group is ours, else to the pidfd plus the other members; KILL unchanged. Python's ProcessEngine.close sends terminate() once, then kill() after 20 s (basalt @ 0db0a4faa process.py 2206-2211); TERM reaching the group's members is our deliberate extension. CUTOVER CRITICAL | engine/src/process/signal.rs (P1), its tests | P1 | `targets()` unit tests: no pid reached twice for TERM with the group ours and not ours, KILL unchanged; a plant restoring the triple send fails them; a fake engine sees one TERM per process DONE (2026-12-19): `targets()` sends each PID once per rung (non-KILL: group plus setsid members while the group is ours, else pidfd plus other members; KILL preserved), coalesces members by `(pid, starttime)`, and the fake-engine test sees one TERM per process. |
| LS1b | LS1 after its first real-GPU run (GPU-QUEUE row 26): the chat check sends a reasoning budget of 0, and the VRAM-back check polls for 30 s | tools/smoke/** | LS1 | the self-test green; a plant (no wait) fails; row 26 rerun  DONE (2026-12-18): the tool fix is merged (PR #142); the row 26 rerun (GPU-QUEUE row 26b, 2026-12-18, phase1 590572ff with the PR #208 "loaded" fix) PASSED 12/12: prereq, port, config, start, chat, stream, cancel, unload, vram_load, vram_card, vram_back, stop; earlier note: was in progress (lane B/C): committed on the lane branch; its merge waits behind telemetry |
| TR1 | echoed reasoning reaches the prompt: an assistant message's reasoning sent back by the client (chat `reasoning_content`, the Responses reasoning item, the Messages thinking block) is kept and rendered, as Python's frontend keeps it; found by LE4c's golden diff. Three halves: the IR field `ChatMessage.reasoning_content: Option<String>` (Python's key; `Some("")` kept; a hook), the translators (lane D) and the LE4 render emitting it (lane A). CUTOVER CRITICAL: prompt parity on multi-turn chats | engine/generate.rs (hook), api/{openai,anthropic,responses} translators, engine/basalt/render/** | LE4c | LE4c's golden TR1 group un-excluded and byte-equal to Python  DONE (PR #173 API half, #175 render half; status audit 2026-12-17); earlier note: was in progress (lane D, then lane A) |
| TR2 | document and file content parts, as Python handles them: the Messages block loop drops file blocks (basalt @ 0db0a4faa serve/frontend.py 790-814), other paths expand them into `<document>` text (frontend.py 217-241, serve/api/documents.py 52-70); today our translators refuse them. Both halves: the translators, and a `ContentPart` document variant (a hook) with the render's `<document>` expansion | api translators, engine/generate.rs (hook), engine/basalt/render/** | TR1 | LE4c's golden TR2 group un-excluded DONE (2026-12-19): Responses `input_file` data/text documents expand through `ContentPart::Document` and `document_frame`/`expand_documents` into the `<document>` prompt frame; both LE4c golden cases are un-excluded and pass. PDF/Office/file_url documents remain the Phase-3 follow-up. |
| TR3 | several text parts stay separate parts: Python's `_text_of` answers `TextParts`, the joined string carrying `.parts` (basalt @ 0db0a4faa serve/frontend.py 75-83, 86-102), and the Qwen4 encoder tokenizes each part on its own (serve/models/qwen4.py 41-42); our translators join them into one string | api translators | LE4c | LE4c's golden TR3 group un-excluded DONE (2026-12-19): tests pin that several text parts stay separate through the OpenAI/Responses/Anthropic translators into Qwen4 per-part tokenization, while Jinja keeps the joined string; the LE4c golden group passes end to end. |
| TR4 | the `developer` role passes through as Python passes it: our translators map it to `system`, so the late-system demotion catches it, while Python keeps `developer` and demotes only a literal `system` (basalt @ 0db0a4faa serve/frontend.py 557-560, 781-783); the Qwen4 encoder renders `developer` as a system turn. Where Python itself maps developer to system (frontend.py 685-686) the mapping stays | api translators | LE4c | LE4c's golden TR4 group un-excluded DONE (2026-12-19): tests pin the mappings: Anthropic keeps `developer` and Qwen4 renders it as a system turn; OpenAI/Responses map `developer` to system as Python does (`frontend.py` 685-686, `responses.py` 202); the LE4c golden group passes end to end. |

### Phase-3 lane D task table (MVP APIs: Anthropic messages, Responses)

The MVP lane-D rows are DONE, and so is the rest of Phase 3 (§5): its three remaining gaps closed on 2026-12-24 (#419-#421).

Lane D (started 2026-12-08, the user's go via the pool session). Ids and owned files agreed with the integrator; the
design note is lane D's. Reference: basalt @ 0db0a4faa. Engine-interface requests IR-1 to IR-4 are rows in
`docs/followups.md`.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| H1 | hook: LC1 request helpers `pub(crate)`, `pub mod anthropic; pub mod responses;`, api-layers rows; no logic change | openai/request.rs (visibility), api/lib.rs, tools/api-layers.toml (hook) | - | the whole suite green  DONE (PR #28) |
| LD7 | Anthropic (05x) and Responses (06x) conformance scenarios with Python mock goldens | conformance/scenarios/05*, 06*, conformance/golden/python/05*, 06* | LC4 | recorded with the LC4 harness against the Python mock  DONE (PR #39) |
| LD1 | Anthropic request -> `GenRequest`, and count_tokens | api/anthropic/{mod,request}.rs | H1 | ported Python request tests; translation goldens from `anthropic_to_messages`  DONE (PR #28) |
| LD1b | the LD1 corpus records and compares the grammar; an Anthropic tool without a description carries `""` | tools/ld1_fixtures.py, api/anthropic/request.rs, the LD1 corpus | LD1 | 16 red cases; the corpus changes only grammar fields  DONE (PR #41) |
| LD2 | Anthropic event writer and collector | api/anthropic/{events,collect}.rs | H1 | goldens from `anthropic_events` / `anthropic_collect` on scripted events  DONE (PR #32) |
| LD3 | Responses request half | api/responses/{mod,request}.rs | H1 | ported test_responses.py request tests; goldens from `input_messages` / `request_tools`  DONE (PR #33) |
| LD4 | Responses Assembler and collect | api/responses/assembler.rs | H1 | goldens from the Python `Assembler` on scripted events  DONE (PR #34) |
| LD0 | `routes::turn` `Format` as a per-answer writer (terminator, error frames, idle event, ordered collect) | server/routes/turn.rs and the `Format` impls (owner row moves at its PR) | LC2 | LC1/LC2 goldens unchanged  DONE (PR #37) |
| LD5 | `/v1/messages`, `/v1/messages/count_tokens` (+ `/v1/v1` aliases) | server/routes/messages.rs | LD0, LD1, LD2, LD7 | the 05x goldens  DONE (PR #54; with routes/error_map.rs, one Python-cited error table for Messages and Responses, and RouterHandle::stopping()) |
| LD6 | `/v1/responses`, `POST /v1/responses/{id}` 404 | server/routes/responses.rs | LD0, LD3, LD4, LD7 | the 06x goldens  DONE (PR #51) |
| LD8 | live request shapes, every string replaced before it is written | api/tests/data/{anthropic,responses}/live/** | LD1, LD3 | each translates as the Python does  DONE (PR #40) |
| LD-IR6 | Anthropic and Responses set `ReasoningSpec.thinking` as the Python's `thinking_on` (and a server default effort that means off) | api/anthropic/request.rs, api/responses/request.rs, their corpora | IR-6 | the IR-6 pins flip to the real value; corpora regenerate  DONE (PR #45) |
| LD-IR129 | the Anthropic mapper sets `stream_tools` = `bool(stream)` (anthropic.py 47) | api/anthropic/request.rs | IR-9 | truthiness cases  DONE (PR #49) |
| LD6b | the Responses route reports the engine's `reasoning_tokens` (IR-2); the IR-2 mark removed | server/routes/responses.rs | LD6, IR-2 | the 11 marked steps byte-exact, goldens unedited  DONE (PR #53) |
| LD0b | the driver holds stream headers until the prompt is counted (Python's `primed`, prompt.py 136-162) on chat, Responses and Messages (not completions), bounded by one queue beat (a declared deviation: Python is unbounded); a count-time refusal answers 400 before the headers. Round 2: a collected chat or completions engine death carries Python's restart hint while the router runs (`_died`, handler.py 449-451, 876-877), bare while stopping. BLOCKS CUTOVER | server/routes/turn.rs, a util.rs hook | LD5, IR-11 | overflow is 400 before the headers per route; normal streams byte-unchanged; the bound path  DONE (PR #77): headers wait for the first event, bounded by the beat left; only a ValueError (the count's refusal, the Basalt ERR line, a request fault) is refused before them; everything else rides the stream as primed holds it |

### Phase-4 task table (after the MVP cutover)

**Lane claims (read before starting any Phase 4 row).** A row marked CLAIMED is being worked by the named session in the named worktree. Another orchestrator (a Claude session or an opencode/DeepSeek run) must not start, redo, rebase or edit that row's files or worktree; ask the user, or leave a note for the claiming session, instead. Claims as of 2026-12-20: P4.9, P4.10 and P4.11 are CLAIMED by the session `p4-api-ops` (branch prefix `p4/api-ops-*`, worktree `.claude/worktrees/p4-api-ops-895207`). P4.3 (ERNIE) and P4.4 (GLM) were claimed by `p4-ernie-glm` and released the same day when the user deferred the model families to `docs/modular-plan.md` (their WIP stays on branches `p4/ernie` and `p4/glm`). The other open worktrees under `flowtilla-wt` (`p4-disk-parking` for P4.7) hold uncommitted work from an earlier lane: leave them untouched until the user assigns them. The `p4-api-ops` worktree's earlier work for P4.9-P4.11 is saved as one WIP commit on branch `p4/api-ops` (not pushed) and is the claiming session's reference. A claim ends when the row's PR merges or the user releases it.

Phase 4 is the remaining parity scope in §5: vision beyond the MVP set, the other model families, disk parking, the web UI pages, the three router operations, and more engine profiles for the generic adapter. The MVP cutover is live, so the rows start in parallel where their files do not overlap. Status is recorded at the end of each row.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| P4.1 | vision beyond the MVP set: the external vision sidecar (`--vision cpu` or a GPU number), remaining media codecs and their documented limits | engine/basalt/vision/**, engine/basalt/backend/session_run*.rs, server setup/facts; vision tests and fixtures | MV1b, LC5b | sidecar modes start, stop, encode through the fake and drop under lazy loading; codec/refusal cases match Python; real-model check via GPU-QUEUE  DONE in code (2026-12-21, session `p4-media-profiles`, archived): #313 (count_tokens refuses media), #315 (Pillow image-decode wording, PFM), #314 (documents on chat, Anthropic and Responses; `docs/media-limits.md` lists what is refused) and #352 (both media golden generators moved to `tools/`, pinned and registered at v0.10.0; data unchanged). Left: the real-model GPU check (the recipe in #352's description), run by the orchestrator in a quiet window |
| P4.2 | Gemma 4 model family: pack recognition, renderer/dialect, reasoning and tool-call parsing, caps | engine/basalt/pack/dialect.rs, models/gemma4_*.rs, server/basalt_kit.rs, tests/data/gemma4/** | PK1, MF1 | render/parser goldens against Python; boot/generate through a synthetic pack  DONE (2026-12-21 check): code merged in #228; the Python-made render/parser corpus and its Rust tests merged as #249 (21 render cases, 46 parser cases, from Basalt v0.10.0), with the parser fixes it found. Left for T4.0: a tokenizer corpus (no Gemma 4 pack on this machine) |
| P4.3 | ERNIE 5.5 Flash family: Baidu renderer, `<ernie:think>`, tool-call XML and forced-call behavior | models/ernie55_*.rs, server/basalt_kit.rs, tests/data/ernie55/** | PK1, MF1 | render/parser goldens against Python; forced-call cases  DEFERRED (2026-12-20) to `docs/modular-plan.md` (T2.7, the dialect registry's acceptance port; T4.1); the stopped lane's ERNIE-only commit is parked on branch `p4/ernie` |
| P4.4 | GLM-5.3-Flash (glm5next) family: Jinja render, role tokens, tool calls and stop texts | models/glm5next_*.rs, server/basalt_kit.rs, tests/data/glm5next/** | PK1, MF1 | render/parser goldens against Python; image/video gates  DEFERRED (2026-12-20) to `docs/modular-plan.md` phase 4 (T4.2), as a dialect module on the registry; the stopped lane's GLM-only commit is parked on branch `p4/glm`. Code merged as T4.2 (#403, #408, in `main` with checkpoint 17). GPU check passed 2026-12-24 (Basalt 0.11.0, Unsloth UD-IQ1_S converted to a pack, one card, checkpoint 17's router): chat, reasoning, a tool call and its result, a forced call and streaming all answered correctly |
| P4.5 | Hy4-flash family: Jinja suffix, tool calls, effort `no_think`, image/video tags | models/hy4flash_*.rs, server/basalt_kit.rs, tests/data/hy4flash/** | PK1, MF1 | render/parser goldens against Python; vision-tag cases  DEFERRED (2026-12-20) to `docs/modular-plan.md` phase 4 (T4.3) |
| P4.6 | Inkling 2 family: Jinja block replies, block reasoning, minimal/none effort and forced-close ban | models/inkling2_*.rs, server/basalt_kit.rs, tests/data/inkling2/** | PK1, MF1 | render/parser goldens against Python; effort and forced-close cases  DEFERRED (2026-12-20) to `docs/modular-plan.md` phase 4 (T4.4) |
| P4.7 | disk parking: the on-disk conversation/model-cache park, spill and restore path under `--conversation-cache-disk-mib`/`--conversation-cache-dir` | engine/basalt/cache*, basalt/backend/folders.rs, server main.rs cache wiring; cache tests | CC1, PK2 | spill/restore and disk-budget cases match the Python cache tests after restart and swap  DONE in code (2026-12-21, session `p4-api-ops`), live with checkpoint 15: #372 (S1: start-up refuses a model whose conversation folder another model uses, per replica, pool `gpu-N` folders and placements included; a zero-budget folder is never refused) and #371 (S2+S3: the v0.10.0 conversation-cache figures in `/metrics`, decisions, page-lock and disk tier; the `conversation-cache-disk-queue-mib` option test). The audit found P4.16 |
| P4.8 | web UI pages and state stream: stats page, `/web/*` assets, `/fonts/*` and `/api/state/stream` | server/src/routes/{web,ui_state,status,body,logs}.rs, server/web/**; web tests | TM5, TM5b, TM10 | pages/assets/state stream match Python; auth, client cap and heartbeat cases; web tests  DONE (2026-12-21, session `p4-api-ops`; live with checkpoints 14 and 15): merged #325, #332, #336, #347 (the v0.10.0 front end, rebranded), #354 (`/api/monitor` recording of chat, messages and responses into the in-memory ring, refusals included; `monitor` key, default on, and `--no-monitor`). #359 (`in_flight` counts the granted, generating requests, Python's `len(svc.live_reqs)`), #360 (the chat's docs/search 404 fix, with P7.2) and #365 (the Overview and `GET /api/events`, with P7.3) |
| P4.9 | `POST /v1/vram`: set a model's VRAM reserve, queue while a request runs, return 200 or 202 with the router's reserve rules | server routes/control, router reserve API/effects; HTTP tests | B3/C1, PK2 | reserve applied, queued and re-applied after restart; refusal cases  DONE, merged (#244 into integration, live since checkpoint 4; session `p4-api-ops`): Basalt 0.10.0's queue (202 `pending`/`replaced` while a holding turn runs; new turns wait until the engine has answered the VRAM command, `Event::VramApplied`), `null` = the start's reserve (bare `VRAM`, nothing re-applied), every loaded model with `models` rows (shown first, incapable models an `error` row and untouched), asleep/loading figures kept for the wake/load. Gaps: the `ok` body carries no engine figures and an engine failure cannot change the answer (the route answers before the engine op); pool `replicas` rows and the `/v1/status` vram state are not ported |
| P4.10 | `POST /v1/answer_now`: end a running request's thinking by request id or session through the backend soft-stop path | server routes/turn or control, router/actor answer_now; HTTP tests | LD0b, P0a | request-id and session lookup; 404/409/200 cases; one soft stop reaches the engine  DONE, merged (2026-12-20, session `p4-api-ops`, #246 into `integration/2026-12-21`): `routes/live.rs` (port of `serve/live.py`), entries opened before the join on chat/completions/messages/Responses with `X-Request-Id`; the per-request `AnswerNow` flag the Basalt sink passes to the Shaper; the soft-stop door (`TokenSink::wants_stop_soon` -> `Input::StopSoon`, one STOP/BSTOP per pass), which also lets the thinking-budget soft stop reach the engine (Python parity, a live behaviour change: canary before the live roll). Gaps: the live state is delta-driven and monotone (Python recomputes it per token); `thinking` is the mapper's value; the openai_child backend ignores the flag. Fix #284 (2026-12-20): a soft-stopped pass's engine `cancel` finish was read as a client cancel, so a `reasoning_budget` request answered 503; now a delivered soft stop with no client cancel, hang-up or hard stop counts as a drained pass (Python `serve/service.py` L88, L415-416, L569-570), solo and batch tests |
| P4.11 | `POST /v1/trace`: flight-recorder trace dump with 200 path, timeout and 409 responses | engine trace ring/config, server routes/control; HTTP tests | P1, config trace flags | path/504/409 behavior and ring bounds match Python  DONE, merged (branch `p4/api-ops-trace` into integration, in main; session `p4-api-ops`): `Backend::trace` seam (default Unsupported) and `POST /v1/trace` with Python's 200/409/503/504 (500 for other engine errors), tested through the fake. Corrected 2026-12-22: until #379 (P4.16 C4, `BasaltBackend::trace` on the session side command, live with checkpoint 15) every real engine answered `/v1/trace` with the trait default's 409, so the route only worked against the fake. The gap as first recorded: the Basalt engine's `TRACE` command (wire.rs + session pump) and `--trace-ring` under `--debug` (argv/config) are not ported, so a Basalt model answers the engine-without-trace 409; the ring bounds are engine-side and come with that hook |
| P4.12 | more engine profiles for the generic adapter: profiles beyond the built-in llama-server, vLLM, SGLang and Maya profiles | engine/openai_child/profile.rs, config/profiles/*.json, profile tests/goldens | LB1, LB2 | argv/env goldens and a boot smoke per new profile  DEFERRED (user, 2026-12-21): new engine profiles are added when a need for that engine comes; Python ships none to port, so each needs its engine's own source |
| P4.13 | Muse Glimmer 1.5 family (`museglimmer`, Basalt v0.10.0): pack recognition, the `museglimmer` pre-tokenizer, Meta's chat template (date line, `{% generation %}`), replies to `self`/`user`/`commentary`/tools (`<atem:function_calls>`), efforts low/medium/high/xhigh, image/video facts under `--vision dynamic` | engine/basalt/pack/dialect.rs, engine/basalt/render/museglimmer.rs, engine/basalt/vision/prompt.rs, engine/shaping/{close,shaper,parse_seam}.rs, models/museglimmer_dialect.rs, models/bpe.rs, models/jinja.rs, server/basalt_kit.rs, server main.rs; tests/data/museglimmer/** | PK1, MF1 | render/parser/tokenizer goldens from Python (`tools/museglimmer_fixtures.py`); boot check with the NVFP4 pack  DONE (2026-12-19): merged #223 (0e617a6b); serving live on :8000 as `muse-glimmer-1.5` since 2026-12-19, replacing both Qwen3.8 entries |
| P4.14 | Basalt v0.10.0 PMATCH `:turn` entries: the wire read and the slot pick's `own_turn` rule (`process_slots.py` `_meet`/`pick_slot`); without it every follow-up turn on a 0.10.0 engine fails with "PMATCH N not understood" | engine/basalt/wire.rs, engine/basalt/session/{board,batch,batch_meet,batch_admit,batch_solo}.rs; tests/data/basalt_pmatch_turn/** | P4.13 | read and pick goldens from Python (`tools/pmatch_turn_fixtures.py`); 3-turn GPU check with the cached prefix reused  DONE (2026-12-19): merged #224 (ecb6654e); unported 0.10.0 change that matters: `ERR context_kv_room` answered as an engine error, not Python's 400 |
| P4.15 | eager start-up load vs re-place: a re-place right after the start-up load read as a boot failure (exit 1, seen live 2026-12-19); `Model::loads_done` on the Metrics row tells a finished load from a failed one | router core/{state,types}.rs, schedule/swap.rs, views.rs; server main.rs | #222 | router and server tests with plants; live restart under the same sequence  DONE (2026-12-19): merged #226 into `main` (b0e71001), live since 2026-12-19 |
| P4.16 | `POST /v1/cache/clear` (new in Basalt v0.10.0): the route, the router's fan-out to each engine and the engine's `CACHE CLEAR` control line, answering `{conversations, ram_mib, disk_conversations, disk_mib}` with the own-page gate (`serve/router.py::Router.clear_cache`, `serve/engine/process_control.py::ProcessEngine.clear_cache`) | engine basalt control, router, server routes | P4.7 S1 | Python's `test_cache_clear.py` cases and the `test_process_run.py` clear case, as goldens  DONE in code (live with checkpoint 15; a live check against the real engines is pending): #369 (C1+C2a: the `CACHE CLEAR` wire, `Backend::clear_cache`, the fake, Python goldens), #374 (C2b: `BasaltBackend::clear_cache` on a session side command), #377 (C3: `POST /v1/cache/clear`, the router seam and Python's fan-out) and #379 (C4: `BasaltBackend::trace` on the side command, which makes `/v1/trace` real, see P4.11) |

### Engine upgrade track (EU; interleaved, user 2026-12-20)

Why (2026-12-19): the Basalt 0.10.0 engine changed one reply format (PMATCH `match:held:turn`), and Flowtilla found out
only when a follow-up turn failed ("PMATCH 4 not understood"); nothing at launch said the engine spoke a newer
protocol. Today the live wrapper pins each model to an engine build (Muse Glimmer on 0.10.0, the rest on 0.7.2), so
moving DeepSeek or Qwen4 to a newer engine means checking every Basalt change in between. This track makes that a
pipeline. It is its own table, not a numbered phase: it is not parity work, it should not wait for phase 6, and phase
6's upstream engine PRs ship through it. EU1-EU3 are independent and start first.

Stages: (1) detect: re-run every golden generator against the new tag and diff `serve/`; (2) port the must-port
changes before any model moves; (3) gate: the router refuses an engine newer than the version its wire reading is
verified for; (4) canary: one model on the new engine on a spare card, checked and compared against the current
engine; (5) promote one model at a time, rollback ready; (6) watch, then the next model.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| EU1 | `engine-delta`: given the pinned Basalt commit and a new tag, run every `tools/*_fixtures.py --check` with `$BASALT_REF` at the new tag (a changed golden is a behaviour change to port), diff `serve/` and classify each changed file as wire/protocol (must port before use), shared behaviour (port soon) or per-model dialect (port only for served models); write a report with one task line per must-port change | tools/engine_delta/**, tools/tests/test_engine_delta.py | - | self-test on a synthetic pair of reference trees (one wire change, one dialect change, one shared change, each classified right); a run of 0db0a4faa -> v0.10.0 lists the PMATCH `:turn` change as must-port  DONE (2026-12-20, branch `eu/eu1-delta` into integration/2026-12-21): `tools/engine_delta/engine_delta.py --tree DIR --old REV --new REV --served NAMES --out R.md [--json R.json] [--gen-args NAME=ARGS]`; wire files compared move-aware with wire words read by the Python tokenizer (docstrings and comments excluded); served dialects by stem, prefix and import closure; generators reported unchanged / changed / broke / needs arguments / failed, with wrote-files; output scrubbed of local paths. On 0db0a4faa -> v0.10.0: 9 must-port engine files (process_slots.py carries `:turn`), 4 served dialect files (qwen.py through qwen4), goldens 6 changed, 8 broke (the reference API moved), 3 need pack arguments; the full report is EU6's input |
| EU2 | engine version gate: the Basalt adapter reads the engine's version at launch and refuses one newer than the version its wire reading is verified for (a clear startup error naming both versions), unless the model sets an explicit allow-unverified override; reply words the wire reader does not understand are counted per model on `/metrics` and logged with the line, so a missed change shows on the first request | engine/basalt/wire.rs, engine/basalt/backend/**, server main.rs, config schema (the override key) | - | refused-newer and allowed-with-override tests; an unknown reply word is counted and logged, not only an error; a plant per rule. PR2 (the wire profile): inside the verified range the reader is strict (it accepts every known form of a word and never skips an unknown one); a `WireProfile` built at READY from the engine version and the INFO flags (`pmatch_turn`, `context_kv_room`, `media_cache`), the verified ranges kept in one file; codec chosen by a protocol id, not the raw version (below 0.10 incl. the fake's 0.0.1 -> v07, 0.10.x -> v010, newer -> the gate's refusal unless overridden, no `engine=` word -> the newest codec with a warning naming the model, shown on `/metrics` beside the not-understood counters); the override per model and shown on `/metrics`; separate codecs only where one word means different things in two versions  PR1 DONE (2026-12-20, session `engine-upgrade`, branch `eu/eu2-gate`): the gate (`VERIFIED_ENGINE_VERSION` 0.10.0 in wire.rs, refusal names both versions and the override, the refused child is stopped), `allow-unverified-engine` model option, the per-model `not_understood {malformed, unknown_word}` counters on `/metrics` (one classifier, counted once per line before and after READY, summed over replicas, kept across respawns). PR2 DONE (2026-12-20, branch `eu/eu2-wire-profile`): `basalt/wire_profile.rs` holds the one table of verified ranges (v07 below 0.10.0, v010 = 0.10.x) and `select()`; the profile is built at READY, a v07 engine's PMATCH `:turn` is malformed (the live 0.7.2 binary carries no `:turn` literal), `ERR context_kv_room` is accepted on every profile (the live 0.7.2 fork sends it), no version -> the newest protocol with a warning (`fallback`), newer than every range -> refused unless `allow-unverified-engine` (then `unverified`); /metrics shows `wire_profile` and `allow_unverified_engine`. Codecs were not split: no word means different things in two versions today |
| EU3 | per-model engine binary: an `engine-bin` key in a model's config entry (falling back to the server's `--engine-bin`), shown per model on `/metrics` and `/props`, so moving a model to another engine is a config change; retires the live wrapper's per-model cases | config schema/cli, server main.rs (launch), telemetry assemble | - | precedence tests (model key over server flag); the launched argv names the model's binary; the row shows it  DONE (2026-12-20, branch `eu/eu3-engine-bin` into integration/2026-12-21): `engine-bin` is a model option (config `engine` section or an entry; the entry wins), resolved against the config folder unless it is a bare name (PATH lookup); the model's value beats the command line's `--engine-bin` (an info line says so), refused when blank or on a non-Basalt entry; `/props` and the `/metrics` engine block carry `engine_bin`. Retiring the live wrapper's per-model cases is a live-config change left to the user |
| EU4 | canary script: reserve a spare card through the card holds, boot a test router on a spare port with one model on the candidate engine, run the smoke checklist (`tools/smoke/basalt_smoke.sh`), a 3-turn conversation with cached-prefix reuse, a tool call, an image, and the vision status fields; the same prompts at temperature 0 on the current engine compared on token counts, finish reasons and event shapes (not text: decode is not deterministic, MV1b); tok/s, TTFT and prefill against the current engine with a regression threshold (default 10%); a pass/fail report | tools/canary/** | EU3 | a dry run against the fake engine; a planted regression (slower decode, a dropped tool call) fails the report  DONE (2026-12-20, session `engine-upgrade`, branch `eu/eu4-canary`): `tools/canary/upgrade_canary.py` (doc: tools/canary/UPGRADE.md) reserves the card through the card holds (clear-wait on reserved_by, residents and free memory; re-reserves after a router restart; releases on every exit), runs the smoke checklist, checks the current then the candidate engine on the same card (3-turn conversation with cached-prefix reuse, a streamed and a non-streamed tool call, an image, the vision status fields, 4 temperature-0 prompts compared on token counts, finish reasons and stream event shapes, perf medians with a per-run nonce) and writes report.md/report.json (exit 0/1/2); dry run and tests against `fake_flowtilla.py` and a fake router, with planted regressions (slower decode, a dropped tool call, a changed finish or event shape, a never-ready candidate). The real-GPU run is the EU6 catch-up's |
| EU5 | promotion and rollback: the runbook for moving one model (EU3 config change, restart, keep the old binary) and rolling back in one step; an automatic rollback signal after promotion (a boot failure, or the EU2 not-understood counter rising) that the live alert hook can act on | docs/cutover/engine-upgrade.md, server telemetry (the signal) | EU2, EU3, EU4 | a rehearsal on the test router: promote, plant a failure, roll back; the signal fires on the plant  DONE (2026-12-20, session `engine-upgrade`, branch `eu/eu5-rollback`): runbook docs/cutover/engine-upgrade.md (before, promote one key, watch, roll back in one step, version gate); the signal: `rollback_signals` on /metrics and `GET /v1/rollback_signals` (answers during start-up too) - boot_failed (a start-up refusal or a failed load, sticky until a load succeeds) and not_understood (the EU2 counters); `tools/canary/rollback_signal.py` (exit 1 signal, 2 router unreadable or stopped answering, 0 clean) and `tools/canary/rollback_alert.sh` (appends to a questions file and notifies on 1 or 2); rehearsal `crates/flowtilla-server/tests/eu5_rehearsal.rs` on the real binary with fake engines (baseline, a gate-refused promotion, rollback, an unknown-word promotion). A failed eager load of the config's FIRST model stops the server instead (exit 1): that case is the unit's own failure alert |
| EU6 | first run, the 0.10.0 catch-up: run EU1 for 0db0a4faa -> v0.10.0 and port what it lists that #223/#224 did not: `ERR context_kv_room` answered as Python's 400 (not an engine error), the union-schema tool-parameter decoding (`_decode_param`/`_tool_properties`), the slot hint (`prefer`), the slot-choice log line; the media-cache features (`ENCM`/`SVM1`) are listed with a decision (port or not) | as each item needs | EU1 | Python-made goldens per item; then EU4 on a model moved to 0.10.0  DONE (2026-12-20, session `engine-upgrade`): the record is docs/cutover/eu6-catchup-0100.md - EU1 delta 0db0a4faa -> v0.10.0; items A (#258), B (#251), C and D (#261) ported with Python-made goldens, the wire profile (#265); media cache not ported (opt-in, a pure optimisation); EU4 canary on card 0, Qwen4 0.7.2 vs 0.10.0 (q4 build): PASS, compare 4/4, decode +4.7%; promoted live (EU5) with no rollback signal. Gap: the canary ran with vision off, so image was not exercised (follow-up). Later 0.10.0 ports found live, each with Python-made goldens and live with checkpoint 15: #381 (a non-strict tool's parameters are opened in the grammar, Basalt #1795; without it Qwen4 and Glimmer looped on identical tool calls), #383 (DeepSeek drops DSML parameters that have no invoke when tools are offered, Basalt #3119, for DeepSeek's 0.10.0 move) and #386 (`logit_bias` values as `%.9g` on the engine line; `g` rounded -99.99999 to -100, a ban) |
| EU8 | launch-flag probe: wire the ported `--list-flags` probe (`engine/basalt/probe.rs`, Python `serve/config.py` `engine_flags_of`) into the Basalt launch so the argv follows what each engine binary supports; today `server/main.rs` passes `None` to `BasaltBackend::new`, so production never probes and the live engines run without `--grammar on` although the 0.7.2 binary supports it (found 2026-12-20 by the modular-plan review) | server main.rs (`basalt_backend`), engine/basalt/{probe,argv}.rs | - | the launched argv carries `--grammar on` for an engine that lists it and not for one that does not; the binary is probed once per distinct path with a timeout; `Err(NoFlagList)` refuses the model with a named error, `Ok(None)` (cannot run, timed out) starts unchecked with a log warning and an "unchecked flags" mark on `/metrics`; `check_engine_flags` wired too; launch tests with a fake engine with and without `--grammar`; canary on the live models before the live roll (the argv changes). The modular plan's T2.5 and T3.1 wait for this row  DONE (2026-12-20, session `engine-upgrade`, branch `eu/eu8-flag-probe`): each distinct engine binary is probed once with `--list-flags` (30 s timeout, its own process group, killed whole on timeout); Checked -> `check_engine_flags` on the file and command-line words and the known set handed to `BasaltBackend::new`; NoFlagList -> that model refused with a named error; Unchecked -> a warning and `flags_checked: false` in the facts and on `/metrics`. The live roll (and its canary) is the user's: on the live 0.7.2 engines the launched argv gains `--grammar on`, `--more-samplers on` when set, and `--gap-warnings`/`--trace-ring` with `--debug` |
| EU9 | parity tooling: one reference-pin file every `tools/*_fixtures.py` reads (today about 25 scripts each name their own commit); one golden runner (`--ref <tag> [--check] [--family X]`); a manifest listing, per golden, the Python symbols it exercises and the Rust module that owns the port; EU1's `engine-delta` reports changed Python symbols (function bodies hashed at the old and new refs) with their Rust owners, which survives upstream file splits; new and touched Rust code cites `serve/x.py::Symbol`, not line numbers (the roughly 2,400 existing line citations stay) | tools/goldens/**, tools/basalt-ref.toml, tools/engine_delta/** (with EU1) | EU1 | every fixture script reads the pin; `--check` against the pin passes; a planted change to a Python function is reported with its Rust owner; a pure file move reports no symbol change  DONE (2026-12-20, session `engine-upgrade`): A - `tools/basalt-ref.toml` pins and `tools/goldens/run.py` (#274); B2 - `engine-delta` symbol reports (#278); B1 - the manifest's Python symbols and Rust owners with `--verify-manifest` (#283); C - the `cite` step in `tools/check.sh fast`: an added Rust line may not cite `serve/x.py` by line number (use `serve/x.py::Symbol`); pure moves and copies of existing text are exempt, the existing line citations stay until touched |
| EU10 | wire tap and replay corpus: a `--wire-tap` option records an engine's real stdin and stdout per model; transcripts are stored per engine version under `tests/data/wire/<version>/` and replayed through the wire reader and the session state machines, asserting no line is left not understood. The only check that covers the C++ emitter (Python goldens could not have caught PMATCH `:turn`); part of every promotion (EU4/EU5) | engine/basalt/backend (the tap), tests/data/wire/**, a replay test | - | a transcript from 0.7.2 and one from 0.10.0 replay clean; a planted unknown word fails the replay; the tap is off by default and costs nothing when off  DONE (2026-12-20, session `engine-upgrade`): step A merged (the `wire-tap` option and tap, `tests/wire_replay.rs`); the canary's `--wire-tap` (#279) captured real transcripts on a spare card from its synthetic probes only - `tests/data/wire/0.7.2/canary-qwen4.wire` (the live 0.7.2 fork) and `tests/data/wire/0.10.0/canary-qwen4.wire` (0.10.0 + Qwen4) - which replay clean; a planted unknown word and a v07 `:turn` each fail the replay naming file:line |
| EU11 | parse PMATCH once, typed: `EngineLine::Pmatch` carries `{ matched, held, turn }` entries and `SlotBoard` takes them; delete the re-serialising in `batch_meet.rs` (`pmatch_fields`) and the second string parser in `session/board.rs` (the stricter one that broke on `:turn`); fold the turn flag into each slot's match value instead of the parallel `turns` list. Small; before EU2's second PR | engine/basalt/{wire,session/board,session/batch_meet,session/batch*}.rs | - | the existing PMATCH goldens (`tests/data/basalt_pmatch_turn/**`) pass unchanged; no string round-trip left; a plant per rule  DONE (2026-12-20, session `engine-upgrade`, branch `eu/eu11-pmatch`): wire.rs parses each PMATCH word to `Result<PmatchEntry, word>`; `SlotBoard::apply_pmatch` reads only the first `batch` entries (a malformed word past the batch is no longer an error, as Python's `_meet`), refuses at the first bad entry inside the batch with the raw line, corrects held only for idle slots; the `:turn` flag is folded into each slot's `SlotMatch`; the string round-trip (`pmatch_fields`) is gone; the Python goldens pass unchanged through the real wire path |
| EU7 | (phase 6) versioned wire handshake: engine and router agree a protocol version at launch; replaces EU2's version gate with an exact contract; the engine half lands upstream in Basalt first | engine/basalt/wire.rs + an upstream Basalt PR | EU2, phase 6 | handshake match/mismatch tests; the upstream PR merged  PLANNED |

### Phase-6 task table (beyond parity; user 2026-12-20)

Phase 6 (§5 row 6) as tasks. Every piece sits behind a switch that is off by default, so the Python rule stays the
default and the parity and scheduling tests stand. Card sharing (P6.1-P6.3) was pulled forward on 2026-12-20 at the
user's request, so the coders can use Qwen4 beside Glimmer on card 0 without a swap (73 swaps in one evening on
2026-12-20 under the ported S4 rule). The modular plan ([modular-plan.md](modular-plan.md)) does not track phase 6.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| P6.1 | card sharing: two models share one card iff both set `vram-budget-mib`, their cards are known, no third model is on the card, and budget A + budget B + `vram-reserve-mib` fits the card's NVML total (live free covers the one not loaded); otherwise S6 unchanged, so growth past a budget means a swap, never a failed start. Basalt has no per-process VRAM ceiling: the rule guarantees only the start and each model's `--kv-pool` floor. Switch `card-share` (needs `co-resident`), off by default; `kv-pool` takes a token count or `"full"` (the 0.7 bool rendered `--kv-pool off`, which 0.8+ refuses). Over budget: a log line and `over_budget` on `/v1/cards`; no engine killed. Design `docs/card-share-design.md` | router choice/schedule, config schema, server startup wiring | S6, T4/T5 | every S6 test unchanged with the switch off; share, refuse and grew-past-budget cases; kv-pool values  DONE, merged (#298, 2026-12-20): budgets Glimmer 48,000 MiB, Qwen4 44,000 MiB on card 0 (97,887 MiB), Glimmer KV fp16; kv-pool now reaches the engine launch words. Not fixed (documented in `docs/card-share-design.md` and #298): two models per card at most; a queued third model is read by the union of its placements (cautious); the reserve is read from the first model; the older `cards_of`/`load_of` recursion for a resident with a stale pick (`docs/followups.md`, P6.1) |
| P6.2 | GPU check and live roll of card sharing on card 0: Glimmer and Qwen4 loaded together under their budgets (Qwen4 with `--gpu-plan kv.per_token`), both answering while the other runs, then `card-share` on live with a 30-minute watch; rollback = switch off | live config only | P6.1 | `/v1/cards` shows both residents; no rollback signal  DONE (2026-12-21): card sharing went live with checkpoint 10 on card 0, then moved to card 1 (DeepSeek on card 0) at the user's request; live since 02:03Z with `config-share1.json` (Glimmer 48,000 MiB, `kv-pool` 1,000,000, 8 slots; Qwen4 45,000 MiB, `kv-pool` 300,000). Since 04:31Z the live config is `config-boost.json`: DeepSeek prefers a split on both cards (see P6.7), and card 1 holds Glimmer and Qwen4 whenever DeepSeek is on card 0 alone |
| P6.3 | measure card sharing live for a day: `over_budget` count, swaps per hour against the 2026-12-20 baseline, coder throughput with Qwen4; then decide Glimmer KV int8 with that evidence (deferred from P6.1: it changes the coders' model output) | none (measurement) | P6.2 | numbers written into this row  STOPPED (2026-12-21): the layout it measured is gone. Card 1 now holds NemoChonk (budget 55,000 MiB, the coder since 2026-12-21), and Glimmer (48,000) or Qwen4 (45,000) swap with it instead of sharing. Glimmer KV int8 is moot while Glimmer is not the coder |
| P6.4 | swap victim and ordering as one pure function in the router core, weighing the conversations a swap would lose (`CONV`, the slot table); the ported S4/S5 rule is its default | router schedule/swap | P6.1 | existing scheduling tests pin the default  DONE, merged (#309 into integration, live with checkpoint 11 on 2026-12-21): `crates/flowtilla-router/src/swap_policy.rs`; R1.5 step 2's busy pick and S5's ordered olds go through it; the router's tests are unchanged and pass (924/924) |
| P6.5 | a second swap policy behind a switch: fewest cached conversation tokens lost, with a fairness bound; replay the 2026-12-20 swap events (`FLOWTILLA_EVENTS_DIR`) for the swap count it would have made | router schedule/swap | P6.4 | per-branch tests; the replay count  DONE, merged (#324, live with checkpoint 12, off by default): the `fewest-tokens` policy behind `swap-policy`/`swap-fairness`, a router book of each slot's cached tokens, and a fairness streak. Replay of the 2026-12-20 events (282 demands): 254 real swaps; simulated, the ported rule gives 214 and fewest-tokens 218, with only 28 real choices, so the swaps are layout-driven. The `cards_of` recursion fix is #323 |
| P6.6 | live trial of P6.5 for a day against the baseline (swaps per hour, latency); keep or roll back | live config only | P6.5 | numbers written into this row  DONE, measured (2026-12-21): no effect on this layout. Every card-1 swap has exactly one valid victim set (card 1 is 97,887 MiB; no two of Glimmer, Qwen4 and NemoChonk fit beside the third), and DeepSeek has card 0 to itself, so `ported` and `fewest-tokens` decide identically on every demand. Baselines: 0.56 swaps/h before NemoChonk; Glimmer<->NemoChonk swaps wait ~9 s median. The user kept `ported` and declined creating choices. The report script stays in the swap lane's notes for a future layout |
| P6.7 | re-place and shrink, reload-based (router plan step 7, early piece): an idle model on a worse placement moves back after `replace-grace`; a multi-card model whose cards a newcomer takes moves to a smaller free placement instead of unloading. Ends and reloads the engine, so its caches drop | router replace.rs | - | replace tests  DONE (live; last fix #226). Live since 2026-12-21 04:31Z with `replace-grace: 60` and DeepSeek placements [split on all cards, card 0]: a coder's request shrinks DeepSeek to card 0 (the swap waits for running turns, rule T13 step 5d), and an idle DeepSeek grows back. Split runs ~168-255 tok/s against ~50 on one card. Extension merged: #344 "drain, then re-place" (`replace-drain`, off by default, bounded by `replace-drain-wait-s` 300, with a back-off; a busy model drains, then reloads on its preferred placement), plus the root fix of the repeated shrink log line. It goes live with checkpoint 13, when the orchestrator turns it on (user, 2026-12-21). The restart watcher used earlier is retired |
| P6.8 | grow/shrink a loaded model in place, without a reload (router plan step 7): add or drop cards of a running engine, with the cache rule (the KV of the conversations on a card moves or is dropped in a stated order). Needs Basalt support upstream first | router, engine adapter | P6.7, an upstream Basalt PR | benchmark of the gain; plain path as fallback  NOT PLANNED (user, 2026-12-23): a reload is good enough. Measured on Basalt 0.11.0 with DeepSeek (stock): ready again in 21-25 s; one card 163.2 tok/s (one run), peer 212.9 and split 218.2 (means of two runs each). On 0.10.0 conversations came back after a reload in all four moves tried, one run each. A running Basalt engine cannot change its cards in place; the upstream proposal (jesdga95/basalt#4312) covered only peer mode, while DeepSeek runs split on two cards, and we closed it on 2026-12-23. P6.7's reload-based moves stay as the way to grow and shrink. In `main`: #396, the replace.rs cache-rule comment (what a reload keeps) |
| P6.9 | cold-start split across free cards (router plan step 6) | router choice | - | benchmark; plain path as fallback  DONE by placement order (2026-12-21, #348, test-only): rule R1.5 takes the first group with a free candidate, so [split on all cards, card 0] cold-starts split when both cards are free; P6.7 shrink, grow and drain complete the lifecycle. Live: 18 cold split loads, median 24.9 s against 26-27 s on one card. A split across a free subset of 3+ cards is out of scope on this box. The tok/s benchmark (recipe in #348) waits for a GPU window |
| P6.10 | a job kind for non-LLM GPU work placed by the same card choice (router plan step 8) | router, server | - | placement tests  DONE (2026-12-22, session `p6-swap-policy`; was IN PROGRESS from 2026-12-21): user answers: the jobs are upscaling and image/video, embeddings and ASR, and benchmarks and training; a job takes only a free card or one whose model is idle, never evicting a busy LLM; a job takes the whole card for now. Slice 1, placed holds behind `--placed-holds` (off by default): `POST /v1/cards {"place": {"cards", "wait-s", "max-s"}}` joins a FIFO, the router picks a free or idle card, then today's booking takes over; `wait-s` bounds the queue (409 on expiry), `max-s` bounds a granted hold (released, never killed), a 3600 s default bound for a waiting place with neither. Slice 1 DONE (#373, live with checkpoint 15, off by default). Slice 2a DONE (#391): router-started embeddings services behind `--services` (off by default, needs `--co-resident`), placed on a free card, beside a budgeted LLM when the card-share fit allows, or on cards whose residents are all idle; never evicts or drains a busy LLM. Slice 2b DONE (#397): speech-to-text services (whisper-server) and `POST /v1/audio/transcriptions`; without a service, `/v1/embeddings` and `/v1/audio/transcriptions` still answer 501. DONE (2026-12-22): slices 1, 2a and 2b, live with checkpoint 16 (#398), off by default. Beyond parity (Python has no counterpart) |
| P6.11 | router-side conversation flush before an engine stops (user 2026-12-21): when the router ends an engine for a restart, a shrink, a swap or an unload, the conversations it holds in VRAM and RAM reach disk first, so a restart costs only time. Basalt does this itself at exit when its disk tier is on; the router waits for that write (see the live finding below) and, for an engine that has no such write (the generic OpenAI-child engines: llama-server slot save/restore, and others as their profiles allow), asks the engine to save each live conversation through its own API, or records that it cannot. Live finding 2026-12-21: during the router stops at 05:43Z and 05:55Z no conversation was written although Basalt's disk tier was on; that Basalt-side fix is the swap lane's engine shutdown item | server engine supervision, engine/openai_child (per-profile save hooks), config | P6.7 | a fake engine with and without a save API: the router waits for the write within a bound, and a restart then reads the conversation back; the live check is a restart with a long conversation whose next turn reads its checkpoint  DONE in code (#407, in `main` with checkpoint 17): llama-server conversations are saved through its slot API before a stop and restored at the next start; vLLM, SGLang and Maya have no such API, which the log says once. Live check passed 2026-12-31 on checkpoint 24: Muse Glimmer 1.5 Q8_0 on llama-server (llama.cpp build 13844) as an extra live model on card 1, with placed holds on. A 5,406-token conversation was cached (5,405 tokens reused); an upscale batch's placed hold took card 1, and the stop saved it (`saved 1 conversation (slots 0; 5605 tokens) in 0.4s`); the next request restarted the engine, restored it in 0.1 s and reused 5,404 of 5,406 prompt tokens (47 ms prompt against 5.2 s cold). Finding corrected 2026-12-21: Basalt writes a conversation of at least `conversation-cache-min-tokens` to disk when its turn ends, so nothing is left to write at a stop; the real fault was the router's SIGKILL before QUIT on stop, fixed in checkpoint 12 (#333). Live check: after a restart, a 38.7k-token conversation came back 38,759 tokens cached. P6.11 stays for engines without such a write (the generic OpenAI-child engines) |
| P6.12 | grow over idle residents, generic (user 2026-12-21: "make sure this is generic such that any large model works similarly"): a BUSY model whose placements list an earlier group with more cards (split, peer, any number of cards) grows onto it when only IDLE residents stand on those cards: drain first (the #344 drain), then unload the idle residents through the idle-unload path, then grow. No model names in code or config; a per-model opt-out; one grower per event when two could take the same cards; hysteresis after a shrink. A request for an evicted model shrinks the grower back (rule T13 step 5d). Cost to the evicted model's next request: the grower's running turn plus its reload plus the evicted model's load (DeepSeek on this box: about 31-60 s median, 130-180 s p90) | router replace.rs, choice.rs, core/state.rs; config; server startup | P6.7, #344 | router tests with synthetic models and a plant per rule; live trial with a long idle bound  DONE (#367, merged 2026-12-21 as "grow-evict"; off by default, turned on live with checkpoint 14) |
| P6.13 | the RAM check must not refuse a load the engine can fit. The router remembers the most RAM a model ever held (`ram/needs.rs`, `max`) and requires it at the next load (`ram/room.rs`, rule R4.6), but Basalt sizes its RAM tier to the RAM that is free. NemoChonk holds about 53 GB on this machine, 46 GiB of it a spare copy of experts already on the card; capped at 16 GB it ran with about 3 GB. With 40 GB free, a reload after that measurement would be refused with 503 although it fits. This is the Python's rule too, so the fix is a stated divergence: an engine that sizes itself needs only its minimum, and an engine that does not keeps today's rule | router ram/{needs,room}.rs, engine facts, config if a stated minimum is needed | - | a load that fits only with a smaller RAM tier starts; a load whose engine cannot shrink is still refused before any parked model is ended; a capped live-engine check  DONE (#412, live in checkpoint 18, 2026-12-24). Evidence, Basalt 0.11.0 under a cgroup RAM cap (`basalt-bench`, conv / struct / prose tok/s, one run each unless noted): NemoChonk on one card 357 / 583 / 367 uncapped, 332 / 490 / 321 at 32 GB, 340 / 507 / 331 at 16 GB (two runs), every expert on the card and about 3 GB of RAM used; DeepSeek split on two cards 152 / 276 / 124 uncapped, 144 / 266 / 120 at 32 GB, 83 / 84 / 84 at 16 GB; DeepSeek on one card 107 / 210 / 87 uncapped, about 38 / 70 / 40 at 32 GB and 9 / 6.5 / 11 at 16 GB (two runs each), prompt reading 4,375 to about 740 and 600 tok/s. So every load here starts at 16 GB, but DeepSeek on one card is barely usable there. Design: a model whose engine sizes its RAM to what is free (Basalt) is let through when the full need cannot be made to fit but what is available, with this swap's credit, is at or above the floor, with a log line saying so; parked models are still ended first when ending them can fit the full need; other engines keep the Python's refusal |
| P6.14 | save the measured RAM needs. `ram::save_measured_need` has no caller outside the tests, so `Effect::PersistRamNeeds` is never emitted and `ram-needs.json` is never written (missing on the live machine); LC5a wired only the read and the file writer. After P6.13: saving today's figures would make a wrong refusal outlive a restart | router schedule/swap.rs, actor | P6.13 | a load writes the file; a restarted router reads the need back; a plant that drops the call fails  DONE (#416, live in checkpoint 19, 2026-12-24). A measured load saves through `ram::save_load_need` (nothing for an unkeyable replica or when its placement is not the active one); the start-up names each model's key (pack real path, size, model-wide launch words) when the pack is on disk. Read-back seen on live in checkpoint 23 (#430, 2026-12-26): at the restart three loads logged their saved need (DeepSeek on card 0 ~117852 MiB) and used it in the room check; the unmeasured-load WARN now prints once per load |
| P6.15 | card-share budgets per card (user 2026-12-23: measure DeepSeek in peer mode beside NemoChonk and make the router support it): `vram-budget-mib` takes one figure for every card or one per card (`{"0": 94000, "1": 40000}`), so a model on two cards can share only one of them; the share rule, the over-budget lines and `/v1/cards` read each card's figure | flowtilla-config sampling/schema/cli, router choice.rs, views.rs, core/state.rs, server book_settings, docs/card-share-design.md | P6.1 | config and router tests with a plant each; the measurement in docs/card-share-design.md  DONE (#413, live in checkpoint 18, 2026-12-24). Measured on Basalt 0.10.0, one run each, tok/s for 1 stream / 4 streams: split 133.6 / 242.1, peer 131.7 / 188.3, peer beside an idle NemoChonk 120.1 / 168.4, peer beside a busy NemoChonk 30.7 / 78.5 (NemoChonk 528 against 585 beside one-card DeepSeek), one card 94.7 / 130.8 with NemoChonk idle or busy alike. The live config keeps split and its shrink to one card. Beside Glimmer instead (2026-12-24, #415): peer 128.8 / 153.3 with Glimmer idle, 41.1 / 97.5 with Glimmer busy (Glimmer 470 against 539 beside one-card DeepSeek); same conclusion, split stays live |

### Phase-7 task table (web UI overhaul; user 2026-12-21)

Phase 7 (§5 row 7) as tasks. It starts once P4.8 has ported the v0.10.0 pages (the fixes, `combined=True` and the
front end), so the overhaul builds on a shell that already matches Python. The pages read the APIs the server already
has (`/v1/cards`, `/metrics`, `/api/state/stream`, `/v1/status`, `/v1/rollback_signals`, the event log); a row that
needs a new server field says so. Every page is checked in a real browser (P7.8), not only by unit tests.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| P7.1 | design note `docs/web-ui-design.md`: who uses the UI and for what (operator at the desk, a phone glance, a dogfooding lane), the page list, a sketch of each page, the data each reads and from which API, what is kept from the v0.10.0 pages and what changes | docs/web-ui-design.md | P4.8 | the user reviews and accepts the note  DONE (#357; amended by #361: the Overview follows llm-stats' router view under grand totals) |
| P7.2 | Flowtilla's identity in the UI: name, palette, icon, light and dark themes, and the assistant persona's name (the v0.10.0 "Salty" persona and images are left out by P4.8), as design tokens in one stylesheet | server/web/app.css, server/web/assets/**, i18n files | P7.1 | the user picks the identity; contrast check in both themes  DONE (#360, live with checkpoint 14): light theme and theme switch, the F favicon, W1 (no docs routes) |
| P7.3 | cards and placement page: each card's residents, placement (one card, split, peer), free VRAM, budgets and `over_budget`, holds and reserves, live from `/v1/cards` and the state stream | server/web/cards.*, routes/web.rs (page route) | P7.1 | browser check against a fake router state with two cards, a split model and a shared card  DONE (#378, live with checkpoint 15): the Cards page at `/cards` and W2 (per-resident budget and VRAM on `/v1/cards`); with it the Overview (#365: grand totals, the llm-stats router view, `GET /api/events`, W5, W7; checkpoint 14) and the Experts map following the busiest MoE model (#368, checkpoint 15) |
| P7.4 | swap and re-place timeline: swaps, shrinks, grows, card-share fallbacks ("cannot join") and the DeepSeek boost, from the event log, filterable by model and time | server/web/timeline.*, an events read route if none fits | P7.3 | browser check against a recorded event file; the route's tests  DONE (#366, live with checkpoint 14): the Timeline page at `/timeline`; W3 structured swap notes (`Effect::SwapNote`) for shrink, grow, grow-evict, cancelled drains and the card-share fallback (#376, checkpoint 15) |
| P7.5 | engines page: each model's engine binary and version, wire profile, `not_understood` counters, rollback signals and the last canary result (the EU track's data) | server/web/engines.* | P7.1 | browser check against a fake with one model on each wire profile  DONE (#380, live with checkpoint 15): the Engines page at `/engines` (engine, version, wire profile, binary, `not_understood`, rollback signals); the last canary result is not shown yet |
| P7.6 | model controls: load, unload, `answer_now` and VRAM from the UI, behind the auth key, each with a confirmation and the API's own answer shown | server/web/controls.* | P7.3 | browser check with the key set and unset; a refused unload (`model_busy`) is shown, not hidden  DONE (live with checkpoint 15): #375, the server half (with no API key, control routes answer only a loopback peer, 403 otherwise; beyond parity), and #382, the controls on Cards (load, unload, answer now, VRAM, empty caches), the backend field on `/metrics` and `answer_now` by monitor id |
| P7.7 | chat, bench and monitor pages on the new shell and identity (the pages P4.8 ports) | server/web/{chat,bench,monitor}.* | P7.2, P4.8 | browser check of each page; no console errors  DONE (#384, live with checkpoint 15): the shell's phone bottom bar, `flowtilla.*` storage keys, the chat names its model |
| P7.8 | real-browser test harness for every page: loads, live updates over SSE, no console errors, keyboard navigation, both themes, a narrow (phone) width; screenshots kept per page | tools/ui-check/**, CI-free local script | P7.3 | runs green on every page; screenshots reviewed by a person  DONE (2026-12-22, in checkpoint 16): #389, the real-browser harness, one command (`tools/ui-check/run.sh`); #390, checks for contrast, focus ring, g keys, Escape, controls 403/model_busy and totals against llm-stats; #395, the gallery-review fixes (grand totals first on the Overview, no Experts map without a MoE model or on a phone, Share in the phone menu, a static phone footer), with the harness on fake GPUs in an idle and a busy scene. The busy-scene gallery was reviewed by the orchestrator |

### MVP cutover task table (active, user 2026-12-10)

The MVP cutover milestone (§5, §10) items. Proposed 2026-12-09; active since 2026-12-10, when the user asked to run as much
in parallel as possible: each starts as soon as its own depends are merged, not after phase 2 reaches `main`. Owned files
are settled when each item is briefed (the integrator approves them first).

| id | task | owned files (proposed) | depends | tests |
| --- | --- | --- | --- | --- |
| MV1a | vision, API half: image parts in the OpenAI, Anthropic and Responses requests mapped to `ContentPart::Image { url }` (already in GenRequest; an Anthropic base64 source becomes a data: URL, as Python's frontend does), and video parts (frontend.py 106-107, 182-215) once IR-13 lands | api/{openai,anthropic,responses}/image*.rs and their tests | LD1, LD3, LC1; IR-13 for video only | the Python's image request goldens, byte-exact  DONE (PR #67, #70, #74): images, then video parts mapped to ContentPart::Video and `_check_videos` before generation (routes/media.rs); the engine half is MV1b |
| MV1b | vision, engine half: the Basalt adapter's image input and its vision launch for the 3 vision models of the live config | engine/basalt/vision*.rs, models/vision/** | MV1a, LC5b, LE4 | one real-GPU check per vision model via GPU-QUEUE  DONE (2026-12-18): the code is merged (PR #187, #190, #192); image answers seen on :8000 on 2026-12-16; the real-GPU checklist (docs/cutover/mv1b-vision-check.md) ran on 2026-12-18 (GPU-QUEUE row 29, Flowtilla from phase1 590572ff against the Python reference at Basalt @ 0db0a4faa) for the two models then on the page: qwen3.8-flash-next-vision MATCH (every status field, video on per the status fields; 14/14 request codes; the 6 non-streaming image and video replies identical; the busy pair 200/200); DeepSeek-V4.1-Flash-1214 MATCH on the status fields, codes and the video refusal ("this model reads no video" on both), with one reply that differs between the servers although both built the same 222-token prompt: the same request sent twice to one server differs as well, but that repeat reused 221 of the 222 prompt tokens from the cache (the first run reused none), so it does not settle whether the cold decode is deterministic; Qwen's repeat was identical. Rerun on 2026-12-18 (GPU-QUEUE row 32, same builds), with the engine's pipe copied on both servers since neither logs protocol lines: the `ENC OK` figures match (qwen3.8-flash-next-vision: image 64 embeddings on an 8x8 grid, video 3 groups of 10x8 at the same frame times; DeepSeek: 184 embeddings, no grid reported; only the encode milliseconds differ), and no `req-*.sve` file is left on either side (so the earlier sve record-count item is moot). Two cold boots of DeepSeek per server, requests at temperature 0: the prompt lines the engine received (token ids and image placeholders, image file paths aside) were identical on all four boots, and the three non-streaming image replies differed between the servers in 3 of 3 cases in the first pair of boots and 2 of 3 in the second, but each server's replies also differ between its own two boots (3 of 3 on each side). So the variation is in the engine (its decode or its image encoder: embeddings were compared by count, not value), not a Flowtilla difference. The engine version (v0.7.2) and the pack checksums are in the GPU-QUEUE row. The streaming replies, joined per route and compared: qwen3.8-flash-next-vision's 6 match between the servers in answer, reasoning, event sequence, finish reason and token counts, and each equals the same server's non-streaming answer; DeepSeek's match in event sequence and finish reason; their text differs between the servers (no streaming repeat on one server was run, so for streaming this rests on the non-streaming boot repeats above). Qwen4-35B-A3B, the third vision model of the live config, added to the page and checked the same way (GPU-QUEUE row 33): MATCH on every status field (video on, and the engine's `VIDEO on` line reads the same on both servers in the pipe copy, as it does for qwen3.8-flash-next-vision), 14/14 request codes, the 6 non-streaming and 6 streaming image and video replies, the `ENC OK` figures (image 64 embeddings 8x8; video 3 groups of 10x8 at the same frame times), identical prompt lines into the engine, and no `req-*.sve` left (one boot per server, same builds and engine v0.7.2). DONE here means each of the three models ran the check and matched on status, codes, `ENC OK` figures and reply shape; DeepSeek's replies themselves are not shown identical. The canary readbacks are dropped: the canary was folded into live :8000 on 2026-12-16; earlier note: was planned (lane A) |
| IR-13 | `ContentPart::Video` in GenRequest (the video item with its frames settings, `fps`/`max_frames`, as Python's frontend passes them to the template); filled by MV1a, read by the renders | engine/generate.rs (integrator hook) | - | the type round-trips; every exhaustive ContentPart match takes the arm  DONE (PR #67) |
| MF1 | the Qwen3.8 chat format: encoding (or template), dialect and output parser, parity with the Python | models/qwen_dialect.rs, tests/qwen_*.rs, tests/data/qwen/** | LE1 | corpora generated from the Python, byte-equal  DONE (PR #75): models/qwen_dialect.rs; CI runs the grid through LA6's committed template; the Qwen3.8 pack's own template is opt-in via FLOWTILLA_QWEN38_PACK with a committed sha256 (the Q13 rule) |
| MF2 | the DeepSeek chat format: encoding (or template), dialect and output parser, parity with the Python | models/deepseek41_encoding.rs, models/deepseek41_dialect.rs, tests/deepseek41_*.rs, tests/data/deepseek41/**, a NOTICE hook | LE1 | corpora generated from the Python, byte-equal  DONE (#166): models/deepseek41_{encoding,dialect}.rs, DeepSeek-V4.1 chat format/template/parser; corpora 873/142/23 and lane E's cross-check; NOTICE hook. |
| MF1b | the Qwen3.8 tokenizer: bpe.rs's `qwen35` pre-tokenizer (a hook to LA5's file), ids parity from the pack, committed ids and text only | models/bpe.rs (hook), tests/data/qwen/** | MF1 | ids == Python's on the corpus  DONE (PR #76): bpe.rs accepts `qwen35` (ignore_merges only for `qwen4`); ids parity from the pack, nothing of it committed |
| MF2b | the DeepSeek-V4.1 tokenizer, for pass-2 ids | models (files settled at the brief) | LA5 (the tokenizer is chosen by the pack's `pre`, apart from the encoder; deepseek41.py imports only the encoding) | ids == Python's on the corpus  DONE (#165): joyai-llm pre, tokenizer/plain-cut parity from the real pack, the QWEN35_PATTERN contiguity guard; opt-in harness. |
| CC1 | the conversation cache end to end: LA4 has the wiring (per-replica dirs, the clash check, spill at QUIT); restore, the router's session keys, and the figures | engine/basalt/cache*.rs, router hooks (integrator) | LC5b, LE1b | restore after sleep and after a restart on the Basalt fake; the Python's cache tests ported DONE (2026-12-19): slice A (#184, #189) and slice B (PR #191) merged: idle-sleep/idle-unload wiring, startup announce, fake SLEEP/WAKE/VRAM, server/engine e2e, and cache restore tests pass (19 idle-sleep, 4 CC1 fake-sleep, 15 server CC1 tests). |
| TG1 | the tool compatibility gate (§10.2): `/health` service, `/v1/status`, `/slots`, `/props`, JSON `/metrics`, process identity for `llm-serve`, the Basalt engine argv form for `llm-stats` | tests/tool_gate/**, server identity hook | LC2, LC5b | the tools' parsed fields equal on Python and Flowtilla  DONE (PR #60, #94, #95, #96, #120, #185; the live tools check passed on 2026-12-16; status audit 2026-12-17); earlier note: was in progress (lane B/C), split: TG1a /health, /v1/status and /v1/models identity (DONE, PR #60); TG1b /slots rows (after LC5b; the JSON /metrics is TM10's); TG1c the gate harness, reading the tools from FLOWTILLA_TOOLS_DIR, never vendoring them (after LC5a); TG1d process identity: a launcher with argv[0] basename `basalt`, so llm-serve works unchanged, plus its pins (no `--serve` in any flag, /props model_path = the engine's --model, TERM to the session ends the engines; after LC5a) |
| RC1 | the recorder (F5), in two parts. RC1a: an opt-in recording proxy in front of the live port (the user opts clients in; streams pass unbuffered; no Authorization value recorded) and a replay of its requests through the Python over `fake_batch.py` for the engine command streams; the perf gate is measured client-side through it. RC1b: Flowtilla's in-server recorder in the same format. Retention: outside any repo, 0700/0600, per-day files, age and size caps, refuses a git checkout | tools/recorder/** (RC1a), server/recorder/** (RC1b) | RC1a none; RC1b LC5b | the refusal and expiry; a recorded session replays into the fake engines  DONE (2026-12-18): RC1a merged (PR #197); RC1b merged (PR #205) and its R2 review follow-up merged (PR #206): tools/recorder/** and server/recorder/** carry the refusal/expiry, replay and fake-engine tests; the replay is tested on synthetic sessions only: no real captured session was replayed, since SH1's G1 run over a recording set was not run (SH1 closed as superseded by the cutover) |
| PB1 | the pass bar (F5), written before the shadow: the match rule and allowed differences, coverage per API and model, the performance gate, the soak and the error budget | docs/cutover/pass-bar.md | - | reviewed by the user before the shadow  DONE (PR #57, vision in G2 #64) |
| DL1 | the drift log (F5) over the reference's `api/`, `frontend.py` and `models/`, and the goldens re-pinned before the shadow | docs/cutover/drift.md, tools/drift/** | - | the log names every reference commit since the pin  DONE (PR #71) |
| RB1 | the runbook and its dry run (§10.4): pre-checks, the rollback command and trigger, teardown, the soak | docs/cutover/runbook.md | TG1, PB1 | a dry run on the fakes, then the user reads it  DONE (2026-12-18, user): superseded by the 2026-12-16 cutover - Flowtilla has served live :8000 since, and the real-GPU checks LS1b, LC5 and MV1b passed on 2026-12-18; no separate read of the runbook was done. Before that: the runbook and its dry run on the fakes are merged (PR #186); the dry run was re-run on commit e3c3780a and passed 17/17 (300 s soak; logs/rb1-dryrun-sh1.log); the user's read remains before the real-GPU window |
| WC1 | the router purity gate (§3, §7): outside `src/actor` the router reads no clock, uses no tokio or async, and does no I/O or logging; a ratchet table pins each existing exception to an exact count | crates/flowtilla-workspace-checks/tests/router_purity.rs, tools/router-purity.toml | - | the gate fails on a planted core clock read, a grouped `std::{fs}` import, a ratchet count up and down, and three checker plants  DONE (integrator, 2026-12-16) |
| SH1 | the shadow (F5): a two-server driver that replays RC1 recordings into Python and Flowtilla over the fake engines, takes /slots, /v1/cards, /v1/status and /v1/models after each event, and compares by the pass bar's §1.1; the fakes hold answers open until a snapshot is taken (hooks to the fakes' owners); its own conversation dir per Basalt model | tools/shadow/**, docs/cutover/shadow.md | RC1a, TG1, LC5b | a planted difference is reported; a clean replay passes  DONE (2026-12-18, user): superseded by the 2026-12-16 cutover - Flowtilla has served live :8000 since, and the real-GPU checks LS1b, LC5 and MV1b passed on 2026-12-18; the real-router G1 replay over a recording set was not run (no recordings were captured). Before that: design PR #63; compare #199; wrapper #200; fake hardware #201; shadow driver slice 1 #202; slice 2 #207 (2026-12-18) with concurrent replay, coverage fill, scripted rows, persistent fake conversation cache, fake CUDA sleep and the keyless Host profile; unit/planted/clean replay tests and the trial gate passed (13/13; reviews SOUND WITH NOTES, LOW only). Then remaining, no longer pending since the closure: the real-router G1 run over an RC1 recording set (no recording store captured yet) and the full pass-bar report |
| CN1 | optional (F6): a canary on one reserved card, Flowtilla serving Qwen4-35B-A3B on another port for an opt-in provider, parking 0 | docs/cutover/canary.md, a GPU-QUEUE row | LC5b, LE1b, TG1 | a soak with no 5xx, RAM above the floor  LIVE/CANCELLED: superseded; the canary (PR #152, #174) ran on :8020 from 2026-12-13 and was folded into the one Flowtilla on :8000 on 2026-12-16; its soak continues as the cutover soak (status audit 2026-12-17); earlier note: was in progress: canary on :8020, Qwen4-35B-A3B, card 0 reserved, 6 engine slots (canary-only wrapper), default opencode model; soak through go-live. |

Tests per adapter: Basalt, wire goldens, a SessionCore property test, `fake_batch.py` end to end, then a byte diff of
the engine's stdin against the Python's; the generic adapter, real engine payloads recorded once and a scripted fake
that replays them (there is no Python reference for it); the API, the Python mock-mode goldens.

### Telemetry (lane F, priority before the MVP cutover; user 2026-12-10)

The user (2026-12-10): "i see telemetry is at the end. I think telemetry should be priory. Can you move it up and work
on it as a priority." Telemetry moves from phase 4 into the MVP cutover set. This section was merged from three
opencode drafts (Qwen3.8, Qwen4-35B-A3B, DeepSeek); Python cites are basalt @ 0db0a4faa.

#### 1. Goals and non-goals

Goals: everything an operator or a tool reads from a running Flowtilla, at parity with the Python.
1. JSON `/metrics` and `?model=` with every block: `engine`, `live`, `requests`, `totals`, `hardware`,
   `hardware_static`, `history`, plus the router additions (service.py:1196-1251, router.py:793-817). LC2 landed the
   skeleton (`server/src/routes/status.rs`, `models` + `requests` only).
2. Prometheus text 0.0.4 on the same route, negotiated as `wants_prometheus` does (prometheus.py:79-104).
3. Per-request records: 500 kept per model, 12 shown (service.py:79, 250), with the fields `llm-stats` reads.
4. Hardware: per-card util/VRAM/temp/power/PCIe/clocks/throttle and host CPU/RAM/disk, 1 Hz, 60-sample history
   (util/telemetry.py:16, 368-371), NVML behind flowtilla-hw's safe trait.
5. Totals and pricing in the Python's file format, so a rollback reads them (§10.3).
6. The monitor ring and the log ring with their routes.
7. OpenTelemetry spans per request, exported over OTLP when an endpoint is set (the init lives in LC5's start-up code, through a hook).

Non-goals: Basalt's `[server]` console lines, done/live lines, startup tags and `--request-lines` (§12.3; no tool parses
them); the web UI pages and `/api/state/stream` (phase 4); `/v1/vram`, `/v1/trace`
(phase 4); Basalt engine-console figures (`experts_map`, `gaps`, `conversation`, the expert/decode-gap/conversation
Prometheus families, prometheus.py:227-321, 345-356) until an adapter reports them; OTel metrics (Prometheus is the
metrics surface; OTLP carries traces only); dashboards; multi-host aggregation.

#### 2. Parity list (inventory §8)

Tiers: **Gate** = blocks the cutover (a tool or the cutover window breaks without it). **Before** = lands in this
lane before the cutover but does not block it. **After** = post-cutover.

| inventory item | Python | tier | reason |
| --- | --- | --- | --- |
| 8a `engine.model`, `max_context` | service.py:1237-1241 | Gate | `llm-stats` names residents and pairs records by `engine.model` (llm-stats:1566) |
| 8a engine INFO words, `spill`, `expert_total` | service.py:1232-1237 | Gate | `llm-stats` reads `expert_total` and `slot_cards` (llm-stats 1503, 1540). The Basalt adapter returns the INFO words verbatim through `Backend::engine_info()` (TM9); TM10 spreads them into the engine block (`slot_cards` arrives that way, as Python's `**info`) and derives `spill` and `expert_total` |
| 8a `live` (state, load, queued, slots{total,active,queue_depth}, queue, tok_s, phase, prefill_tok_s_mean) | service.py:1223-1233 | Gate | `llm-stats` reads `live.slots.active` and `live.queued` every frame (llm-stats:134-150) |
| 8a `requests` core fields (id, path, slot, time, duration_s, finish, prompt_tokens, reused, output_tokens, prompt_ms, decode_tok_s, ttft_s) | service.py:2325-2337 | Gate | `llm-stats` `total_sample` computes its rates from them (llm-stats:1024-1120); Rust keeps only `{turn, replica}` today (router `core/types.rs:740`) |
| 8a `requests` Basalt fields (hit_rate, pcie_share, ssd_share, drafts, draft_len) | same | Gate for `drafts_offered`/`drafts_accepted` (llm-stats 884 reads them; TM8 carries them in the record, filled by the Basalt session), After for the rest | the rest is engine-console data the Rust `Done` does not carry; `None` until an adapter reports it |
| 8a `totals` + prices + `cost_usd` | service.py:1202-1209, totals.py:122-132 | Gate | `llm-stats` maps five totals keys (llm-stats:128-152) |
| 8a `hardware`, `hardware_static` | util/telemetry.py:268-296, 373-383 | Gate | the cutover window is watched on per-card util/temp/power and host RAM (§10.4 pre-checks, the RAM-floor rollback trigger) |
| 8a `history` (60 s series) | util/telemetry.py:16, 258-261 | Before | page graphs only; cheap once the sampler exists |
| 8a `best` | service.py:1243 | After | page hero only; no tool reads it |
| 8a `slots` rows | service.py:1140-1179 | Gate, owned by LC5 | the production `slot_rows` closure is LC5's (routes/mod.rs:128); TM tasks consume it |
| 8a router: `models` | router.py:796-810 | Gate, done (LC2) | |
| 8a router: pool `replicas`, summed tok_s/queue, queue rows in `queued` | router.py:800-817 | Gate | a pool must not read as one replica; `queued` is what `llm-stats` reads |
| 8a router: `swap`, `startup` | router.py:784-791 (swap), 816-817 (startup) | Before | page banner only |
| 8a `/v1/models` status/`asleep`/`parked_mib` | service.py:114-121, router.py:550 | Gate, done (task 13) | |
| 8b core families: running/waiting, prompt/generation/prefix-cache counters, `requests_finished_total{finished_reason}`, TTFT/E2E/TPOT histograms, `model_state{state}`, decode/prefill tok/s, max_context, prompt/decode seconds | prometheus.py:186-226 | Before (checked 2026-12-10: nothing on this machine scrapes :8000) | dashboards; no tool parses `basalt_*` (verified: `llm-stats`' Prometheus reader matches `^llamacpp:` only, llm-stats:122, also for its `/metrics/prometheus` fallback, llm-stats:177) |
| 8b draft counters | prometheus.py:202-205 | After | `Usage` carries no draft counts (engine/generate.rs:515-531) |
| 8b hardware families (`basalt_gpu_memory_used/total_bytes`, util ratio, temperature, power `{gpu,name}`, `basalt_ram_used/total_bytes`) | prometheus.py:323-343, once per scrape (324) | Gate | the same window watch as the JSON hardware block |
| 8b Basalt-only families | prometheus.py:227-321, 345-356 | After | no data source until an adapter reports it |
| 8b label `model_name` | prometheus.py:170-180 | Gate with the families | dashboards join on it |
| 8c persistent totals, `.prev.json` on reset | totals.py:21-106 | Gate | §10.3: the Python must read it after a rollback; the cost window must survive |
| 8c pricing, `POST /api/pricing`, `POST /api/totals-reset` | totals.py:108-119; handler.py:702-741 | Before | operator routes; the config keys already parse (config `schema.rs:95-105`) |
| 8c monitor ring, `/api/monitor[?id=]`, clear | monitor.py:12-131, 330-341; handler.py:505-513, 630 | Before | the operator's request inspector during the window; no tool reads it |
| 8c log ring, `GET /api/logs?after=&limit=`, levels | util/logbuf.py:12-49; util/loglevel.py; handler.py:543-545, 1035-1049 | Gate | the operator diagnoses a bad engine during the window from the ring (engine stderr included) |
| 8c `/api/logs/stream` SSE | handler.py:545 | Before | UI ticker |
| 8c engine log rotation | engine/process.py:590 | done (P1) | |
| 8c console lines (startup tags, done/live lines, router lines, engine relays) | service.py:2614, 1607; router.py:432; engine/process.py:103-150 | Never | §12.3; §10.2 keeps them out of the gate |
| 8c `--request-lines` | engine/process.py:759 | Never | checked 2026-12-10: no tool or test in the engines repo mentions it (the inventory's "parsed by supervisors" has no reader) |

#### 3. Design

**Where it lives** (§3; no new crate edges).

| piece | crate | module |
| --- | --- | --- |
| `CardStats`, `Hardware::card_stats()`, NVML impl, procfs host reads, fake | flowtilla-hw | `card_stats.rs` (new, TM1); the trait method and the fake in `hardware.rs`/`fake.rs` by integrator hook |
| per-request record on `RequestEnded`, history ring | flowtilla-router | `records.rs` (new, TM8); `core/types.rs`, `dispatch.rs`, `state.rs` by integrator patch |
| Basalt `Backend::metrics()` aggregation | flowtilla-engine | `basalt/metrics_agg.rs` (new, TM9); the `metrics()` call in `basalt/served.rs` by hook |
| telemetry hub, registry, Prometheus renderer, totals, monitor ring, log ring, sampler, spans | flowtilla-server | `telemetry/{mod,registry,prom,totals,monitor,logs,hw,spans,assemble}.rs` |
| routes | flowtilla-server | `routes/{logs,monitor,pricing}.rs` (TM6, TM5, TM4; mounts via integrator patch); `/metrics` stays in `routes/status.rs`, which calls TM10's `assemble_metrics()` (a hook) |

**Its own thread, never the inference threads.** USER (quoted, 2026-12-10): "this should be on a different thread
from the inference." All telemetry work (the hub, the sampler, rendering, totals writes, log tailing, OTLP export)
runs on a dedicated telemetry thread with its own single-threaded runtime, never on the runtime that serves
requests and never in an engine session task. The inference path's whole cost is a non-blocking `try_send` of
data it already holds (once per request, and once per stream chunk for the monitor, which hands over the chunk it
already has). A test asserts that every telemetry handler runs on the telemetry thread.

**The hub** (chosen over a server-side mutex: same single-owner rule as the router, §7.4, and no lock on a request
path). One task on the telemetry thread owns all mutable telemetry state: counters, histograms, totals, the monitor and log rings.
Producers (the route at a turn's end, the sampler, the log layer) send `TelemetryMsg` over a bounded channel; a
full channel drops the message and bumps a drop counter, never blocks the sender. Readers get a `watch` snapshot.

**Per-request records** (one ring, one source). The route already sees `GenEvent::Done { finish_reason, usage,
timings }` and knows path, arrival and first-token times. `Event::RequestEnded` (core/types.rs:1215) grows the
`Done` summary (finish, usage, `ttft_s`, `duration_s`), and `RequestRecord` grows the Python record's core fields
(the Gate row above; the Basalt-only ones stay `None`). The core keeps 500 per model; `Views::History` serves it, so
`/metrics?model=` serialises it as LC2 does today. The same record goes to the hub for the histograms, the
finished-reason counter and totals. Chosen over a server-side ring (two rings) and a router snapshot API. This is a
router-internal event, not the frozen `Backend` interface; the patch goes through the integrator.
The generic adapter already fills `Backend::metrics()` from its engine's scrape (LB2); the Basalt adapter
aggregates its own finished-request figures into `Metrics` (today the trait's `Unsupported` default).

**Hardware.** `CardStats` has every field `Option` (unreadable = `None`, never 0): name, bus id, util, VRAM
used/total, temperature, power and limit, PCIe gen/width/rx/tx, SM/memory clocks, throttle reasons
(util/telemetry.py:130-203). Host: CPU %, RAM used/total/cached, disk read rate from procfs, the fallback spec of
util/telemetry.py:224-254. `CardReading` and its 2 s `FREE_CACHE_S` cache stay the router's scheduling read,
untouched. The sampler runs on the telemetry thread at a 1 s default period. Each tick's NVML read is a
blocking call with a deadline, over every card the `Hardware` trait reports (no count is assumed; cards the router does not watch are sampled too), never a fixed number. It never touches the router
actor or a decode loop. nvml-wrapper's safe API covers every call, so no new `unsafe`.

**Prometheus names — decision: keep `basalt_*` and the `model_name`/`gpu`/`name` labels through the cutover,
from one name table in `telemetry/prom.rs`; no `flowtilla_*` aliases.** All three drafts keep `basalt_*`. The
DeepSeek draft's alias set is dropped: it doubles every scrape and gives two series for one fact, while a later
rename is a one-table change. Its premise that `llm-stats` reads `basalt_*` is wrong (verified above). A rollback
restarts the Python, so a renamed family would break every dashboard's `rate()` at the worst moment. HELP texts say
Flowtilla. The renderer follows prometheus.py exactly: 0.0.4 content type, one HELP/TYPE per family in order, the
bucket bounds of :12-14 verbatim, number rendering of :117-129 via `flowtilla_models::pyfmt`, hardware once per
scrape, pool replicas summed before render. It is hand-written, with no new dependency (the workspace already
hand-parses Prometheus, `openai_child/metrics.rs`).

**Totals.** The Python file contract byte for byte: keys `since` + the six `TOTALS_KEYS` + the cost keys, indent-2
JSON, temp-in-dir + rename, finite-only load-merge, reset to `.prev.json`, path `<config>.totals[.<slug>].json`
(totals.py:18-132). Same path as the Python, so the cost window survives the cutover and a rollback with no import
step (all three drafts agree). The hub writes after each request, as the Python does, off the request path.

**Monitor ring.** Python's bounds verbatim: 100 records per model, 128 KiB per field, 128 tools / 64 params / 64
calls (monitor.py:12-20). Hooks at begin, the stream capture and finish; the route only sends, the hub stores.
`clear` keeps in-flight records. Memory only, never on disk (it holds prompt bodies: RC1's privacy rule). On by
default, as in Python (USER, 2026-12-10: "on by default"); one config switch turns it off.

**Logs.** A `tracing` layer feeds a 2000-entry ring `{id, t, src: srv|eng, lvl, msg}` (Python's keys, logbuf.py 40-41): ANSI stripped, 2000-char
cap, the `[server] ` prefix strip (util/logbuf.py:12-49). Engine logs are tailed from the P1 supervisor's files
(tail from the end, re-read on shrink). `GET /api/logs?after=&limit=` uses the Python's cursor; the first-call 300
and max 500 constants are UNVERIFIED (the task reads them from handler.py first). SSE stream: 8 clients.

**Traces.** Spans: `http.server` (root: method, path, status, `flowtilla.model`, `flowtilla.api`), `router.grant`
(queue wait to grant), `engine.generate` (grant to `Done`: finish reason, usage, timings, `ttft_s`), and
`engine.lifecycle` (load/unload/park/wake). Inbound `traceparent` is honoured; `X-Request-Id` becomes an attribute.
Configured by the standard `OTEL_*` environment variables, with no Flowtilla keys; no endpoint means no exporter
and no cost. New dependencies (`opentelemetry`, `opentelemetry_sdk`, `opentelemetry-otlp`, `tracing-opentelemetry`)
are named for §7.12 sign-off; one consistent version set must build offline (UNVERIFIED).

#### 4. Generic, not machine-tuned

- Cards come from `Hardware::card_count()`/`cards` and the placements' `watched_cards`, at run time. No card number,
  count, port or path appears in any default.
- Every card is read alone; a failed field is `None`, and one unreadable card never fails a scrape.
- No NVML (no driver, no permission, a container, another vendor): `card_stats` answers `Unsupported`, `gpus: []`,
  the GPU families are not emitted, host readings continue from procfs, and everything else answers. The Python
  behaves the same (telemetry.py:46-48, 279; prometheus.py:328-338). The `nvml` feature stays as today, and the fake covers
  every test, so no test needs a GPU.
- Paths derive from the config path (totals.py:21-30). Ring sizes and buckets are parity constants, not tuning.
  The sample period is a config default.
- Engines: counters come through `Backend::metrics()`. An engine that reports nothing gives `None`, never invented
  figures.

#### 5. Overhead budget

Telemetry never runs on an inference thread (section 3). The inference path does only non-blocking sends of data it
already holds: no formatting, no lock, no allocation per token. A full channel drops and counts; it never waits.
OTel is a no-op without an endpoint.
**Checks:** (a) a test that every telemetry handler runs on the telemetry thread, and a plant that moves one onto
the request runtime and fails it; (b) a harness (`tools/bench/**`, std `Instant`) runs a scripted stream through the
fake engines with telemetry on and off and records decode tok/s and p50/p99 TTFT in
`docs/cutover/telemetry-overhead.md`, so any cost the sends add is measured, not assumed. The PB1 `llm-bench`
performance gate is the real-GPU backstop.

#### 7. User answers (2026-12-10)

- Prometheus: "not right now but should be easily integratable" (section 6, TM10).
- Monitor ring: "on by default".
- Overhead: "this should be on a different thread from the inference" (sections 3 and 5).
- Machine checks: nothing scrapes :8000 with Prometheus; nothing parses `--request-lines`.

No open questions remain.

#### Task table (lane F, telemetry)

Every row: real tests first, one plant per new or changed assertion shown failing first, goldens generated from the
read-only Python and never hand-edited, the fast gate including taplo. Shared files go through an integrator patch
first: `core/types.rs`, `core/dispatch.rs`, `state.rs` (the `RequestEnded` fields), `routes/mod.rs` (mounts),
`server/src/lib.rs` (the `telemetry` module) and the workspace `Cargo.toml` (new dependencies). A hunk in another lane's
file is a hook commit that lane approves. The module skeleton lands first, as TM2's opening hook commit (integrator-approved):
`pub mod telemetry;` in server lib.rs, `telemetry/mod.rs` declaring every TM module with empty stubs, the three route
modules declared in routes/mod.rs with stubs (mounts later), `pub mod card_stats;` in hw lib.rs, and the
server-layers rows; TM3-TM6 branch from it.

| id | task | owned files | depends | tests |
| --- | --- | --- | --- | --- |
| TM1 | hw: `CardStats`, `Hardware::card_stats()` (`Unsupported` default), the NVML impl behind the safe trait, procfs host reads (CPU, RAM, disk rate), the static block, the fake | hw/src/card_stats.rs (the trait method, the NVML and procfs readers), hw/tests/card_stats*.rs; hooks: the `Hardware` trait and the fake in hw/src (integrator) | - | fake round-trip; procfs fixtures; no NVML gives `[]` without a panic; the `nvml` feature compiles in the gate; a GPU-QUEUE row reads real cards once  DONE (PR #109): per-card GPU and host statistics; real cards are read on live :8000 (`/metrics` hardware.gpus, checked 2026-12-18); earlier note: IN PROGRESS (lane F): card_stats |
| TM2 | server: the telemetry thread and hub - a dedicated thread with its own single-threaded runtime, never the request runtime (the user, 2026-12-10: "this should be on a different thread from the inference"); registry (counters, gauges, histograms), a bounded inbox with a drop counter (the inference path only makes non-blocking sends), a `watch` snapshot | server/src/telemetry/{mod,registry}.rs, server/tests/telemetry_tm2*.rs | the lib.rs patch | cumulative counters, one-hot state, non-finite and negative skips (prometheus.py 28-29), a full inbox drops and counts and never blocks; every handler runs on the telemetry thread, not a request-runtime thread  DONE (PR #66 skeleton, #98 hub and registry); earlier note: IN PROGRESS (lane F): the module skeleton DONE (PR #66); the hub in progress |
| TM3 | server: the Prometheus renderer (pure) - the `basalt_*` name table, buckets, `_num` via pyfmt, `wants_prometheus` | server/src/telemetry/prom.rs, server/tests/prom_tm3*.rs, server/tests/data/prom_tm3/** | TM2's module | golden text vs `render_prometheus` on the same inputs; NaN/Inf/0 edges; the Accept/`?format` matrix  DONE (PR #97); earlier note: IN PROGRESS (lane F): the Prometheus renderer |
| TM4 | server: the totals and pricing store (pure) - load, save, merge, reset, slug, cost, in Python's file format | server/src/telemetry/totals.rs, server/src/routes/pricing.rs (`/api/pricing`, `/api/totals-reset`), server/tests/totals_tm4*.rs | TM2's module | a Python-written file read by Rust and a Rust-written file read by `totals_load_file`; slug goldens; `.prev.json`; a crash plant for the atomic write; cost goldens  DONE (PR #99; /api/totals-reset in #154); earlier note: IN PROGRESS (lane F): totals and pricing |
| TM5 | server: the monitor ring, `/api/monitor[?id=]`, `POST /api/monitor/clear` | server/src/telemetry/monitor.rs, server/src/routes/monitor.rs, server/tests/monitor_tm5*.rs | TM2's module; the mount patch | on by default with a config switch to turn it off (the user, 2026-12-10: "on by default"); caps under a flood; clear keeps in-flight; newest first with `in_flight`/`capacity`; `?id=` 404  DONE (PR #101 ring and routes, #106 /api-monitor page, #125 the routes in the real server); earlier note: IN PROGRESS (lane F): the monitor ring |
| TM6 | server: the log ring, level markers, the engine-log tail, `GET /api/logs`, `/api/logs/stream` | server/src/telemetry/logs.rs, server/src/routes/logs.rs, server/tests/logs_tm6*.rs | TM2's module; the mount patch | ring overflow keeps the tail; `after`/`limit` cursor goldens; ANSI and prefix strip; tail-from-end and re-read on shrink with a rotating fixture; the SSE client bound  DONE (PR #102; follow-ups #108, #122, #128); earlier note: IN PROGRESS (lane F): the log ring |
| TM7 | server: the hardware sampler - period, the blocking NVML/procfs read on its own blocking thread (never the hub's single-threaded runtime) with a deadline, every card the trait reports, a 60-sample history, the last reading kept | server/src/telemetry/hw.rs, server/tests/hw_tm7*.rs | TM1, TM2 | a fake-clock series rolls at 60; an unreadable card stays `None`; the read runs off the runtime threads; no NVML means absent sections  DONE (PR #110); earlier note: PLANNED (lane E, after TM1+TM2) |
| TM8 | router: per-request records - `RequestEnded` carries the `Done` summary (integrator patch: core/types.rs, dispatch.rs, state.rs), `RequestRecord` grows, the record goes to the hub; the route's `ttft_s`/`duration_s` is a hook in routes/turn.rs (lane D) | router/src/records.rs, router tests records_tm8*.rs; hooks: routes/turn.rs | TM2; IR-12 for the Basalt goldens only | golden `requests` block vs service.py 2325-2337 on scripted turns, including `drafts_offered`/`drafts_accepted` (fake and generic adapter now, Basalt after IR-12); the ring caps at 500; the pool merge sums; history stays with the model  DONE (PR #111); earlier note: IN PROGRESS (lane F): the router patch, then records |
| TM9 | engine: Basalt `Backend::metrics()` aggregation from finished-request figures | engine/src/basalt/metrics_agg.rs, tests/basalt_tm9*.rs; hook: the `metrics()` call in basalt/served.rs (LA4) | IR-12 | the four `Metrics` fields; `Backend::engine_info()` (an integrator-approved hook; Unsupported by default) returns the last INFO words verbatim, which TM10 spreads into the engine block with `spill` and `expert_total` derived as service.py 1232-1237; on scripted sessions; an engine that reports nothing gives `None`  DONE (PR #107; follow-ups #117, #126); earlier note: PLANNED (lane F, after IR-12) |
| TM10 | server: the JSON `/metrics` assembly as a pure `assemble_metrics()` - every block, the pool `replicas`/queue merge, the Prometheus branch through TM3; status.rs calls it in one line, a hook after TG1b | server/src/telemetry/assemble.rs, server/tests/metrics_tm10*.rs, docs/telemetry.md (a ready-to-copy Prometheus scrape job); hook: routes/status.rs | TM2, TM3, TM4, TM7, TM8, TM9, TG1b | the JSON dict vs Python `router.metrics` on the mock (key order, `None`); the engine block spreads `engine_info()` (`slot_cards` included) and derives `spill` and `expert_total` (an int `spill_total` only) as service.py 1232-1237, and an adapter without INFO gives Python's block without them; the Accept matrix on the route; `?model=` 404; hardware once per scrape; plain `/metrics` answers 0.0.4 text to the exact Accept headers a stock Prometheus 2.x and 3.x scrape sends (the user, 2026-12-10: Prometheus "not right now but should be easily integratable"). The JSON part BLOCKS CUTOVER (llm-stats reads it)  DONE (PR #103 corpus, #113 pure assembly, #114, #115, #116, #125, #137, #139, #154, #156 /metrics with the route test metrics_tm10_live.rs (Accept matrix answering 0.0.4 text, `?model=` 404), #157 live counters); earlier note: PLANNED (lane E; lane D the Python golden corpus) |
| TM11 | server: OTel span definitions; the OTLP init goes into LC5's start-up code as a hook, over the four OTel dependencies LC5 already added behind the server's `otel` feature | server/src/telemetry/spans.rs, server/tests/spans_tm11*.rs; hooks: startup/** (LC5) | TM2's module; the init after LC5b | an in-memory exporter: span names, attributes, parent links; `traceparent` in; no endpoint gives zero spans  DONE (PR #100); earlier note: PLANNED (lane F, span module NOW) |
| TM12 | tools: the overhead harness and `docs/cutover/telemetry-overhead.md` | tools/bench/**, docs/cutover/telemetry-overhead.md | TM8, TM10 | the harness runs on the fakes; a plant adding per-delta work fails it; the recorded margin is read before PB1's perf gate  DONE (PR #155: the harness on the fakes, the off switch and the recorded margin); the order in the done-when did not happen: PB1 (#57) merged before #155, so the margin was not read before PB1's perf gate; moot since the 2026-12-16 cutover; earlier note: PLANNED (lane E) |
| TM13 | the tool gate's telemetry rows: `llm-stats` counters, records and `?model=` blocks equal on Python and Flowtilla, under TG1c's harness | tests/tool_gate_telemetry/** (its own folder, so TG1's tests/tool_gate/** stays one owner) | TG1c, TM10, LC5b | field-by-field equality on a fixture pair; a planted field breaks the diff. BLOCKS CUTOVER  DONE (PR #119 layer 1, #158 layer 2 live capture); earlier note: PLANNED (lane B/C) |

Start now in parallel: TM1-TM6, TM8 on the fake and the generic adapter, TM11's span module. The cutover-blocking chain
is TM2 -> TM8 -> TM10 -> TM13, plus TM4 -> TM10 and TM1 -> TM7 -> TM10. TG1b keeps `/slots` rows only; the JSON
`/metrics` is TM10's.

## 7. Guardrails

1. Every task owns disjoint files and one concern; the task list names the owner. Two runs never edit one file.
2. Tests first: the ported tests are written (failing) before the code.
3. Every new test is shown to fail on a deliberately broken version (one script: mutate, run, restore, check md5).
4. No shared mutable state outside the router's owner task (no `Mutex`/`RwLock` around router or model state; a
   clippy `disallowed-types` rule in flowtilla-router).
5. Every wait has a bound; bounds live in the `bounds.rs` single sources.
6. clippy (pedantic for flowtilla-router) and rustfmt clean; `cargo test` green before any review.
7. Reviews before every commit: an independent Claude agent and a DeepSeek review split by area; only HIGH/MEDIUM
   block; one joint review, one fix round, a short check. DeepSeek reviews run only in the announced windows of §8a,
   batched by area; between windows the per-task reviews are by Claude agents. A commit does not wait for a window:
   the next window's batched DeepSeek review covers every commit since the last one, and its HIGH/MEDIUM findings
   are fixed on top before the phase closes.
8. The reference Basalt trees are read only. The live router on :8000 is never restarted or
   stopped; test servers use other ports (never 8000/8013); one DeepSeek at a time.
9. Local models only (`llamacpp/*`), launched via `ocrun`; briefs carry the mistake-log guards (the prompt's first
   line names the first tool call; one concern per run; no /tmp, no /dev/null; read-only git).
10. The repository is public on GitHub (§12.5). `main` changes only through a pull request; nothing is pushed
    without the user's go. After phase 1 each item has its own
    pull request (§6, "One PR per item").
11. Static checks in CI from the first code commit (`tools/check.sh`, the same locally):
    - dependency direction: `tests/deps.rs` asserts only the allowed crate edges from `cargo metadata` (the router
      never depends on the API; the API never reaches router internals); `cargo deny` for licenses, advisories, sources
      and wildcard versions (crate direction is the deps test's job: cargo-deny's bans do not express it for path
      crates); `cargo modules` for module cycles inside a crate; `cargo machete` for unused
      dependencies; items `pub(crate)` by default. The deps test checks crate edges; "the API never reaches
      router internals" is enforced by `tests/router_api.rs` (closing task C1, item 13);
    - duplication: `jscpd` over `crates/` failing on new duplicated blocks above a threshold. jscpd 4 skips files over
      1000 lines by default; closing task C4 raised the limit (`.jscpd.json` `maxLines: 20000`), so the largest files
      are checked;
    - features: the gates compile and test the `nvml` feature of flowtilla-hw (closing task C4, done: the clippy and
      test steps each run `-p flowtilla-hw --features nvml`);
    - lints: clippy pedantic (and selected nursery lints) with `-D warnings`, the deny list of item 12; rustfmt check;
    - concurrency and states: `loom` tests for the router actor's channel code and any lock or atomic, `shuttle` for
      randomized interleavings (the Rust twin of test_router_fuzz.py), `proptest` properties for the invariants (no
      card held twice, every state has an exit), exhaustive enums (and typestate where it fits) so illegal hold moves
      do not compile;
    - parsers: `cargo fuzz` and `miri` for the config and engine-protocol parsers;
    - status of loom, shuttle, miri and cargo-fuzz: planned, not run. Phase 1 closed (tag `phase1-close`) without
      them (decision 2026-12-07, pre-PR review): `tools/loom-crates.txt` and `tools/miri-crates.txt` are empty and no
      crate has a `fuzz/` directory, so `check.sh slow` reports SKIP for all three. Still to wire in phase 2: miri and
      loom on the id counters (`Arc<AtomicU64>`, `core/types.rs`, shared between the handlers and the core) and the
      actor channels, and a cargo-fuzz target for the Basalt wire codec, which waits for the first fetch of
      `libfuzzer-sys` (morning question 15). The proptest fuzz of the router core (`tests/fuzz.rs`) does run;
    - mutation: `cargo mutants`, time-boxed, on changed functions.
    Tool judgement for agent-written Rust (installed 2026-12-07, user-level; exact versions in `tools/versions.txt`;
    `tools/check.sh fast|slow`, described in `docs/checks.md`):

    | Tool | Tier | Verdict | Why |
    | --- | --- | --- | --- |
    | rustfmt | fast | essential | agents produce inconsistent layout; a format diff hides real changes in review |
    | clippy (pedantic + deny list) | fast | essential | catches the `unwrap`, wildcard-match and lock-across-await mistakes local models make |
    | cargo-deny | fast | essential | licenses (MIT project), advisories, wildcard versions, sources in one check; replaces cargo-audit |
    | deps test (`flowtilla-workspace-checks`) | fast | essential | the separation-of-concerns rule as a failing test, not a convention |
    | cargo-machete | fast | essential | agents add dependencies and forget them; stable and fast (cargo-udeps needs nightly and a full build) |
    | typos | fast | essential | cheap; agents misspell identifiers and doc words that then spread |
    | taplo | fast | useful | keeps Cargo.toml edits from parallel runs mergeable |
    | jscpd | fast | essential | the duplication rule as a number; agents copy-paste across files |
    | cargo-nextest | fast | essential | per-test timeouts and isolation: a hung test fails instead of stalling a run (the bounded-wait rule for tests) |
    | cargo-modules | on demand | useful | module cycles and structure inside a crate; for reviews, not a gate |
    | miri | slow | essential for unsafe and parsers (planned: not wired yet) | undefined behaviour in low-level modules and parsers |
    | cargo-mutants | slow | essential | tests that cannot fail are the local models' most common test mistake |
    | cargo-fuzz | slow | essential for parsers (planned: no fuzz target yet) | config and engine-protocol parsers take untrusted input |
    | loom / shuttle / proptest | slow (dev-deps) | essential for the router (loom and shuttle planned; proptest runs) | the Python router's bug class was interleavings and invariants |
    | cargo-llvm-cov | slow | useful | shows code no test reaches; a report, not a gate |
    | cargo-audit | - | not installed | cargo-deny covers advisories |
    | cargo-semver-checks | - | not installed | nothing is published as a library yet |
    | cargo-udeps | - | not installed | cargo-machete covers it without nightly |

12. Brief guards from the observed failure profile: pinned dependency versions and "if an API is not in the crate
    source in `~/.cargo/registry`, stop and report"; no new dependencies without the brief naming them;
    `#![forbid(unsafe_code)]` and no tokio or locks in the router core; transition matches with no `_` arm; tests
    written directly in Rust (no generated heredocs); expected and golden values never edited to make a test pass;
    stop after each part and report rather than run on. The guards learned in phase 1 (write first, list every
    changed branch and caller, fresh sessions, plant scripts in the repo) are in the brief template of §8a.
13. Router public API (closing task C1, done 880c1d8): other crates use only `flowtilla_router::api`; the other
    modules are `pub(crate)`, or `pub` under the `internals` feature for the router's own tests. `server/src/testing.rs`
    and `api/src/errors.rs` import `flowtilla_router::api`, and `tests/router_api.rs` fails on a reach into an
    internal module from any other crate.
14. Lint suppressions are gated (closing task C2): every `allow`/`expect` and every `unsafe` is checked against a
    list, and an unlisted one fails. Every crate has `#![forbid(unsafe_code)]` (the workspace lint is `deny`, which a
    local `allow` overrides), except future low-level modules, which carry their own documented allow (below). Today
    the engine fakes bring in a `Mutex` through `#![allow(clippy::disallowed_types)]` (`fake.rs`:17,
    `fake_api.rs`:16).
15. The API layer owns the API (closing task C3, done 022e52c): the OpenAI translation (`max_new_of`, `py_repr`,
    `prompt_of`, `openai_finish`, `chunk`, `completion_body`) moved from `server/routes/chat.rs` to flowtilla-api
    `openai.rs` before phases 2 and 3 grow it; the error body and the Retry-After header each have one source,
    `errors.rs` (§3).
16. Separation of concerns is gated before phase 2 (user decision 2026-12-07, "make them required before phase 2"): C1 (narrow router API, cross-crate layer check), C5 (layer tables for api and server, acyclic, same test) and C6 (file-ownership gate over `tools/owners.toml`) are required gates, and each is proven to fail on a planted violation before phase 2 starts.

Low-level code is a normal tool (the user: "you should be able to freely write bare metal when needed"). Components
low-level by nature may be written at that level from the start: GPU and RAM telemetry (NVML/libnvidia-ml and the
CUDA driver API through FFI, /proc, cgroups and mmap read directly instead of shelling out to nvidia-smi or ps), pinned
or DMA buffers, the engine IPC path (shared-memory rings if pipes are slow), timing-critical scheduling ticks; by FFI,
`unsafe`, `std::arch` SIMD, C, CUDA or `asm!`. Guardrails for such a module: isolated in one small crate or module
behind a safe interface (no unsafe, FFI or asm spreading into router or API code); a portable fallback chosen at run
time (generic, never tuned to this machine); unit tests, fuzzing and miri where it applies, with the safety
assumptions written down; its own review for memory safety and timing; a benchmark records the gain (not a gate).

Shared-machine safety (2026-12-07, after the 08:08 OOM): every build and test run on this machine shares RAM with
the live :8000 router, whose engines Basalt marks as the preferred OOM victims (oom_score_adj 1000). So test work
runs at the same score (`choom -n 1000 --`, which `tools/check.sh` applies to its cargo calls and ocrun to every
opencode run), and any run of mutated code (cargo-mutants, plant scripts, new fuzz seeds) also runs under a memory
cap, `systemd-run --user --scope -p MemoryMax=<N>G -p MemorySwapMax=0`, with N derived from MemAvailable at run time
(never a fixed number). A time bound is not a memory bound: an uncapped mutants run grew a test to 221 GB and took
both router engines down. After the plan review (G2, §8a) the cap covers every test run, not only mutated code
(a `config_file` test binary grew to 90-221 GB in all three OOM kills, closing task A3), and at most 2 heavy cargo
jobs run machine-wide (planned; `docs/checks.md`).

Who writes code: opencode on the local models by default. When the same item fails twice (two fix rounds that do not
converge, or the model keeps misreading the brief; a stall counts as a round, §8a), Claude may write that item itself, low-level modules included,
scoped to the failing item; tests first and proven to fail, the same reviews and the diff read before commit still
apply. Each such step-in is recorded in the model's mistake ledger.

## 8a. Parallel operation

From the plan review of 2026-12-07 (§14 G), on what phase 1 measured.

**Sessions (G1).** One integrator and 2 workers; a 3rd worker only after a measured day. Each worker has its own
worktree, branch, `CARGO_TARGET_DIR` and disjoint files. At most 6 opencode runs at once on :8000, 3 per model. The
router's 8 slots were never the limit: the peak was 4-5 runs at once, and 46 of 9,132 requests waited 10 s or more
for their first token. Claude's review time is the bottleneck: runs took 2-27 min (median about 6), and each then
needed 5-15 min of review and gate runs.

**Coordination.** Runs are tracked as leases in a shared `ops/leases.md`, kept outside the repo. Each lease names the
worker, run, model, owned files, start time, estimate and round. It is taken before the run and released after
review.

**Machine-wide limits (G2).** At most 2 heavy cargo jobs (test, mutants, fuzz soak) at once, machine-wide, through
one lock in `tools/check.sh`. Every test run at `choom -n 1000` and under a memory cap derived from MemAvailable at
run time (§7). Three RAM kills of the live engines (01:26, 01:53, 08:08) came from test work. The cap is wired:
the test, doctest and fuzz steps run under it (`cargo_run CAPPED`, A3 and C4). The heavy-job lock is planned
(`docs/checks.md`).

**DeepSeek windows (G3).** DeepSeek runs only in announced windows. Each window is announced 10 min ahead; it needs
GPU-QUEUE clear of jobs on the card it takes and 150 GB or more free RAM; it runs at most 4 reviews in 45 min; it
ends with both Qwen models reloaded and probed. Workers review and write briefs during a window. The 09:42-10:23
window stopped all Qwen work for 41 min, and the 4 follow-up reviews at 10:24 died with `UnknownError`. When
DeepSeek loaded at 09:42 the live router ended Qwen3.8 instead of parking it (RAM was short), so its return was a
cold load; that router behaviour needs a fix in the live (Basalt) router, outside this repo. Until it lands, a window
plans for a Qwen3.8 cold reload.

**Stalls (G4).** A run has stalled when its log is unchanged for 10 min, its model has no processing slot for
10 min, its worktree has no file written by minute 15, or it has run more than 2x its estimate. It is killed by PID
and restarted fresh from its brief, writing first. A stall counts as a round; two rounds on one item and Claude
writes it (§7, "Who writes code").

**Ownership and merges (G5).** File ownership is data in `tools/owners.toml` (glob -> task); the `owners` step of
`tools/check.sh` fails when a task's diff touches a file it does not own (closing task C6, wired; `docs/checks.md`). A worker that needs a change to a core type
stops and files a request (a followups row with the proposed signature and its callers); the batch's interface task
lands it, reviewed, before dependent tasks branch. Only the integrator merges, one worktree at a time, interface
patches first; after each merge the fast tier, the parity table and 2,000 fuzz seeds. Only the integrator edits
`Cargo.lock`, `tools/deps-allowed.toml` and `tools/router-layers.toml`; the task prose in `router-layers.toml` moves
to `docs/`. Workers rebase and rerun the fast tier before handing over; an integration branch goes to `main` only on
the user's go (§7.10). `phase1` did so for the last time on 2026-12-19 (#225) and is closed.

**Brief template (G6).**
- First line: the first tool call.
- Goal (one concern); owned and forbidden files; Python sources with line numbers.
- Tests to port, shown failing before any code; the plants. Plant scripts are kept in the repo, not in `logs/tmp`.
- Steps in order, writing first (Qwen4-35B-A3B read for a whole run and wrote nothing, twice); when to stop and
  report.
- "List every branch and every caller you changed" (fixes that missed a branch, and a helper change that missed
  three callers).
- A fresh session from the brief file for each run and each fix round, not an `-s` resume (two of three resumes into
  another worktree hung).
- Guards: no git writes, no /tmp, no /dev/null, pinned dependencies, no `_` arms.
- Gates to run, under the memory cap.
- Estimate in minutes; report format.

## 9. Conformance and testing

- Router: every Python router test is classified in `docs/parity/router.csv` (tree, Python file::class::test ->
  Rust test -> `ported` same outcome / `adapted` same behaviour, new API / `replaced` Rust-specific / `dropped` with a
  reviewed reason). The Python tests are threaded HTTP tests (394 concurrency markers, 80 held replies, 33 calls into
  private router methods): scheduling behaviour is ported at Core level through the driver, as an ordered script of
  commands and events with clock jumps (a paused clock alone does not fix arrival order); only status, body and
  stream assertions go through the `TestServer`. White-box tests become tests of the pure functions they probe. The
  invariant checker runs after every event; the fuzz property test is proven on planted bugs.
- Engines: each adapter against a fake (Basalt: `fake_batch.py`; the generic adapter: a scripted HTTP fake), plus one
  real-GPU smoke run each via GPU-QUEUE.md.
- HTTP: the conformance harness compares Flowtilla and the Python server (mock mode) response for response
  (design.md §6), then engine-wire parity with `fake_batch.py`, then router parity with fake hardware.
- Static: clippy pedantic (router), rustfmt, the dependency test, `cargo deny`.

## 10. Cutover and rollback

The cutover target is the MVP cutover milestone (§5), not the end of phase 4.

1. Decision shadow: recorded live traffic and engine transcripts replayed into both servers with fake engines;
   router decisions, engine command streams and answers compared. No second router on real cards. The reference is
   now the live tree, which has card choice, holds, parking and the RAM guard (§1a), so the shadow covers those too;
   the real-GPU window checks them again by a written checklist, on top of the ported tests.
   - Recorder (F5): nothing records live traffic today (the Python keeps only the monitor ring, and its done lines
     carry no bodies). A recorder task captures request bodies and engine stdin/stdout, with retention rules. The
     recordings stay out of git and out of the goldens: prompts and code are private, and the repository is public.
   - Pass bar (F5), written before the shadow: the match rule and the allowed differences (ids, `created`, timings);
     coverage per API and model; a performance gate (TTFT, prefill and decode rates within an agreed margin, measured
     with `bin/llm-bench`); the soak length and the error budget.
   - Drift log (F5): the reference gets about 10 serve commits a day, mostly APIs and dialects. A drift log covers
     `api/`, `frontend.py` and `models/`, and the goldens are re-pinned before the shadow.
2. Tool compatibility gate (its tests from phase 2 on, comparing the parsed fields; F4): `bin/llm-stats` and
   `bin/llm-serve` work unchanged against Flowtilla. It checks:
   - `/health` with `service: "basalt"`, which `llm-stats` uses to pick its parser (without it, it falls back to
     llama.cpp Prometheus names); `/v1/status` with its `service` field; `/slots`; `/props` (`model_path`,
     `model_alias`);
   - JSON `/metrics` and `/metrics?model=`;
   - `llm-serve` finds servers by their command line (basename `basalt`/`llama-server`, `-m serve.server`,
     `maya.py`), so as things stand it cannot see or stop a `flowtilla` process; the gate covers process identity;
   - `llm-stats` reads the engine processes' `--model`, `--gpu` and `--gpu-mode` arguments, so the Basalt engine's
     argv form is kept.
   No tool parses the `[server]` console lines, so the gate does not check them.
3. A real-GPU window booked in GPU-QUEUE.md: the Python router is stopped by its owner session, Flowtilla takes :8000
   with the same model config, a set test load runs, and the Python unit is restarted at the end (or at the first
   failure). Rollback = restart the Python unit; nothing in the Python tree changes. Made concrete (F5):
   - the live router is a one-off `systemd-run` unit, so the runbook records the exact rollback command (tree pin,
     config and environment) before the window;
   - GPU-queue runners that restore servers with `llm-serve -d router` must not restart Python during the cutover
     (they are frozen for the window, or `llm-serve` learns a Flowtilla profile);
   - shared state files (`ram-needs.json`, totals files, conversation-cache dirs) keep formats Python can still read
     after a rollback, or Flowtilla uses its own paths.
4. A runbook, written and dry-run before the window: pre-checks (both parsers read the same config to the same models
   and placements; keys, Host and CORS enforced; no stray children; cards free); the rollback trigger (any 5xx outside
   the test plan, a stuck hold, RAM under the floor, a tool gate failing) and its owner; teardown (Flowtilla ends its
   engines and the pids, VRAM and RAM are observed released before the Python unit starts); in-flight streams are
   allowed to finish within a bound; a short soak with the agreed load.
5. The user decides the switch; until then the Python router is the live one.
6. Option, proposed (F6): a canary on one GPU before the window. Python reserves a card for Flowtilla via
   `POST /v1/cards`, and Flowtilla serves Qwen4-35B-A3B there on another port for an opt-in opencode provider: a
   real-GPU soak without stopping :8000. Flowtilla's parking is set to 0 during it, because the two routers share
   host RAM.

## 11. Risks

| Risk | Mitigation |
| --- | --- |
| Three reference trees, never merged in Python | phase 1 ported the union and tested interactions in Rust; since 2026-12-07 the pin is the live tree, which has them merged (§1a) |
| design.md §4 drifting from the Python tests | the tests are the spec; corrections recorded (§13) |
| Behaviour drift while the Python router keeps changing | pinned commits; re-sync the parity table when they move; a drift log for APIs and dialects, goldens re-pinned before the shadow (§10.1) |
| Local models' churn on a large Rust port | small tasks, tests first, reviews |
| Python tests built on threads and timing | port the scenario through the actor under a paused clock |
| Byte parity with Python (jinja2, float repr) | parity corpora (template, floats, sampling) |
| Backends without memory reporting, mmap'd weights | per-pid anonymous memory from hw; memory model in capabilities |
| Shared :8000 capacity (DeepSeek reviews, other sessions) | pace runs, check `/v1/cards` and `free -g` before DeepSeek |

## 12. Decisions (the user, 2026-12-07)

1. No merged Python reference: the Rust port is where the three trees meet; their tests' union is the oracle. (2026-12-07: superseded. Since the rebase the live tree basalt-live-main already combines step 5, step 2 and the RAM guard on upstream main; §1a pins the reference to it, and the three-tree union is history.)
2. Phase 2 backends: Basalt first, then one generic OpenAI-HTTP-child adapter; no dedicated llama-server adapter.
3. Logging: `tracing` with OpenTelemetry (OTLP); no copy of Basalt's `[server]` lines.
4. Engines: generic wrappers driven by engine profiles; Maya through the generic adapter.
5. GitHub: public repository `sramteare/flowtilla` (https://github.com/sramteare/flowtilla), pushed 2026-12-07 after an
   author/email check, a secrets scan and a private-path
   check.

## 13. Plan check (2026-12-06): what changed

Reviewers: (a) a Claude agent on completeness against the three trees; (b) a Claude agent and DeepSeek on design
correctness; (c) DeepSeek on feasibility. Reports in `logs/reviews/plan-*.md` and `ds-plan-*.md`.

- References: the live tree is a third reference (13 live-only router tests); the ported set is the union (§1a).
- About 70 router tests had no owning task; every class now has one (§6), and big ones are split.
- Phase 1 now includes the HTTP surface the Python router tests drive (they are end to end through `serve(router)`)
  and an outcome -> status table, so tasks 7-11 have a test driver from the start; the dispatch is fixed by task 5.
- Phase 2 carries Qwen4-35B-A3B's tokenizer, template and dialect, without which no Basalt request can run.
- Missing behaviours placed: start-up registry, load path (restart tries, min-free-VRAM wait, boot_error, VRAM
  reserve), idle sleep, the periodic RAM floor guard, config file format, engine flag probes, card index mapping,
  pool-affinity inputs, security, shutdown order, the llm-stats gate.
- Backend trait completed (pid tree at spawn, slot count, wake check, death note, weights bytes and fingerprint,
  footprint, memory model); memory has one home (hw); only the actor kills.
- DeepSeek's correctness review added: the snapshot fields above (total VRAM, per-pid memory, held-pid liveness);
  a failed unload or park keeps the old model resident with its error (as the Python tests expect); a pool load is a
  transaction (one replica failing ends the loaded ones, bounded); the RAM ledger has two slots (promised, started
  but unmeasured) released at `OpDone(ok)` + measurement; the sleep gate sits inside the booking step; `/sleep` with a
  running turn answers busy; a hold keeps a queue position; tombstones expire. These and the grant/swap algorithm go
  into design.md §4 as task 0, before any router code.
- DeepSeek's feasibility review: phase 1 is about 34 small runs, not 13 (the task list is split by the 25-test /
  400-line rule); every run gets its own worktree and target dir; shared interface files have one owner and an
  integration task closes each batch; Python tests are classified ported/adapted/replaced/dropped, scheduling ported
  at Core level; the FakeBackend has a test API (held replies, event log, hooks, faults); one planted bug per
  behaviour plus time-boxed `cargo-mutants`, not one hand-written mutation per test; Rust-only guarantees get their
  own rows; the fuzz is redesigned, not translated; shape and probe tests moved to config and the Basalt adapter;
  cutover has a runbook and needs a Python reference branch.
- design.md §4 corrected where it contradicted Python tests: a hold waits untouched until no old turn runs, then
  drains its olds together, with its own drain bound, and a released hold cancels the drain; a blocked wake keeps the
  model parked; the RAM guard refuses before ending anything and an unmeasured model ends nothing; a choice whose own
  drain starts is not dropped (usability vs occupancy); turns queued before a hold keep FIFO; a swap's new load waits
  for its olds to be Cold; `/v1/load` places without a queued turn; pid reuse is guarded; design.md's phase numbers
  follow this plan.

## 14. Plan review (2026-12-07): what changed

After phase 1, five independent read-only reviews (phase 1 lessons; phase 2 adapters; phases 3-5 and the cutover;
architecture and guardrails; parallel process) and one consolidated change list. The user approved all of it
("Yes, apply all"). Where each item landed:

- **A. Close phase 1 honestly.** A1-A8 are rows of §6 "Phase-1 closing tasks". A4's preload deviation is in
  design.md §8; A4, A5 and A6 are single sources in §3.
- **B. Make the plan true again.** B1: the status line, §6 (run count) and §7.10 (push rule, now in line with §12.5).
  B2: §1a re-pinned to basalt-live-main 0db0a4faa, the older trees kept as history; §10.1 and §11 follow; the
  inventory notes the pin. B3: §7.11 (loom, shuttle, miri and cargo-fuzz marked planned) and `docs/checks.md`. B4:
  §2 and §3 describe the code as built.
- **C. Architecture fixes before phase 2.** C1-C4 are rows of §6 "Phase-1 closing tasks"; the rules are §7.11 (C1,
  C4), §7.13 (C1), §7.14 (C2), §7.15 (C3) and §3 (C3); the gate changes are in `docs/checks.md`.
- **D. Phase 2 prerequisites.** §6 "Phase-2 task table": D1 = P0a, D2 = P0b, D3 = P1, D4 = LA7 (its home named by
  P0a), D5 = LA6, D6 = LA5 and the §5 phase 2 row, D7 = LA1 and §5 ("What of the prototype").
- **E. Phase 2 task breakdown (proposed).** §6 "Phase-2 task table".
- **F. Phase order and a smaller cutover.** F1, F2: §5 phase 2 and 3 rows and the mapping paragraph; F3: the §5
  "MVP cutover" milestone and §10; F4: §10.2 and the inventory's `/health` row; F5: §10.1 and §10.3; F6 (proposed):
  §10.6.
- **G. Parallel operation.** §8a (G1-G7), with `tools/owners.toml` for G5; G2 also in §7 and `docs/checks.md`; G3 in
  §7.7. G7 (model choice) was dropped from the plan on 2026-12-09: the plan covers the router only.

What the reviews found to hold: the crate edges match §3; the engine does no scheduling; the router uses no HTTP
crates and talks to engines only through `Backend`; the actor single-owner design.
