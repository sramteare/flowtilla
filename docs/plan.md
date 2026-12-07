# Flowtilla: plan

Status 2026-12-07: plan written and checked by four reviewers (§13); waiting for the user's look before any code.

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
- Writing an inference engine. Flowtilla launches and drives engines; it does not run kernels.
- Changing the Basalt engine binary or the `.basalt` pack format.
- Mirroring the Python's file structure (handler.py mixes HTTP and routing; Flowtilla separates them).
- Multi-host clusters. Windows (Linux first; nothing Linux-only leaks out of the hw and engine-process modules).
- New API features beyond what the Python serves, until parity is reached.
- `before_load` (a Service hook no flag or config key sets; tests only) is not carried.

## 1a. Reference trees

No single Python tree has the whole router. Flowtilla ports the union, and resolves their interaction in Rust:

| Tree | Commit | Contributes | Router tests |
| --- | --- | --- | --- |
| `basalt-card-choice` | 9cf54085b | step 5 final: shapes, card choice, holds as states, outside processes, fuzz | test_router.py 217, test_router_fuzz.py 2, test_shape_drop.py 4 |
| `basalt-ram-room` | 612bd0dd3 | step 2 + RAM guard: room making, refuse-first, `ram-needs.json`, floor guard | test_router.py 111 (+1 RAM), test_parking.py 46 (+21 RAM) |
| `basalt-slots-live` (live on :8000) | ccf8e80fb | the trial card choice as live, plus live-only tests: multi-resident `/slots` (tags, `?model=`, 404), CoResidentPoolSlots, overlapping reserves, a resident hold left out of rows, `/slots` 503 at start-up | test_router.py 184 (13 not in the others) |

All three branch from 51d68801f; the ported test set is the union, de-duplicated by behaviour, each row of the parity
table naming its tree. Where two trees disagree, the newest commit wins and the row says so. There will be no merged
Python reference (the user, 2026-12-07): the Rust port is the first place the live tree, the final card choice and
the RAM guard meet, and the union of the three trees' tests is the oracle.

## 2. Abstractions

| Abstraction | What it is | Owner crate |
| --- | --- | --- |
| `Backend` (trait) | one engine kind: launch on given cards, report its pid tree as soon as spawned, readiness and health, slot count after ready, submit/stream/cancel, unload, (if capable) sleep/park/wake with a wake check, death note, weights bytes and a launch fingerprint, per-card footprint | flowtilla-engine |
| `Capabilities` | per backend: vision, tools, logprobs, grammar/structured output, prompt cache, sleep/park, can be ended, memory model (anonymous RSS vs mmap'd weights), multi-card modes, text or token prompts | flowtilla-engine |
| `ModelSpec` | a configured model: name, backend kind, files, launch options, placements | flowtilla-config |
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
death note.

## 3. Separation of concerns

One concern per crate. Dependencies only point down this list; anything else is a build error, checked by
`tests/deps.rs` (reads `cargo metadata`) and `cargo deny` bans.

| Crate | Concern | May depend on |
| --- | --- | --- |
| flowtilla-config | CLI and config file parsing, validation, the one config schema | (none of ours) |
| flowtilla-hw | reading the machine: cards, NVML-to-CUDA index map, free VRAM, GPU processes, available RAM, per-pid memory, pid liveness (with start time, against pid reuse); trait + NVML/procfs impl + fake | (none of ours) |
| flowtilla-engine | the `Backend` trait, process launch/health/readiness, two adapters (`basalt`, and the config-driven `openai_child` for every OpenAI-compatible engine); model-family encodings live in the adapter that needs them, or in flowtilla-models if several share them | config, models |
| flowtilla-models (only if shared) | chat templates, tokenizers, dialect output parsers shared by several adapters | (none of ours) |
| flowtilla-router | the single-owner state: placements, card choice, holds, RAM guard, scheduling, parking, start-up registry; no HTTP, no engine specifics; talks to engines only through the `Backend` trait | config, hw (trait), engine (trait) |
| flowtilla-api | API types and translation, outcome -> HTTP status/body; no router state | engine (request/response types), router (outcome types) |
| flowtilla-server | wiring, HTTP (axum), the `flowtilla` binary, security, telemetry, web UI, shutdown | all of the above |
| flowtilla-conformance | tests only: the parity harness against the Python reference | (none of ours; talks HTTP) |

Single sources: each rule has exactly one implementation, and every task names the ones it touches.

| Rule | Single source |
| --- | --- |
| config schema, defaults, precedence | flowtilla-config `schema.rs` |
| placement shapes expansion | flowtilla-config `placements.rs` |
| card usability (holds, outside processes, Stuck: decides refusal and whether a choice survives) | flowtilla-router `choice.rs` `usable()` |
| card choice ranking (groups, free, 8 GiB steps, round-robin, least load) and the sticky/committed choice | flowtilla-router `choice.rs` |
| state transition tables (replica, turn, hold) | flowtilla-router `core/transitions.rs` |
| RAM check (need, estimate, ledger, floor, refuse-first, room making, floor guard) | flowtilla-router `ram.rs` |
| invariants | flowtilla-router `core/invariants.rs` |
| bounds (every timeout value) | flowtilla-router `bounds.rs`, flowtilla-engine `bounds.rs` |
| backend capabilities | flowtilla-engine `capabilities.rs` |
| outcome/error -> HTTP status and body | flowtilla-api `errors.rs` |
| session key and prompt prefix (pool affinity inputs) | flowtilla-api `affinity.rs` |
| Python float formatting (Basalt protocol, templates) | flowtilla-engine `basalt/pyfmt.rs` |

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
| 2. Basalt + the generic adapter + OpenAI | the Basalt adapter (wire codec and session core; Qwen4-35B-A3B text: its tokenizer, template with jinja2 parity corpus, and dialect; engine flag probes), then the generic OpenAI-HTTP-child adapter with profiles for the engines the router serves, OpenAI chat/completions full, `/props`, `/v1/status`, `/tokenize`, `/detokenize`, `/apply-template`, the 501 family list, security (keys, key file, Host check, Origin/CORS, payload cap, chunked bodies) | conformance scenarios match the Python goldens (mock mode); Basalt adapter passes against `fake_batch.py`; the generic adapter against a scripted HTTP fake; one real-GPU smoke run per adapter via GPU-QUEUE |
| 3. APIs | Anthropic messages and count_tokens, Responses (and `POST /v1/responses/{id}` 404), tool calls, structured output and grammar, logprobs, logit_bias, documents, KoboldCpp and llama.cpp-compatible routes, per-backend translation | scenarios match; a capability-matrix test per backend |
| 4. The rest | vision, the other model families (Basalt adapter), conversation cache and disk parking, telemetry, Prometheus, monitor, totals/pricing, logs, web UI; `/v1/vram`, `/v1/trace`, `/v1/answer_now`; more engine profiles for the generic adapter | scenarios match; real-model dialect checks via the queue |
| 5. Shadow and cutover | §10 | the user decides the switch |

Feature inventory with each item's scope (core / basalt / ui-ops): [inventory.md](inventory.md). Mapping: core router
items -> 1; core OpenAI chat, health, models, cards, slots, load -> 1-2 as above; other APIs and request features -> 3;
basalt vision, caches and encodings beyond Qwen4 text, and ui/ops -> 4. Logging is `tracing` with OpenTelemetry (OTLP
export) from phase 1; Basalt's `[server]` console lines are not copied (a thin compatibility layer only if `llm-stats`
still needs them, or `llm-stats` changes).

What of the prototype (commit f19690b) is kept:
- the conformance harness -> flowtilla-conformance, after its open fix round (12 items from two reviews);
- `basalt-pyfmt` -> `flowtilla-engine::basalt::pyfmt`;
- the wire codec and `sampling_keys` port -> `flowtilla-engine::basalt::wire` (phase 2);
- `fake_batch.py` (extracted verbatim) -> the Basalt adapter's test fake;
- `basalt-models` (byte tokenizer, unfinished template) and the unfinished session core -> phase 2 material,
  re-briefed then.

## 6. Phase 1 task list (router port)

Each task: one run of a local model in its own git worktree with its own `CARGO_TARGET_DIR`, owned files, one
concern, tests first. Acceptance = its ported tests green; one representative planted bug per behaviour shown to make
them fail (a per-task mutation list), plus a time-boxed `cargo-mutants` pass on the functions it changed; clippy and
rustfmt clean. A task above ~25 ported tests or ~400 new lines is split. Phase 1 is about 34 runs. Python classes are
from CC tests/test_router.py unless a file is named.

Shared interface files have one owner each: `core/state.rs` (the `Core` fields), `core/dispatch.rs` (the event match),
`bounds.rs`, `driver.rs` (the Core-level test driver), `testing.rs` (the HTTP `TestServer`) and the `FakeBackend` test
API. Only the interface task of the current batch edits them, as small reviewed patches; a task that needs a new
field, event or bound asks for it before the batch starts. After each batch an integration task merges the worktrees,
runs the whole suite and the invariant checker, and fixes conflicts.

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

Model per task (§8): batch tasks alternate between the two Qwen models by kind and size, recorded in
`docs/qwen-ab.csv`; a paired benchmark set runs both.

## 7. Guardrails

1. Every task owns disjoint files and one concern; the task list names the owner. Two runs never edit one file.
2. Tests first: the ported tests are written (failing) before the code.
3. Every new test is shown to fail on a deliberately broken version (one script: mutate, run, restore, check md5).
4. No shared mutable state outside the router's owner task (no `Mutex`/`RwLock` around router or model state; a
   clippy `disallowed-types` rule in flowtilla-router).
5. Every wait has a bound; bounds live in the `bounds.rs` single sources.
6. clippy (pedantic for flowtilla-router) and rustfmt clean; `cargo test` green before any review.
7. Reviews before every commit: an independent Claude agent and a DeepSeek review split by area; only HIGH/MEDIUM
   block; one joint review, one fix round, a short check.
8. The reference Basalt trees are read only. The live router on :8000 is never restarted or
   stopped; test servers use other ports (never 8000/8013); one DeepSeek at a time.
9. Local models only (`llamacpp/*`), launched via `ocrun`; briefs carry the mistake-log guards (the prompt's first
   line names the first tool call; one concern per run; no /tmp, no /dev/null; read-only git).
10. No push and no GitHub repository until the user says so.
11. Static checks in CI from the first code commit (`tools/check.sh`, the same locally):
    - dependency direction: `tests/deps.rs` asserts only the allowed crate edges from `cargo metadata` (the router
      never depends on the API; the API never reaches router internals); `cargo deny` for licenses, advisories, sources
      and wildcard versions (crate direction is the deps test's job: cargo-deny's bans do not express it for path
      crates); `cargo modules` for module cycles inside a crate; `cargo machete` for unused
      dependencies; items `pub(crate)` by default;
    - duplication: `jscpd` over `crates/` failing on new duplicated blocks above a threshold;
    - lints: clippy pedantic (and selected nursery lints) with `-D warnings`, the deny list of item 12; rustfmt check;
    - concurrency and states: `loom` tests for the router actor's channel code and any lock or atomic, `shuttle` for
      randomized interleavings (the Rust twin of test_router_fuzz.py), `proptest` properties for the invariants (no
      card held twice, every state has an exit), exhaustive enums (and typestate where it fits) so illegal hold moves
      do not compile;
    - parsers: `cargo fuzz` and `miri` for the config and engine-protocol parsers;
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
    | miri | slow | essential for unsafe and parsers | undefined behaviour in low-level modules and parsers |
    | cargo-mutants | slow | essential | tests that cannot fail are the local models' most common test mistake |
    | cargo-fuzz | slow | essential for parsers | config and engine-protocol parsers take untrusted input |
    | loom / shuttle / proptest | slow (dev-deps) | essential for the router | the Python router's bug class was interleavings and invariants |
    | cargo-llvm-cov | slow | useful | shows code no test reaches; a report, not a gate |
    | cargo-audit | - | not installed | cargo-deny covers advisories |
    | cargo-semver-checks | - | not installed | nothing is published as a library yet |
    | cargo-udeps | - | not installed | cargo-machete covers it without nightly |

12. Brief guards from the observed failure profile: pinned dependency versions and "if an API is not in the crate
    source in `~/.cargo/registry`, stop and report"; no new dependencies without the brief naming them;
    `#![forbid(unsafe_code)]` and no tokio or locks in the router core; transition matches with no `_` arm; tests
    written directly in Rust (no generated heredocs); expected and golden values never edited to make a test pass;
    stop after each part and report rather than run on.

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
both router engines down.

Who writes code: opencode on the local models by default. When the same item fails twice (two fix rounds that do not
converge, or the model keeps misreading the brief), Claude may write that item itself, low-level modules included,
scoped to the failing item; tests first and proven to fail, the same reviews and the diff read before commit still
apply. Each such step-in is recorded in the model's ledger and in `docs/qwen-ab.csv`, and counts against that model.

## 8. Qwen A/B (the user's ask)

Both local Qwen models write tasks: `llamacpp/qwen4-35b-a3b` and `llamacpp/qwen3.8-flash-next`.

- Paired benchmark: a fixed set of about 10 phase-1 tasks of different kinds (pure logic, state machine, async,
  tests-only, config) runs on BOTH models, each in its own worktree, in random order, with the same brief. Reviews are
  blind: the reviewer sees "A" and "B", not the model. Results are paired deltas per task, not averages. This set is
  kept out of the ledgers' training records so it measures the models, not their feedback.
- The other tasks alternate between the models, balanced by kind; they add data but are not the comparison.
- Recorded per run (`docs/qwen-ab.csv` and the plan doc's table): model, effort, sampling, quantisation, context
  size, task id and kind, tokens in/out, lines changed, ported tests, wall minutes (from the first request to the
  report, excluding a model swap on the router), first-try `cargo test` pass, compile-error rounds, review findings
  (HIGH/MEDIUM/LOW), fix rounds until accepted, regressions found later in its code, stopped mid-task or ran out of
  output, and the router's load at the time.
- The :8000 router runs one model per card: both Qwen models at once need two free cards (not while DeepSeek is
  resident), so "parallel" means queued runs on the shared server, paced so no run waits behind a model swap.
- After about 20 runs per model, an assessment of which model for which kind of task, re-checked as the project goes
  on. Mistakes go to the per-model mistake ledgers (kept outside the repo).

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

1. Decision shadow: recorded live traffic and engine transcripts replayed into both servers with fake engines;
   router decisions, engine command streams and answers compared. No second router on real cards. There is no
   merged Python reference, so the shadow covers HTTP and choice-independent paths; holds, parking and the RAM guard
   are checked in the real-GPU window by a written checklist, on top of the ported tests.
2. Tool compatibility gate (its tests from phase 2 on, comparing the parsed fields): `bin/llm-stats` and `bin/llm-serve` work unchanged against Flowtilla (`/health`,
   `/v1/status` with its `service` field, JSON `/metrics`, `/slots`, `/props`, the console lines they parse).
3. A real-GPU window booked in GPU-QUEUE.md: the Python router is stopped by its owner session, Flowtilla takes :8000
   with the same model config, a set test load runs, and the Python unit is restarted at the end (or at the first
   failure). Rollback = restart the Python unit; nothing in the Python tree changes.
4. A runbook, written and dry-run before the window: pre-checks (both parsers read the same config to the same models
   and placements; keys, Host and CORS enforced; no stray children; cards free); the rollback trigger (any 5xx outside
   the test plan, a stuck hold, RAM under the floor, a tool gate failing) and its owner; teardown (Flowtilla ends its
   engines and the pids, VRAM and RAM are observed released before the Python unit starts); in-flight streams are
   allowed to finish within a bound; a short soak with the agreed load.
5. The user decides the switch; until then the Python router is the live one.

## 11. Risks

| Risk | Mitigation |
| --- | --- |
| Three reference trees, never merged in Python | port the union, test interactions in Rust, newest commit wins, ask the Python owner for a merged reference |
| design.md §4 drifting from the Python tests | the tests are the spec; corrections recorded (§13) |
| Behaviour drift while the Python router keeps changing | pinned commits; re-sync the parity table when they move |
| Local models' churn on a large Rust port | small tasks, tests first, A/B measurement, reviews |
| Python tests built on threads and timing | port the scenario through the actor under a paused clock |
| Byte parity with Python (jinja2, float repr) | parity corpora (template, floats, sampling) |
| Backends without memory reporting, mmap'd weights | per-pid anonymous memory from hw; memory model in capabilities |
| Shared :8000 capacity (A/B runs, DeepSeek reviews, other sessions) | pace runs, check `/v1/cards` and `free -g` before DeepSeek |

## 12. Decisions (the user, 2026-12-07)

1. No merged Python reference: the Rust port is where the three trees meet; their tests' union is the oracle.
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
  the A/B is a paired, blind benchmark; cutover has a runbook and needs a Python reference branch.
- design.md §4 corrected where it contradicted Python tests: a hold waits untouched until no old turn runs, then
  drains its olds together, with its own drain bound, and a released hold cancels the drain; a blocked wake keeps the
  model parked; the RAM guard refuses before ending anything and an unmeasured model ends nothing; a choice whose own
  drain starts is not dropped (usability vs occupancy); turns queued before a hold keep FIFO; a swap's new load waits
  for its olds to be Cold; `/v1/load` places without a queued turn; pid reuse is guarded; design.md's phase numbers
  follow this plan.
