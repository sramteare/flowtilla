# Flowtilla: design notes

> **Status (2026-12-06):** design notes from before the plan. [plan.md](plan.md) is authoritative: Flowtilla is
> engine-agnostic (a `Backend` trait; Basalt is one adapter), the phases and their numbers are the plan's, and the
> Python router tests are the specification. §4 is being rewritten from the Python router and its tests (plan task 0);
> where §4 below contradicts a Python test, the test wins. (Task 0 done 2026-12-07: §4 now points to the rule documents.) §5 and §5a describe the Basalt adapter and the HTTP surface.
> Decisions since (plan §12): the reference is now the live tree basalt-live-main 0db0a4faa, which carries card choice,
> the RAM guard and /slots (plan §1a, re-pinned 2026-12-07; the three-tree reading below is history); backends are the Basalt
> adapter plus one config-driven OpenAI-HTTP-child adapter; logging is `tracing` + OpenTelemetry (OTLP), so the
> `[server]` console-line question in §9 is closed.

Flowtilla began as a Rust rewrite of Basalt's Python front end (`serve/`, ~23k lines plus ~34k lines of tests). Since
2026-12-07 the reference is `basalt-live-main` 0db0a4faa (plan §1a). Until then it was the tree that ran live
(`basalt-slots-live/serve/`, commit ccf8e80fb), plus two router branches that are not merged
there yet: card choice (`basalt-card-choice`, feat/router-card-choice 9cf54085b, `docs/cards.md`) and the RAM guard
(`basalt-ram-room`, wip/router-ram-guard 359c85091). The C++/CUDA engine (`bin/basalt`) and the `.basalt` pack format
stay Basalt's: this server starts the engine as a child process and drives it over stdin/stdout. Engine changes are
allowed only as measured upstream PRs to Basalt, used behind a capability flag (plan §1, non-goals).

Why a rewrite: the Python router took twelve review/fix rounds on card choice and card holds alone, and a host OOM on
2026-12-06. The design reviews (`basalt-card-choice/logs/design/review-*.md`, `logs/restructure.md`) traced the bugs to
the same root causes every round. This design is built to remove those causes, not to translate the Python.

## 1. What went wrong in the Python router, and the rule that answers each

| Root cause (from the reviews) | Example | Rule here |
| --- | --- | --- |
| One fact kept in several hand-synced places | "who holds card N" in `reserved`, `holds`, `residents`, `current`, the queue and `hold._loaded` | State is stored once; everything else is derived by pure functions (§4.1). |
| A check made outside the lock its action takes | `cards()` read the sleep gate before taking `cv`; `place()` checked, released `cv`, then placed | There is no lock. One owner task holds all router state; a check and its action happen in the same message handling step (§3). |
| The worker acts on state it read earlier | `head.gpu_indices` read under `cv`, used after `cv` was released; "released while the drain ran" bugs | Long work runs in effect tasks that report back with an op id; the owner re-validates on the completion event, against the state of that moment (§4.1). |
| A hold was a fake model, so every model path needed an `isinstance` guard | 11 guards, each a bug site | A hold is its own type with its own state machine (§4.1). |
| Invariants written in comments, never checked | "no two holds share a card", "chosen implies a live turn" | `core::invariants::check` (and `check_at`) runs after every event in debug and test builds (§4.1). |
| Query helpers that mutate | `_placement_of` discarded from `chosen`; `_reap_holds` mutated the queue inside `_nowhere` | Readers take `&self`; only event handlers take `&mut self`. The compiler enforces it. |
| A worker thread with no crash guard and nothing to restart it | one stray NVML exception under `cv` bricked the server | The core is a pure function that returns errors as values; effect tasks are supervised and a panic in one becomes a failure event for its op (§3.3). |
| NVML and psutil read under the lock, on handler threads | blocking calls under `cv`, 20 wakes a second | Hardware is read by a sampler task; the core sees only the last snapshot (§3.4). |
| Waits with no bound | `cv.wait_for(...)` on shutdown, `with svc.fifo:`, engine lock acquisition | Every wait has a deadline, and the state it waits in has a timeout transition (§4.1). |
| Lock-order inversions (`park_lock` vs `cv`) | fix round 7 | No locks shared between tasks; one owner per piece of state. |
| Machine-specific defaults | card 1 is the desktop, two cards | Card count, VRAM and RAM are read at run time; no card numbers or counts in defaults. |

## 2. Crates

One Cargo workspace. Arrows are "depends on". The crate table and its allowed edges are plan §3 and
`tools/deps-allowed.toml`; where this section differs, those win.

```
flowtilla-server (bin) ──> every crate below
flowtilla-api ──> flowtilla-router, flowtilla-engine
flowtilla-router ──> flowtilla-engine, flowtilla-hw, flowtilla-config
flowtilla-engine ──> flowtilla-config, flowtilla-models
flowtilla-config, flowtilla-hw, flowtilla-models: none of ours
flowtilla-conformance (tests only, not created yet): HTTP scenarios, record/compare against any server
```

- **flowtilla-config**: the CLI (clap) and the JSON config file (`{"server": {...}, "engine": {...}, "models": [...]}`),
  with the Python's precedence (command line wins, for every model). Model entries, placements and shapes (`"gpu":
  "any" | "all"` expanded per card at start from the card count read at run time). Pure: parsing and validation only,
  no I/O beyond reading the file. Errors name the key and the model.
- **flowtilla-engine**: the `Backend` trait (`backend.rs`), capabilities, outcome types and `FakeBackend`; the shared
  process supervisor (`process/`: spawn, stop ladder, death note from the log tail); and the adapters: `basalt` (argv
  building, the stdin/stdout wire codec, the reader task, per-request streams, cancel) and the config-driven
  `openai_child`. A mock engine for conformance (byte-for-byte the Python `MockEngine`'s behaviour) is phase-2 task
  LA6. The Basalt adapter is tested end to end against the Python tests' own fake engine script (§5.5), without a
  GPU.
- **flowtilla-models**: tokenizers, the chat template, streaming detokenization on UTF-8 boundaries, and the
  per-architecture dialects of `serve/models/` (reasoning split, tool-call parsing, special tokens). Phase 1 carries
  the default (Qwen) dialect only; the rest come in phase 4.
  - Tokenizers: the byte tokenizer (the mock's) and Basalt's own BPE as packs ship it (`tools/tokenizer.py` in the
    Basalt tree, with its qwen35, sentencepiece and ignore-merges variants), ported, not the HF `tokenizers` crate;
    checked against Basalt's `tokenizer_parity.py` corpus.
  - Chat template: `minijinja` (with `minijinja-contrib`'s Python-compatible string methods), plus the Python setup's
    differences (`serve/frontend.py:58-64`): a `tojson` that writes like `json.dumps` (`", "`/`": "` separators,
    `ensure_ascii=False`, Python float repr, no HTML escaping), the custom `{% generation %}` tag, and Python repr for
    non-strings. A parity corpus renders the bundled template and every pack's exported template with jinja2 and with
    the Rust side over the dialect test fixtures (`serve/tests/fixtures`), byte for byte.
  - Python float repr: one shared formatter, `flowtilla_models::pyfmt` (shortest round-trip, Python's exponent and
    `.0` rules), used by the template's `tojson` and the engine's sampling words, with a table test.
- **flowtilla-router**: the owner task and its pure core: models, replicas, placements, card choice, turns and the
  queue, holds, the RAM guard, parking, the invariant checker. Split in two layers (§3): `core` (no I/O, no clock, no
  tokio) and `actor` (the tokio task that feeds events into the core and runs the effects it returns).
- **flowtilla-api**: serde types and translation for the OpenAI (chat/completions, completions, models), Anthropic
  (messages), Responses APIs, `/v1/cards`, `/v1/load`, `/slots`, `/metrics`, health; SSE framing; error bodies with the
  Python's exact status codes and shapes. It holds no routes: the axum routes are in flowtilla-server
  (`server/src/routes/`), and they call it.
- **flowtilla-hw**: hardware reads behind a `Hardware` trait: per-card free VRAM and processes (NVML via `nvml-wrapper`),
  available RAM (`/proc/meminfo`), pid liveness, the card count. A `FakeHardware` for tests that can also fail on
  demand. Only the sampler task calls it (§3.4).
- **flowtilla-server**: the binary: wiring, the axum routes, logging (`tracing` + OTLP; the Python's `[server]` console lines are not kept: no
  tool parses them, plan §10.2 / F4), telemetry, Prometheus text, the monitor, the static web UI (Basalt's `serve/web`
  files, embedded).
- **flowtilla-conformance**: the parity harness (§6).

## 3. Concurrency model

### 3.1 One owner, messages in, effects out

All router and model state lives in one value, `Core`, owned by one tokio task (the actor). Nothing else can read or
write it. HTTP handlers, effect tasks, the sampler and timers talk to it only through one command channel.

```
handler ──Command{.., reply: oneshot}──> actor ──core.handle(event, now) -> Vec<Effect>──> spawn effect tasks
effect task ──Event::OpDone{op_id, result}──> actor
sampler ──Event::Hw(snapshot)──> actor
timer (next deadline from core) ──Event::Tick──> actor
```

`Core::handle(&mut self, event: Event, now: Instant) -> Vec<Effect>` is synchronous and does no I/O. It changes state,
answers replies (an `Effect::Reply` carrying the oneshot), and asks for work (`Effect::StartOp {op, replica, kind, ..}` with
`OpKind::Load`, `Unload`, `Park`, `Evict`, `Sleep` or `WakeFromSleep`, `Effect::Kill`, `Effect::PersistRamNeeds`, ...). The actor runs each
effect in its own task, with the op's deadline, and the task's result comes back as `Event::OpDone`. Because the core
never awaits, a check and the action it guards are one step: there is no window between them for another request to
change the state.

Time is an argument (`now`), never read inside the core, so tests drive it.

### 3.2 Handlers

A handler never holds router state. To serve a chat request it allocates a `TurnId` (a never-reused u64 from an
atomic counter), sends `Command::Join {turn, model, kind, reply}` and awaits a `Grant` (or an error). The `Grant`
carries the replica's engine and its generation (`GrantedEngine`, `router/src/actor/handles.rs`); the handler
submits the request to that replica's engine session (§5.4) with a `Lease` naming the replica *and its generation*
(`engine/src/generate.rs`, §4.1); a session refuses a lease of an older generation. As built, both are `Clone` (the
`Lease` is `Copy`): the stale-generation guard is that generation check, not move-only ownership.

**A turn ends when the engine session says the request ended, not when the handler lets go.** Dropping the handler's
guard (the answer finished, the client went away, the handler panicked) only sends `Cancel {turn}` to the session.
The session sends `Event::RequestEnded {turn, replica, generation}` to the actor once the engine has really released
the request (`DONE`/`BDONE`, or the bounded drain after `STOP`/`BSTOP`, or the process gone). Only then does the turn
leave the running set. This is the Python's order (`chunks.close()` cancels the engine before `router.leave`,
handler.py:1108; a leaving batch request waits for its `BDONE`, process.py:1329), made structural: the actor cannot
park, unload or hand the slot to another turn while a slot still decodes.

Join and Leave travel on different channels, so the actor tolerates any order: a `Leave {turn}` (sent when a handler
gives up before it was granted) for an unknown turn leaves a tombstone that the later `Join` consumes, and a grant
whose reply cannot be delivered (the receiver is gone) is treated as that turn's leave at once. Ids are never reused.

Writes to the client have a deadline (60 s without progress, the Python's socket timeout, handler.py:158); a client
that stops reading is cancelled like one that left. The engine session never awaits a per-request channel: each
request's token channel has a fixed capacity, and a request whose channel is full is cancelled as too slow, so one
stalled client can never stall the session, the stdout reader or the engine's pipe. The capacity is a length of time, not of text: one event per decoded token, 4096 events, about 10 s of lag at 400 tok/s (T4.5: 64 events cancelled readers that lagged 0.2 s, and the reply ended with "stop" and no answer). A request cancelled as too slow ends with a 503 "cut off" error, not a finish, so the client knows the reply is incomplete; its request record then says "error" and keeps only the delivered count, because an error terminal carries no usage.

### 3.3 Supervision

- An effect task that panics is caught (`JoinSet` + `catch_unwind` on the join error) and reported as `OpDone {op,
  Err(Panicked)}`; the op's state machine takes its failure transition.
- An effect task that overruns its deadline is reported as `OpDone {op, Err(TimedOut)}` by the actor's deadline timer;
  the task is aborted, and the model goes to a state whose exit is a hard kill (§4.1).
- If the actor itself panics, the server exits with a non-zero status (systemd restarts it). A half-alive server that
  answers `/health` with a dead router is the worst outcome, so this is deliberate; it should never happen because the
  core returns errors as values, and a debug-build invariant failure is a test failure, not a production path.
- Two channels into the actor. Unbounded, for everything that reports or ends something and must never be dropped or
  block its sender: `Leave`, `Unsubmitted`, `RequestEnded`, `Spawned`, `ProcessExited`, `OpDone`, `Hw`, ticks. Bounded,
  for new work only (`Join`, `Reserve`, `Load`, ...), so a flood of requests applies back-pressure at the HTTP layer
  instead of growing memory. The actor never sends to its own bounded channel, and the engine session only ever
  sends to the unbounded one, so neither can block on the other.

### 3.4 Hardware readings

A sampler task reads `Hardware` on a fixed period (and on demand after an op finishes) and sends a snapshot
(`flowtilla_hw::hardware::Snapshot`: per card free VRAM and processes, available RAM, taken at). The core keeps the last one and its age. A decision that
needs a reading uses the snapshot; a snapshot older than its bound, or an unreadable card, is handled explicitly (the
same rules as the Python: an unreadable card is not "outside-busy", and a model whose cards cannot be read is refused
while any card is held). NVML never runs inside the core or on a handler.

The RAM guard does not trust a snapshot alone: RAM promised to loads already started but not yet visible in the
snapshot is subtracted (§4.1, "RAM ledger").

## 4. The router's behaviour (normative) and its Rust structure

**The behaviour is specified by two rule documents, extracted from the Python routers and their tests (task 0,
2026-12-07):**

- [design-rules-scheduling.md](design-rules-scheduling.md): turns, admission and grants, `waiting_before`, swaps,
  co-resident admission and load beside, pools and replica affinity, failed loads, preload, `/v1/load`, unload and
  idle rules, sleep control, `stop()`, every bound. Source: `basalt-card-choice` 9cf54085b.
- [design-rules-cards-ram.md](design-rules-cards-ram.md): card choice, outside processes, the sticky choice, the quick
  503, holds and `/v1/cards`, parking, the RAM guard, `/slots`, every constant and invariant. Sources:
  `basalt-card-choice` 9cf54085b (cards, holds), `basalt-ram-room` 612bd0dd3 (RAM guard), `basalt-slots-live`
  ccf8e80fb (`/slots`).

Each rule there cites the Python lines and the tests that pin it, and ends with a "Rust shape" line. A task ports the
rules its tests need; where this section's structure and a rule disagree, the rule wins and this section is fixed.
The earlier §4 (written before the extraction) is superseded; its review findings are folded into the rules.

### 4.1 Structure

- **`Core`** (`flowtilla-router::core`): all router state, `handle(event, now) -> Vec<Effect>`, synchronous, no I/O,
  no clock. Fields, one owner each (`core/state.rs`): models and their replicas (state enum per replica, generation,
  placement), the turn queue and running turns, the current model and resident order (co-resident off/on), the swap
  record (`Option<Swap>`: at most one; while it is in flight the scheduling pass makes no other decision, as the
  Python worker does), the pending choice per model, the round-robin pointers, holds, `card_errors`, the model cache
  (parked replicas, LRU), the RAM needs table and ledger, the last hardware snapshot, the sleep-control state,
  error records per model, tombstones.
- **Events**: commands from handlers (join, leave, unsubmitted, load, unload, reserve/release, sleep/wake, metrics
  views), engine reports (spawned with pid and generation, op done, request ended, process exited, kill requested),
  hardware snapshots, ticks.
- **Effects**: replies, op starts (spawn/load, unload, park, wake, evict, sleep), kills, persist RAM needs, log lines.
- **Ops** carry never-reused ids and deadlines; one live op per replica; a stale completion is logged and ignored;
  only the actor kills processes; a process is gone only when its pid is observed gone.
- **Replica states** follow the Python's lifecycle as the rules give it: cold, loading, resident, parked (asleep in
  the cache), asleep (idle or external sleep), and the exit states (unloading, exiting, killing, stuck); a failed
  unload keeps the replica resident with its error (rules S1-S7).
- **Holds** are records with their own states (booked, draining, resident; released, reaped, failed), a queue turn
  for ordering, and no engine: they are never RAM-checked or measured.
- **Invariants**: the seven `core::invariants::check` items and the six fuzz oracles of the rules (§6 of the cards/RAM doc),
  plus the Rust-only ones: one live op per replica, every non-idle state has a deadline, no turn on a stale
  generation, every turn answered once, pids observed.

### 4.2 Decisions where the Python branches disagree or interact (cards/RAM doc §7)

| # | Point | Decision |
| --- | --- | --- |
| 1 | base split | card choice from card-choice, RAM guard from ram-room; their combination gets its own Rust tests |
| 2 | RAM needs per card for `any` shapes | port exactly (per placement); sharing a measured need within a group is a later change (morning question) |
| 3 | card choice ignores RAM | port exactly |
| 4 | holds and RAM | holds carry no load kind and are never RAM-checked; their drain parks olds as the Python does |
| 5 | four evictors of parked copies | all are owner decisions emitting `Evict`; a replica already being evicted is skipped by its state |
| 6 | router-global `_waking` credit | per replica, passed with the weights-start event; the double count of a finished wake is not reproduced (morning question) |
| 7 | error mapping | RamShort keeps its 503 + Retry-After; the quick 503 of `_nowhere` stays without Retry-After |
| 8 | floor with the cache off | ram-room's rule: the floor applies with the cache on or off |
| 9 | free vs total VRAM | one snapshot carries both; choice reads free, the estimate reads total |
| 10 | failed wake falling back to a weights load | checked by the RAM guard in Rust (a deliberate difference, with a test) |
| 11 | RamShort during the start-up load | Rust answers 503 and lets a later request load, as ram-room's docs promise, instead of exiting (deliberate difference, morning question) |
| 12 | live vs card-choice holds | card-choice is authoritative; the live overlapping-reserve test is not ported (parity row "dropped: superseded") |
| 13 | outside processes evict parked copies | port exactly |

Deliberate differences are listed in §8 and in the parity table.

## 5. The engine protocol (as observed from `serve/engine/process.py`)

References are to `basalt-slots-live/serve/engine/process.py` (P) unless named; its module docstring (P:3-38) is the
authoritative summary, and the engine side's line formats are pinned in Basalt's `tests/program/protocol_lines_test.cpp`.
There is no version handshake: capabilities come from `--list-flags`, the `READY` line and `INFO` keys.

### 5.1 Spawn and readiness

- **argv**: `[engine_bin, "--serve", "--model", <abs pack path>, <pack words + command-line words, later wins>]`, plus
  `--vision` / `--vision-external`, `--gpu`, `--gpu-mode`, `--gpu-share` (per replica `--gpu N` for a pool),
  `--max-running N`, `--kv-pool off`, `--grammar on` when `bin/basalt --list-flags` (a separate short run, 30 s
  bound) lists it, `--more-samplers on` only when the server option is on *and* the binary lists it
  (server.py:420-425), `--gap-warnings` and `--trace-ring` only with `--debug` *and* listed (server.py:362-373).
  Unknown server flags pass through. `--max-running` is only the ask: the slot count is `INFO batch_slots` after
  READY (0 or absent = solo only; the Python warns when it is lower, process.py:443-448).
- **INFO keys the session reads** (absent = off / the default): `batch_slots` (slot count), `text_prompt`
  (GENT/PROMPT text allowed), `slot_cache` (a lone request may go back to solo), `slot0_solo` (slot 0 is the solo
  session: a lone request must not take the plain GEN path over it), `solo_any_slot` (SGEN), `continuous` (every
  request runs in a slot), `slot_context` (per-slot context), `prefill_yield_media` (BYIELD allowed on prompts with
  images), `eos_ids`, `logit_bias` (the vocabulary size; absent = no logit_bias), `engine` (version), plus the
  figures VRAM replies update (`expert_slots`, `vram_free_mib`). Each key's use is cited in the session's code and
  has a test for its absent default.
- **env**: the parent's, plus `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<cards>` when cards are chosen.
  cwd inherited.
- **Process guard**: on Linux the child gets its own process group and `PR_SET_PDEATHSIG=SIGKILL`, so it dies with the
  server. (Rust: `pre_exec` with `setpgid` + `prctl`; the Python forks from a long-lived anchor thread because
  PDEATHSIG fires on the *thread's* exit, and tokio's blocking threads come and go, so the spawn must happen on one
  dedicated long-lived thread here too.)
- **Pipes**: UTF-8 with replacement, framed on `\n` only (`\r\n` -> `\n`; a lone `\r` is data). stderr goes to the
  engine log with a `MM-DD HH:MM:SS ` prefix per line (rotated to `.1` at 10 MiB); stdout lines that are not protocol
  lines are copied there too.
- **Before READY**: `auto flags: ...` (a console line), `INFO k=v ...` (integers parsed), `VIDEO on|off ...`, then
  `READY <ctx> [stop]` (`max_context`; `stop` means `STOP` is honoured mid-request). Bound 900 s
  (`ENGINE_READY_S`), then kill; an exit before READY is a start error whose message comes from the log's error lines.
  Right after READY the server sends `STATS` once (turns on `XSLOT`/`XMAP`/`XGAP` console lines).

### 5.2 Commands (server -> engine)

One line each, space separated, token ids comma-joined. Sampling goes as optional `k=v` words, sent only when
meaningful: `temperature` (absent = greedy), `top_p`, `top_k`, `min_p`, `penalty_repeat|freq|present` with
`penalty_last_n` (default 64), `seed`, `tfs`, `typ`, `top_a`, `xtc_p|t`, `dyna_lo|hi|exp`, `sm_f|c`, `relax`, `cvec`,
`logit_bias=id:v,...` (sorted by id), `grammar=<compact JSON, spaces escaped>`, `gprompt=N`, `reply=N`, `logprobs=K`.
Floats are written as Python `repr` writes them (the shared formatter of §2), except `logit_bias`, which the Python
writes with `%g` (`f"{i}:{b:g}"`, api/logit_bias.py:41: six significant digits). The send predicates are those of
`sampling_keys` (process.py:959-1045), which is normative: temperature only > 0, tfs and typ only in (0, 1), top_a and
relax only > 0, xtc_t only with xtc_p > 0, sm_c only with sm_f > 0, dyna only when lo != hi, penalty_last_n only with
a penalty on, reply only > 0, cvec only when given. A golden table of request -> GEN line pins both.

| Command | Use |
| --- | --- |
| `GEN <max_new>[ kv] <ids>` / `GENI ... <emb_path> <ids>` | solo run; GENI with an image/video embedding file |
| `GENT <max_new>[ kv][ clip=1] <nbytes>[ plain=a:b,...]` + raw bytes | solo, text prompt (`INFO text_prompt=1`); `plain` spans are literal text |
| `PROMPT <nbytes>[ plain=...]` + bytes / `PROMPTI[ img] <ids>` | batch: hold a prompt, answered `PROMPT <handle> <n>` or `PROMPT ERR <why>` at once |
| `PMATCH <handle>` / `PFREE <handle>` | batch: per-slot cached match of a held prompt / drop it |
| `GEN`/`GENI` with `#<handle>[+ids]` | batch engine, a request running alone |
| `SGEN <slot> ...` / `SGENI` | solo on that slot's state (`INFO solo_any_slot=1`) |
| `BGEN <slot> <max_new>[ kv][ more=1] <ref>` / `BGENI` | admit into a batch slot |
| `STOP`, `BSTOP <slot>`, `BYIELD <slot>` | cancel solo/admission; cancel a slot; ask a long prompt read to yield |
| `VRAM [mib]`, `SLEEP`, `WAKE`, `TRACE`, `STATS`, `QUIT` | expert-cache resize; sleep/wake around the CUDA checkpoint; flight recorder; console stats; shutdown (stdin closed after) |
| `ENC <img> <out> ...`, `ENCV <video> <out> [kv]` | in-engine image/video encoder |

### 5.3 Messages (engine -> server)

- Solo: `PT <n> <max_new>` (GENT), `PP <read> <total> <ms> <tok/s>` (prompt progress), `PL ...` (live position),
  `RESUME <n>` (reused prompt tokens), `P <id> <lp> [<id>:<lp>...]` (logprobs, before its `T`), `T <id>`, then
  `DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> [optional fields by position]`; `finish` in
  `stop|length|cancel|error|room`. Optional trailing fields are parsed by length (older engines), at fixed
  positions, counting the `DONE` word as f[0] (process.py:739-756): f[1] generated, f[2] prompt_tokens, f[3]
  prompt_ms, f[4] decode_ms, f[5] finish, f[6] drafts accepted, f[7] drafts offered, f[8] reused (len >= 9), f[9]
  hits and f[10] lookups (>= 11), f[12] file reads (>= 13), f[14] prompt tokens read (>= 15), f[15] offloaded
  (>= 16), f[16] windows (>= 17); f[11] and f[13] are not used. Unit tests parse captured full and short lines.
- Batch: admission prints the solo lines then `BADM <slot> <0|1|2>`; `BWAIT <slot>` (no KV room, nothing ran);
  `BT <slot> <ids...>` per decode window; `BP <slot> ...` before its `BT`; `BDONE <slot> <n> <finish> <ms> [...]`
  with f[5] accepted, f[6] offered (only when both are digits), f[7] windows, f[8] hits, f[9] lookups, f[10]
  offloaded (all three digits), f[3] finish, f[4] decode ms (process.py:1255-1274); `YIELDED <slot> <read>`. `REUSED ...` is a recognized protocol line with no consumer
  (process.py:136): it is accepted and ignored, never logged as unexpected.
- Replies: `PROMPT`, `PMATCH <handle> <match>:<held> ...`, `VRAM k=v...`, `TRACE path=` / `TRACE ERR`, `ENC OK ...` /
  `ENC ERR`.
- Any time: `INFO k=v`, `CONV parked= bytes= ...`, `XSLOT`/`XMAP`/`XGAP`, `TRACE ...`.
- Errors: `ERR <text>`; `ERR context_overflow|context_no_room prompt=N ...: msg` is coded; texts with a
  `REQUEST_ERRS` prefix are HTTP 400, others 500; `FATAL_PREFIXES` lines end the process.

The Python routes lines by kind: `PROMPT` replies to one queue, `BT/BP/BDONE` to a per-slot queue, `TRACE` to another,
the rest to a shared queue; EOF closes every queue.

### 5.4 The engine session in Rust

`process.py` is 2.2k lines because a batch engine needs a scheduler of its own: holding prompts, matching slots
(session affinity, a 1024-token shared-head rule), moving a lone request between solo and batch (`STOP` -> `BGEN
#handle+generated`, and back with `slot_cache`), re-queueing on `BWAIT`, `BYIELD` for long reads. In the Python this
is guarded by `wlock`, `ctl` and per-slot queues shared by request threads. Here it follows the same rule as the
router: **one engine-session task per replica owns the process's stdin, the slot table and the held prompts**.
Requests send it `Submit {turn, lease, prompt, sampling, max_new, session, reply: mpsc<TokenEvent>}` and `Cancel
{turn}`; a reader task parses stdout lines into typed `EngineLine` values and sends them to the session task, which
routes them to the right request stream. Nothing else writes to stdin. Besides `Cancel` (drop the request's
remaining tokens, STOP/BSTOP, free the slot) there is `SoftStop {turn}` (the Python's `stop_soon`: send STOP but keep
the tokens already decoded, for `/v1/answer_now` and the reasoning-budget wrap, service.py:1834-1847, 2010-2022).
Side commands are of two kinds: `Trace` and `Vram` are processed between stdout lines even while requests decode
(TRACE must answer mid-decode within 15 s); `Unload`, `Park`, `Sleep` and `Wake` run only when the session has no
request in flight, or are refused with "busy" (the Python's non-blocking `fifo`). Each has its bound.

The session task is built like the router: a pure `SessionCore::handle(input, now) -> Vec<Output>` (inputs: submits,
cancels, engine lines, ticks; outputs: stdin lines, token events, `RequestEnded`, deadlines) with its own state enums
(per request: `Holding{handle}` -> `Admitting{slot}` -> `Solo` | `Batched{slot}` -> `Draining` -> ended; per slot:
free / busy(request); the solo/batch moves as explicit transitions) and its own invariants, checked after every input
in debug and test builds:

1. a slot is busy iff exactly one live request holds it;
2. every held prompt handle is freed exactly once (`PFREE`), and never used after;
3. every submitted request gets exactly one terminal event (`RequestEnded`), whatever the order of cancel, `DONE`,
   `BDONE`, `BWAIT`, `YIELDED` and EOF;
4. every waiting request has a deadline (silence watchdog, drain bound);
5. at most one admission or solo run is in progress (the Python's `ctl` lock as a state, not a lock).

A property test drives random interleavings of submits, cancels and the fake engine's lines (including EOF in any
state) and checks the invariants and the terminal-event rule; it must catch planted bugs before it counts.

Bounds (all carried over): silence watchdog `ENGINE_SILENCE_S` 300 s, extended during prompt reads (chunk / 50 tok/s
before the first `PP`, then 3x the previous chunk); `VRAM` 120 s, `ENC` 300 s, `TRACE` 15 s; close = `QUIT`, wait 20 s
(300 s with the disk conversation cache), SIGTERM, 20 s, SIGKILL, 20 s, then `EngineStuck`. A timeout kills the
process (the replica goes `Killing`, then `Cold` once the pid is observed gone, §4.1); requests end with the death
note (exit code or signal, last `ERR`, last log error block).

Sleep/wake use the CUDA driver's checkpoint API on the engine's pid (`cuCheckpointProcessLock/Checkpoint/Restore/
Unlock`, `serve/engine/suspend.py`): `SLEEP` (expects a `VRAM` line), then lock + checkpoint; `WAKE` after restore +
unlock; on failure `WAKE`. Precisely (process.py:777-795): `SLEEP` -> the `VRAM` reply, then the RAM check
(`ram_check()`, "no ram" refuses) and the per-card footprint read, and on a refusal `WAKE` before any checkpoint;
only then lock + checkpoint. Rust calls the driver through `libloading` (no link-time CUDA dependency).

### 5.5 The mock

The Python `--mock-engine` is in-process at the `generate()` level, not a wire-level fake: each `--script` text is
tokenized (byte tokenizer when no tokenizer dir), `<|im_end|>` appended, and the ids yielded one by one up to
`max_new`; several scripts are used in turn, the last repeating; `--max-running N >= 2` admits N at once, FIFO;
`max_context` 32768; no unload/sleep (they answer "unsupported"). Model name `basalt`, the `Qwen` dialect and the
bundled `chat_template.jinja`. Conformance runs both servers in this mode, so `MockEngine` in Rust must match it
exactly (same token stream, same byte tokenizer, same template rendering, hence the same `prompt_tokens`).

Separately, a fake engine speaks the real wire protocol: the Python tests' `FAKE_BATCH` script
(`serve/tests/test_parallel.py:28-293`: INFO, READY, PROMPT/PROMPTI, PMATCH, PFREE, GEN/SGEN/BGEN,
BT/BP/BDONE/BADM/BWAIT, BYIELD/YIELDED, BSTOP, STATS, QUIT, with flags for slot cache, windows, `BWAIT`, slot-0 solo,
reuse) extracted verbatim to `conformance/fake-engine/fake_batch.py` by `tools/extract_fake_engine.sh`. It is not
ported: the Rust engine session is tested end to end against the very script the Python's own tests use, and the
engine-wire parity mode (§6) runs both servers against it.

### 5.6 The config profile schema (P0b, frozen 2026-12-07)

A model runs on one of two engines: Basalt, driven in code over its stdin/stdout protocol (§5.2), or any
OpenAI-compatible server (`llama-server`, `vLLM`, `SGLang`, Maya), driven by data. The data is an **engine
profile**, and it is frozen here so P0a's generic adapter and LB1's built-in profiles are written against one
schema. Python: no counterpart — `serve/` drives Basalt alone (§4), so it reads no `"profiles"` section.

The profile is data only (`flowtilla-config`'s `profile.rs`): no I/O, no process code, and no branching beyond
parsing and checking what a profile says. An `if` in a profile means it should have been a code adapter (plan §6,
LB1). Its `argv` and `env` words are templates carrying exactly eight placeholders — `{model_path}`, `{port}`,
`{alias}`, `{cards}`, `{free_vram_mib}`, `{n_cards}`, `{shares}`, `{save_dir}` — which the adapter fills at launch.
`{save_dir}` is the eighth argv/env placeholder: the model's save folder, `<log dir>/slot-saves/<model>`,
created at start when the profile saves.
`{free_vram_mib}` is handed in by the router from its hardware snapshot, because the engine crate may not read the
hardware (plan §3). `{n_cards}` is the number of cards in the launch, decimal, and `{shares}` the per-card shares
as a comma list in the order of `{cards}`, each the shortest decimal of its `f64`; the two are what a multi-card
launch word needs as data (`--tensor-parallel-size {n_cards}` on vLLM, `--tp-size {n_cards}` on SGLang (`--tp-size`, SGLang fields/parallel.py:49-55),
`--tensor-split {shares}` on `llama-server`), and rendering them is the adapter's (LB1), not the schema's.

```json
{"version": 2,
  "profiles": [{"name": "llama",
    "argv": ["llama-server", "--model", "{model_path}", "--port", "{port}", "--alias", "{alias}",
             "--tensor-split", "{shares}"],
   "env": [["CUDA_VISIBLE_DEVICES", "{cards}"], ["LLAMA_ARG_NGL", "{free_vram_mib}"]],
   "cwd": "/opt/llama.cpp",
   "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
   "slots": {"path": "/slots", "format": "llama_server_json"},
   "metrics": {"path": "/metrics", "format": "prometheus_text"},
   "stop": "quit_then_signals",
   "sleep": {"sleep_path": "/sleep", "wake_path": "/wake"},
   "caps": {"tools": true, "grammar": true, "logprobs": false, "vision": false,
            "prompt_cache": true, "multi_card": "tensor_parallel"},
   "card_index": "cuda"}],
 "models": [{"model": "m.basalt", "alias": "L", "backend": "openai_child", "profile": "llama"}]}
```

`name`, `argv`, `env`, `health`, `stop` and `caps` are required; `slots`, `metrics`, `sleep`, `cwd`, `card_index`,
`service_path`, `service_timeout_s` and `save` default respectively to none, none, none, none, `"nvml"`, none, 600
and none. `"profiles"` is a **list** of profile objects, each carrying its own
`"name"` once — an object would make the user write the name twice (outer key and inner `"name"`), and the two
could silently disagree. The profile is found by that `"name"`, which is the word a model entry's `"profile"`
names, and a refusal names the profile by its place in the list (`profiles[0].argv`). A model entry with no
`"backend"` is Basalt, so every v2 config written before profiles existed parses exactly as it did (plan §6,
P0b: "Basalt v2 config files unchanged").

**Built-in profiles.** A model entry may name one of the four built-in profiles — `llama_server`, `vllm`, `sglang`, `maya` (`flowtilla-config`'s `profiles/*.json`) — without writing a `"profiles"` section. The file's own profile wins when it carries the same name, so a built-in is overridden by redefining it. Flowtilla only: Basalt reads no `"profiles"` section, so there is no Python behaviour to match.

**Capability gate (P3).** Flowtilla only: Python ships no generic child profiles, so there is no Python behaviour to match. A request that asks an `openai_child` engine for a capability its profile's `caps` do not offer is refused before it is forwarded, the same way as a request that names a tool it does not offer (`openai_child::caps::caps_refusal`; a 400 `invalid_request_error`). The checks run in this order:
- `tools` without `caps.tools`; `tool_choice: "none"` is exempt, since it sends no tools;
- `response_format` without `caps.grammar`;
- a request's own GBNF `grammar` or `grammar_schema`, on every child profile, because the OpenAI body has no field for one (the message points to `response_format`). A json_schema grammar counts as the format's own only when the format is json_schema with the same schema;
- `logprobs` without `caps.logprobs`;
- image or video parts without `caps.vision`.

The message names the profile, e.g. `tools: the vllm engine profile serving this model does not support tool calls`. A `response_format` the profile can serve is forwarded as OpenAI's own field; a json_schema format gets `"name": "response"` when it has none, since vLLM requires one. The built-in caps are:

| profile | tools | grammar | logprobs | vision |
| --- | --- | --- | --- | --- |
| llama_server | yes | yes | yes | no |
| vllm | no | yes | yes | yes |
| sglang | yes | yes | yes | yes |
| maya | yes | no | yes | yes |

**Conversation save (P6.11).** Flowtilla only: Python drives Basalt alone.
An `openai_child` profile may carry `save` with `save_path` and `restore_path`, both required to start with `/`, contain `{slot}` and carry no other `{...}` placeholder; `bound_s` is 1 to 3600 (default 60), `min_tokens` is 0 or more (default 1024), and a profile with `save` must have `slots`.
The built-in `llama_server` profile passes `--slot-save-path {save_dir}` and carries that block, so every llama-server model saves by default; a file-defined profile of the same name without the block turns it off.
At every stop of such an engine that answered ready (unload, evict, and the restart, shrink and swap paths that call them), before the stop signal, the backend reads the slot table and POSTs save for each slot under one `bound_s` deadline.
Each body is `{"filename": "<first 16 hex of SHA-256 of the card-free save identity>-slot<id>.bin"}`; a reply whose token count is under `min_tokens` has its file deleted, and a save never changes the stop.
The engine log records `conversation save: saved N conversations (slots ...; T tokens) in Xs`, a partial line naming each slot that was not saved and why, `nothing to keep`, or `not saved: the slot table did not read: ...`; a profile without save logs `conversation save: not saved: profile <name> has no save API`.
At the next start, inside readiness and before the start reports ready, the backend removes save files of other save identities (another model or words); if the current save identity's file exists, it restores each slot that has one under the same bound, then deletes the file, and a refused restore also deletes it. The restore happens inside readiness, before the start reports ready; the save prefix is the launch fingerprint without the cards, so a model brought back on other cards restores; only an engine that answered ready is saved; and a router shutdown's bounds grow by the save bound for such engines.
One `conversation restore:` line is logged when anything was restored, refused or removed; llama-server reuses a restored slot for the next turn by its longest-common-prefix slot choice, and the router does no matching.
For models whose engine saves, `/metrics` gains per-model (`model_name`) counters `flowtilla_conversation_saves_total`, `flowtilla_conversation_save_failures_total`, `flowtilla_conversation_saved_tokens_total` and `flowtilla_conversation_save_seconds_total`; the JSON engine block has `conversation_saves {saved, failed, tokens, seconds}`.
llama-server has the save API; vLLM has no save endpoint, only launch-time KV connectors such as LMCache; SGLang has no endpoint, its HiCache with a file storage backend writes to disk itself; Maya has no route, its engine parks conversations in its own folder; Basalt writes conversations to disk itself, unchanged.

The refusals, each naming the location first as `serve/config.py` does:

| refused | message |
| --- | --- |
| a `"profiles"` that is not a list | `"profiles": expected a list of profiles` |
| a key that is not a profile setting | `profiles[<index>].<bad>: not a profile setting (name, argv, env, cwd, health, slots, metrics, stop, sleep, caps, card_index, service_path, service_timeout_s, save)` |
| a placeholder that is not one of the eight | `profiles[<index>].argv[i]: unknown placeholder '{foo}' (expected {model_path}, {port}, {alias}, {cards}, {free_vram_mib}, {n_cards}, {shares}, {save_dir})` |
| a `cwd` that carries a placeholder | `profiles[<index>].cwd: unknown placeholder '{foo}' (a path takes no placeholders)` |
| a `save_path` that is not an absolute path containing `{slot}` | `profiles[<index>].save.save_path: a path such as "/slots/{slot}?action=save" (it names the slot with {slot})` |
| a `save_path` with an unknown placeholder | `profiles[<index>].save.save_path: unknown placeholder '{foo}' (only {slot})` |
| a `bound_s` that is not whole seconds from 1 to 3600 | `profiles[<index>].save.bound_s: whole seconds from 1 to 3600` |
| a `min_tokens` that is negative or not a whole number | `profiles[<index>].save.min_tokens: a whole number of tokens (0 or more)` |
| a `save` block without `slots` | `profiles[<index>].save: needs "slots" (the slot ids to save come from the slot table)` |
| an `argv` with no command in it | `profiles[<index>].argv: a profile needs a command to launch` |
| two profiles with one name | `profiles: '<name>' names two profiles: give each its own name` |
| a `"backend"` that names no engine | `models[i]: "backend": '<word>' is not one of basalt, openai_child` |
| an `openai_child` with no profile | `models[i]: "backend": "openai_child" needs a "profile"` |
| a profile that names none in the section and no built-in | `models[i]: "profile": '<name>' names no profile in "profiles"` |
| a profile on a model that runs no engine which needs one | `models[i]: "profile": '<name>' needs "backend": "openai_child"; a Basalt model has no profile` |

**What P0a added to `LaunchSpec`** (`flowtilla-engine`'s `backend.rs`, which P0b does not touch). Before P0a it
carried `model`, `model_path`, `cards` and `flags`. The fields below, landed with P0a, are what a profile-driven
launch needs and what `ModelSpec`/`LaunchOptions` in `flowtilla-config` already resolve, so P0a carries them through:

- `card_index: CardIndexSpace` — which numbering `cards` uses, the profile's `"nvml"` or `"cuda"`. Decision
  2026-12-07 (LB1 review): there is no mapping step. Every profile of a CUDA engine sets
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` in its `env`, so CUDA numbers the cards in PCI bus order, which is NVML's order:
  the router's (NVML) card numbers are the child's CUDA numbers as they are. An engine that takes NVML numbers
  itself (Maya's `--gpus`) gets them unchanged. `card_index` records which one a profile's words mean.
- `engine_words: Vec<String>` (P0a round 4) — the entry's own engine words (`shared_words` then `own_words`, the Python's order:
  ctx-size, mmproj, ...), which a profile-driven launch appends to the child's argv. `flags` holds the ROUTER's
  entry words (`--alias`, `--gpu`, `--gpu-share`, `--max-running`, sampling defaults) and never reaches a child
  engine's command line: vLLM and llama-server exit on words they do not know (LB1 review, HIGH).
- `cwd: Option<String>` in the profile (P0b addition) — the working directory a child starts in (Maya runs
  `python maya.py` from its checkout). The built-in Maya profile has none and names a launcher on PATH; a
  config profile names the checkout.
- `gpu_mode: Option<String>` and `shares: Vec<f64>` — the entry's `--gpu-mode` and per-card `--gpu-share`, which
  the profile's `{cards}`, `{n_cards}` and `{shares}` expansions and the engine's own multi-card words all need
  (`{n_cards}` is `cards.len()`, `{shares}` is `shares` in the order of `cards`).
- `vision: Option<String>` — the entry's `--vision`. Note the brief calls this an mmproj path; the Python has no
  mmproj-path key (Basalt keeps the projector inside the pack as the `vision/mmproj` section,
  `serve/engine/modelfile.py:73-81`), and the entry key `vision` is a mode (`serve/config.py:27`,
  `serve/engine/vision.py:819`). It carries the mode.
- `port: Option<u16>` and `alias: Option<String>` — the two placeholders the profile's `argv` and `env` templates
  need that are not the model's; the router owns both, and each is `None` until the router assigns it.
- `free_vram_mib: Vec<u64>`, one per card in `cards`, in the same order — passed in by the router, since the
  engine crate may not depend on `flowtilla-hw` (plan §3).

`ModelSpec::name` is the model's identity for `{alias}` and for `/v1/models`: its `--alias`, else its model
file's name, else `"basalt"` (`serve/server.py:658`, `flowtilla-router`'s `SlotEntry::name`).

## 5a. HTTP surface (from `serve/handler.py`)

The Python uses `ThreadingHTTPServer` with HTTP/1.0 (an SSE stream ends by closing the connection), a 60 s per-read
body timeout and a 256 MiB payload cap. Routes (all carried over; the phase in brackets):

- GET: `/` and `/web/*`, `/fonts/*` (web UI) [4]; `/api-monitor`, `/api/monitor` [4]; `/metrics` (JSON, or Prometheus
  text by Accept / `?format=prometheus`) [4]; `/api/logs`, `/api/logs/stream`, `/api/state/stream` [4]; `/health`,
  `/api/health` [1]; `/status`, `/v1/status` [1]; `/v1/models`, `/models`, `/v1/models/{id}` [1]; `/props` [1];
  `/slots` [2]; `/v1/cards` [2]; `/api/extra/version` [3].
- POST: `/v1/chat/completions` [1]; `/v1/completions` [1]; `/v1/messages`, `/v1/messages/count_tokens` [3];
  `/v1/responses` [3]; `/tokenize`, `/detokenize`, `/apply-template` [1]; `/api/v1/generate`,
  `/api/extra/generate/stream`, `/api/extra/tokencount` (KoboldCpp) [3]; `/load`, `/unload`, `/v1/load`, `/v1/unload`,
  `/models/load|unload` [2]; `/sleep`, `/wake` [2]; `/v1/cards` [2]; `/v1/vram`, `/v1/trace`, `/v1/answer_now` [4];
  `/api/pricing`, `/api/totals-reset`, `/api/monitor/clear` [4].
- Auth: `Authorization: Bearer` or `x-api-key` (401 `authentication_error`); without a key, POSTs to `/v1/*` from a
  foreign Origin are 403, control routes need JSON (415) and a same-host or trusted Origin. OPTIONS answers 204 with
  CORS headers. `/v1/v1/messages` and `/v1/v1/messages/count_tokens` map to the single-`v1` paths. Unknown `/v1/*` POST is the OpenAI 404 `unknown_url`; a
  known-family unsupported path 501 `unsupported_endpoint`; GET on a POST-only path 405 with `Allow: POST`.
- Errors: `EngineError` 500 `server_error`; bad body 400/413/408 `invalid_request_error`; `ModelBusy` 409
  `model_busy`; `GpuBusy`/`EngineStarting`/`ModelUnavailable`/`EngineDied`/`EngineStuck` (and `RamShort`) 503
  `server_error` with Retry-After where the Python sets it (`RamShort` comes from the RAM-guard branch, not the live
tree); starting 503 with Retry-After. Unknown model: OpenAI 404
  `model_not_found` with `param: "model"`, Anthropic `not_found_error`; with a single model any name is served.
- SSE: `Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`; `: keep-alive` comments,
  also while queued. OpenAI: `data:` frames, first delta `{"role":"assistant","content":""}`, deltas
  `reasoning_content` / `content` / `tool_calls`, optional `prompt_progress` chunks, the last chunk carries
  `finish_reason`, `usage` (with `prompt_tokens_details.cached_tokens`) and `timings`; `stream_options.include_usage`
  adds a `choices: []` usage chunk; a mid-stream error is a `data: {"error":...}` frame then `[DONE]`. Anthropic and
  Responses use `event:` + `data:` frames in their own orders (phase 3).

The Rust server answers HTTP/1.1 (axum/hyper) and ends SSE with the chunked terminator. Conformance compares bodies,
status codes and the headers clients read, not the transport framing.

## 6. Conformance harness

One set of HTTP scenarios, run against the Python server (`python -m serve.server --mock-engine ...`) and the Rust
server, compared response for response. It is built before phase 1 code, so parity is measured from the first route.

- **Scenarios** are data files (`conformance/scenarios/*.json`): the server arguments (mock script, max-running,
  config file), then steps: method, path, headers, body, `stream: true|false`, optional `parallel` groups and waits.
- **Runner** (`basalt-conformance`): `run --target <name>` spawns the target on a free port (never 8000/8013), runs
  every scenario, and writes normalized results; `compare <a> <b>` diffs two result sets; `record` stores the Python
  results as goldens under `conformance/golden/`, so the Rust server can be checked without the Python tree.
- **Normalization** (rules in `conformance/normalize.json`, so they change without code): generated ids
  (`chatcmpl-*`, `cmpl-*`, `msg_*`, `resp_*`, `call_*`, `toolu_*`) become stable placeholders by order of appearance;
  listed keys keep their key and have the value masked, so presence is still compared: `created`, `created_at`,
  `timings`, `started`, `uptime_s`, `last_request_at`, `last_timings`, `machine`, `percent`. JSON is compared
  structurally (a key present on one side only is a difference); SSE streams event by event. Compared headers:
  content-type, retry-after, allow, cache-control, x-accel-buffering (never Date or Server). Everything else must
  match exactly, including status codes, error bodies and the chunking of streamed deltas. The log and state streams
  (`/api/logs*`, `/api/state/stream`) and `/metrics` are compared by shape only (phase 4).
- **Parallel scenarios** use one mock script (the Python mock's script choice is unsynchronized under batching,
  mock.py:64-76) or pin the order with a delay.
- **Self-test**: the harness is proven able to fail: a scenario run against a deliberately wrong target (a recorded
  golden with one field changed) must report the difference.

What the mock mode can and cannot compare. The Python `--mock-engine` sits at the `generate()` level and has no
unload, sleep or delay; the Python router reads real NVML. So mock-mode parity covers the HTTP layer, the template,
the dialect's output parsing, streaming and errors, and nothing below `generate()`. Three more modes close the gap:

1. **Engine-wire parity** (plan phase 2): both servers drive the same fake engine (`fake_batch.py`) (a pack-shaped fixture with a
   tokenizer and template, so the Python accepts it as `--model`), and the harness diffs the engine's received stdin
   byte for byte (GENT/PROMPT, sampling words and float formatting, STOP/BSTOP order) as well as the HTTP answers.
   This compares `RESUME`/`cached_tokens`, logprobs and grammar words that the mock never reaches.
2. **Router parity** (plan phase 1-2): a local reference branch of the Python tree (`conformance-ref`: the live tree +
   card choice + the RAM guard merged, plus a conformance-only patch: fake hardware read from a JSON file the harness
   writes, a mock engine with unload, sleep and a delay) runs router scenarios with several mock models; the Rust
   server takes the same fake-hardware file. Scenarios with concurrency are written so that their outcome does not
   depend on arrival order, or pin the order with the mock's delay.
3. **Ported unit scenarios**: the Python router tests' scenarios (test_router.py, the twelve rounds' probes) become
   rows of the Rust core's table-driven tests, since many need fakes no HTTP scenario can reach.

## 7. Phases

See [plan.md](plan.md) §5 and §6. (The earlier phase table here used different numbers and is removed.)

## 8. Deliberate changes from the Python

- A failed wake that falls back to a weights load goes through the RAM guard (§4.2 #10).
- A RamShort during the start-up load answers 503 instead of ending the server (§4.2 #11).
- The wake credit is per replica; a finished wake is not credited twice (§4.2 #6).

- A queue deadline (30 min default) where the Python waits until the client leaves.
- HTTP/1.1 with keep-alive instead of HTTP/1.0 closing every connection; SSE ends with the chunked terminator.
- `ram-needs.json` written by one writer task with an atomic rename; reserve's 202 decided by the core at its 1 s
  deadline, so the answer and `/v1/cards` agree.

- **Preload turns run on their engine (recorded 2026-12-07, plan review A4).** In the Python a granted preload turn
  holds nothing: it has `holds=False`, counts in no running total and does no engine work
  (`docs/design-rules-scheduling.md`:23, router.py L728, L1005). In Rust a granted preload turn stays Running on its
  engine while it still counts in no running total. Every check that asked "does a turn run here?" through the
  running totals therefore missed it, and an engine was ended under a running preload. That caused four fixes on
  2026-12-07: the hold drain (5facd14, fuzz seed 2824), idle sleep (73201b4), the swap gate (9480cd4, seed 8839) and
  `/v1/unload` (a8b67e3). The check was written out in four places (schedule.rs:192 and :1251,
  sleep/check.rs:210, holds/drain.rs:309, at f16bb81). Plan §6 closing task A4 (done) replaced them with one gate,
  `core::transitions::may_end` ("may this replica be ended") and `may_end_model`, which count every running turn on
  the replica, preload turns included; every path that ends, parks, sleeps or unloads a replica asks it.

## 9. Open questions

- (Closed 2026-12-07, plan §10.2 / F4.) The Python's `[server]` console line formats are not kept: no tool parses
  them; llm-stats picks its parser from `/health service:"basalt"` and reads JSON `/metrics`.
- Engine-wire parity needs a pack-shaped fixture the Python accepts as `--model` with a fake `--engine-bin`; how
  small that fixture can be is checked at the start of phase 1.
