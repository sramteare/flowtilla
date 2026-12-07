# Flowtilla: design notes

Flowtilla began as a Rust rewrite of Basalt's Python front end (`serve/`, ~23k lines plus ~34k lines of tests). The reference is the tree
that runs live today (`basalt-slots-live/serve/`, commit ccf8e80fb), plus two router branches that are not merged
there yet: card choice (`basalt-card-choice`, feat/router-card-choice 9cf54085b, `docs/cards.md`) and the RAM guard
(`basalt-ram-room`, wip/router-ram-guard 359c85091). The C++/CUDA engine (`bin/basalt`) and the `.basalt` pack format
stay Basalt's: this server starts the engine as a child process and drives it over stdin/stdout.

Why a rewrite: the Python router took twelve review/fix rounds on card choice and card holds alone, and a host OOM on
2026-12-06. The design reviews (`basalt-card-choice/logs/design/review-*.md`, `logs/restructure.md`) traced the bugs to
the same root causes every round. This design is built to remove those causes, not to translate the Python.

## 1. What went wrong in the Python router, and the rule that answers each

| Root cause (from the reviews) | Example | Rule here |
| --- | --- | --- |
| One fact kept in several hand-synced places | "who holds card N" in `reserved`, `holds`, `residents`, `current`, the queue and `hold._loaded` | State is stored once; everything else is derived by pure functions (§4.6). |
| A check made outside the lock its action takes | `cards()` read the sleep gate before taking `cv`; `place()` checked, released `cv`, then placed | There is no lock. One owner task holds all router state; a check and its action happen in the same message handling step (§3). |
| The worker acts on state it read earlier | `head.gpu_indices` read under `cv`, used after `cv` was released; "released while the drain ran" bugs | Long work runs in effect tasks that report back with an op id; the owner re-validates on the completion event, against the state of that moment (§4.4). |
| A hold was a fake model, so every model path needed an `isinstance` guard | 11 guards, each a bug site | A hold is its own type with its own state machine (§4.3). |
| Invariants written in comments, never checked | "no two holds share a card", "chosen implies a live turn" | `Core::check_invariants()` runs after every event in debug and test builds (§4.7). |
| Query helpers that mutate | `_placement_of` discarded from `chosen`; `_reap_holds` mutated the queue inside `_nowhere` | Readers take `&self`; only event handlers take `&mut self`. The compiler enforces it. |
| A worker thread with no crash guard and nothing to restart it | one stray NVML exception under `cv` bricked the server | The core is a pure function that returns errors as values; effect tasks are supervised and a panic in one becomes a failure event for its op (§3.3). |
| NVML and psutil read under the lock, on handler threads | blocking calls under `cv`, 20 wakes a second | Hardware is read by a sampler task; the core sees only the last snapshot (§3.4). |
| Waits with no bound | `cv.wait_for(...)` on shutdown, `with svc.fifo:`, engine lock acquisition | Every wait has a deadline, and the state it waits in has a timeout transition (§4.5). |
| Lock-order inversions (`park_lock` vs `cv`) | fix round 7 | No locks shared between tasks; one owner per piece of state. |
| Machine-specific defaults | card 1 is the desktop, two cards | Card count, VRAM and RAM are read at run time; no card numbers or counts in defaults. |

## 2. Crates

One Cargo workspace. Arrows are "depends on".

```
basalt-server (bin) ──> basalt-api ──> basalt-router ──> basalt-engine ──> basalt-config
        │                   │               │                  │
        │                   └─> basalt-models (encodings, dialects, chat template, tokenizer)
        └─> basalt-hw (NVML, /proc/meminfo, pid liveness; trait + fake)
basalt-conformance (bin): HTTP scenarios, record/compare against any server
```

- **basalt-config**: the CLI (clap) and the JSON config file (`{"server": {...}, "engine": {...}, "models": [...]}`),
  with the Python's precedence (command line wins, for every model). Model entries, placements and shapes (`"gpu":
  "any" | "all"` expanded per card at start from the card count read at run time). Pure: parsing and validation only,
  no I/O beyond reading the file. Errors name the key and the model.
- **basalt-engine**: the engine process: argv building from config, spawn, the stdin/stdout wire codec, the reader
  task, per-request streams, cancel, stderr capture into the log ring, exit detection. An `Engine` trait with two
  implementations: `ProcessEngine` (the real binary) and `MockEngine` (byte-for-byte the Python `MockEngine`'s
  behaviour, for conformance and tests). `ProcessEngine` is tested end to end against the Python tests' own fake
  engine script (§5.5), without a GPU.
- **basalt-models**: tokenizers, the chat template, streaming detokenization on UTF-8 boundaries, and the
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
  - Python float repr: one shared formatter (shortest round-trip, Python's exponent and `.0` rules), used by the
    template's `tojson` and the engine's sampling words, with a table test.
- **basalt-router**: the owner task and its pure core: models, replicas, placements, card choice, turns and the
  queue, holds, the RAM guard, parking, the invariant checker. Split in two layers (§3): `core` (no I/O, no clock, no
  tokio) and `actor` (the tokio task that feeds events into the core and runs the effects it returns).
- **basalt-api**: axum routes and serde types for the OpenAI (chat/completions, completions, models), Anthropic
  (messages), Responses APIs, `/v1/cards`, `/v1/load`, `/slots`, `/metrics`, health; SSE framing; error bodies with the
  Python's exact status codes and shapes.
- **basalt-hw**: hardware reads behind a `Hardware` trait: per-card free VRAM and processes (NVML via `nvml-wrapper`),
  available RAM (`/proc/meminfo`), pid liveness, the card count. A `FakeHardware` for tests that can also fail on
  demand. Only the sampler task calls it (§3.4).
- **basalt-server**: the binary: wiring, logging (the `[server]` console lines the Python prints, kept where clients
  or the user's tools read them), telemetry, Prometheus text, the monitor, the static web UI (Basalt's `serve/web`
  files, embedded).
- **basalt-conformance**: the parity harness (§6).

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
answers replies (an `Effect::Reply` carrying the oneshot), and asks for work (`Effect::Load {op, model, placement}`,
`Effect::Unload`, `Effect::Park`, `Effect::Wake`, `Effect::Kill`, `Effect::PersistRamNeeds`, ...). The actor runs each
effect in its own task, with the op's deadline, and the task's result comes back as `Event::OpDone`. Because the core
never awaits, a check and the action it guards are one step: there is no window between them for another request to
change the state.

Time is an argument (`now`), never read inside the core, so tests drive it.

### 3.2 Handlers

A handler never holds router state. To serve a chat request it allocates a `TurnId` (a never-reused u64 from an
atomic counter), sends `Command::Join {turn, model, kind, reply}` and awaits a `Grant` (or an error). The `Grant`
carries an `EngineLease`: a non-cloneable handle naming the replica *and its generation* (§4.1). The handler submits
the request to that replica's engine session (§5.4) with the lease; a session refuses a lease of an older generation.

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
stalled client can never stall the session, the stdout reader or the engine's pipe.

### 3.3 Supervision

- An effect task that panics is caught (`JoinSet` + `catch_unwind` on the join error) and reported as `OpDone {op,
  Err(Panicked)}`; the op's state machine takes its failure transition.
- An effect task that overruns its deadline is reported as `OpDone {op, Err(TimedOut)}` by the actor's deadline timer;
  the task is aborted, and the model goes to a state whose exit is a hard kill (§4.5).
- If the actor itself panics, the server exits with a non-zero status (systemd restarts it). A half-alive server that
  answers `/health` with a dead router is the worst outcome, so this is deliberate; it should never happen because the
  core returns errors as values, and a debug-build invariant failure is a test failure, not a production path.
- Two channels into the actor. Unbounded, for everything that reports or ends something and must never be dropped or
  block its sender: `Leave`, `Unsubmitted`, `RequestEnded`, `Spawned`, `ProcessExited`, `OpDone`, `Hw`, ticks. Bounded,
  for new work only (`Join`, `Reserve`, `Load`, ...), so a flood of requests applies back-pressure at the HTTP layer
  instead of growing memory. The actor never sends to its own bounded channel, and the engine session only ever
  sends to the unbounded one, so neither can block on the other.

### 3.4 Hardware readings

A sampler task reads `Hardware` on a fixed period (and on demand after an op finishes) and sends a `HwSnapshot {
taken_at, cards: [free_mib, processes], avail_ram_mib }`. The core keeps the last one and its age. A decision that
needs a reading uses the snapshot; a snapshot older than its bound, or an unreadable card, is handled explicitly (the
same rules as the Python: an unreadable card is not "outside-busy", and a model whose cards cannot be read is refused
while any card is held). NVML never runs inside the core or on a handler.

The RAM guard does not trust a snapshot alone: RAM promised to loads already started but not yet visible in the
snapshot is subtracted (§4.6, "RAM ledger").

## 4. State machines

States are Rust enums whose variants carry the data valid in that state, so "loading with no placement" or "resident
hold with a drain op" cannot be written. Transitions are methods on `Core` that match on `(state, event)`
exhaustively; an impossible pair is an `unreachable!`-free error value that the invariant checker reports.

### 4.1 Replica (one engine of a model)

A model has one replica, or one per card for a pool. Each replica has a **generation**, bumped at every spawn; every
event from an engine process carries the generation it belongs to, so a late event of an old process (an exit, a
`RequestEnded`) can never move the current one. **A process is gone only when its pid is observed gone** (the
process task's `waitpid`, reported as `ProcessExited {pid, generation}`), never because a timeout was asserted.

```
Cold ──Load──> MakingRoom{deadline}        (RAM guard, §4.6: waits for evicted pids to be gone + a fresh snapshot)
MakingRoom ──fits──> Loading{op, placement, need_mib};  ──no fit | deadline──> Cold (queued turns get RamShort)
Loading ──Spawned{pid, gen}──> Loading     (pid known; in the server's own-pids set from here on)
Loading ──OpDone(ok)──> Resident{placement, gen, since, draining: None}
Loading ──OpDone(err) | op deadline──> Exiting{pid}     (a failed or overrun load still owns its process; no pid yet: Cold)
Resident{draining: None} ──a swap, hold or unload wants it──> Resident{draining: Some(reason)}   (no new grants;
                                                         running turns go on)
Resident{draining: Some} ──no running turn left──> Unloading{op} | Parking{op}
                                                         (Parking only if no hold covers its cards, else Unloading)
Resident ──Sleep{op} (idle sleep, /sleep)──> Sleeping{op}
Sleeping ──ok──> Asleep{gen, ram_mib};  ──err──> Resident (WAKE sent) | Exiting{pid};  ──op deadline──> Exiting{pid}
Parking ──ok──> Asleep (in the model cache = parked);  ──err | op deadline──> Exiting{pid}
Asleep ──Wake{op}──> Waking{op} ──ok──> Resident;  ──err | op deadline──> Exiting{pid}
Asleep ──End (room making, a hold on its cards, cache prune, unload)──> Exiting{pid}   (kill: no QUIT to a
                                                         checkpointed process)
Unloading{op} ──OpDone | op deadline──> Exiting{pid}   (QUIT sent)
Exiting{pid} ──ProcessExited{pid}──> Cold               (RAM ledger and VRAM claim released here, not before)
Exiting{pid} ──deadline──> Killing{pid}                 (SIGTERM, then SIGKILL the group)
Killing{pid} ──ProcessExited{pid}──> Cold;  ──deadline──> Stuck{pid}
Stuck{pid} ──ProcessExited{pid}──> Cold   (the card stays occupied and the model refuses loads, reason in /v1/models)
any state with a pid ──ProcessExited{pid, gen} (unexpected: a crash)──> Cold
                         (running turns end with the death note; the state's live op is closed as failed; a restart
                          is a new Load through the RAM guard)
```

Parked is `Asleep` while the model cache holds it (the Python's `ModelCache`); idle sleep (`--idle-sleep`) and the
external `/sleep` reach the same `Asleep` state, and `external_sleep` (only `/wake` reclaims it) is a flag on it. A
spawned process's pid is recorded before `READY`, so an aborted load never orphans an engine the core does not know.
A replica's process set includes its vision sidecar when it has one (phase 2 on): the sidecar's pid is in the
own-pids set and its exit is a crash of the replica's vision, restarted under the same bounds.

### 4.2 Turn

```
Queued{model, kind, since} ──grant──> Running{replica, generation}
Queued ──Leave (client left before the grant)──> (gone)
Queued ──model failed / refused (RamShort, held cards, unknown model)──> (gone, reply Err)
Running ──RequestEnded (from the engine session)──> (gone)
Running ──replica ProcessExited──> (gone, the request gets the death note)
Queued ──deadline──> (gone, reply 503)
```

The Python's queue wait has no deadline: it waits until granted or the client leaves (handler.py:350-365, a
keep-alive comment every `QUEUE_BEAT_S` on streams, a socket poll every 0.5 s otherwise). Here the client-gone check is
explicit (a failed keep-alive write, or the connection's close notification), and a queue deadline exists too, with a
large default (30 min) so it never fires in normal use: this is a deliberate change, listed in §8.

Who ends a running turn: the handler holds the `Grant`; if it drops the grant before it ever sent `Submit` to the
session (an error in between, the client gone), the drop sends `Unsubmitted {turn}` and the actor ends the turn. Once
`Submit` is sent, the session owns the ending: it answers every `Submit` with exactly one `RequestEnded`, including a
`Submit` it refuses (a stale generation, a session already gone). `Join` carries the request's session key and prompt
prefix, which the grant rule uses for pool replica affinity (router.py:1035-1063).

The grant rule (who runs next, the swap/beside decision) is a pure function of the queue, the replicas and the holds.

### 4.3 Card hold (`POST /v1/cards`)

A hold is a record, not a model, and it has **no op of its own**:

```
Booked{cards, holder, pid?} ──every card clear (derived)──> Resident
Booked ──a replica on its cards cannot be ended (no unload, Stuck, an Unload/Park op failed)──> Failed(reason)
Booked|Resident ──Release──> Released
Booked|Resident ──pid gone (snapshot)──> Reaped
```

`Booked` is bounded transitively: it waits only for running turns (bounded by §4.5) and for its replicas' own ops
(each bounded, ending in `Cold` or `Stuck`; a `Stuck` replica fails the hold with its reason). A release of some of a
hold's cards (`ReleaseSome`) shrinks the hold and keeps its state; only a release of its last card is terminal. The
reserve's HTTP reply is a pending reply id held by the actor beside the hold: the core answers it on the hold's
`Resident`, on any terminal state, or at its 1 s deadline with 202, exactly once. The documented repeat rules (same
holder: its status back and its pid taken; a different live pid: 409; all-or-nothing booking; a pid not running at
reserve time: 400, a zombie counts as running) are checks in the booking step, each with a test. Holds are not kept
across a restart.

Booking a hold, in the same step as its checks: every `Resident` replica whose cards touch the hold's gets
`draining: Some(hold)` (no new grants; its running turns go on), and takes its own `Unloading` op once no turn runs
(never `Parking`: a parked copy would stay on the held card). After every event, a derived pass ends (`Asleep ->
Exiting`) any asleep or parked replica on a card of a non-terminal hold, so one that reached `Asleep` after booking is
caught too. The hold becomes `Resident` by a derived check after every event: no replica in any state but `Cold` has
a card of the hold. Ordering: a booked hold waits only for turns already running on its cards. Turns queued for a
model whose every placement now touches a held card fail at once with the 503 of §4.6 (the same answer a new request
gets); turns of a model with another available placement are re-placed there. Terminal states leave the table at
once and write `card_errors` for a failure; the reserve's waiter is answered from the terminal reason (never "ok" for a
hold that left). A replica whose Unload finishes after its hold was released goes on to `Exiting` and `Cold` as usual. The rules of
`docs/cards.md` (all-or-nothing reserve, 409 naming the other holder, pid per hold, release by holder vs operator,
outside processes steering only the choice between placements, co-resident required) carry over unchanged; the
conformance scenarios pin each one.

### 4.4 Ops

Every effect that takes time is an op with an id (a never-reused u64), a target replica, a kind and a deadline. The
target's state names the op it waits for. An op has exactly one terminal: whichever of its `OpDone` and its deadline
comes first; the other is recognized by id and ignored. An `OpDone` whose op id is not the one the target waits for
is stale: it is logged and ignored (the Python "released while it ran" class). At most one op runs per replica. A
replica op started for a hold that is then released still completes on the replica along §4.1; nothing is
orphaned.

### 4.5 Bounds

| Wait | Bound | On timeout |
| --- | --- | --- |
| engine start to ready | 900 s, fixed (the Python's `ENGINE_READY_S`) | Exiting -> Killing, turns fail |
| unload / park / sleep / wake | per kind (the Python's command bounds) | Exiting -> Killing |
| Exiting (QUIT sent) | 20 s, or 300 s with the disk conversation cache | Killing |
| Killing (SIGTERM, then SIGKILL the group) | 20 s + 20 s | Stuck (the pid is still watched; the card stays occupied) |
| a request running | engine silence watchdog (§5.4) and the 60 s client write deadline | cancel, then the session's bounded drain |
| a session's drain after STOP/BSTOP | the Python's bounds (2 s for a batch slot's BDONE) | the replica goes Killing (process group killed) |
| a draining replica (`draining: Some`) | its running turns' bounds (the two rows above) | -- (it moves on when they end) |
| a booked hold | transitively: its cards' running turns and its replicas' ops, each bounded; a `Stuck` replica fails it | Failed |
| a request waiting in the queue | 30 min default (a change, §8) | 503 |
| room making (§4.6) | until the evicted pids are gone and a newer snapshot arrived, bounded | the load is refused (RamShort) |
| a reserve's HTTP answer | ~1 s | 202 pending (the hold keeps its state) |
| handler waiting for a reply from the actor | per command | 503 "router busy" (should never happen; counted in metrics) |
| shutdown | fixed | remaining children killed |

Every state has either its own deadline or a bound by its dependencies, as in the table. Only `Cold`, `Resident`
(not draining), `Asleep`, `Stuck` (watched by pid on every snapshot) and a resident hold are waits without an end,
and each of them leaves on demand.

### 4.6 Stored once, derived elsewhere

Stored: replicas (with state), holds (non-terminal only), the turn queue, the running turns per replica, the card
choice per model (`choice: Map<ModelId, PlacementId>`, one writer), `card_errors`, the RAM-needs table, the last
hardware snapshot, the RAM ledger.

Derived (pure `&self` functions): which models are on a card, who holds a card, whether a placement is free, the load of
a placement, the round-robin pick, whether a model is "nowhere" (every placement held), the `/v1/cards` and
`/v1/models` views.

**Card choice** (from `docs/cards.md`): groups in written order, then free cards, then most free VRAM in 8 GiB steps,
then round-robin between equals; when none is free, the least loaded placement of all groups, whose residents are
drained. Both the normal pick and the least-loaded fallback, and every load path, use ONE predicate,
`card_available(card)`: no non-terminal hold (Booked counts from the moment it books), not outside-busy, no replica
`Draining` or in `Exiting/Killing/Stuck` on it, and no VRAM ledger claim by another loading model. A model none of
whose placements passes is refused at once (503 naming the card and its holder). `choice` is only a pending-load
record: it exists from the first pick until the replica reaches `Loading` (then the replica's own placement is the
record), and is dropped when the model's last queued turn leaves or a card of it stops being available. The
round-robin pointer advances only on a successful load.

**RAM guard** (from the ram-room branch, the 2026-12-06 OOM): before every weights load (swap, beside, restart after a
crash, start-up, `/v1/load`) the core computes the need **per replica and sums it over the replicas the load
starts** (a pool's need is the sum): each replica's measured need (largest process RAM seen during and after its
load, persisted in `ram-needs.json` under the cache root, keyed by the pack's real path, its size, that replica's
card set and a hash of the launch argv), or, unmeasured, an estimate (pack size minus the cards' VRAM, floored at 0).
As in the branch's final docs, an unmeasured model is not refused for its estimate: the estimate is logged and the
load measures it; it does enter the room-making (parked models are ended to make room for it). No snapshot yet, or a
snapshot older than its bound (2 s), means the guard waits for a fresh one (bounded; then refuses). RAM that an
in-flight unload or park of the same swap will free is credited only once the process is observed gone. `available = snapshot.avail_ram - ledger(loads started, not yet measured)`. If `available -
need < floor`, parked models are ended least recently used first (a wake in the same swap is credited); if it still does
not fit, the load is refused (`RamShort`, 503 with Retry-After and the numbers). A wake is never refused. Ending
parked models to make room puts the load in a bounded `MakingRoom` wait: it starts only once the evicted pids are
observed gone *and* a snapshot taken after that shows the RAM, so RAM still held by exiting processes is never counted
twice. The ledger entry is taken when the load starts and released when the process's measured RSS shows in a
snapshot (then the snapshot counts it) or the process is gone; a VRAM ledger does the same for cards, so two loads
started between snapshots cannot both pick the card the first one fills. The floor is the highest `ram-reserve-mib`
of any model plus a fixed margin, as in the branch. The branch's LOW follow-ups (peak vs steady
measurement; idle-sleep models invisible to the room maker; mixed pool replicas; a wake that becomes a restart) are
decided here, not inherited: measure the peak during the load; count an asleep model as parked for room making;
credit per replica; route an engine-initiated restart through the guard.

**Outside processes** (`--outside-mib`): a card where a process the server did not start holds more than the limit is
taken for the choice between placements and for holds only. The server's own pids include every child of every engine
it started (the Python only knew direct children). `0` turns the detection off, which is what a container whose NVML
pids differ from the server's needs (PID namespaces are not otherwise handled). The card count is read from the
hardware at start and never cached as 0 from a transient failure (it is retried with a bound, then the start fails).

### 4.7 Invariant checker

`Core::check_invariants(&self) -> Result<(), Violation>` runs after every `handle` in debug and test builds
(`cfg(any(debug_assertions, test))`; a feature flag turns it on in release for the shadow run). It checks at least:

1. no two non-terminal holds share a card, and no hold lists a card twice; no replica in any state but `Cold` shares
   a card with a `Resident` hold; no replica is `MakingRoom`, `Loading`, `Waking`, `Sleeping` or `Parking` on a card
   of any non-terminal hold;
2. holds have no ops; every replica on a card of a `Booked` hold is `Cold`, `Resident{draining: Some}`, `Unloading`,
   `Exiting`, `Killing` or `Stuck`; every pending reserve reply belongs to a non-terminal hold;
3. every replica in `Loading`, `Sleeping`, `Parking`, `Waking` or `Unloading` has exactly one live op whose id
   matches; `Exiting`, `Killing` and `MakingRoom` have a registered deadline instead; no other state has an op;
4. every key of `choice` has a queued turn and its replica is `Cold` or `MakingRoom`, and every card of its placement
   is `card_available`; every queued turn has exactly one pending reply;
5. running turns exist only on `Resident` replicas (draining or not) of the generation they were granted, never more
   than the replica's slot count (`INFO batch_slots`, or 1), and a draining replica gets no new grant;
6. no card carries two replicas whose placements are exclusive, counting `Loading` and `MakingRoom` replicas;
7. every replica in `MakingRoom` or `Loading` has a RAM and VRAM ledger entry, and every ledger entry belongs to a
   replica in `MakingRoom`, `Loading`, or `Resident` whose RSS no snapshot has shown yet;
8. every state that the bounds table gives a deadline has one registered;
9. every replica with a recorded pid is in `Loading` (after `Spawned`), `Resident`, `Sleeping`, `Asleep`, `Parking`,
   `Waking`, `Unloading`, `Exiting`, `Killing` or `Stuck`, and every pid in the own-pids set belongs to such a
   replica (or its sidecar);
10. a running turn ends only on `RequestEnded`, `Unsubmitted` or its replica's exit; turn and op ids are never reused.

In release builds (the shadow run) a violation is logged and counted in `/metrics`, never a panic.

Tests: unit tests per transition; table-driven scenarios (the twelve rounds' findings, one row each, with the invariant
that catches it); and a property test (`proptest`) that drives random interleavings of joins, leaves, reserves,
releases, pid exits, op completions in any order, op failures, timeouts and snapshot changes, checking the invariants
after every event and answer consistency at the end (a reserve never answered ok for a hold that left, every turn
answered exactly once). The property test must fail on a planted bug before it counts (the lesson of the 2026-12-06
harness that could not fail).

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

1. **Engine-wire parity** (phase 1): both servers drive the same fake engine (`fake_batch.py`) (a pack-shaped fixture with a
   tokenizer and template, so the Python accepts it as `--model`), and the harness diffs the engine's received stdin
   byte for byte (GENT/PROMPT, sampling words and float formatting, STOP/BSTOP order) as well as the HTTP answers.
   This compares `RESUME`/`cached_tokens`, logprobs and grammar words that the mock never reaches.
2. **Router parity** (phase 2): a local reference branch of the Python tree (`conformance-ref`: the live tree +
   card choice + the RAM guard merged, plus a conformance-only patch: fake hardware read from a JSON file the harness
   writes, a mock engine with unload, sleep and a delay) runs router scenarios with several mock models; the Rust
   server takes the same fake-hardware file. Scenarios with concurrency are written so that their outcome does not
   depend on arrival order, or pin the order with the mock's delay.
3. **Ported unit scenarios**: the Python router tests' scenarios (test_router.py, the twelve rounds' probes) become
   rows of the Rust core's table-driven tests, since many need fakes no HTTP scenario can reach.

## 7. Phases

| Phase | Scope | Done when |
| --- | --- | --- |
| 0 | repo, this design, the plan doc, the conformance harness recording the Python mock server | harness runs against the Python reference; design reviewed |
| 1 | config, engine (session task over the process + mock + fake-engine), byte and Basalt BPE tokenizers, the chat template with its jinja2 parity corpus, the default (Qwen) dialect's reasoning split, OpenAI chat/completions with streaming, `/v1/models`, `/health`, `/status`, `/v1/status`, `/props` (capabilities as the phase delivers them, listed as a known difference until phase 4), `/tokenize`, `/detokenize`, `/apply-template`; the actor with one model | phase-1 scenarios match the Python goldens; `ProcessEngine` passes against the fake engine; one real-GPU smoke run (a GPU-QUEUE row) |
| 2 | router: co-resident models, placements and shapes, card choice, holds and `/v1/cards`, outside processes, RAM guard, parking, `/slots`, `/v1/load` | router scenarios match; property test clean and proven on planted bugs |
| 3 | Anthropic messages, Responses, tool calls, structured output and grammar, logprobs, logit_bias, documents | scenarios match |
| 4 | vision, all model encodings, conversation cache and parking to disk, telemetry, Prometheus, monitor, web UI | scenarios match; real-model tests for each dialect via the queue |
| 5 | shadow and switch (below) | an agreed shadow window with no unexplained differences; the user decides the switch |

Phase 1 already runs the actor with one model (no direct-engine path), so the handler API does not change in phase 2.
It also carries what the live Qwen4-35B-A3B pack needs to start at all beside text: its tokenizer and template; vision
for that pack is phase 4, so the phase-1 GPU smoke run uses a text-only start.

Phase 5 never runs two routers on the same cards and RAM at once (that is the contention the RAM guard exists for):
(a) a decision shadow: recorded live traffic (request bodies and timings from the Python's monitor) and recorded
engine transcripts replayed through `fake-engine` into both servers, comparing router decisions, engine command
streams and answers; (b) a real-GPU window from GPU-QUEUE.md in which the Rust server replaces the Python on :8000
for a set time with the Python restart ready as rollback; (c) the user decides the switch.

Behaviours of the Python carried into the phases that the first draft missed: pool replica affinity by session hash
and prompt prefix (router.py:1035-1063) [2]; the per-placement `--gpu-plan` check (vision.py:48) and the start
registry with per-model refusal [1-2]; `before_load`, the `min-free-vram-mib` wait, the vision sidecar restart,
restart tries every 15 s, `boot_error` replayed to queued requests, and re-applying the VRAM reserve after a restart
[2, vision 4].

The live router keeps running the Python tree until phase 5's switch. Test servers use their own ports and the mock
engine; any real-GPU run is a row in GPU-QUEUE.md.

## 8. Deliberate changes from the Python

- A queue deadline (30 min default) where the Python waits until the client leaves.
- HTTP/1.1 with keep-alive instead of HTTP/1.0 closing every connection; SSE ends with the chunked terminator.
- `ram-needs.json` written by one writer task with an atomic rename; reserve's 202 decided by the core at its 1 s
  deadline, so the answer and `/v1/cards` agree.

## 9. Open questions

- Whether to keep the Python's `[server]` console line formats exactly (the user's tools such as llm-stats parse
  some of them) or offer them through structured logs plus a compatibility printer.
- Engine-wire parity needs a pack-shaped fixture the Python accepts as `--model` with a fake `--engine-bin`; how
  small that fixture can be is checked at the start of phase 1.
