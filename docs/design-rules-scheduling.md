# Scheduling rules: what the Rust core must reproduce

Source of truth: `basalt-card-choice/serve/router.py` at 9cf54085b (cited `L<n>`), its tests
`serve/tests/test_router.py` (cited `Class::test`), live-only tests from `basalt-slots-live/serve/tests/test_router.py`
at ccf8e80fb (cited `live:Class::test`), `serve/tests/test_sleep_control.py` (cited `sleep:SleepControl::test`), and
`service.py` / `handler.py` / `startup.py` where the router depends on them. Where this file and a test disagree, the
test wins (plan.md).

Vocabulary for the Rust shape lines (see design.md §3): `Event::Cmd(..)` is a handler command with a reply oneshot,
`Event::OpDone{op, result}` is an effect task's completion, `Event::Tick` is the core's next deadline. Effects:
`Reply`, `Grant(turn)`, `Fail(turn, err)`, `Load{op, model, placement}`, `Unload`, `Park`, `Wake`, `Evict`, `SwapOut`,
`Log`. "Run `schedule()`" means: re-run the worker pass (rule T13) against the current state. Python's worker is one
thread; while it runs `_swap` outside `cv` it makes no other decision, so in Rust **`schedule()` is a no-op while a swap
op is in flight** (only `join`'s admit and `leave` act until `OpDone`).

---

## 1. Turns

**T1. A turn.** `Turn{svc, holds=True, state=WAITING, error=None, at=now, replica=svc, generation, session, prefix}`
(L129-136). `prefix` is cut to `POOL_PREFIX_CHARS` (L136). `session` is `blake2b(session utf-8 surrogatepass,
digest 16)` only when the session string is non-empty **and** `svc in pools`; else None (L705-706). States:
`waiting, granted, failed, left` (L33). A preload or hold turn has `holds=False` (L728, L1005): it counts in no running
total.
Rust shape: `struct Turn{id, model, holds: bool, state: TurnState, err: Option<Err>, at, replica, generation, session:
Option<[u8;16]>, prefix: String}`; the hash is computed in the handler before `Event::Cmd(Join)`.

**T2. `join` (L703-721), checks in this order, all under one step:**
1. `stopping` -> turn FAILED with `EngineDied("the server is stopping")` (L709-710).
2. `external_sleep is not None or _sleep_control` -> FAILED with `GpuBusy("GPU control is held; POST /wake before
   using the model")` (L711-712).
3. `_admit(svc)` -> if `svc` has placements, `svc.active is None` and not loaded, `_place(svc)` first (L714-715); then
   `_grant(turn)` (L716).
4. else append to `queue`, start the worker if absent/dead, notify (L718-720).
`join` never raises; a failed turn is returned and `wait` raises its error. A lone service never starts a worker.
Tests: `OneModel::test_a_lone_service_never_queues`, `sleep:SleepControl::test_new_turn_during_checkpoint_is_refused_and_cannot_wake`,
`sleep:SleepControl::test_other_models_cannot_swap_while_external_owner_holds_gpu`, `Placements::test_v1_load_places_the_model_it_loads`.
Rust shape: `Event::Cmd(Join{..}) -> if stopping {Fail(Stopping)} else if sleep_gate {Fail(GpuBusy)} else if admit {place?;
Grant} else {queue.push; schedule()}`.

**T3. `_admit`, co-resident OFF (L697-698):** granted at once iff `current is svc and swap is None and _unloading is
None and queue is empty`. Any queued turn (any model) makes every arrival queue behind it.
Tests: `Turns::test_arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap`, `Turns::test_a_stream_of_one_model_cannot_starve_another`,
`Swap::test_the_same_model_does_not_swap`.
Rust shape: `fn admit_single(&self, m) -> bool { current==Some(m) && swap.is_none() && unloading.is_none() && queue.is_empty() }`.

**T4. `_admit`, co-resident ON (L699-701):** false if `svc` already has a queued turn (its older turns go first);
else `_may_grant(svc, [t.svc for t in queue if t.svc not in residents])` (all non-resident queued models; with no
own turn queued that equals `_waiting_before(svc)`).
Tests: `CoResident::test_a_new_turn_does_not_pass_the_one_already_queued_for_its_model`,
`CoResident::test_a_resident_keeps_answering_while_another_loads`, `CoResident::test_a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue`.
Rust shape: `fn admit_co(&self, m) -> bool { !queue.any(m) && may_grant(m, non_resident_queued()) }`.

**T5. `_may_grant(svc, waiting_before)` (L685-693):** false if `svc not in residents` or `_unloading is svc`; false if
a swap is under way and `svc in swap.olds`; else true iff no model in `waiting_before` conflicts (`_conflict`, rule S6)
with `svc`. A queued CardHold counts as a waiting model (it is never resident until loaded).
Tests: `CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests`,
`CoResident::test_a_new_turn_for_an_outgoing_model_is_not_granted_while_it_ends`,
`CoResident::test_a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends`.
Rust shape: pure `fn may_grant(&self, m, before: &[ModelId]) -> bool`.

**T6. `_waiting_before(svc)` (L405-414):** walk the queue in order; stop at `svc`'s first turn; collect each
non-resident model once. If `svc` has no queued turn, every non-resident queued model.
Rust shape: pure fn over `queue` returning `Vec<ModelId>` (dedup, order kept).

**T7. `_grant(turn)` (L1238-1270):** pool replica choice first (rule P2, only `turn.generation and svc in pools`);
then `state=GRANTED`, `running += holds`, `running_by[svc] += holds`. Non-generation pool turns keep
`replica = svc` (the primary).
Rust shape: `fn grant(&mut self, t) -> Effect::Grant{turn, replica}`; counters live in core state.

**T8. `_grant_batch(svc)` (L1272-1277):** every queued turn of `svc`, in queue order, is removed and granted — including
turns queued behind other models. Used only with co-resident OFF (L1366, L1414).
Tests: `Turns::test_arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap` (queue B,A,B -> one B swap serves both
B; then A), `Turns::test_mixed_traffic_is_served_in_batches_without_ping_pong`.
Rust shape: `queue.drain_filter(|t| t.model==m).map(grant)`.

**T9. `_admit_residents()` (L1279-1292):** walk a copy of the queue in order with `waiting=[]`; a turn of a
non-resident model adds its model to `waiting` (once) and stays; a turn of a resident model is granted iff
`_may_grant(svc, waiting)`. Grants happen in queue order. Used with co-resident ON at the top of every worker pass
(L1335-1336) and after a successful load (L1411-1412).
Tests: `CoResident::test_a_turn_held_behind_a_waiting_model_is_not_granted_by_a_load_beside`,
`CoResident::test_a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue`,
`CoResident::test_a_new_turn_does_not_pass_the_one_already_queued_for_its_model` (old granted before new).
Rust shape: part of `schedule()`; emits `Grant` effects in queue order.

**T10. `wait(turn, timeout)` (L732-738):** blocks until `state != WAITING` or timeout; FAILED raises `turn.error`;
returns `state == GRANTED` (LEFT returns False). Handler (handler.py L351-365): `wait(turn, 0)`, then loops
`wait(turn, TURN_POLL_S=0.5)`; a hung-up client (socket watch every 0.5 s, L370-380) raises `ClientGone`; a stream
writes `": keep-alive\n\n"` every `QUEUE_BEAT_S=10.0` (service.py L69); after the grant the request uses
`turn.replica`. Errors map: GpuBusy/EngineDied/EngineStartError -> 503 (a stream gets the error in its own SSE form).
Tests: `Turns::test_a_stream_gets_keep_alives_and_then_its_reply`, `FailedLoad::test_a_stream_that_waited_gets_the_error_in_its_own_form`.
Rust shape: no blocking in core; `Join` returns the turn id and the reply oneshot resolves on `Grant`/`Fail`; the
session task owns keep-alives and client-gone detection and sends `Event::Cmd(Leave)`.

**T11. `leave(turn)` (L740-754):** if GRANTED and `holds`: `running -= 1`, `running_by[svc] -= 1`, and for a
generation turn of a pool `in_flight[turn.replica] -= 1`; elif WAITING: removed from the queue (a FAILED or
preload-granted turn changes no counter). Then `state=LEFT`; if `svc` has a pick (`choice`) and no running and no
queued turn, the pick is dropped (`_end_choice`); notify (the worker re-decides: a new head, or a swap whose olds are
now idle).
- Leaving while queued before its swap starts: no swap happens on its behalf (`Turns::test_a_client_that_leaves_gives_its_place_up`).
- Leaving while its model is mid-swap: the swap still completes and the model becomes resident; `_grant_batch` /
  `_admit_residents` simply find no turn (`CoResident::test_a_new_turn_for_an_outgoing_model_is_not_granted_while_it_ends`).
- Leaving while running: frees the count that may hold back a swap (`Turns::test_running_requests_finish_before_a_swap`).
- A queued model that blocked others leaves -> the turns behind it are granted on that wake
  (`CoResident::test_a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue`), and its pick is reconsidered
  (`CardChoice::test_a_chosen_card_is_reconsidered_after_the_queued_turn_left`).
Rust shape: `Event::Cmd(Leave{turn}) -> update counters; if no turn of m left {choice.remove(m)}; schedule()`. The
session sends it only once the engine has released the request (design.md `RequestEnded`).

**T12. `current` and `residents`.** `residents` = loaded models in load order; `current` = the last loaded, or after a
removal `residents[-1]` or None (L1488, L866, L912, L1118). Init: `current = front` iff exactly one service and no
pools; `residents = [current]` if any (L216, L222). `add_service`: if not `multi` and not a pool, `current=svc`,
`residents=[svc]` (L557-559). Invariant: `current is None or current in residents` (L1669). Co-resident OFF keeps at
most one resident.
Tests: `Residents::test_residents_follow_current_and_running_by_follows_running`, `Placements::test_a_single_placed_model_survives_unload_then_load`.
Rust shape: `residents: Vec<ModelId>`; `current()` derived as `residents.last()` — check every Python path that sets
`current` explicitly (L1506, L1521, L826) also moves that model to the end of `residents`, which they do.

**T13. The worker pass (`_run`, L1322-1416).** Repeated on every notify; waits with timeout `_hold_beat()`
(`HOLD_BEAT_S` if any hold has a pid, else unbounded, L1317-1320). One pass, under the lock:
1. `stopping` -> exit (L1330). Clear `head` (L1332). `_reap_holds()` (L1334).
2. co-resident ON: `_admit_residents()` (L1336).
3. `head = queue[0].svc` or None.
4. `head is None or _unloading` -> wait (L1338-1339).
5. co-resident ON and `head not in residents` (L1340-1362):
   a. `_nowhere(head)` -> `_fail_batch(head, GpuBusy(text))`, next pass.
   b. head parked on a held card (`_held_parked`) -> leave the lock, `_end_held_parked(head)`, next pass (L1345-1347, L1382-1384).
   c. `_place(head)`; `olds = [r in residents if _conflict(head, r) and r is not a CardHold]` (residents order).
   d. no old has `running_by > 0` -> **start swap(head, olds)** (olds may be empty: a load beside).
   e. else `beside = _load_beside()` (T14); None -> wait; else `head=beside, olds=[]`, parked-check as in b,
      `_place(beside)`, **start swap(beside, [])**.
6. co-resident ON and head resident -> wait (its turns were just considered by step 2) (L1363-1364).
7. co-resident OFF: `head is current` -> `_grant_batch(head)`, next pass (L1365-1366); elif `running == 0` ->
   `_nowhere` -> fail batch as 5a; else **start swap(head, [current] if current else [])** (L1367-1373); else wait.
8. Starting a swap: `waiting = len(queue)`; a booked CardHold head -> `draining`; `swap = {svc: head, from:
   olds[0].model or None, olds, phase: "unloading" if olds else "loading", since: now}` (L1376-1381). Outside the lock:
   a CardHold head whose olds can all be ended first evicts parked copies on its cards (L1385-1388); then `_swap` (S1).
9. On return, under the lock (L1390-1416): failure -> F1; a CardHold that went terminal meanwhile -> nothing; success ->
   hold `resident`; `current = head`; append to residents if absent; `_end_choice`; `_round_up`; `swaps += 1`;
   `errors.pop(id(head))`; co-resident ON `_admit_residents()` else `_grant_batch(head)`. Always `swap = None`, notify.
With co-resident OFF the worker never calls `_place`; a placed model then loads via `Service.load`, which uses
`placements[0]` when nothing is active (service.py L718-726).
Tests: `Turns::test_running_requests_finish_before_a_swap`, `CoResident::test_a_model_that_shares_a_card_waits_for_the_running_reply_then_swaps`,
`CoResident::test_a_model_loads_beside_one_on_other_cards`, `Preload::test_the_first_entry_loads_through_the_queue`.
Rust shape: `fn schedule(&mut self, now) -> Vec<Effect>` = steps 1-8 as a loop until a wait or a swap start; a swap
start emits `Effect::Swap{op, head, olds}` (or a sequence `Park/SwapOut` per old then `Load` per replica, each with its
own `OpDone`), sets `self.swap`; step 9 runs on the final `OpDone`.

**T14. `_load_beside()` (L1294-1307):** walk the queue with `taken=[]`; skip turns whose model is resident or has
`_nowhere`; a model that conflicts with no resident and with no model in `taken` is returned; otherwise it is added to
`taken` (the blocked head is the first one taken). Returns the first fit or None.
Tests: `CoResident::test_a_model_with_free_cards_loads_while_another_waits_for_a_busy_one` (head keeps queue[0]),
`CoResident::test_a_model_that_loaded_beside_serves_the_request_that_made_it_load`,
`CoResident::test_a_model_does_not_load_beside_onto_a_card_an_earlier_waiter_needs`,
`Placements::test_a_model_on_card_zero_it_loads_its_second_placement_beside_it`.
Rust shape: pure `fn load_beside(&self) -> Option<ModelId>`.

---

## 2. Swap

**S1. `_swap(olds, new, waiting)` order (L1446-1528):**
1. new is a CardHold and some old `_cannot_end` its cards -> return `EngineStuck("<old> cannot be ended (no unload)")`
   before touching anything (L1449-1452).
2. With a cache: `prune()`, then take every replica of `new` that is parked out of the cache (`parked` map) (L1456-1459).
3. Each replica: `load_kind = "wake" if parked else "weights"`, `loading = True`, `engine.load_status = {}` (L1460-1463).
4. Log line: swap / loading beside / loading (L1466-1472).
5. For each old in order, for each replica: cache on -> `_park(replica)` if loaded (S7); cache off -> `swap_out()`
   (engine unload incl. encoder; a sleeping engine is ended without a wake). An exception: for a CardHold new it
   becomes `EngineStuck("<old> could not be ended: e")`, else re-raised. **After** each old ends: it leaves
   `residents`, `current = residents[-1] or None` (L1485-1488). So a failing old stays resident; olds before it are out.
6. If there were olds: `swap.olds = []`, `swap.phase = "loading"` (L1489-1492).
7. `replica.load()` for each replica in order; `loading = False` after each (L1493-1496).
On exception (L1497-1523): if `new` has placements and its engine is not asleep: `new.swap_out()`; if that raises,
`current = new` and `new` moves to the end of residents (it may still run: keep its cards counted); else
`new.active = None`. Parked replicas still asleep go back into the cache. Each replica that loaded is `swap_out()`;
if that raises, `current = new`, `residents = [r not new and not in olds] + [new]`. Return the error. Finally every
replica `loading = False`. Success returns None.
Tests: `Swap::test_a_swap_ends_one_engine_before_it_starts_the_next`, `Swap::test_a_sleeping_engine_is_ended_without_a_wake`,
`Swap::test_a_sidecar_runs_only_with_its_model`, `FailedLoad::test_a_start_that_cannot_end_the_old_engine_keeps_it_current`,
`CoResident::test_an_old_model_whose_end_fails_stays_resident`, `CoResident::test_an_old_that_cannot_end_leaves_the_ones_that_did_end`,
`CoResidentPool::test_a_load_that_cannot_end_its_replicas_keeps_the_new_model_once`, `PoolRouting::test_partial_load_is_released_and_retried`,
`Placements::test_a_failed_load_ends_the_placement_it_tried`, `Placements::test_a_failed_load_ends_the_placements_encoder_too`,
`Placements::test_a_failed_load_leaves_no_active_placement`, `Placements::test_a_placement_that_cannot_be_ended_stays_counted_on_its_cards`,
`Placements::test_a_blocked_wake_leaves_a_parked_placement_alone`, `Placements::test_a_blocked_wake_leaves_a_parked_model_without_placements_alone`.
Rust shape: a swap op state machine `Ending{olds_left} -> Loading{replicas_left} -> Done|Failed{cleanup}`; each step is
an effect (`Park`/`SwapOut` per old replica, `Load`/`Wake` per new replica); on each `OpDone` the core applies the
residents update of step 5 before issuing the next effect; failure issues `SwapOut` cleanups and applies the
"cleanup failed -> stays counted" rule on their `OpDone`.

**S2. The swap record (L224, L1380-1381, L1491-1492, L1415, L1429).** `{svc, from, olds, phase, since}`; phase
`"unloading"` while olds end, `"loading"` after (or from the start with no olds); cleared on completion, failure and in
the worker's error guard. `swap_status()` (L625-632): `{from, to: svc.model, phase, elapsed_s: round(now-since, 1),
waiting: len(queue)}` or None. `shown()` (L589-595): swap target, else `external_sleep`, else `current`, else `front`
(a CardHold shows as front).
Tests: `Swap::test_progress_is_visible_during_a_swap`, `Swap::test_a_swap_does_not_show_the_last_load_percent`,
`CoResidentOff::test_the_outgoing_model_is_not_busy_once_it_is_out`.
Rust shape: `swap: Option<SwapRec{op, target, from, olds: Vec, phase, since}>`; `phase` flips on the last old's `OpDone`.

**S3. New arrivals held behind a waiting swap.** Co-resident OFF: any queued turn or swap under way queues every arrival
(T3), so the loaded model cannot overtake a waiting other model. Co-resident ON: an arrival for a resident is held iff
it has an older queued turn, or it is an old of the running swap, or it is being unloaded, or any non-resident queued
model (including a queued hold) conflicts with it (T4/T5). Arrivals for non-conflicting residents keep flowing.
Tests: `Turns::test_arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap`,
`CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests`,
`CoResident::test_a_resident_keeps_answering_while_another_loads`.
Rust shape: covered by `admit_single` / `admit_co`; no extra state.

**S4. Starvation.** The queue head alone decides the next model (T13 step 3); a swap waits only for running turns of
the olds, and no new turn of an old can be granted while a conflicting model waits (S3), so the running count drains
to zero in bounded time. A stream of model A cannot delay a request for B by more than the running replies.
Batching: co-resident OFF serves every queued turn of the loaded model at once (T8), so mixed traffic swaps once per
batch, not per request.
Tests: `Turns::test_a_stream_of_one_model_cannot_starve_another` (B served within 5 s under constant A load),
`Turns::test_mixed_traffic_is_served_in_batches_without_ping_pong` (36 requests, each engine alone, `swaps < 36`).
Rust shape: property test over random Join/Leave scripts: B's grant time <= time the running A turns end + swap.

**S5. A queued model conflicting with two residents.** `olds` is every non-hold resident that conflicts, in residents
order; the swap starts only when none of them has a running turn; their new arrivals queue behind (T5); all olds are
ended (in order) before the new one loads; turns of the olds queued behind it go after it, so the old reloads.
Tests: `CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests`.
Rust shape: `olds = residents.filter(conflict(head)).filter(!is_hold)`; start iff `olds.all(running_by==0)`.

**S6. Cards and conflicts.** `_placement_cards(p)` = `gpu_indices ∪ {vision_gpu}` or None when `gpu_indices` is None
(L84-94). `_cards(svc)`: placed model -> the cards of `_placement_of(svc)`; otherwise the union over every replica, None
if any is unknown (L388-399). `_clash(a, b)` = either None or they intersect (L97-99): **unknown cards conflict with
everything**.
Tests: `Cards::test_plain_cards`, `Cards::test_the_vision_card_counts`, `Cards::test_unknown_cards_are_none`,
`Cards::test_a_pool_unions_its_replicas`, `CoResident::test_unknown_cards_conflict_with_everything`,
`CoResident::test_a_vision_card_on_the_loaded_models_card_makes_it_conflict`, `CoResidentOff::test_b_ends_a_as_today`.
Rust shape: `type Cards = Option<BTreeSet<u32>>`; `fn clash(a,b) = a.is_none()||b.is_none()||!a∩b.is_empty()`.

**S7. Parking an old (cache on, `_park` L1530-1570).** `svc.park(fits)` retried every 0.1 s while it answers "busy",
up to `PARK_BUSY_WAIT_S`. `fits` refuses when `park_refusal(ram_floor)` says why, when `park_need_mib()` is None, or
when it exceeds the budget. Asleep -> `held = held_mib()`; `cache.eviction_for(held)` None -> not parked; else evict
the LRU list it names. Not parked -> `swap_out()` (ended, logged). Parked -> `cache.add(svc, held)`; then evict
`over_budget()` LRU-first. `_evict` (L1572-1580): books first, then `svc.evict()` (errors only logged). `prune()`
(L1609-1615) drops parked entries whose engine died. `guard_once` every `GUARD_BEAT_S`: evict the LRU parked model
when available RAM < `ram_floor_mib` (L1617-1632).
Tests: `Placements::test_a_blocked_wake_leaves_a_parked_placement_alone`, `CoResidentRoutes::test_unloading_one_resident_leaves_the_other_answering`.
Rust shape: `Effect::Park{op, replica}` -> `OpDone(Asleep{held}|Busy|Refused)`; core retries Busy via a Tick deadline
`now+0.1` until `+3 s`, then `Effect::SwapOut`; cache book is core state; guard is `Event::Hw(ram)` + Tick 2 s.

---

## 3. Pools

**P1. Replicas.** `pools: primary -> [replicas]` (primary first); `replicas_for(svc) = pools.get(svc, (svc,))`
(L246-247); `engines` = every replica of every service (L205, L553); `primary` maps a replica to its pool's primary
(L206, L552). Only the primary is a router model: turns, residents, `running_by` and the queue use the primary; a swap
loads/ends every replica (S1).
Tests: `PoolRouting::test_pool_concurrency_and_swap`.
Rust shape: `Model{replicas: Vec<ReplicaId>}`; `ReplicaId -> ModelId` map.

**P2. Replica choice in `_grant` (L1239-1267), only for `generation` turns of a pool:**
1. `least = min(replicas, key=in_flight)` — first replica in pool order on ties.
2. With a session key: `preferred = pool_sessions[svc].get(key)`.
   Else with a prefix: per replica `affinity = (max prefix_length(prefix, p) over that replica's recent prefixes or 0,
   -in_flight[replica])`; `candidate` = the max affinity (first on ties); `preferred = candidate` iff its length > 0.
3. `replica = least`; `replica = preferred` iff `preferred` and `in_flight[preferred] < in_flight[least] + 2`.
4. Session: `sessions[key] = replica`, move to end (LRU), drop the oldest past `POOL_SESSION_LIMIT` (1024). Prefix
   (no session): move/append `prefix` to `pool_prefixes[replica]` (deque, maxlen `POOL_PREFIX_LIMIT` 16).
5. `in_flight[replica] += 1` (decremented in `leave`, T11).
`prefix_length(prompt, prev)` (L64-77): equal -> `len`; shorter than 32 on either side or first 32 chars differ -> 0;
else the longest common prefix by binary search. The handler builds the prefix only for a pool request with no session
(handler.py L337-350): `"text\n" + prompt[:4096]`, or `"chat\n"` + one `json.dumps(message, sort_keys=True,
ensure_ascii=False)` line per message within a 4096-char running budget.
Tests: `PoolRouting::test_session_follows_last_replica_until_load_gap_is_two`, `PoolRouting::test_anonymous_followup_uses_longest_prompt_prefix`,
`PoolRouting::test_pool_concurrency_and_swap` (two requests on two replicas at once).
Rust shape: pure `fn pick_replica(&self, model, session, prefix) -> ReplicaId` + book updates inside `grant`; port
`prefix_length` byte-exact on Python str semantics (char indices, not bytes).

**P3. Pool unload (`_unload_pool`, L886-914).** `replicas = (svc,)` for an idle unload of one replica, else every
replica. Busy (no change) if any swap, any `_unloading`, the primary resident with running turns, or a queued turn of
the primary. Idle unload of a non-resident primary -> "not loaded". Claims `_unloading = primary`. Without `idle_for`
and with a cache: evict parked replicas first (each counts "unloaded"). Then `replica.unload(idle_for)` for each;
any "busy" -> "busy"; any "unloaded" -> "unloaded"; else "not loaded". Finally: without `idle_for`, if every replica
is unloaded, the primary leaves residents and `current = residents[-1] or None`; clear `_unloading`, notify. An idle
unload of one replica never removes the primary from residents.
Tests: `CoResidentPool::test_unload_of_a_pool_with_a_running_request_is_busy`,
`CoResidentPool::test_an_idle_resident_pool_unloads_while_another_model_is_current`,
`PoolRouting::test_pool_concurrency_and_swap` (unload 409 while A runs and B waits),
`live:CoResidentPoolSlots::test_a_pool_stays_in_slots_while_its_primary_was_idle_unloaded`.
Rust shape: `Event::Cmd(Unload{model, idle_for})` -> busy checks -> `unloading=Some(m)`, `Effect::Unload` per
replica -> on last `OpDone` fold results and update residents.

---

## 4. Failed loads, preload, /v1/load, unload, stop

**F1. A failed swap (L1391-1397).** `_end_choice(head)`; a CardHold -> `_release_failed_hold` (state `failed`, reason
on its cards in `card_errors`); else `errors[id(head)] = str(failure)`; then `_fail_batch(head,
load_failure(model, failure))`; `swap = None`. The queue moves on; the next request for that model tries again (one
load per batch). `current`/`residents` change only as S1 left them.
Tests: `FailedLoad::test_a_failed_load_fails_its_batch_once_and_the_queue_goes_on` (b1,b2 503 with one start; a2 200),
`FailedLoad::test_waiting_clients_get_the_error_and_the_server_stays_up`, `CardReserve::test_a_failed_load_lets_the_next_choice_avoid_a_reserved_card`.
Rust shape: final swap `OpDone(Err(e))` -> `choice.remove; errors.insert(m, e); fail_batch(m, load_failure(m, e)); swap=None; schedule()`.

**F2. `load_failure(name, e)` (L139-144).** Text `"<name> did not load: <e>"`; `EngineStartError` keeps its log;
`GpuBusy` and `EngineStuck` keep their type; everything else becomes `EngineDied`. All answer 503.
Rust shape: `enum LoadErr{Start{log}, GpuBusy, Stuck, Died}` with that mapping.

**F3. `errors` (L229).** `id(service) -> last load failure`; set on failure (F1, F5), popped on the next successful
load (L1410). `/v1/models` shows `{"value":"failed","error":..}` only when the row would otherwise say "unloaded"
(L611-613). A failed hold writes `card_errors` instead (L1393-1396).
Tests: `FailedLoad::test_waiting_clients_get_the_error_and_the_server_stays_up`, `Preload::test_a_failed_preload_leaves_the_server_up`,
`Page::test_the_page_posts_routes_and_reads_values_the_server_has`, `CardHoldReview::test_a_failed_hold_records_no_error_of_its_own`.
Rust shape: `errors: HashMap<ModelId, String>`; row status derived.

**F4. `_fail_batch(svc, err)` (L1309-1315).** Every queued turn of `svc` -> FAILED with `err`, removed; if it has a
pick and nothing running, drop the pick; notify. Used for failed loads and for `_nowhere` (GpuBusy).
Rust shape: `fn fail_batch(&mut self, m, err) -> Vec<Effect::Fail>`.

**F5. Worker error guard (L1417-1443).** Any exception in a pass: log `[server] router worker error: e`, the same
text at most once per `WORKER_ERR_S` with a repeat count; then `swap = None`; if this pass chose a `head`:
`_end_choice(head)`; a CardHold -> `_release_failed_hold` (only from booked/draining); a head that is resident and
`current` -> left alone (it loaded); else `errors[id] = str(e)` and `_fail_batch(head, load_failure(...))`. Errors
inside the guard are logged only. Sleep `WORKER_BACKOFF_S` before the next pass. `_start_worker` replaces a dead thread.
Tests: `CardHoldReview::test_a_worker_error_fails_the_batch_it_was_handling_and_the_router_serves_on`,
`CardHoldReview::test_a_worker_error_that_repeats_backs_off_instead_of_spinning`,
`CardHoldReview::test_a_worker_error_after_a_hold_became_resident_leaves_it_resident`,
`CardHoldReview::test_a_worker_error_on_a_pass_that_chose_no_head_blames_no_hold`, `CardHoldReview::test_start_worker_restarts_a_dead_thread`.
Rust shape: core is total (no panics); an effect task's `Err(Panicked)` is `OpDone(Err)` handled as F1 for the op's
model; reproduce the "resident-and-current is not failed" branch.

**F6. Nowhere to load (`_nowhere`, L1192-1216).** A CardHold: never. A placed model: each placement's cards are judged
with `_kept_from(card, outside=True)` (hold, or an outside process > `outside_mib`); a model without placements: its
`_cards` with `outside=False` (only holds refuse it). Unknown cards are judged on the union of held cards. If any set is
clear -> None; else `"<model> has no card: <why per card, sorted>"`. The worker fails the head's batch with
`GpuBusy(text)` (L1341-1344, L1368-1371); `_load_beside` skips such models; `place()` raises it (L506-508).
Tests: `CardReserve::test_a_model_pinned_to_a_reserved_card_is_refused_at_once`, `CardReserve::test_a_plain_model_on_a_reserved_card_is_refused_at_once`,
`CardReserve::test_a_pool_on_a_reserved_card_is_refused_at_once`, `OutsideCards::test_a_model_with_no_card_left_is_refused_at_once`,
`OutsideCards::test_a_model_with_no_placements_loads_on_a_taken_card`, `Swap::test_a_fixed_card_model_loads_on_a_taken_card`.
Rust shape: pure `fn nowhere(&self, m) -> Option<String>` reading `holds` + last `Hw` snapshot.

**F7. Placement choice the turn rules rely on (`_placement_of` L356-386, `_place` L470-488, `_pick` L437-462).**
- Loading, or the swap target, with an active placement: it binds (L368-370).
- A pick whose card became held: picks again (L371-374). Resident, loading, loaded or asleep: keeps `active`
  (L375-377) — a resident whose engine died is counted on the placement `Service.load` restarts on.
- A pick not yet bound is re-picked every pass; a `free`/`only` placement replaces it, a busy one keeps it (L378-383).
- A resident with nothing placed stands on `placements[0]` (L384-385); otherwise `_pick`.
- `_place`: a placed model with `active None` and not loaded picks fresh; else `_placement_of`; if the result differs
  from `active`: `choice[svc] = p`, `svc.use(p)` (which ends the engine/encoder of the old placement), log
  `"<m> on cards [..] (placement i of n, free|only|least load)"`.
- `_pick`: first group with a candidate not held and free of residents and of `waiting_before` models, best
  `-(min free MiB // 8192)` (unreadable = best), ties by round-robin pointer -> "free" ("only" if one placement);
  else least `(load_of, -step)` over every non-held placement of every group, group order breaking ties ->
  "least load"; else the first group with any non-held placement. `_load_of` = running + queued turns of the residents
  it clashes with. `_round_up` moves the pointer only after a successful load. The pick is dropped on load end, failure,
  last turn leaving, unload, a reserve of its card, and `stop`.
- Dead engine: a non-resident model whose engine died is re-picked (it may move to a free card, and nothing is drained
  for it); a resident one keeps its placement.
Tests: all of `CardChoice::*`, `Placements::test_a_dead_engine_lets_the_next_load_pick_again`,
`Placements::test_a_resident_with_a_dead_engine_is_counted_on_the_placement_it_restarts_on`,
`Placements::test_a_dead_placed_model_does_not_load_over_a_resident_one`, `Placements::test_a_dead_placed_model_is_not_ended_for_nothing`,
`Placements::test_a_resident_with_nothing_placed_stands_on_its_first_placement`, `Placements::test_pick_never_asks_for_the_cards_of_the_model_it_picks`,
`CardReserve::test_a_chosen_placement_does_not_outlive_the_card_it_was_chosen_on`, `CardHoldReview::test_a_loading_model_keeps_its_active_placement_when_its_card_is_held`.
Rust shape: `choice: HashMap<ModelId, PlacementId>` + `bound: bool` derived from `swap.target==m || loading(m)`;
`place()` emits `Effect::Use{model, placement}` (which may imply a `SwapOut` of the previous placement).

**F8. `preload(svc)` (L723-730).** Sleep gate -> raises `GpuBusy("... before loading a model")` (no turn). Otherwise
queues `Turn(svc, holds=False)` and starts the worker. It does not check `stopping`. The server preloads the first
entry (server.py L800). Once granted it holds nothing; a request for the same model queued during the load is granted
with the batch.
Tests: `Preload::test_the_first_entry_loads_through_the_queue`, `Preload::test_a_failed_preload_leaves_the_server_up`,
`sleep:SleepControl::test_other_models_cannot_swap_while_external_owner_holds_gpu`.
Rust shape: `Event::Cmd(Preload{m}) -> if sleep_gate {Reply(Err GpuBusy)} else {queue.push(Turn{holds:false}); schedule()}`.

**F9. `/v1/load` (handler.py L674-700; router `place` L502-513, `load` L515-526).** The handler first takes a normal
turn (`join` + `wait`, T2/T10) so the load waits for other models' turns and swaps. Then: a pool or a model already
loading -> `router.load(target)`: `place()`, then `replica.load()` for each; failure drops the pick and re-raises;
success drops the pick and advances the round-robin. Otherwise `router.place(target)` then `target.ensure_loaded()`
under its fifo (busy -> 409 `ModelBusy`). `place()`: reap holds; `_nowhere` -> `GpuBusy`; a parked copy on a held card
is evicted outside the lock; `_place`. `load` does not touch `residents` (the turn's grant already made it resident).
Legacy `/load` uses `shown()` (handler.py L643-656).
Tests: `Swap::test_load_names_the_model_and_takes_its_turn`, `Placements::test_v1_load_places_the_model_it_loads`,
`Placements::test_v1_load_does_not_move_a_resident_off_its_placement`, `Page::test_the_page_posts_routes_and_reads_values_the_server_has`.
Rust shape: `Cmd(LoadModel{m})` = `Join` then on `Grant`: `place` + `Effect::Load` per replica, then `Leave`.

**F10. `unload(svc, idle_for)` (L837-884).** Pool -> P3. Single-model router -> `svc.unload(idle_for)` directly.
No engine `unload` -> "unsupported". Under the lock, "busy" if: a swap is under way and (`svc` is its target, an old,
or `current`); or any `_unloading`; or a queued turn of `svc`; or `svc` resident with `running_by > 0`. A resident:
claim `_unloading = svc`, call `svc.unload(idle_for)`; on "unloaded"/"not loaded" remove from residents, `current =
residents[-1] or None`; always drop the pick, clear `_unloading`, notify; return the result. Not resident, with a
cache: prune; if parked: "busy" if it is the swap target or queued, or `idle_for` has not elapsed since
`last_request_at or started_at`; else evict -> "unloaded". Else "busy" if swap target or queued, else "not loaded".
`Service.unload` (service.py L956-989): fifo/ctl not free -> "busy"; engine dead -> "not loaded" (encoder ended,
`active = None`); live or busy/queued requests -> "busy"; idle not elapsed -> "busy"; externally asleep -> discard
(never wake); else unload; `active = None`.
Idle unload: each replica runs `router.unload(replica, idle_for=idle_unload_s)` every `max(1, min(30, s/4))` s
(server.py L778, service.py L991-1008); `EngineStuck` is logged and retried. Idle sleep (`Service.sleep(idle_for)`)
bypasses the router: the model stays resident asleep and the next request wakes it without a swap.
Tests: `CoResident::test_unload_of_a_model_being_swapped_out_is_busy`, `CoResidentOff::test_the_outgoing_model_is_not_busy_once_it_is_out`,
`CoResidentRoutes::test_unloading_one_resident_leaves_the_other_answering`, `CoResidentRoutes::test_unload_of_an_idle_resident_is_not_busy_while_another_one_runs`,
`CoResident::test_a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends`, `Placements::test_unload_ends_the_active_placement`,
`Placements::test_a_single_placed_model_survives_unload_then_load`, `Swap::test_a_request_for_a_sleeping_engine_wakes_it_with_no_swap`,
`CardHoldReview::test_a_reserve_during_an_idle_unload_does_not_deadlock`.
Rust shape: `Cmd(Unload{m, idle_for})` -> busy checks -> `unloading=Some(m)`, `Effect::Unload` -> `OpDone` updates
residents and clears `unloading`, then `schedule()`; idle timers are core deadlines (`Tick`).

**F11. `stop()` (L756-786).** Under the lock: `stopping = True`; every hold -> `released`; every queued turn ->
FAILED `EngineDied("the server is stopping")`, queue cleared; every pick dropped; notify. Then every engine `stop()`;
wait until `_sleep_control` is false; discard externally-asleep engines (never wake them); with a cache, `close()`
the residents' replicas then the parked ones; stop telemetry. Running requests end with the stopping error (503), a
reply that already reached its cap keeps `finish_reason: length`. Later `join`s fail at once (T2).
Tests: `Turns::test_stopping_answers_the_waiting`, `Turns::test_a_stop_ends_the_running_request_with_the_stopping_error`,
`Turns::test_a_stop_ends_a_running_stream_with_the_stopping_error`, `Turns::test_a_reply_that_reaches_its_cap_during_a_stop_keeps_length`,
`CoResidentRoutes::test_stop_closes_every_resident`, `Placements::test_stop_closes_the_active_placement`,
`CardHoldReview::test_a_shutdown_releases_the_hold_a_running_turn_left_booked`, `CardHoldReview::test_a_shutdown_drops_a_pick_whose_turn_is_over`.
Rust shape: `Cmd(Stop)` -> state changes + `Fail` all queued + `Effect::StopEngines` + defer the final close until
`sleep_control` op is done.

---

## 5. Sleep control and external sleep

**E1. `sleep_control(wake)` (L788-835).** "busy" if `stopping`, a swap, `_unloading`, any running turn, any queued
turn, or more than one resident. "not loaded" if (`multi` or pools) and nothing is externally asleep and `current` is
None. Target = `external_sleep or current or front`; a CardHold -> "busy". Claim: `_sleep_control = True`,
`_unloading = target` (this blocks joins, preloads, reserves, unloads and the worker). Outside the lock: wake -> each
replica `wake()` until one is not "awake"; sleep -> each replica `sleep(external=True)` until one is neither "asleep"
nor "not loaded"; result = that failure, else "asleep" if any asleep else "not loaded"; a pool that did not end
"asleep" clears every replica's `external_sleep`. Under the lock: "asleep" -> `external_sleep = target`; "awake" ->
`external_sleep = None`, `current = target`, `residents = [target]`. Finally (also on exceptions): if any replica still
has `external_sleep`, `external_sleep = target`; clear `_sleep_control` and `_unloading`; notify. HTTP: asleep/awake
200, busy 409, unsupported 501, else 503.
**E2. External sleep as the router sees it.** While `external_sleep` or `_sleep_control` is set: `join` fails
GpuBusy (T2), `preload` raises GpuBusy (F8), a reserve is 409 `ModelBusy` (L982-983); `/load` and requests are 503;
no swap starts because no turn is queued. A failed wake keeps the hold (service `external_sleep` stays True, so
`router.external_sleep` is re-set in the finally). `shown()` prefers `external_sleep` over `current`.
Tests: `sleep:SleepControl::test_idempotence_and_explicit_wake`, `sleep:SleepControl::test_busy_does_not_sleep_or_hold_ownership`,
`sleep:SleepControl::test_sleep_checks_service_queue_and_control_lock`, `sleep:SleepControl::test_ram_unsupported_and_dead_engine_are_not_success`,
`sleep:SleepControl::test_failed_wake_keeps_automatic_admission_blocked`, `sleep:SleepControl::test_failed_sleep_does_not_report_release`,
`sleep:SleepControl::test_sidecar_is_released_and_failure_stays_latched`, `sleep:SleepControl::test_unload_and_shutdown_never_restore_external_gpu_state`,
`sleep:SleepControl::test_new_turn_during_checkpoint_is_refused_and_cannot_wake`, `sleep:SleepControl::test_a_disconnected_controller_does_not_abandon_the_transition`,
`sleep:SleepControl::test_failed_restore_and_reload_leave_the_hold_in_place`, `sleep:SleepControl::test_other_models_cannot_swap_while_external_owner_holds_gpu`,
`CoResidentRoutes::test_sleep_control_is_busy_with_two_residents`, `CardReserve::test_a_reserve_during_the_server_s_sleep_control_answers_409`,
`CardReserve::test_a_reserve_racing_a_sleep_control_transition_books_nothing`.
Rust shape: `Cmd(SleepCtl{wake})` -> checks -> `sleep_ctl = Some(op)`, `unloading = Some(m)`, `Effect::Sleep|Wake` per
replica -> `OpDone` folds; the transition survives the client disconnecting (the op is owned by the core, not the HTTP
task).

---

## 6. Card holds, as far as scheduling sees them

**H1.** A reserve (co-resident only) books a `CardHold` and queues its `holds=False` turn (L1003-1007); from that
moment its cards are held for `_pick`/`_nowhere` and picks on them are dropped (L1011-1014). It is scheduled like a
model: it is a non-resident in `_waiting_before`/`_may_grant` (blocks conflicting residents' new turns), it waits for
the olds' running turns, it is never an old itself (L1349-1350), its drain evicts parked copies on its cards first and
fails with `EngineStuck` over a model without `unload`. States move only through `_hold_to` (L1097-1123, allowed moves
L49-56); a terminal move removes it from holds, queue (turn LEFT), residents. A reserve answers within `HOLD_ANSWER_S`
(200 ok / 202 pending / 409 failed, released, held, held_pid, stuck). Holders with a pid are reaped when the pid dies
(checked each pass; the worker's wait is bounded by `HOLD_BEAT_S`). Tests: `CardReserve::*`, `CardHoldReview::*`,
`CardHoldParked::*`, `ReserveNonCoResident::*`, `live:CardReserve::test_overlapping_reserves_each_keep_their_cards`.
Rust shape: holds are their own type (design.md §4.3) but must enter the same queue order and conflict checks as
models; `Hold` turns appear in `waiting_before`.

**H2. Invariants (`check_invariants`, L1634-1671):** no terminal hold in holds/residents/queue; hold resident iff in
residents; a booked hold's turn is queued; no two holds on one card; no non-hold resident on a resident hold's card; a
pick implies a queued or running turn or loading; `current` is None or a resident; queue non-empty implies a live
worker (unless stopping). Run after every event in Rust (design.md §4.7).

---

## 7. Time and size constants

| Name | Value | Where | Used for |
| --- | --- | --- | --- |
| `PARK_BUSY_WAIT_S` | 3.0 s | router.py L34 | `_park` retries a busy `park` (every 0.1 s, L1551) |
| `GUARD_BEAT_S` | 2.0 s | L35 | RAM-floor guard period (L1630) |
| `VRAM_STEP_MIB` | 8192 | L36 | free-VRAM comparison step in `_pick` |
| `FREE_CACHE_S` | 2.0 s | L38 | free-MiB and outside-process reading cache per card |
| `OUTSIDE_MIB` | 4096 | L39 | default `outside_mib`: an outside process above it takes a card (0 = off) |
| `HOLD_BEAT_S` | 0.05 s | L41 | worker wait bound while a hold has a pid |
| `HOLD_ANSWER_S` | 1.0 s | L43 | reserve POST waits for its hold (polls every 0.05 s, L1068) |
| `BEST_STEP` | +inf | L44 | free key of an unreadable card / excluded candidate |
| `WORKER_BACKOFF_S` | 0.05 s | L45 | sleep after a worker error |
| `WORKER_ERR_S` | 1.0 s | L47 | same worker error printed at most once per window |
| `POOL_SESSION_LIMIT` | 1024 | L59 | LRU sessions per pool |
| `POOL_PREFIX_LIMIT` | 16 | L60 | recent prefixes per replica |
| `POOL_PREFIX_CHARS` | 4096 | L61 | prefix cut (Turn and handler) |
| prefix minimum | 32 chars | L68 | `prefix_length` ignores shorter matches |
| preference gap | 2 | L1255 | preferred replica kept while `in_flight < least + 2` |
| `TURN_POLL_S` | 0.5 s | handler.py L90 | a queued request notices a client hang-up |
| client watch | 0.5 s | handler.py L375 | socket EOF poll |
| `QUEUE_BEAT_S` | 10.0 s | service.py L69 | stream keep-alive while queued |
| `DRAIN_FIFO_S` | 60.0 s | service.py L70 | `swap_out`/`evict` wait for the model's fifo, then `EngineStuck` |
| `WAKE_VRAM_WAIT_S` | 15.0 s | service.py (class attr, before `_wake_vram_check`) | a wake waits for its VRAM |
| `SLEEP_RAM_MARGIN_MIB` | 8192 | service.py (class attr, before `sleep`) | RAM left free when sleeping |
| idle loop period | `max(1, min(30, s/4))` | service.py L949, L1000 | idle sleep / idle unload checks |
| `REGISTER_WAIT_S` | 60.0 s | startup.py L15 | `await_model` waits for registration, then 503 |
