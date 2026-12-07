# DeepSeek review B: router correctness and the port plan
Scope: `docs/plan.md`, `docs/design.md`; reference `basalt-card-choice/serve/router.py` + `tests/test_router.py`,
`basalt-ram-room/serve/router.py` + `tests/test_parking.py`. Read only.
## HIGH
### H1. Invariant 1 forbids states the hold tests require (Booked vs. Loading)
- Section: design §4.1 (`Loading`/`Parking`/`Sleeping`/`Waking`), §4.3 (booked hold), §4.7 invariant 1.
- Problem: booking is immediate, but invariant 1 forbids `MakingRoom/Loading/Waking/Sleeping/Parking` on a card of
  *any* non-terminal hold. The tests book a hold while a replica is still `Loading` on that card and expect the load
  to finish, then the replica to be unloaded. §4.3's post-event pass only ends `Asleep`; nothing drains a replica
  that enters `Resident` after booking, so the hold can stay `Booked` for ever (breaks the bounded-wait rule).
- Scenario: `test_router.py:2574 test_a_reserve_during_a_load_is_pending_until_the_model_is_off_the_card`,
  `:2664 ...holder_takes_the_card`: C loads on card 1, reserve answers 202, then C lands and `("end","C on 1")` is
  expected. Under the design the reserve cannot book (breaks the 202) or `check_invariants` (called in tearDown) fails.
- Fix: allow those states under a `Booked` hold with the hold's pending drain; add a post-event rule that any replica
  entering `Resident` on a non-terminal hold's card gets `draining: Some(hold)` + `Unloading` (or fails the hold if
  it cannot be ended). Restrict invariant 1's “any state but Cold” clause to `Resident` holds.
### H2. `HwSnapshot` cannot supply what the hold reaper and RAM guard consume
- Section: design §3.4 snapshot; §4.3 pid reaping/reserve checks; §4.6 estimate and ledger.
- Problem: the snapshot is `{taken_at, cards:[free_mib, processes], avail_ram_mib}`: no total VRAM per card, no
  per-process RSS, no liveness for arbitrary held pids. The core is pure and may not read NVML/proc. But the estimate
  uses **total** VRAM (`ram-room/router.py:150`), the ledger releases on the new process's RSS (§4.6, §4.7 inv 7),
  holds reap on pid gone, and a reserve refuses a non-running pid.
- Scenario: `test_parking.py:542 ...stale_free_vram...` needs total, not free; `test_router.py:2347
  test_a_reservation_ends_with_its_holder`, `:2366 ...pid_that_has_exited_is_400`, `:3913 ...release_and_a_reap...`
  need `psutil`-style liveness at command time; a CPU-only holder never appears in a GPU-process list.
- Fix: extend the snapshot (or a watched-pid Hw effect) with `total_mib` per card, per-pid RSS for own pids, and
  liveness of each held pid; keep derivation pure; never call psutil from the router.
### H3. A blocked wake must leave the model parked; the design kills it
- Section: design §4.1 `Waking`.
- Problem: `Waking --err|deadline--> Exiting{pid}` makes every wake error fatal. Python's `WakeBlocked` (cards held)
  touches nothing: the model stays `Asleep` in the cache on its placement, the request answers 503.
- Scenario: `test_router.py:1718 test_a_blocked_wake_leaves_a_parked_placement_alone`,
  `:1734 ...without_placements_alone` assert `engine.asleep`, cache still holds it, no `("end",...)`;
  `router.py:1508-1515` re-adds parked wake failures. The design's `Exiting` removes it from the cache.
- Fix: split `WakeBlocked` (back to `Asleep`, keep cache/placement, 503) from real failure/deadline (`Exiting`).
### H4. Make-room must refuse before evicting when ending all parked cannot fit
- Section: design §4.6 (“ended LRU first; if it still does not fit, the load is refused”).
- Problem: Python pre-checks whether ending *every* eligible parked model could fit; if not it ends none and raises
  `RamShort` (`ram-room/router.py:1119-1126`). The design as written evicts LRU models and only then refuses.
- Scenario: `test_parking.py:513 test_a_load_that_cannot_fit_is_refused_before_any_parked_model_is_ended`
  (avail 40 GiB, need 60, parked A 3) expects `[]` evictions and no `("start","D")`.
- Fix: state the pre-check: if `avail + sum(held of victims) + credit - need < floor`, refuse with no eviction;
  else evict LRU one at a time on fresh snapshots.
### H5. Unmeasured loads must not drive room-making
- Section: design §4.6 (“an unmeasured model ... does enter the room-making (parked models are ended ...)”).
- Problem: contradicts `_make_room`, which returns early when no loading replica has a known/saved need; the estimate
  is logged only and never used to evict (`ram-room/router.py:1103-1109`).
- Scenario: `test_parking.py:427 test_a_load_with_no_measured_need_ends_nothing_parked` (avail 40, D unmeasured)
  expects zero evictions and A,B,C parked.
- Fix: unmeasured replicas contribute 0; room-making may wait for pids gone/fresh snapshot but never evicts on an
  estimate.
## MEDIUM
### M1. `card_available` cannot be the single predicate for both pick modes
- Section: design §4.6 (“Both ... use ONE predicate, `card_available(card)`”).
- Problem: Python has two conditions: `_kept_from`/outside/ledger (card *usable*) and `_free_of` (conflicts with a
  resident or an earlier-waiting model, `router.py:330-334,429-436`). “No resident” must hold for the free pick but be
  allowed (then drained) for the least-loaded fallback. One predicate cannot be both.
- Scenario: `test_router.py:1983 ...least_loaded_resident_s_card`, `:1990 ...least_loaded_of_every_group...`,
  `:2016 ...split_group_wins_a_tie...` pin both behaviours and their ranking (load asc, group order, 8 GiB steps,
  round-robin).
- Fix: keep `card_usable` and `conflicts_with_resident_or_waiting` separate; document fallback ranking in choice.rs.
### M2. RAM ledger release is unachievable and can double-count
- Section: design §4.6/§4.7 inv 7 (“released when the process's RSS shows in a snapshot”).
- Problem: without per-process RSS (H2) release can only happen on `OpDone`; while it is held, the snapshot already
  reflects the process, so `available` subtracts it twice. Inv 7 also counts `MakingRoom` (not started) while
  `available` subtracts “loads started”.
- Scenario: `test_parking.py:652 test_a_pool_makes_room_for_the_sum_of_its_replicas_needs`: the second replica must
  not double-count the first.
- Fix: two slots (promised-not-started; started-not-measured) with release at `OpDone(ok)` (record the need) or
  `OpDone(err)`/process gone; subtract only started-not-measured.
### M3. Failed unload/park diverges from tests that keep the old model serving
- Section: design §4.1 (`Unloading --OpDone|deadline--> Exiting`).
- Problem: Python leaves a model `Resident` when its unload raises (`router.py:1478-1488`); the design sends it to
  `Exiting -> Killing -> Stuck`, so it stops answering for ~40 s and leaves derived residents.
- Scenario: `test_router.py:1347 test_an_old_model_whose_end_fails_stays_resident`,
  `:1357 ...cannot_end_leaves_the_ones_that_did_end`, `:3561 ...drain_cannot_end_its_model...` assert the old is still
  in `residents`/`current` after the failure.
- Fix: choose explicitly: keep `Resident` with an error (Python behaviour) or update the parity table and the
  observables; do not call it a resident while it is `Stuck`.
### M4. Pool partial-load semantics are undefined
- Section: design §4.1 (Load/OpDone), §4.6 (“a pool's need is the sum”).
- Problem: pools load replica by replica; tests require (a) a partial failure ends the already-started replica and
  retries later, and (b) when cleanup also fails, one replica is kept and the new model stays.
- Scenario: `test_router.py:288 test_partial_load_is_released_and_retried` (both dead) vs
  `:1500 test_a_load_that_cannot_end_its_replicas_keeps_the_new_model_once` (`residents.count("A") == 1`).
- Fix: per-replica `Loading` op state and a pool load transaction: failure -> end loaded replicas (bounded); if
  cleanup fails, retain the replica whose engine is still up and mark it degraded.
### M5. Extending-reserve dependency is not in the hold state machine
- Section: design §4.3 (hold FSM, reserve reply).
- Problem: an extension books a fresh hold and waits on covering holds. If a covering hold is released/reaped while
  the POST waits, the fresh hold must also terminate (“a 409 books nothing”). The design's per-hold reply and
  `ReleaseSome` rule do not express this cross-hold link.
- Scenario: `test_router.py:2396 ...extending_reserve_that_answers_409_books_nothing`,
  `:2430 ...card_was_given_back_while_it_waited...` (fresh hold must be gone when card 1 is reaped).
- Fix: record the waiting set (`booked + covering`) on the pending reserve; any terminal move of a member
  terminalises the fresh hold and answers 409 with that reason.
### M6. The idle RAM-floor guard is missing from design and task scope
- Section: design §4.6 (names only the floor value), plan tasks 8/10.
- Problem: Python runs `start_guard`/`guard_once` every `GUARD_BEAT_S`, evicting the LRU parked model under the
  floor; nothing owns this periodic guard, yet tests pin it.
- Scenario: `test_parking.py:213 test_low_ram_ends_the_least_recently_used_parked_model`,
  `:244 test_guard_evicting_target_around_swap_does_not_crash_and_loads_cold`.
- Fix: add a `Tick`-driven guard to `ram.rs` (task 8) that may not evict a target being woken (single owner makes
  the check atomic).
### M7. The `Backend` boundary is under-specified for the router's invariants
- Section: plan §2/§4, design §4.1/§4.6.
- Problem: the plan's `Backend` only “reports capabilities and its memory”. The router also needs spawn -> pid +
  generation, exit/death-note with generation, live slot count after ready (inv 5), the load identity the RAM-needs
  table keys on, measured RSS/park need, and the own-pid tree (outside detection). The key (“pack real path + size +
  argv hash”) assumes one pack file; llama-server/vLLM/SGLang/Maya use dirs/multiple files, so a router deriving the
  key from a pack path will not generalise.
- Scenario: inv 5 (“never more than `INFO batch_slots`, or 1”), inv 9 (own pids belong to replicas),
  `test_parking.py:592 ...changed_launch_flag_is_a_new_key...`,
  `test_router.py:3014 ...routers_own_engine_is_not_an_outside_process`.
- Fix: write the trait in the plan before task 4: `spawn()->{pid,gen}`, `on_exit(gen,pid,note)`,
  `ready()->{slots,...}`, `load_identity()->{path,size,kind,argv_hash,total_mib}`, `measured_ram()`,
  `children()->[pids]`, plus capability flags. Let the backend supply identity/size; do not hardcode pack semantics.
### M8. Ownership hand-off (Submit vs Unsubmitted) and a failed grant reply leak a turn
- Section: design §3.2, §4.2.
- Problem: (a) `Submit` is enqueued while the handler still owns the guard; a concurrent drop must send `Cancel`, not
  `Unsubmitted`. The intent is stated but no atomic rule, and the turn FSM omits `Running --Unsubmitted--> gone`
  although inv 10 permits it. (b) If the grant `Reply` fails because the receiver is gone, relying on an effect task
  that drops the error leaves the turn `Running` with no Submit and no `RequestEnded` (unbounded wait, inv 10 break).
- Scenario: client disconnects between grant and `Submit`; or aborts while queued.
- Fix: make Submit consume the pre-submit guard (type-enforced) or add a session `Submitted` ack; make the `Reply`
  effect always feed `Unsubmitted{turn}` on `Err` (bounded); add `Running -> Unsubmitted` to the FSM.
### M9. Swap serialization and the grant/`waiting_before` rule are not specified
- Section: design §4.2 (“The grant rule ... is a pure function”), §4.6.
- Problem: Python has a single `self.swap` plus `_waiting_before`/`_may_grant`; the design's per-replica `draining`
  admits several drains in flight and gives no algorithm for starvation, “no overtaking a waiting swap”, or affinity.
  Plan task 9 says “port the tests”, so the design cannot be reviewed up front.
- Scenario: `test_router.py:525 ...arrivals_do_not_overtake_a_waiting_swap`, `:544 ...stream_cannot_starve...`,
  `:1128 ...queued_model_conflicting_with_two_residents_blocks_their_new_requests`.
- Fix: write the algorithm (single active swap per model set, `waiting_before` admission, affinity) into §4.2 /
  `schedule.rs` before task 9.
## LOW
### L1. Estimate, snapshot TTL, reserve gate and bounded sends
- design §3.4/§4.3/§4.6: skip on-demand snapshot reads younger than 2 s (`test_router.py:2072`); the estimate uses
  **total** VRAM (`ram-room/router.py:150-163`) and is `None` when unreadable; reserve is 409 during external
  sleep/ownership transition (`test_router.py:2559`, `:2841`) but has no owner; bound the handler's bounded `send`.
### L2. Holds leaving the queue; sleep with a running turn; tombstones/timer
- design §4.3/§4.1/§3.3/§4.5: Python queues the hold's preload turn (`test_router.py:2739` expects `["hold:x","A"]`),
  so confirm the ordering or keep a placeholder; state `Sleep` is refused/queued while a turn runs (inv 5); expire
  `Leave` tombstones and re-arm the timer after every event.
Summary: The design is a sound direction, but it currently forbids two states the hold tests require (H1) and lacks
the hardware data the pure core needs (H2); the wake, room-making and unmeasured-load rules are directly wrong versus
the Python tests (H3-H5). Fix these five before writing tasks 5-10, then resolve the medium gaps (single predicate,
ledger release, failed-unload/partial-pool semantics, reserve extension, idle guard, Backend trait) so the ported
suite can pass.
