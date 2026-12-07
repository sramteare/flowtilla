# Plan check (b): correctness of the design (Claude, read-only, 2026-12-06)

Summary: the single-owner core holds up for generic backends, but six places in design.md §4 contradict Python
tests the port must pass (hold booking/drain, drain bound, choice vs `card_available`, blocked wake, unmeasured RAM
need, phase-1 task order), and the Backend trait lacks what the router needs. 6 HIGH, 7 MEDIUM, 8 LOW.

Refs: CC = basalt-card-choice/serve (router.py, tests/test_router.py), RR = basalt-ram-room/serve
(router.py, tests/test_parking.py), P = basalt-slots-live/serve/engine/process.py.

## HIGH

H1. design §4.3, §4.7 inv 1-2: hold booking does more, sooner, than the Python, and four tests break.
- Reserve over a model still loading: CC `test_a_reserve_during_a_load_is_pending_until_the_model_is_off_the_card`
  and `test_a_failing_hold_ends_no_parked_copy` book a hold while B is `Loading` on the card (202, then B lands and is
  ended or the hold fails over it). Inv 1 ("no replica Loading ... on a card of any non-terminal hold") and inv 2 are
  violated the moment such a hold books.
- Drain of all touching residents at booking: CC `test_a_partial_release_keeps_the_other_card_held_and_drains_nothing`
  reserves [0,1] with A running on 0 and B idle on 1, then releases 1; B must never be ended. The Python drains the
  hold's olds together only once none of them runs (CC router.py:1349-1352, `not any(running_by[r] for r in olds)`);
  the design gives every touching resident `draining` at booking and unloads B at once.
- Parked copies ended at booking: the design's derived pass ends asleep/parked replicas on a booked hold's cards
  after every event. CC `test_a_failing_hold_ends_no_parked_copy` requires that a hold that will fail ends no parked
  copy (the Python ends them only when the hold's turn is taken, router.py:1385-1388, after the no-unload check).
- Release of a pending hold: CC `test_a_release_cancels_a_pending_reservation` requires B to stay resident and
  unended. The design has no `Resident{draining: Some(hold)} -> Resident{draining: None}` transition when the hold
  goes terminal before the replica's op started.
Fix: give `Booked` two phases. In `Waiting` nothing is touched; a new grant on the hold's cards is blocked as by
waiting_before. The hold moves to `Draining` in one step once no old has a running turn and no replica on its cards is
`MakingRoom/Loading/Waking`: all olds drain together and parked copies end, after the can-end check. Any terminal hold
clears `draining` on replicas whose op has not started. Reword inv 1/2 to allow `Loading` and parked replicas under a
`Waiting` hold.

H2. design §4.3, §4.5 "Booked is bounded transitively": the Python's drain bound is missing.
CC `test_a_reserve_behind_a_turn_that_will_not_end_fails_the_hold` (R7b) needs `DRAIN_FIFO_S` (service.py:70, 712-716,
60 s): a hold whose model is still busy after the bound fails with 409 "... is still busy after N s: cannot be ended",
`last_error` on the card, and the model stays resident and served. CC
`test_a_load_waits_for_a_turn_the_drain_bound_would_have_given_up_on` (R7c) requires that a swap does not use that
bound. The design's bounds (300 s engine silence, 60 s client write) never end a turn that keeps streaming, so the
hold waits for ever and R7b fails. Fix: add a hold drain deadline (`DRAIN_FIFO_S`, router `bounds.rs`). On timeout:
`Failed(reason)` and the replicas go back to `draining: None` (as in H1). Model swaps do not get this bound. Add both
tests to §4.5.

H3. design §4.6 card choice and inv 4: the choice cancels itself as soon as its own drain starts.
The least-loaded fallback picks a placement whose residents are then drained. `card_available` excludes cards with a
`Draining` or `Exiting/Killing/Stuck` replica, inv 4 requires every card of a choice to be `card_available`, and the
choice is "dropped when ... a card of it stops being available". So the pick is invalid as soon as the drain it
caused starts, and again while the old is `Exiting`: it re-picks and flaps, or a model waiting on an exiting old is
told no. The Python's sticky rule is not stated either: until the swap starts, every pass re-picks; the choice moves
only to a `free`/`only` placement, and a busy pick is kept so it does not flap between two busy cards; from the swap's
start through loading it is bound (CC router.py:368-383; tests `test_a_pick_made_while_every_card_was_busy_is_...`
(M1/r8m1), `test_the_choice_holds_when_the_free_vram_turns_under_it`, `test_a_chosen_card_is_reconsidered_after_the_
queued_turn_left`, `test_a_second_wake_does_not_flip_the_placement`). Fix: split the predicate. `card_usable` (no
non-terminal hold, not outside-busy, not `Stuck`) decides refusal and whether a choice survives. Occupancy
(residents, draining, exiting, VRAM ledger) only ranks candidates. Add a `Committed` choice state from the swap's start
until `Loading`, and write the re-pick rule into §4.6.

H4. design §4.1 `Waking --err--> Exiting`: a blocked wake must leave the model parked.
CC `test_a_blocked_wake_leaves_a_parked_placement_alone` and `..._without_placements_alone`: the wake's VRAM check
(service.py:797-814, P:800-804 `WakeBlocked` before `resume`) refuses, the request gets 503, the engine stays asleep
in the cache, nothing is ended and the placement is kept. Only a failure *after* resume is EngineDied (P:805-815).
Fix: run the wake VRAM check in the core before the Wake op (snapshot free VRAM vs the per-card footprint recorded at
park, P:785 `process_by_gpu`). A refusal is an answer, and the replica stays `Asleep`. `Asleep` must carry that
footprint (see M1).

H5. design §4.6 RAM guard: unmeasured loads and the refuse-first rule contradict RR tests.
- The design says an unmeasured model "does enter the room-making (parked models are ended to make room for it)". RR
  router.py:1110 (`if not known: return`) and `test_a_load_with_no_measured_need_ends_nothing_parked` require that it
  ends nothing (a pool sums only its measured replicas).
- The rule "parked models are ended LRU first ...; if it still does not fit, the load is refused" reads as the
  round-1 bug (ds-ramguard-review M3, "a refused load empties the cache first"). RR router.py:1120 refuses before
  ending anything when ending every victim would not fit (`test_a_load_that_cannot_fit_is_refused_before_any_parked_
  model_is_ended`).
- The ledger ("loads started, not yet measured") has no amount for an unmeasured load. If it takes the estimate, a
  second load can be refused on an estimate, which the branch forbids (`test_the_first_load_is_not_refused_on_an_
  estimate...`).
Fix: write the three rules as the RR code has them. Unmeasured: need 0 and no eviction (the estimate is only logged);
ledger entry 0, or measured on the first snapshot. Refuse up front when `avail + sum(victims) + credit - need < floor`.

H6. plan §6 tasks 6-10 "in parallel, add functions not fields".
- The Python router tests are HTTP end to end: CC tests/test_router.py:91-160 `Base` starts `serve(router)`, and
  tests assert status codes and body text (409 "still busy after", 503 "card 1", 202 pending). A Rust twin needs a
  grant/swap loop (9), the actor (11), a request driver standing in for the session, and the error -> status mapping
  (`flowtilla-api errors.rs`, phase 2). Tasks 6, 7, 8 and 10 cannot reach "ported tests green" alone, and phase 1
  cannot either as staged.
- The behaviours interlock. Holds need the drain/swap (9), parked-copy ending (10) and choice drop (6). The RAM guard
  needs swap order (9) and parked eviction (10). Scheduling needs choice, `nowhere` (7), RAM (8) and wake (10).
  `Core::handle`'s event match is one file (task 5), so every task edits it, or task 5 writes every arm and so
  designs all of the behaviour.
Fix: task 5 also owns the dispatch with named stub functions and a phase-1 test driver
(`flowtilla-router/tests/support`: FakeBackend plus typed `Outcome` and a ported outcome -> status/body table, with
the table later becoming errors.rs's source). Run 9 first, then 6/7/8/10 as pure modules with unit-level tests, and
take the Python-scenario ports as acceptance at 11/13. Or give 6-10 to one owner in sequence.

## MEDIUM

M1. plan §2/§4 Backend trait vs router needs; memory has two homes. The router needs from each backend: pids
(process tree, reported at spawn before readiness, for `Spawned`, own-pids and outside detection); the slot count
after readiness (Basalt `INFO batch_slots` P:443-448, llama-server `total_slots`, vLLM `max_num_seqs` or "unbounded")
for inv 5; can-end (unload) for the stuck check; the death note; weights bytes and a launch fingerprint for the RAM
estimate and the ram-needs key (today Basalt pack size and argv hash, RR router.py:126-165, which is
engine-specific logic in `ram.rs`); the per-card parked footprint (H4) and GPU-state MiB for park refusal
(service.py:761-780). Memory has two homes: plan §2 says the Backend "reports its memory", while design §4.6 releases
ledger entries when "measured RSS shows in a snapshot", yet the §3.4 snapshot has no per-pid fields and plan §3 hw
reads only pid liveness. Basalt measures RssAnon+RssShmem of one pid (P:693-702); plain RSS would count mmap'd GGUF
pages for llama-server. Fix: hw reads per-pid-tree RssAnon+RssShmem and per-pid VRAM into the snapshot (one home);
Backend supplies pids, slots, can-end, weights bytes, fingerprint and death note; list these in task 4.

M2. design §3.3, §5.4: per-engine session state can disagree with router state about the process. The session
terminates the engine on FATAL lines (P:536-544) and the design has its drain timeout put "the replica Killing", but no
session -> actor event exists in the unbounded list. That makes two owners of kill. For HTTP backends, "RequestEnded
once the engine really released the request" cannot be observed (llama-server/vLLM cancel on disconnect
asynchronously), so inv 5 is only advisory there, and the HTTP error can beat `ProcessExited`, losing the death note.
Fix: add `Event::SessionFailed{replica, gen, why}` so the actor alone kills; define RequestEnded per backend; the
handler waits briefly for the death note on a transport error.

M3. design §4.3 "a booked hold waits only for turns already running". The Python queues the hold FIFO: turns
queued before it for a resident on its cards are still granted (`_admit_residents`, CC router.py:1279-1292, where the
hold is only in later turns' waiting_before). Queued turns of a model with no other placement fail with GpuBusy when
they reach the head after the hold lands, not at once. The design denies or fails them at booking. This is not listed
in §8. Fix: keep the hold as an entry in waiting_before order, or list it as a change and check the fuzz oracle.

M4. design §4.3 reserve reply. The design keeps one pending reply beside one hold. Missing rules: an extending reserve
waits on the booked hold *and* the covering holds (CC router.py:1031, 1053-1080); a requested card released during the
wait answers `released`/409 even when the hold is resident (r9b); a repeat of the holder's own cards answers ok/pending
at once (CC router.py:1022-1027); a model that cannot be ended is refused at booking as `{"status":"stuck","models":[...]}`
409 (`test_a_reserve_that_cannot_end_a_model_answers_409_naming_it`), not by reaching `Failed`. Plan task 7's booking
checks also omit "stuck". Fix: put these into §4.3 and the task-7 list.

M5. design §4.1 swap order with the RAM guard. `Cold --Load--> MakingRoom` does not say the new replica waits until the
swap's olds are Cold (pid observed gone). If it decides while an old still holds RAM, it ends parked models for nothing
or refuses (RR `test_a_parked_model_survives_a_swap_whose_old_model_ends_and_frees_its_ram`; CC
`test_a_swap_ends_one_engine_before_it_starts_the_next`). Inv 6 does not count `Unloading/Exiting/Killing` olds, so a
spawn can overlap an exiting old's VRAM. Fix: the committed choice (H3) holds the new replica until its olds are Cold,
and inv 6 counts every replica with a pid.

M6. design §4.3 reaping by "pid gone": pid reuse (lesson qfn-holds R2, not covered) keeps or reaps a live holder's cards.
The same applies to engine pids. Fix: key the holder and engine pids by (pid, start time) or a pidfd.

M7. design §4.7 inv 4 vs `/v1/load`: the Python places and loads with no queued turn (CC router.py:502-526; its
inv 5 allows `svc.loading`). Fix: `/v1/load` enqueues a preload turn (as `preload()` does), or inv 4 names it.

## LOW

L1. Hold states: the Python has booked/draining/resident and `test_an_illegal_hold_move_asserts`; map them in the parity table.
L2. "Never Park for a hold" fixes review B6 (q4-holds) but is a behaviour change: list it in §8.
L3. §5.3 "FATAL_PREFIXES lines end the process": the server terminates it and publishes EOF, not the trailing DONE (P:536-544).
L4. RAM unreadable: the Python proceeds (`avail is None`, RR router.py:1117); the design refuses after a bounded wait. This change is not in §8.
L5. Undecided lessons: an unreadable card ranks "most free" (qfn-choice M2); a single-model server never picks (qfn M3); `_kept_from` uses the largest outside process, not the sum (followups rev7).
L6. Config parses Basalt mode words (`gpu-mode`, `gpu-share`), and the check of placement mode vs backend capability has no home (config cannot see engine): put it in server wiring.
L7. Sleep via the CUDA checkpoint works on any CUDA process; "llama-server: no sleep/park" is a choice, not a limit. Say so in §4.
L8. §5 spot checks passed: DONE fields (P:739-756), BDONE (P:1255-1274), SLEEP order (P:777-795), REUSED (P:136), max-running warning (P:443-448), STATS after READY (P:484), ENGINE_READY_S 900 / SILENCE 300.

## Answers per question
1. The core, actor, two channels, generation tags and pid-observed exits all hold for generic backends. Session state lives per replica in the adapter, and it can disagree with the router on kill and request end (M2). The trait is insufficient (M1, H4).
2. Protocol claims check out except the FATAL wording (L3, L8).
3. H1-H5, M3-M5, M7.
4. Not carried: the drain bound (H2), refuse-first (H5), pid reuse (M6), the M2/M3 choice lessons (L5).
5. The crate graph is sound. Memory measurement has two homes (M1). Engine-specific logic in the router: the RAM estimate and key, slot discovery, park refusal (M1).
6. No (H6).
