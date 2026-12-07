# Design rules: card choice, card holds, parking and the RAM guard

> Extracted 2026-12-07 from the Python sources, read-only. The Rust port must reproduce this behaviour exactly, as a pure
> state machine owned by one task (events in, effects out; no locks). Where this file and a Python test disagree, the
> test wins.

Sources and abbreviations:

- **CC** = `~/dev/basalt-builds/basalt-card-choice/serve/router.py` @ 9cf54085b (placements, shapes, card choice,
  outside processes, holds, `/v1/cards`). Tests: `CC:tr` = `serve/tests/test_router.py`, `CC:fz` =
  `serve/tests/test_router_fuzz.py`, `CC:tp` = `serve/tests/test_parking.py`. Doc: `docs/cards.md`.
  CC has **no RAM-need code at all** (it branches from 51d68801f, before RAM step 2).
- **RR** = `~/dev/basalt-builds/basalt-ram-room/serve/router.py` @ 612bd0dd3 (= 51d68801f + e47d7aefe make-room + the
  RAM guard). Tests: `RR:tp` = `serve/tests/test_parking.py`, `RR:tr` = `serve/tests/test_router.py`. RR still has the
  OLD first-free `_pick` (RR 343-352) and no holds: it is not a source for card choice.
- **SL** = `~/dev/basalt-builds/basalt-slots-live` @ ccf8e80fb (live). Source only for `/slots` (`serve/handler.py`
  876-930) and its tests `SL:tr`. Its holds code is an EARLIER card-choice trial (a1565c8db) that CC supersedes; the
  differences are listed in §7.
- Tests are cited `file::Class::test`. "Rust shape" lines name state (S), events (E) and effects (X).

## 0. Vocabulary

- `_placement_cards(p)` (CC 84-94): `set(p.gpu_indices) ∪ {p.vision_gpu}`; **None** when `gpu_indices` is None.
  `_clash(a, b)` (CC 97-99): true if either is None or they intersect. Unknown cards conflict with everything.
- `_cards(svc)` (CC 388-399): placed model -> cards of `_placement_of(svc)[0]`; otherwise the union over every pool
  replica of its own + encoder card; None if any replica is unknown. Pins: `CC:tr::Cards::test_plain_cards`,
  `::test_the_vision_card_counts`, `::test_unknown_cards_are_none`, `::test_a_pool_unions_its_replicas`.
- `_conflict(a, b)` = `_clash(_cards(a), _cards(b))` (CC 401-403).
- Shapes (config.py `shape_cards` 182-203, `placement_words` 206-253): `"gpu": "any"` -> one placement per card
  `0..card_count()-1`, in card order; `"all"` -> one placement over every card with `"gpu-mode": "split"` (required when
  >1 card, else ValueError), or `"0"` with no gpu-mode on a 1-card server. Every expanded placement keeps `group` = index
  of the written placement. A shape refuses `gpu-share` and a `vision` naming a card; 0 cards is a ValueError; `"gpu-mode":
  "pool"` is never a placement. A written list needs >= 2 placements unless one is a shape. `card_count()` is read once
  per process from NVML (config.py 171-179).
- `_groups_of(svc)` (CC 322-328): placements grouped by `group`, groups in first-appearance order.

## 1. Card choice

**R1.1 Held cards.** `_kept_from(card, outside=True)` (CC 290-305): (a) a hold in `holds` whose `gpu_indices` contains
the card (any non-terminal state, booked included) -> `"card {c} ({holder}) reserved for work outside the router"`;
(b) else if `outside` and `outside_mib != 0`: `procs = outside(card)`; if `procs` non-empty and `procs[0].mib >
outside_mib` (strict) -> `"card {c} held by an outside process (pid {pid}, {mib} MiB)"`; else None.
`_held(p)` (CC 416-421) = cards known AND any card `_kept_from(card)` with outside ON; pure (never reaps).
Tests: `CC:tr::OutsideCards::test_a_card_an_outside_process_holds_is_left_alone`, `::test_with_outside_mib_zero_a_taken_card_is_chosen_normally`,
`::test_a_little_outside_use_is_ignored`. Rust shape: S `holds`, `outside_cache`; pure fn `kept_from(&S, card, outside)`.

**R1.2 Outside processes.** `outside(card)` (CC 259-268) caches `_outside_of(card)` per card for `FREE_CACHE_S`
(re-read when `now - t >= 2.0`). `_outside_of` (CC 270-275): rows `(pid, used >> 20)` from `processes(card)` (NVML,
max 64 rows per card, vram.py 28-44) skipping `used is None` and pids in `_own_pids()`; sorted by MiB descending.
`_own_pids()` (CC 277-288): `engine.proc.pid` and `vision.proc.pid` of every service, every pool replica, and every
placement's engine/vision. NVML unreadable -> `[]` -> card never taken. `outside_mib` default 4096 (CC 39, config.py
824 `--outside-mib`); 0 disables. A raising `processes()` propagates (fuzz injects it). Tests:
`CC:tr::OutsideCards::test_the_routers_own_engine_is_not_an_outside_process`, `::test_a_card_nvml_cannot_read_is_not_taken`,
`::test_the_resident_on_the_free_card_is_drained_and_the_taken_one_left`, `::test_a_resident_on_a_taken_card_is_not_drained`.
Rust shape: E `CardsSampled{card, free_mib: Option, procs: Vec<(pid, mib)>, at}`; own pids are S (engine pids known to
the owner); the 2 s cache is S keyed by card with a timestamp from the event, never a clock read inside a reader.

**R1.3 Free VRAM.** `free_vram(card)` (CC 249-257): cached per card for 2.0 s; None = unreadable. `_step_of(p)` (CC
335-340) = min over the placement's cards of `free // 8192` (`VRAM_STEP_MIB`, CC 36), an unreadable card = `BEST_STEP`
(= +inf, CC 44), no cards -> `BEST_STEP`. Tests: `CC:tr::CardChoice::test_a_card_s_free_vram_is_read_once_for_two_seconds`,
`::test_the_card_with_more_free_vram_comes_first`, `::test_the_card_with_more_free_vram_comes_first_the_other_way_round`.
Rust shape: same `CardsSampled` event; `step_of` pure.

**R1.4 Free key.** `_free_key(p, residents, waiting_before)` (CC 429-435) = `BEST_STEP` (worst) if `_held(p)` or not
`_free_of(cards(p), residents, waiting_before)`; else `-step_of(p)` (smaller wins; unreadable card -> -inf, the best).
`_free_of` (CC 330-333): no `_clash` with any resident's `_cards` and none with any `waiting_before` model's `_cards`.

**R1.5 `_pick(svc, waiting_before)`** (CC 437-462), residents = `residents` minus `svc` (svc never consulted:
`CC:tr::Placements::test_pick_never_asks_for_the_cards_of_the_model_it_picks`):
1. For each group in order: keys = `_free_key` of each placement; if `min(keys) < BEST_STEP` return
   `_turned(svc, group, keys)` with reason `"only"` if `len(svc.placements) == 1` else `"free"`.
2. Else rank every NOT-held placement of every group by tuple `(load_of(p), group_index, -step_of(p))`; take the min ->
   winning group `at` and `top = (load, -step)`; inside that group each not-held p with `(load_of, -step_of) == top`
   gets key `top`, every other gets `(inf, 0.0)`; return `_turned(svc, groups[at], keys)`, reason `"least load"`.
3. Else (every placement held): first group with any not-held placement, else `groups[0]`; keys `(BEST_STEP if held
   else load_of, -step_of)`; `_turned`; reason `"least load"` (unreachable in practice: `_nowhere` refuses first).
`_load_of(p)` (CC 342-346) = sum over residents whose cards clash with p of `running_by[r] + (queued turns of r)`.
Tests: `CC:tr::CardChoice::test_with_nothing_free_it_takes_the_least_loaded_resident_s_card`,
`::test_the_least_loaded_of_every_group_wins_over_the_first_groups_dearer_one`, `::test_the_lesser_of_two_busy_cards_wins_over_the_split`,
`::test_the_split_group_wins_a_tie_between_two_busy_cards`, `::test_the_split_comes_first_and_a_single_card_when_one_is_held`,
`::test_a_model_with_explicit_placements_still_takes_the_first_free_one`, `CC:tr::Placements::test_with_both_cards_free_it_loads_its_first_placement`,
`::test_a_model_on_card_zero_it_loads_its_second_placement_beside_it`. Rust shape: pure `pick(&S, svc, &waiting_before)
-> (PlacementId, Reason)`; reasons an enum printed as `only|free|least load`.

**R1.6 Round-robin `_turned`** (CC 348-354): `at = round.get((svc, group[0].group), 0) % len(group)`; tied = indices
with key == min; return first tied index `>= at`, else `tied[0]`. The pointer advances ONLY in `_round_up` (CC
490-500) after a successful load: `round[(svc, active.group)] = (index of active within its group + 1) % len(group)`.
Callers: `Router.load` success (CC 526) and the worker's success path (CC 1408), which includes a wake. A failed load,
a pick or a read never moves it. Tests: `CC:tr::CardChoice::test_any_alternates_the_two_cards_it_loads_on`,
`::test_a_card_a_model_holds_is_left_alone_whatever_the_pointer_says`, `::test_a_failed_load_lets_the_next_pick_choose_again`
(pointer unchanged: `on cards [0]` twice). Rust shape: S `round: Map<(ModelId, Group), usize>`; X none; updated on
E `LoadFinished{ok}` only.

**R1.7 `_placement_of(svc)`** (CC 356-386), in order (no placements -> `(None, None)`):
1. `active` set and (`svc.loading` or a swap is for svc) -> `active` (binds even if its card is now held:
   `CC:tr::CardHoldReview::test_a_loading_model_keeps_its_active_placement_when_its_card_is_held`).
2. `active` set and svc in `choice` and `_held(active)` -> treat active as None (pure; does not drop the choice).
3. `active` set and (resident, loading, loaded, or engine asleep) -> `active`.
4. `active` set and svc in `choice` -> re-pick; take it only if reason is `"free"`/`"only"`, else keep `active`
   (M1: a busy pick never flaps; a free card wins).
5. svc resident and not `_held(svc.active)` -> `placements[0]`, `"only"` (resident with nothing placed:
   `CC:tr::Placements::test_a_resident_with_nothing_placed_stands_on_its_first_placement`).
6. Else `_pick(svc, _waiting_before(svc))`.
`_waiting_before(svc)` (CC 405-414): distinct non-resident models of queued turns before svc's first turn (all of them
if svc has none queued). Tests: `CC:tr::CardChoice::test_a_pick_made_while_every_card_was_busy_is_reconsidered_when_one_goes_free`,
`::test_the_choice_holds_while_the_model_loads`, `::test_the_choice_holds_when_the_free_vram_turns_under_it`,
`::test_a_second_wake_does_not_flip_the_placement`, `CC:tr::Placements::test_a_resident_with_a_dead_engine_is_counted_on_the_placement_it_restarts_on`.
Rust shape: pure fn over S; it must never mutate (the Python is pure here too).

**R1.8 `_place(svc)`** (CC 470-488): if svc has placements and `active is None` and not loaded -> `_pick`; else
`_placement_of`. If result None or `is active` -> no-op (no line). Else `choice[svc] = p`, `svc.use(p)` (ends the
previous placement's engine/encoder if loaded or encoder present, service.py 693-708) and prints
`[server] {model} on cards {sorted cards} (placement {i+1} of {n}, {reason})`. Called by: `join` admit path (CC 714-715),
`place()` (CC 502-513), worker head (CC 1348) and beside (CC 1361). Tests: `CC:tr::CardChoice::test_the_line_says_free_when_a_card_was_free`,
`::test_the_line_says_least_load_when_no_card_is_free`, `::test_the_line_says_only_when_there_is_one_placement`,
`::test_the_model_loads_on_the_card_it_said_and_drains_that_one`, `CC:tr::LonePlaced::test_the_first_load_of_a_lone_placed_model_picks_its_cards`,
`::test_a_lone_placed_model_picks_again_after_it_is_unloaded`, `CC:tr::Placements::test_v1_load_places_the_model_it_loads`,
`::test_v1_load_does_not_move_a_resident_off_its_placement`. Rust shape: E (internal) `Place(model)` -> S `choice`,
`active`; X `UsePlacement{model, placement}` (which ends the old placement's processes) + log line.

**R1.9 Sticky choice and `_end_choice`** (CC 464-468). `choice[svc]` is set only by `_place`; it binds per R1.7 step 1
once loading/swap starts. It is dropped (`choice.pop`) by exactly these callers:
`Router.load` failure (CC 522) and success (525); `leave()` when svc has no running and no queued turn (CC 751-753);
`stop()` for every pick (767-768); multi-model `unload()` of a claimed resident in its finally (867); a reserve that books
fresh cards, for every pick whose placement touches them (1012-1014); `_fail_batch` when svc has no running turn
(1313-1314); worker swap failure (1392), success (1407), worker exception (1431). Tests:
`CC:tr::CardChoice::test_a_chosen_card_is_reconsidered_after_the_queued_turn_left`, `CC:tr::CardReserve::test_a_chosen_placement_does_not_outlive_the_card_it_was_chosen_on`,
`::test_a_failed_load_lets_the_next_choice_avoid_a_reserved_card`, `CC:tr::CardHoldReview::test_a_shutdown_drops_a_pick_whose_turn_is_over`,
`CC:fz::RouterFuzz::test_sticky_choice`. Invariant: every key of `choice` has a queued or running turn or is loading
(CC 1666-1668). Rust shape: S `choice: Map<ModelId, PlacementId>`; each listed event handler removes the entry in the
same step.

**R1.10 `_nowhere(svc)` - the quick 503** (CC 1192-1216). Holds -> None. `sets` = each placement's cards (placed
model), else `[_cards(svc)]`. For each set: if None (unknown cards) use the union of every hold's cards; `kept` =
cards with `_kept_from(card, outside=bool(placements))` (outside processes judge ONLY placed models); if `kept` empty
-> None (servable). Otherwise accumulate first reason per card. Result:
`"{model} has no card: " + "; ".join(reasons sorted by card)`. Raised as `GpuBusy(msg)`: in `place()` (CC 506-508, POST
`/v1/load`) and in the worker for a co-resident non-resident head (1341-1344) or a swap-mode head with `running == 0`
(1368-1371) via `_fail_batch(head, GpuBusy(msg))` (NOT wrapped by `load_failure`). Handler -> 503 without Retry-After
(handler.py 872). `_load_beside` skips nowhere models (CC 1301). Tests: `CC:tr::CardReserve::test_a_model_pinned_to_a_reserved_card_is_refused_at_once`,
`::test_a_plain_model_on_a_reserved_card_is_refused_at_once`, `::test_a_pool_on_a_reserved_card_is_refused_at_once`,
`CC:tr::OutsideCards::test_a_model_with_no_card_left_is_refused_at_once`, `::test_a_model_with_no_placements_loads_on_a_taken_card`.
Rust shape: pure `nowhere(&S, model) -> Option<String>`; X `FailTurns{model, err: GpuBusy(msg)}`.

**R1.11 Unreadable cards.** free None -> most free (R1.3); NVML process list unreadable -> not taken (R1.2); a model
whose cards are unknown conflicts with everything (`_clash`) and, while any hold exists, is refused by `_nowhere`
naming the held cards (docs/cards.md 17-18).

**R1.12 Admission (co-resident).** `_may_grant(svc, waiting_before)` (CC 685-693): svc resident, not `_unloading`, not
an old of the running swap, and no conflict with any model in `waiting_before` (a queued hold counts). `_admit` (CC
695-701): co-resident off -> `current is svc and no swap/unloading/queue`; on -> no older own turn queued and
`_may_grant(svc, non-resident queued models)`. `_admit_residents` (CC 1279-1292) walks the queue in order granting what
`_may_grant` lets through. `join` (CC 703-721): stopping -> FAILED EngineDied; sleep control held -> FAILED GpuBusy
`"GPU control is held; POST /wake before using the model"`; admitted -> `_place` if unplaced, grant; else queue +
start worker. Rust shape: E `Join{turn, model}` -> X `Grant|Fail|Enqueue`.

## 2. Card holds

**R2.1 States** (CC 49-56, 156-191). `booked -> draining -> resident`; terminal `released | reaped | failed`. Allowed:
booked->{draining, released, reaped, failed}; draining->{resident, released, reaped, failed}; resident->{released,
reaped}. `_hold_to(hold, state, reason=None)` (CC 1097-1123) is the only setter: from a terminal state it returns False
(no-op; first terminal wins); a move not allowed raises AssertionError. On a terminal move, in the same step: remove from
`holds`; its turn removed from the queue and set LEFT; removed from `residents`; `current = residents[-1] or None` if it
was current; for `failed` set `card_errors[c] = reason` for each of its cards. Always notify. A hold's `loaded()` is
`state == "resident"`; `model = "hold:{holder}"`; `gpu_indices` = its cards; no engine. Tests:
`CC:tr::CardHoldReview::test_an_illegal_hold_move_asserts`, `::test_a_release_and_a_reap_racing_leave_one_terminal_state`.
Rust shape: `enum HoldState`; `fn hold_to(&mut S, id, to) -> Result<bool, Illegal>`; a hold is its own type, not a model.

**R2.2 POST /v1/cards reserve: checks in this order** (CC 957-1035):
1. body not a dict -> ValueError; exactly one of `reserve`/`release` else ValueError
   `'"reserve" or "release": one list of cards, not both and not neither'`.
2. `holder` must be a non-blank str (stripped) -> else ValueError.
3. if key `pid` present: int, not bool, > 0 -> else ValueError `'"pid": the holder\'s process, a positive whole number'`
   (`"pid": null` is a 400).
4. `card_numbers("reserve", ...)` (CC 102-113): non-empty list; ints not bools; every card `< card_count()` else
   `'"reserve": this server has no card {c}'`; result sorted, deduplicated.
5. Under the lock: co-resident off -> ValueError `"reserved cards need the co-resident server option"` (400).
6. pid given and not alive (`psutil.pid_exists`; OSError -> alive; zombie counts alive) -> ValueError
   `"pid {pid} is not running"` (400).
7. `external_sleep` set or `_sleep_control` -> ModelBusy `"GPU control is held; POST /wake before reserving cards"` (409).
8. `_reap_holds()`.
9. Compute: `wanted` = residents + the running swap's `olds`; `stuck` = distinct models (not holds) with
   `_cannot_end(svc, cards)` (CC 1182-1190: any replica standing on a requested card whose engine lacks `unload`);
   `fresh` = requested cards no hold stands for; `covering` = holds touching any requested card; `other` = first
   covering holder != name; `clash` = pid of the first covering hold of the same holder that has a pid != given pid.
10. Book iff `fresh and other is None and not stuck and clash is None`: clear `card_errors` for fresh cards; new
    `CardHold(fresh, name, pid)` appended to `holds`; its preload turn `Turn(hold, holds=False)` appended to the queue;
    start worker; if pid given, every covering hold takes it; end every pick touching the fresh cards (R1.9).
11. Result precedence: `other` -> `{"status":"held","holder":other}`; `clash` -> `{"status":"held_pid","pid":clash}`;
    `stuck` -> `{"status":"stuck","models":[...]}`; not fresh (pure repeat) -> covering holds take the pid (if given),
    notify, `{"status": "ok" if all covering resident else "pending"}`; else `_await_hold([booked, *covering], cards,
    name)`. A `failed`/`released` answer releases the booked hold (`_hold_to(booked, "released")`, a no-op if terminal).
12. Answer is `{**result, **card_state()}`.
No refusal books anything (all or nothing). Tests: `CC:tr::CardReserve::test_a_bad_body_is_400`, `::test_a_bad_pid_is_400`,
`::test_a_reserve_with_a_pid_that_has_exited_is_400`, `::test_a_reserve_with_a_pid_psutil_says_is_not_running_is_400`,
`::test_a_reserve_during_the_server_s_sleep_control_answers_409`, `::test_a_reserve_racing_a_sleep_control_transition_books_nothing`,
`::test_a_reserve_over_another_holder_s_card_books_nothing`, `::test_an_extending_reserve_that_answers_409_books_nothing`,
`::test_a_reserve_that_extends_its_own_cards_takes_the_pid_to_all_of_them`, `::test_a_pid_goes_only_on_the_hold_it_belongs_to`,
`::test_a_repeat_with_a_different_pid_answers_409`, `::test_a_repeat_reserve_with_a_pid_wakes_the_idle_worker`,
`::test_a_reserve_that_cannot_end_a_model_answers_409_naming_it`, `::test_a_reserve_over_a_pool_replica_without_unload_answers_stuck`,
`CC:tr::CardHoldReview::test_an_overlapping_reserve_is_refused_and_a_repeat_returns_its_status`,
`::test_a_reserve_that_cannot_end_its_model_keeps_answering_409`, `CC:tr::ReserveNonCoResident::test_a_reserve_with_co_resident_off_is_400`,
`::test_a_reserve_on_the_card_a_model_runs_on_is_400_and_changes_nothing`, `::test_a_refused_reserve_does_not_hang_the_server`.
Rust shape: E `Reserve{cards, holder, pid, reply}`; validation 1-4 in the HTTP layer; 5-11 in one owner step;
X `PidProbe` is an input (pid liveness arrives as E `PidsSampled`), the await (R2.5) is a pending reply keyed by hold id.

**R2.3 The hold's turn.** The booked hold's preload turn sits in the FIFO queue like any model's; as a non-resident
queued model it blocks (`_may_grant`) every later turn of a resident sharing its cards, and resident turns queued before
it still go (`CC:tr::CardHoldReview::test_a_reserve_answers_within_a_second_behind_a_queued_model`,
`CC:tr::CardReserve::test_release_wakes_queued_turns_at_once`). In the worker (CC 1322-1416), a hold head in
co-resident mode: `_nowhere` = None; `_place` is a no-op; `olds` = conflicting residents that are not holds; if any old
has a running turn, `_load_beside()` may load another queued model first (a hold can itself be loaded "beside" when its
cards are free); else wait `_hold_beat()`. When the worker commits: a `booked` hold -> `draining` (CC 1378-1379), then
`swap = {svc, from, olds, phase: "unloading"|"loading", since}`. Worker waits use `_hold_beat()` = 0.05 s
(`HOLD_BEAT_S`) when any hold has a pid, else unbounded (CC 1317-1320). Every pass starts with `_reap_holds()` and
`head = None` (CC 1332-1334). Tests: `CC:tr::CardReserve::test_a_running_turn_holds_the_reserve_back`,
`::test_reserve_during_a_load_is_pending_until_the_holder_takes_the_card`, `::test_a_reserve_during_a_load_is_pending_until_the_model_is_off_the_card`,
`::test_a_hold_waits_for_a_turn_that_never_ends_until_it_is_released`, `CC:tr::CardHoldReview::test_a_reserve_during_an_idle_unload_does_not_deadlock`,
`::test_a_reserve_answers_while_an_unrelated_model_runs`. Rust shape: the hold's turn is a queue entry of kind `Hold(id)`;
the 50 ms beat becomes a timer event `Tick` armed only while a hold has a pid.

**R2.4 The drain** (CC 1382-1416, `_swap` 1446-1528). Outside the lock, in order:
1. If no old `_cannot_end(old, hold.cards)` -> `_end_parked_on(hold.cards)` (R3.6): parked copies on the held cards are
   evicted. Skipped when the hold will fail (`CC:tr::CardHoldReview::test_a_failing_hold_ends_no_parked_copy`).
2. `_swap(olds, hold)`: any old `_cannot_end` -> failure `EngineStuck("{old.model} cannot be ended (no unload)")`
   before anything is touched. Each old: with a cache, every loaded replica is `_park`ed (parked if it fits, else ended,
   R3.2); without, `swap_out()`. A raise there -> `EngineStuck("{old.model} could not be ended: {e}")`. Each old leaves
   `residents` as it goes. `swap_out`/`evict` take the model's turn waiting at most `DRAIN_FIFO_S` = 60 s
   (service.py 70, 710-716) -> EngineStuck `"{model} is still busy after 60 s: cannot be ended"`. Then the hold's
   `load()` is a no-op.
3. Under the lock: failure -> `_end_choice`, `_release_failed_hold(hold, failure)` (only from booked/draining:
   `_hold_to(failed, "hold {holder}: {failure}")` + log `hold {h} failed, cards {c} released: {failure}`), no
   `errors[]` entry; already terminal (released/reaped during the drain) -> nothing (olds stay out); else -> `resident`,
   `current = hold`, appended to residents, `_admit_residents()` grants its preload turn.
4. Worker exception (CC 1417-1444): swap cleared; `_end_choice(head)`; a hold head -> `_release_failed_hold`; a model
   head already resident+current -> nothing; else `errors[id] = str(e)` and fail its batch. Same error string within
   `WORKER_ERR_S` = 1.0 s is counted, printed once with `(repeated n times)`; then sleep `WORKER_BACKOFF_S` = 0.05 s.
   A dead worker thread is replaced on the next `_start_worker` (CC 1233-1236).
Parked vs ended: residents on the cards are parked when a cache exists and they fit; their parked copies stay in the
cache and are ended only on their next turn if the card is still held (R3.7). Pre-existing parked copies on the cards are
ended at step 1. Tests: `CC:tr::CardReserve::test_reserve_unloads_the_model_on_the_card`,
`CC:tr::CardHoldReview::test_a_hold_whose_drain_cannot_end_its_model_is_released_and_shows_why`,
`::test_a_reserve_whose_drain_fails_at_once_answers_409_with_the_reason`, `::test_a_hold_is_released_when_an_old_it_should_end_has_no_unload`,
`::test_a_reserve_whose_swap_meets_a_no_unload_model_answers_409`, `::test_a_failed_hold_records_no_error_of_its_own`,
`::test_a_release_during_the_holds_drain_leaves_it_released_and_never_resident`, `::test_a_release_during_the_holds_load_leaves_the_router_serving`,
`::test_a_pool_replica_that_cannot_be_ended_after_the_reserve_fails_the_hold`, `::test_a_reserve_behind_a_turn_that_will_not_end_fails_the_hold`,
`::test_a_worker_error_fails_the_batch_it_was_handling_and_the_router_serves_on`, `::test_a_worker_error_that_repeats_backs_off_instead_of_spinning`,
`::test_a_worker_error_after_a_hold_became_resident_leaves_it_resident`, `::test_a_worker_error_on_a_pass_that_chose_no_head_blames_no_hold`,
`::test_start_worker_restarts_a_dead_thread`. Rust shape: E `DrainStart(hold)` -> X `EvictParked{cards}`, `Park|SwapOut{replica, op}`;
E `OpDone{op, Result}` re-validated against the hold's CURRENT state (terminal -> ignore).

**R2.5 `_await_hold(holds, cards, name)`** (CC 1053-1080): wait up to `HOLD_ANSWER_S` = 1.0 s, polling every 0.05 s,
until every hold is resident, any is terminal, or stopping. Then, first match wins: any `failed` ->
`{"status":"failed","error": hold.reason}`; any `released`/`reaped` -> `{"status":"released","reason": state}`; not all
resident -> `{"status":"pending"}`; a requested card not stood for by a RESIDENT hold of this holder ->
`{"status":"released","reason":"a requested card was released"}`; else `{"status":"ok"}`.
HTTP (handler.py 764-794): ok 200, pending 202 (both with `cards`); `stuck` 409 `"the cards are not clear: {models
joined ', '} cannot be ended (their engines have no unload)"`; `held` 409 `"those cards are held by {holder}"` (+
`"reserved_by"` field when the release path set it); `held_pid` 409 `"those cards are held by pid {pid}"`; `failed` 409
`{error.message: reason}`; `released` 409 `"the reserve's hold left before the cards were ready: {reason}"`. All errors are
`{"error":{"type":"server_error","message":...}}`; ValueError 400 `invalid_request_error`; ModelBusy 409 `model_busy`.
Tests: `CC:tr::CardReserve::test_a_reserve_whose_hold_is_released_while_it_waits_answers_409`,
`::test_a_reserve_whose_holder_exits_while_it_waits_answers_409`, `::test_a_reserve_whose_card_was_given_back_while_it_waited_answers_released`,
`CC:tr::CardHoldReview::test_a_reserve_behind_a_running_turn_answers_202`. Rust shape: S `pending_replies: Map<HoldId,
(deadline, holds, cards, name, reply)>`; answered on the first hold transition or E `Tick >= deadline`.

**R2.6 Release** (CC 1036-1051). `card_numbers("release")`; optional `holder` (non-blank str else 400); under the lock
`_reap_holds()`; if holder named and any hold of ANOTHER holder covers a named card -> `{"status":"held","holder":o,
"reserved_by":o}` (409, nothing released, no `cards` view); else `_release_holds(cards, "released")` and `{"status":"ok",
**card_state()}`. No co-resident check on release. `_release_holds` (CC 1082-1095): a hold not touching the cards is
untouched; a hold losing some cards keeps the rest (`gpu_indices = left`, state unchanged, nothing drained); a hold
losing all cards -> `_hold_to(state)`. A release of a booked/draining hold cancels it. `card_errors` are NOT cleared by
a release. Tests: `CC:tr::CardReserve::test_release_gives_the_card_back`, `::test_a_release_cancels_a_pending_reservation`,
`::test_a_partial_release_keeps_the_other_card_held_and_drains_nothing`, `::test_a_release_naming_a_holder_refuses_a_card_of_another`,
`::test_a_release_without_a_holder_frees_any_hold`. Rust shape: E `Release{cards, holder: Option}` -> one step.

**R2.7 Reaping** (CC 1158-1169). Holds with a pid whose process is gone are released with state `reaped` through
`_release_holds` (so a dead holder's ALL cards go), logging `card {c} released: holder {h} (pid {p}) has exited` per
card. Called at: `place()` (505), reserve (984), release (1044), `card_state()` (1145), every worker pass (1334). The
worker notices within `HOLD_BEAT_S`. Tests: `CC:tr::CardReserve::test_a_reservation_ends_with_its_holder`,
`::test_a_dead_holder_lets_its_card_go_before_the_next_request`, `::test_a_dead_holder_lets_its_hold_go`,
`CC:tr::CardHoldReview::test_a_holder_exiting_during_load_beside_leaves_the_worker_alive`. Rust shape: E
`PidExited(pid)` (from a watcher task) -> release holds with that pid as `reaped`; the HTTP read paths must observe the
same state (send the pid sample before answering, or reap on every event).

**R2.8 Shutdown** (CC 756-786): every hold -> `released`; queued turns FAILED EngineDied `"the server is stopping"`;
queue cleared; every pick dropped; engines stopped; residents' engines closed before parked ones. Test:
`CC:tr::CardHoldReview::test_a_shutdown_releases_the_hold_a_running_turn_left_booked`.

**R2.9 GET /v1/cards** (CC 1138-1156, handler.py 607-609): reaps first; `{"cards":[{"card", "free_mib" (free_vram,
None if unreadable), "reserved_by" (holder of the non-terminal hold standing for it, or None), "residents" (model names
of non-hold residents whose `_cards` include it; unknown-card residents listed nowhere), "last_error" (card_errors or
None)}]}` for every card in `range(card_count())` ∪ resident cards ∪ held cards, sorted. `shown()` never returns a hold
(CC 593-594); a hold is not in `/v1/models`. `sleep_control` answers `"busy"` when the target is a hold (CC 796-797).
Test: `CC:tr::CardReserve::test_the_get_shows_every_card_with_its_residents_and_free_vram`.

## 3. Parking (model cache) - identical `serve/parking.py` in CC, RR, SL

**R3.1 ModelCache** (parking.py 11-74): budget >= 1 MiB else ValueError; an LRU OrderedDict key -> MiB.
`eviction_for(need)`: None if `need > budget`; else LRU-first keys until `total + need <= budget`. `add(k, mib)`: moves to
MRU, stores `max(0, int(mib))`. `take(k)`: pop, returns MiB. `over_budget()`: LRU-first until `total <= budget`.
`short_of_ram(avail, floor)`: LRU key iff `avail is not None and avail < floor and non-empty`. Tests: `CC:tp::Books::*`
(all eight, e.g. `::test_low_ram_names_the_oldest_only_when_it_is_low_and_known`). Rust shape: a plain struct in S.

**R3.2 `_park(svc)`** (CC 1530-1570, RR 999-1039). `fits()`: `svc.park_refusal(ram_floor)` (service.py 770-779: sleep
margin `SLEEP_RAM_MARGIN_MIB` = 8192, then `avail - gpu_state < floor`) -> else `park_need_mib()` None -> `"its RAM use
cannot be read"`, `> budget` -> `"it holds {x}, over the {b} budget"`. `svc.park(fits)` retried every 0.1 s while `"busy"`
up to `PARK_BUSY_WAIT_S` = 3.0 s. Then under park_lock: `held = held_mib()` if asleep; `eviction_for(held)` None ->
reason, not parked; else evict each listed (`"the budget needs {x} for {m}"`). Not parked -> log
`not parked: {m}: {why[0] or out}, ended` and `swap_out()`. Parked -> `cache.add`, log, evict `over_budget()`.
Tests: `CC:tp::Parking::test_a_model_swapped_away_from_sleeps_and_wakes_for_its_next_turn`,
`::test_the_least_recently_used_is_ended_when_the_budget_is_full`, `::test_a_model_over_the_whole_budget_is_ended_and_says_so`,
`::test_a_ram_refusal_ends_the_model_and_says_why`. Rust shape: X `Park{replica, op}` -> E `ParkDone{asleep|busy|refused,
held_mib}`; the 3 s busy retry is a timer in the effect task, the cache decision is in the owner.

**R3.3 Wake** (`_swap` CC 1454-1461, RR 924-934): after `prune()`, every replica of the new model in the cache is
`take`n (`parked = {replica: mib}`); `load_kind = "wake"` for those, `"weights"` for the rest. On failure (CC 1497-1523):
a placed model whose engine is not asleep is `swap_out` (cleanup failure keeps it resident and current) or `active =
None`; every parked replica still asleep goes back with `held_mib() or mib`; loaded replicas are swapped out. A blocked
wake (`WakeBlocked` -> GpuBusy `"the model cannot wake: ..."`, service.py 785-787) leaves it parked in place. Tests:
`CC:tp::Parking::test_swap_failure_before_wake_returns_target_to_cache`, `CC:tr::Placements::test_a_blocked_wake_leaves_a_parked_placement_alone`,
`::test_a_blocked_wake_leaves_a_parked_model_without_placements_alone`. Rust shape: E `LoadFinished{model, per-replica
outcome}` restores cache entries in the same step.

**R3.4 Evict / prune.** `_evict(svc, why)` (CC 1572-1580): `cache.take` first, then `svc.evict()` (errors logged,
never raised), log `unparked {m}: {why}, {x} freed, ...`. `prune()` (CC 1609-1615): keys whose engine is not alive are
dropped from the books (no evict call). Unload of a parked model evicts without waking (CC 870-880; pool 897-903; with
`idle_for`, busy if used within it). Tests: `CC:tp::Parking::test_a_parked_engine_that_ended_by_itself_leaves_the_books`,
`::test_unloading_a_parked_model_evicts_it_without_waking_and_keeps_current`, `::test_idle_unload_on_a_parked_model_respects_idle_for_and_evicts`,
`::test_stopping_ends_the_loaded_model_before_the_parked_ones`. Rust shape: cache entry removed in the owner step that
emits X `Evict{replica}`; `EngineExited` event replaces prune.

**R3.5 Guard.** See R4.8 (`guard_once`, CC 1617-1624 = RR 1137-1144).

**R3.6 `_end_parked_on(cards)`** (CC 1582-1595, CC only): with a cache, under park_lock: prune; parked keys with
`_holds_own(svc, cards)` (CC 1176-1180: a pool replica judged on its OWN cards, others via `_cards`) are evicted
`"the cards are held"`. Tests: `CC:tr::CardHoldReview::test_a_reserve_ends_only_the_parked_pool_replica_on_its_card`,
`::test_a_reserve_over_one_card_leaves_the_pools_other_replica_parked`, `CC:tr::CardReserve::test_a_parked_any_model_wakes_on_the_card_that_is_left`.

**R3.7 Parked copies on held cards** (CC only). `_held_parked(svc)` (CC 423-427) = cache on, svc in cache, and
`_held(svc.active)` (a reserved OR outside-busy card). `_end_held_parked(svc)` (CC 1597-1607) re-checks under the lock
and evicts `"its cards are held"`. Called outside the lock, park_lock before cv, by `place()` (CC 509-513) and the worker
(CC 1345-1347, 1358-1360, 1382-1384: the pass restarts). The model is then placed again by `_pick` (it never wakes on a
held card). Tests: `CC:tr::CardHoldParked::test_a_parked_model_whose_card_is_reserved_is_dropped_and_re_placed`,
`::test_a_parked_model_on_a_held_card_is_placed_again_without_a_deadlock` (guard thread + worker, subprocess). Lock
order everywhere: park_lock, then cv. Rust shape: no locks; the worker step emits X `Evict` then re-runs placement
on E `EvictDone`.

## 4. RAM guard (RR only)

**R4.1 Need per replica.** `ram_need_mib` on the replica: a placed model keeps a dict Placement -> MiB, others a
scalar. `_need_of` (RR 94-100) reads the active placement's entry. `_remember_need` (RR 103-115) keeps the max. A pool
needs the SUM of its loading replicas. Tests: `RR:tp::Parking::test_a_load_remembers_the_most_ram_a_model_needs`,
`RR:tp::MakeRoom::test_a_placed_model_makes_room_for_the_need_of_the_placement_it_loads_on`,
`RR:tp::MakeRoomPool::test_a_pool_makes_room_for_the_sum_of_its_replicas_needs`.

**R4.2 Hooks.** `_hook(replica)` (RR 281-286), installed for every engine at init and on `add_service` (RR 405-406):
`before_weights = _make_room(primary of replica)`, `after_weights = _measure(replica)`. `Service._ensure_loaded` calls
`before_weights` right before the engine start (after before_load, reap, min-free-VRAM wait, vision restart and the
stopping check) and `after_weights` right after a successful start (service.py 490-500). Covers swap, single-model load,
start-up load, restart of a dead engine, POST /load. A wake returns before both. `load_kind` is set by `ensure_loaded`
(service.py 446) and by `_swap` (RR 932). Tests: `RR:tp::OneModel::test_a_current_model_whose_engine_died_restarts_only_if_it_fits`,
`RR:tp::MakeRoom::test_a_wake_is_never_refused_for_ram`, `::test_a_wake_ends_no_parked_model_and_remeasures_nothing`.

**R4.3 Measurement** (`_measure` RR 288-297): `held_mib()`; any exception or None -> nothing; else `_remember_need`
then `_save_need`. Test: `RR:tp::Parking::test_a_load_with_an_engine_that_cannot_measure_its_ram_still_succeeds`.

**R4.4 ram-needs.json** (RR 118-217, 1051-1076; server.py: `cache_root()/"ram-needs.json"`). Key = `(realpath(model_path),
size_bytes of the realpath, frozenset(load cards), flags)`; load cards = active placement's cards for a placed model,
else the replica's own (+ vision); flags = first 12 hex of `sha256(repr(list(engine.spawn[1])))`. Unkeyable (no path,
stat fails, cards unknown) -> not saved, not read. File = JSON list of `{"pack","size_bytes","cards" (sorted),"flags",
"need_mib"}` sorted by (pack, size, sorted cards, flags), `indent=2`. Write: `makedirs`, `mkstemp(dir, suffix=".tmp")`,
dump, `os.replace`; on any error remove the temp and re-raise; `_save_need` catches it and logs `warning: saving the RAM
needs to {path} failed ({e})`. Save only when the value grows: `max(prev, need)`, skip if equal. Read at init: missing
-> {}; not JSON or not a list -> {} + `warning: RAM needs file {path} not read (corrupt): every model starts unmeasured`;
records skipped unless pack non-empty str, size int >= 0, need int >= 1, flags non-empty str, cards list of int >= 0
(bools rejected). `_saved_need` is consulted only when the in-memory need is None, and only when a path is set. Tests:
`RR:tp::MakeRoom::test_measured_needs_are_kept_across_restarts_and_a_corrupt_file_falls_back_to_the_estimate`,
`::test_a_changed_launch_flag_is_a_new_key_and_the_pack_is_keyed_by_its_real_path`,
`RR:tp::OneModelSaved::test_a_saved_need_that_does_not_fit_refuses_the_load_and_never_starts_the_engine`.
Rust shape: S `ram_needs: Map<Key, u64>`; X `WriteRamNeeds(snapshot)` to an IO task (atomic write); a write failure
comes back as E and is only logged.

**R4.5 Estimate - log only** (RR 150-162, 1103-1107): per unmeasured replica `max(0, (size_bytes >> 20) - Σ total VRAM
of its load cards)` (`vram.total_mib`, NOT free); None if any input unreadable. If any estimate exists, log
`{model}: RAM need not measured yet (pack minus VRAM suggests ~{sum} MiB); this load measures it`. Never refuses.
Tests: `RR:tp::MakeRoom::test_the_first_load_is_not_refused_on_an_estimate_and_measures_its_need`,
`::test_a_stale_free_vram_reading_right_after_a_swap_does_not_refuse_a_load_that_fits`, `::test_a_load_with_no_measured_need_ends_nothing_parked`.

**R4.6 `_make_room(svc)`** (RR 1078-1127), exact order:
1. `loading` = replicas of svc with `load_kind == "weights"` and not loaded; none -> return.
2. per loading replica: in-memory need, else saved need, else unmeasured. Log the estimate (R4.5). No known need ->
   return (proceed).
3. `need = Σ known`; `credit = Σ _waking[r]` over replicas of svc that this swap is waking (RR 930, 993: `_waking` is
   the `parked` dict of the running `_swap`, reset in its finally).
4. Loop under park_lock: prune (if cache); `avail = MemAvailable`; `avail is None` or `avail - need + credit >= floor`
   -> return. `victims` = cache keys not among svc's replicas (LRU first; [] with no cache). **Refuse first:** if no
   victims or `avail + Σ held(victims) + credit - need < floor` -> stop and raise; else evict `victims[0]` with log
   `parked {v} ended to make room for {m} (needs {need} MiB, {avail} MiB available)` and why `making room for {m}`;
   re-read and repeat.
5. Raise `RamShort("{m} needs {need} MiB of RAM, {avail} MiB available (floor {floor} MiB): not loaded")` with the last
   `avail`. Partial eviction then RamShort is possible if a re-read RAM figure falls short of the sum.
Tests: `RR:tp::MakeRoom::test_a_load_ends_parked_models_least_recently_first_to_make_room`,
`::test_a_load_stops_ending_parked_models_once_the_ram_fits`, `::test_a_load_with_enough_ram_ends_nothing_parked`,
`::test_a_load_that_cannot_fit_is_refused_before_any_parked_model_is_ended`, `::test_a_parked_model_survives_a_swap_whose_old_model_ends_and_frees_its_ram`,
`RR:tp::MakeRoomPool::test_a_pool_credits_the_ram_its_parked_replica_s_wake_will_free`, `RR:tp::Off::test_a_load_that_cannot_fit_is_refused_without_a_cache`.
Rust shape: E `WeightsStartRequested{replica, op, credit}` -> pure decision `Room::{Go, Evict(v), Refuse(msg)}` over
(S, E `RamSampled{avail}`); evictions are X; the engine start effect is emitted only on `Go`.

**R4.7 Floor.** `ram_floor_of(services)` (RR server.py 506-511) = max over models of `--ram-reserve-mib` (default
`RAM_RESERVE_DEFAULT_MIB` = 2048) + `RAM_FLOOR_BEAT_MIB` = 1024; default 3072. `set_ram_floor` (RR 415-418) at start,
cache on or off (server.py 754); `set_cache` also sets it with the cache. A router built without it has floor 0.
Tests: `RR:tr::Startup::test_the_floor_reaches_the_router_with_the_cache_off`, `RR:tp::Setting::test_the_floor_is_the_highest_reserve_and_a_margin_and_the_start_line_says_so`,
`::test_the_floor_is_computed_with_the_cache_off_too`.

**R4.8 Periodic floor guard** (`guard_once` RR 1137-1144, `start_guard` 1146-1152): only started when the cache is on
(server.py 760-761); every `GUARD_BEAT_S` = 2.0 s until stopping: prune; `avail`; `short_of_ram(avail, floor)` -> evict
ONE LRU model `RAM: {avail} MiB available, under the {floor} MiB floor`. Unreadable RAM -> nothing. Tests:
`RR:tp::Parking::test_low_ram_ends_the_least_recently_used_parked_model`, `::test_guard_evicting_target_around_swap_does_not_crash_and_loads_cold`.
Rust shape: E `Tick` every 2 s while the cache is non-empty -> X `Evict` at most one.

**R4.9 Unreadable RAM:** `_make_room` proceeds, the guard does nothing, `park_refusal` skips its RAM check.

**R4.10 RamShort -> HTTP.** `RamShort(GpuBusy)` (errors.py). `load_failure` (RR 229-235) keeps the type: queued
requests get `RamShort("{m} did not load: {m} needs ...")`. Handler catches RamShort BEFORE GpuBusy -> `_starting` ->
503 `{"error":{"type":"server_error",...}}` + `Retry-After: 5` (`RETRY_AFTER_S`, startup.py 16) on POST /load, chat
routes, /props wait and /v1/responses (handler.py 642-647, 842-846, 875-879, 1067-1071). Plain GpuBusy (incl. the
`_nowhere` 503) has no Retry-After. Nothing was started; `errors[id]` records it (model row `failed`); the worker lives.

## 5. /slots with several residents (SL handler.py 876-930)

**R5.1** `shown()` runs first (503 + Retry-After while starting). `?model=N`: unknown -> 404 `{"error":{"message":"model
not found"}}`; a hold name (`hold:x`) is unknown -> 404; no replica loaded -> `200 []`; else rows of every LOADED replica.
**R5.2** No `model`, co-resident off -> `shown.slot_table()[0]` if its engine is alive else `[]` (unchanged).
**R5.3** No `model`, co-resident on -> for each resident in order, skipping holds and residents with no loaded replica,
each loaded replica's rows. **R5.4** Every row gets `resident` = model alias, `cards` = sorted `_placement_cards(replica)`
(the replica's own cards + encoder; `null` if unknown), `gpu_mode` = `"pool"` if the model has >1 replica, else the
replica's `gpu_mode`, else `"single"` (a placed model reports its ACTIVE placement's mode). A pool whose primary was
idle-unloaded still lists the replica that is loaded. Tests: `SL:tr::CoResident::test_slots_list_every_resident_tagged_with_its_resident_and_cards`,
`::test_slots_model_filter_narrows_to_one_residents_rows`, `::test_slots_unknown_model_is_404`, `::test_slots_of_a_resident_with_unknown_cards_says_null`,
`::test_slots_tags_a_split_resident_with_its_gpu_mode`, `::test_slots_tags_a_resident_without_a_gpu_mode_as_single`,
`SL:tr::CoResidentOff::test_slots_are_unchanged_and_the_model_filter_still_works`, `SL:tr::CoResidentPoolSlots::test_slots_lists_every_replica_of_a_pool_with_its_own_cards`,
`::test_a_pool_stays_in_slots_while_its_primary_was_idle_unloaded`, `SL:tr::Placements::test_slots_reports_the_active_placements_gpu_mode`,
`SL:tr::CardReserve::test_slots_leave_a_resident_hold_out_of_the_rows`. CC's handler still has the OLD single-model
`/slots` (CC handler.py 597-601): the port takes SL's. Rust shape: snapshot (resident, replica, cards, mode) from the
owner, then fetch slot rows from each replica outside it.

## 6. Constants, bounds and invariants

| Name | Value | Where |
| --- | --- | --- |
| `PARK_BUSY_WAIT_S` / retry step | 3.0 s / 0.1 s | CC 34, 1546-1551; RR 34 |
| `GUARD_BEAT_S` | 2.0 s | CC 35; RR 35 |
| `VRAM_STEP_MIB` | 8192 | CC 36 |
| `FREE_CACHE_S` (free MiB and outside processes) | 2.0 s, re-read at `>=` | CC 38, 254, 265 |
| `OUTSIDE_MIB` / `--outside-mib` | 4096, strict `>`, 0 = off | CC 39, 302; config.py 824 |
| `HOLD_BEAT_S` | 0.05 s (only while a hold has a pid) | CC 41, 1320 |
| `HOLD_ANSWER_S` / poll | 1.0 s / 0.05 s | CC 43, 1063-1068 |
| `BEST_STEP` | +inf | CC 44 |
| `WORKER_BACKOFF_S` | 0.05 s | CC 45, 1442 |
| `WORKER_ERR_S` | 1.0 s | CC 47, 1422 |
| `_HOLD_TERMINAL`, `_HOLD_ALLOWED` | see R2.1 | CC 51-56 |
| `POOL_SESSION_LIMIT` / `POOL_PREFIX_LIMIT` / `POOL_PREFIX_CHARS` | 1024 / 16 / 4096 | CC 59-61 |
| Pool preferred replica allowed | `in_flight[pref] < in_flight[least] + 2` | CC 1255 |
| `DRAIN_FIFO_S` (CC service.py only) | 60.0 s | service.py 70, 715 |
| NVML processes per card | 64 rows | vram.py 39-43 |
| `RETRY_AFTER_S` | 5 | startup.py 16 |
| `RAM_RESERVE_DEFAULT_MIB` / `RAM_FLOOR_BEAT_MIB` | 2048 / 1024 | RR server.py 487-488 |
| Flags hash | sha256 hex[:12] | RR 126-130 |
| `SLEEP_RAM_MARGIN_MIB` / `WAKE_VRAM_WAIT_S` | 8192 / 15.0 s | service.py 823, 799 |
| Fuzz | 50 seeds (`FUZZ_SEEDS`), chat 10 s, cards POST 2 s, settle 4 s, thread 15 s, final 10 s, 2 cards | CC:fz 196-210 |

**`check_invariants`** (CC 1634-1671; run in tearDown of `CC:tr::Cards`, `CardChoice`, `CardReserve`, `OutsideCards`,
`LonePlaced`, `CardHoldParked`, `CardHoldReview` and by the fuzz):
- I1 every hold in `holds` is non-terminal; no terminal hold in residents or the queue.
- I2 hold resident ⇔ hold in residents; a booked hold's turn is in the queue.
- I3 no card stood for by two holds.
- I4 no non-hold resident's known cards intersect a RESIDENT hold's cards.
- I5 every model in `choice` has a queued or running turn, or is loading.
- I6 `current` is None or a resident.
- I7 not stopping and queue non-empty ⇒ the worker is alive.
Asserted on moves: illegal hold transition -> AssertionError (CC 1105-1106).
**Fuzz oracles** (CC:fz 1-23, 101-190, 213-290): (a) liveness - every chat answers in 10 s, every cards POST in 2 s,
settles in 4 s, no hold left after every holder released or exited, a final request to each model is served; (b) clean
state - `check_invariants`, `reserved_by` only for a live hold, no card both reserved and listing a non-hold resident;
(c) the worker alive whenever the queue is non-empty and at the end, after injected `free_mib`/`processes`/engine
faults; (d) reference model - ok/pending by H with pid P means H keeps its cards until released or P exits (a card freed
with a `card_errors` entry is excused); `held`/`held_pid`/`stuck` book nothing; (e) an ok answer shows `reserved_by == H`
for all its cards in its own view; a release naming another holder's card does not free it; (f) sticky choice.
Rust shape: `Core::check_invariants()` after every event in debug/test; port the fuzz as a property test over events.

## 7. Where card-choice and ram-room disagree or would interact (they never met in Python)

1. **Base split.** CC has no `_need_of`/`_make_room`/hooks; RR has the old first-free `_pick` (RR 343-352), old
   `_placement_of` (RR 302-313), no `choice`, no holds, no outside detection, no `_nowhere`. The port takes card
   choice from CC and RAM from RR; neither tree tests the combination.
2. **Need keyed per placement.** An `"any"` shape expands to one Placement per card, so RAM needs (in memory, keyed by
   Placement object; on disk, keyed by cards) are per card. The first load on each new card is unmeasured and never
   refused, even when the same model on another card measured a need. Decide: keep exactly (port rule) or share needs
   within a group (a behaviour change needing a test).
3. **Card choice ignores RAM.** A RamShort on the picked placement fails the batch; `_end_choice` runs and the
   round-robin does not move, so the next request picks the same placement in the same state; no fallback to a
   placement with a smaller need.
4. **Holds and RAM.** A CardHold has no engine: never RAM-checked or measured (it is not in `engines`, so `_hook` never
   runs on it). Its drain PARKS olds, adding RAM; only `park_refusal` and the guard react. The Rust hold type must not
   carry `load_kind`; `_swap` sets `load_kind = "weights"` on a hold in Python (CC 1461), harmless there.
5. **Two evictors of parked copies.** `_end_parked_on`/`_end_held_parked` (CC) and `_make_room`/the guard (RR) all evict
   under park_lock; CC's `CardHoldParked::test_a_parked_model_on_a_held_card_is_placed_again_without_a_deadlock` pins
   the order park_lock -> cv. `_make_room` runs inside `Service.load` (holding the model's fifo) and takes park_lock only;
   in Rust all four are owner decisions emitting `Evict`, so a victim already being evicted must be skipped by state.
6. **`_waking` is router-global** (RR 277, 930, 993) while CC's `Router.load` (POST /v1/load) can start weights outside
   the worker; credit is only taken for the same model's replicas. Rust: pass `credit` in the weights-start event. Also,
   a wake that finishes BEFORE the weights replica in the same pool already freed its RAM, and is still credited
   (double count); Python behaviour, untested.
7. **Error mapping.** CC's `load_failure` and RR's keep RamShort's type; the merged handler must keep `except RamShort`
   before `except GpuBusy` (Retry-After) while `_nowhere`'s GpuBusy stays without it.
8. **Floor with the cache off.** CC sets `ram_floor_mib` only via `set_cache` (0 without a cache); RR always sets it.
   `park_refusal` and `_make_room` both read it.
9. **Free vs total VRAM readers.** CC reads free VRAM through the injectable `router.free_mib` (2 s cache); RR's
   estimate calls `vram.total_mib` directly. One card-reader input in Rust.
10. **Failed-wake fallback is NOT checked** (RR finding): `_wake` swallows ValueError/EngineDied and falls through to a
    weights start with `load_kind` still `"wake"` (service.py 446, 788-790), and `_make_room` filters on
    `load_kind == "weights"` (RR 1091), so it returns without a check although the commit message says it is checked.
    No test covers it. Recommend the port check it (and add the test), flagged as a deliberate difference.
11. **Start-up RamShort ends the server** (RR finding): the start-up load records any GpuBusy as `boot_error`
    (`EngineStartError`, service.py 450-455) and server.py 810-813 exits rc 1, unlike the "a later request loads"
    promise in docs/running.md. Untested. Decide before porting.
12. **SL vs CC holds.** SL (live) differs from CC: a reserve overlapping another holder books its FRESH cards
    (`SL:tr::CardReserve::test_overlapping_reserves_each_keep_their_cards`; CC refuses: `CC:tr::CardReserve::test_a_reserve_over_another_holder_s_card_books_nothing`);
    a stuck reserve books the hold with no turn and keeps the cards; a second book `reserved` card -> (holder, pid);
    `_await_hold` answers ok when the hold vanished; no states, no `last_error`, no `held_pid`, no release-by-holder;
    `_kept_from`/`_nowhere` without the placed-only outside rule. CC is authoritative; SL's overlap test must not be ported.
13. **`_held` includes outside processes** in `_held_parked`, so a parked copy on an outside-busy card is evicted on
    its next turn - an outside process costs a parked copy, which then may hit RAM-guard paths. Pinned only for holds.
