# Follow-ups

LOW review findings that did not block a commit. Newest first.

## Static checks (2026-12-07, Claude + DeepSeek reviews of tools/check.sh)

- `clippy.toml` bans `std`/`tokio`/`parking_lot` Mutex workspace-wide; plan §7 scopes the ban to the router, and
  `parking_lot::RwLock`, `futures`/`async_lock` mutexes are not listed. Decide the scope when the router crate exists.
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
- config fix1: cargo-mutants still MISSES 10 mutants in cli.rs word classifiers (negative_number, looks_like_option, normalise guard, is_value); see flowtilla-wt/2e/logs/tmp/mutants_after.txt. The run ended without a final report (output cut); items 1-6 verified by its plant script + check.sh. — DONE p1-lows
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
- config cli.rs:156 mutant `i += 1 -> i *= 1` loops with unbounded Vec growth: a full-file mutants run aborts under the memory cap (safe now). Consider a bound in the loop or an `--exclude-re` for that line (LOW).
- clippy.toml (router, api): `tokio::process::Command::new` is not a reachable path (warning on every clippy run); fix the path or add allow-invalid (LOW, pre-existing) — DONE p1-lows2
- sched r3 check MEDIUM (pre-existing, own item): a pool load failure `release` -> `end_placement` (schedule/fail.rs ~484-492 via schedule.rs ~712) KILLS every pid of the model, including replicas that loaded fine, then `cleanup_opened` starts graceful Unloads on them; a Busy answer keeps a killed replica Resident/current (probe zr_primary_pid_at_failure). Python swaps out gracefully (router.py L1497-1520). — DONE p1-poolkill (Qwen4 r1-r2 + Claude step-in, merged 09:40)
- sched r3 check LOW: an overran pool cleanup fails the batch with the sweep's "op ran out its deadline" instead of the swap's own load error (schedule.rs ~1045-1049). — DONE p1-slows
- fuzz seed 8839: a swap parks/unloads an old while a preload turn (counted in no running total) still runs on it; gate is schedule.rs ~1196 (core.running == 0) and ~1258 (co-res running_by), plus swap.rs endings; same hole in sleep/check.rs idle_blocked. Diagnosed, 2 red regression tests in p1/s8839; fix after poolkill2 merges (schedule.rs busy) — DONE p1-s8839 (swap gate waits for any running turn on an old; option A, Python-faithful for swaps since a granted Python preload never runs on the engine)
- router-layers.toml: `schedule::fail -> schedule::swap` (poolkill r2) closes a cycle with `swap -> schedule::fail` (and fail -> swap -> vram/placements -> fail). Move the op opener (`open_op`, `open_unload_of`, `opening_state`) into a leaf `schedule::ops` that both reach; and make `flowtilla-workspace-checks/tests/layers.rs` check acyclicity of the allowed-edge graph, not only per-edge membership (LOW, gate gap). — acyclicity check DONE p1-acyclic (edge waived); the ops-module refactor that removes the waiver is still open
- invariants.rs OrphanResident exempts single-engine models only because two hand-built fixtures (views metrics row, grant::running_by_follows_the_turns) build a Resident engine on an uncounted model; fix the fixtures and drop the exemption (LOW). — DONE p1-orphan
- fuzz.rs never calls on_worker_error (nor does src outside schedule.rs:584): add a drawn worker-error action so the F5 guard is fuzzed (MEDIUM gap in coverage; poolkill step-in review). — DONE p1-fuzzwe; its 10k soak found seeds 3240, 4063 (RunningTurnNotResident with a preload + worker error): both pass after the 8839 fix; full 10k soak with worker errors green
- F10 /v1/unload (schedule.rs unload_resident ~444) ends a resident under a running Rust preload turn (RunningTurnNotResident, probe in the 8839 report). The Python does the same (router.py:853, a granted preload holds neither the counter nor the fifo), but in the Python a granted preload does no engine work, so it is harmless there; in Rust it breaks the invariant. Decide: end a preload turn at its grant (Python's shape), or make unload_resident wait/refuse like the swap gate (LOW-MEDIUM, morning). — DONE p1-slows
- fuzz 50k seeds (17661, 24413, 36901, 44413): `REF: card N shows None but holder hX (pid None) still expects it` — the harness's reference model of holds disagrees with the core for a pid-less holder; pre-existing (fails the same before p1-slows). Triage: harness bug or core bug (MEDIUM until triaged).
- DeepSeek holds HIGH 1 (parked as #[ignore] test ds_holds_fixes::a_repeat_with_a_dead_pid_is_refused_and_the_hold_remains): a repeat reserve naming a dead pid answers ok and the hold is reaped later; the Python answers 400 "pid N is not running" (router.py:980-981). Fix = defer the repeat's reply until the pid reading; two tests pin the immediate ok (holds_booking::a_repeat_reserve_takes_the_pid_and_answers_ok, holds_review::an_overlapping_reserve_is_refused_and_a_repeat_returns_its_status). DONE p1-repeat (repeat parks for its reading; Reply::Reserved carries its turn and is routed by it).
- pools: with the cache on and TWO olds, `out_old`'s `.find()` keeps returning the already-retired first old, so a second fully parked old is never retired (pre-existing). Probed by the ds review: HIGH — DONE p1/twoolds (each fully parked old retires; invariant SwapUnloadingIdle).
- DeepSeek LOWs not taken: chat stream truthiness/404 shape are in p1-ds-chat2; holds L (reads answer without reaping, 50 ms window); core L1 (busy park re-issued at once instead of every 100 ms).
- holds LOW: the UNVERIFIABLE_START sentinel is permanent (pid_liveness only updates start 0; the beat skips the sentinel): one failed read leaves the hold never re-read, so a reused pid is missed. Re-probe sentinel holds on the holder beat.
- holds LOW: a pid booking whose 1 s answer window runs out before the reading stands 202 pending and step_ten (card errors, picks) and the held/clash/stuck re-checks never run (PID_PROBE_WAIT 500 ms makes it unlikely).
- ram room: a ram::room -> park edge in tools/router-layers.toml would let book_evict call park/evict.rs's booking instead of writing the two steps out (ds-ram round 1 note; LOW)
- actor/channel.rs: the ReplyOwner::Reserve doc comment still describes hold-keyed routing; replies are routed by turn since p1-repeat (LOW, docs).

## integration-todo.md triage (A8, 2026-12-07)

- integration-todo: park/wake.rs:72 a failed Wake from `Waking` re-parks with held_mib 0 (the cache book holds 0 MiB); read the figure from `Swap::waking` or the claim, or guard it — MEDIUM
- integration-todo: the VRAM reserve (`Core::vram_reserve`, /vram) reaches no engine: core/transitions.rs:154 `reserve_note` only logs "applying/re-applying", no Effect or Backend call carries it (start, restart, wake) — MEDIUM
- integration-todo: RAM-needs ledger start-up wiring: nothing calls `ram::load_ledger` at start and the only persist hook is `LogPersist` (actor/backend.rs:166), so ram-needs.json is never read or written; belongs to LC5 wiring — LOW
- integration-todo: `Capabilities::can_unload` has no Core home; holds/booking.rs:665-669 reads `ReplicaState::Stuck` as its proxy; add a capability field on Replica — LOW
- integration-todo: the single-model half of F10 /v1/unload (Python keeps the model resident, clears `active` only) has no Core path (no multi flag); tests/placements.rs:399 `emulate_single_unload` still moves state by hand — LOW
- integration-todo: flowtilla-server routes/chat.rs:617 `prompt_of` is a placeholder for the chat template (phase 2, Basalt adapter) — LOW
- DONE (p1/flaky): flaky: actor_pid::a_reused_holder_pid_counts_as_an_exit failed once in a full workspace run (11:46, after the A4 merge), then passed 6 runs alone and 3 full runs. Likely a timing assumption around the 50 ms holder beat under load; make it drive time explicitly (MEDIUM: a flaky gate).
- dup in tests: ~54 jscpd clones between router test files (common/mod.rs vs holds_review/holds_booking/failed_loads/swap/grant/ram_room...; list in flowtilla-wt/c4/logs/tmp/c4-dup-clones.txt). Tests are out of the 0% dup gate until a test-dedup task moves the shared setup into tests/common (LOW).
- OpKind::Wake is never opened by the core (A9): park::on_op_done now answers it with nothing, so a Wake op opened by future code or a test helper (ram_room.rs claim_replica) would sit in core.ops until its deadline, and the deadline path (dispatch.rs ~252) routes it to the same no-op. Remove the variant (actor core_task.rs ~1116, fuzz.rs ~2192, test helpers) or make the arm drop the op (LOW; with A5's 'fuzz draws every Event variant').
- fuzz.rs stale citations (A7 found, for A5): :1 '§6, task 14', :355/:1463 '(task 5a)', :370 '(S1, task 6b-3)', :1857 'supervision's unfinished step (task 12b)' - 12b landed in actor_supervision.rs, so that claim is false; fuzz.rs names no RouterFuzz:: test, so the two fuzz parity rows stay deferred until it cites its port (LOW, ride with A5).
- DONE (p1/flaky2): ds_holds_fixes.rs:329 a_parked_repeat_with_a_dead_pid_is_refused_at_its_own_waiter has the same paused-clock exposure as the fixed actor_pid tests (a dead-pid probe on spawn_blocking + a parked settle lets tokio jump the clock over PID_PROBE_WAIT): move it to actor_pid.rs's spin helpers (settle_reading / beat_reading), or move those helpers into tests/common (MEDIUM: can flake the gate).
- lane-a prep (LOW): sampling_keys.json header says 'the reference converts' logit_bias keys; it is the generator that converts {int(k): float(v)}. Fix the wording with LA1.
- DONE (p1/lintreason): lint_allows.py crashes on an attribute with `reason = "..."` (e.g. #[expect(dead_code, reason = "...")]), reported by lane-bc: the lint list parser must skip key = value items (MEDIUM: the gate crashes instead of judging; blocks #[expect(.., reason)] use).
