# DeepSeek review C: feasibility of the phase-1 router port

Evidence read: docs/plan.md, docs/design.md §3-§6, §4; the three reference trees' router tests; prototype run logs
(logs/run-p1-*.txt, run-c1*.txt). Counts are Python `def test_`/call occurrences, not unique behaviours.

## HIGH
### H1. Phase 1 is already 22 tasks, not 13, and most exceed the plan's own 25-test/400-line rule.
§6's table has rows 0,1,2a,2b,3,4,5,6,7a,7b,8a,8b,9a,9b,10,11a,11b,12a,12b,13,14,15 (plan.md:162-183). Named
acceptance counts: 2a shapes+placements 26; 2b ConfigFile 13 + Precedence 16 + EveryOption 3 = 32 named, 58 if
SamplingOptions/ThinkingBudget/SlotContext/ApiKey/Startup are included (test_config.py); 7b CoResident 17+Off 2+Routes
4+Pool 3+Option 2+Preload 2+FailedLoad 4+PoolRouting 4 = 38; 8a CardChoice 21+OutsideCards 9+sticky = 30+; 8b
Placements 26+LonePlaced 2+Cards 4+ShapeDrop 4 = 36; 9a CardReserve 40+ReserveNonCoResident 3+overlaps = 43+; 9b
CardHoldReview 29+CardHoldParked 2 = 31; 10 ~21 RAM + Books 8; 11b 9+13+4 = 26; 12b test_startup 23+Startup 12+
restart 11+fatal 8+SharingTheGpu 10+RestartWindow 4 = 68. Task 14 is 2 tests but 685 Python lines with a reference
model and fault injection. The Swap class (10 tests) has no acceptance owner at all (plan.md:170 names Routing, Turns,
OneModel, Residents, ThirdModel only), although swap is task 7a's centre.
Fix: split before briefing: 2a shapes/placements; 2b file+sections/MODEL_OPTIONS+precedence/sampling-thinking-key; 5a types+Event+Effect+driver/5b Core+dispatch; 7a grant+leave+turns/swap+starvation (+Swap); 7b co-resident/pools+preload/failed loads; 8a ranking/sticky/outside; 8b placement life/`/v1/load`/cards (move ShapeDrop); 9a booking/states+drain; 9b replies+extend/release+reap; 10 needs+ledger/room+floor; 11a cache/park+wake; 11b idle/external sleep; 12a actor/channels+supervision; 12b registry/load path/boot+restart (move probes). ~30-38 runs; budget accordingly.
### H2. The parallel batches will collide on shared interfaces and the cargo workspace, not on owned files.
Plan.md:185-186 puts 6 tasks in parallel after 7b and says "the Core struct and the dispatch are fixed by task 5, so
these add functions, not fields or match arms". But each of 8a/8b/9a/10/11a/11b needs new state (choice, placements,
holds, RAM ledger, cache, sleep), new Event/Effect variants and new bounds; `bounds.rs` is a single source
(plan.md:110) and `driver.rs`/`testing.rs` are shared harness. The prototype already demonstrates the cargo collision:
run-p1-0b.txt:255,365 records a concurrent run leaving `crates/basalt-engine/Cargo.toml` target-less and "broke
workspace loading mid-session"; Cargo.lock is written by every cargo run. Also §8's A/B uses one model server with a
"~35 s swap between models" (plan.md:210-211), which contradicts "in parallel" unless several model servers exist; the
batch is otherwise a queue.
Fix: one worktree per run (not only `both`), per-worktree `CARGO_TARGET_DIR`/lock, and named owners for `core/state.rs`, `core/dispatch.rs`, `bounds.rs`, `driver.rs`, `testing.rs`; do not freeze fields before semantics (H4), add an integration task per batch, and state whether parallel means concurrent model servers or queued runs.
### H3. The Python tests are not a portable test suite; they are an end-to-end threaded HTTP harness.
`test_router.py` has 394 concurrency markers, 130 `wait_until`, 80 `chat_later`, 23 `time.sleep`, and 33 calls to
private router methods (`_pick`, `_place`, `_conflict`, `_end_choice`); every Base test starts `serve(router)` on a real
socket (test_router.py:104). `test_loading.py` drives `svc.start_load()`/`on_loaded`/`open_when_ready`
(test_loading.py:127-153); `test_sleep_control.py:86-95` tests the Python `ctl` lock and `svc.status["queued"]`;
`test_router_fuzz.py:3,7,11` requires per-thread actions, 10 s/2 s liveness and a live worker thread. These test Python
objects and races, not a pure `Core` + actor.
Fix: classify every test in docs/parity/router.csv as `ported` (same outcome), `adapted` (same behaviour, new API),
`replaced` (Rust-specific) or `dropped` (reason reviewed). Port most scheduling tests at Core level by injecting
`Join`/`Leave`/`RequestEnded`/`OpDone`/`Hw`/`Tick`; keep only status/body/stream tests on the TestServer; do not let
"written reason" silently discard the 33 white-box and 80 held-reply tests.
### H4. Task 5 is under-scoped and on the critical path; freezing the full Core before the semantics exist is not credible.
Task 5 (one run, model 4) owns ids, every state enum, Event/Effect/Outcome, "the full Core struct", dispatch stubs,
transitions, invariants and the test driver (plan.md:168). The struct must carry replicas, holds, queue, per-model
choice, card errors, RAM needs/ledger/snapshot, registry, cache and sleep; design §4.6 lists them. Design §4 was still
being corrected by review before task 0 (ds-plan-b.md H1-H5), so task 5 can freeze a wrong shape; later discovery then
blocks every parallel task.
Fix: 5a = scalar types, ids, Event/Effect/Outcome, driver; 5b = Core with only the scheduling state; each later task
adds its own state through one small patch to a `state.rs` owned by Claude. Alternatively let a Claude interface spike
write and own the struct/dispatch, with local models filling functions. Run integration after 7a and after each batch.
### H5. Cutover step 1 has no owner and no reference server; the shadow comparison as written cannot run.
§10 step 1 replays live traffic into "both servers with fake engines" (plan.md:232). But design §6 says the Python side
needs a `conformance-ref` branch (live+card-choice+RAM, plus a fake-hardware/mock-with-unload/sleep patch,
design.md:579-581), and no §6 task creates it. Plan §12 Q1 still asks whether that branch will exist (plan.md:258).
Without it, the Python side either uses the live tree (no card choice/RAM) or mock mode (reads real NVML, no unload or
sleep, design.md:571-577): holds, parking and the RAM guard cannot be shadowed, and decision diffs cannot be told from
expected branch differences.
Fix: make conformance-ref a phase-1/2 deliverable with its own task and commit pin, and gate §10 on it; or declare the shadow scope (HTTP + choice-independent paths) explicitly and cover holds/RAM/parking only in the real-GPU window with a written checklist.
### H6. The observed local-model failure profile makes tasks 5, 9, 10, 12a and 14 high risk.
Prototype logs: hallucinated APIs — `add_global_function`/`pycompat` on the pinned minijinja (run-p1-a.txt:1642,1730),
`Config` in `ureq` (run-c1.txt:1322), `iter` on `&mut str` (run-p1-a.txt:1408); enum handling — E0004 non-exhaustive
match (run-p1-b.txt:3155), incompatible match arms (run-c1.txt:1373); output blowups — a generated Python heredoc ended
in SyntaxError after 5,327 transcript lines (run-p1-a tail), 28 compile-error markers; conformance had 17 compile
markers and 42 FAILED markers (run-c1). The small, precisely specced pyfmt run passed first try (run-p1-0b); the
well-itemised 684-line wire codec also succeeded (run-p1-b), so line count alone is not the predictor — semantic
entanglement is.
Fix in briefs: pin dependency versions and "if the API is not in the local crate source, stop and report"; forbid new
deps; `#![forbid(unsafe_code)]` + no tokio/Mutex in core; deny `wildcard_enum_match_arm`, `unwrap_used`,
`expect_used`, `await_holding_lock`; require transition matches with no `_`; require a reference oracle and planted-bug
proof for proptest; never edit expected/golden values; write Rust tests directly (no shell/Python heredoc generation);
checkpoint after each part and stop rather than run on.

## MEDIUM
### M1. Some tasks are filed under the wrong subsystem, creating dependency inversion.
`test_shape_drop.py` is assigned to 8b, but it tests `config.model_settings`, `server.plan_of` and
`server.check_placements` (test_shape_drop.py:1-9, 40-113), i.e. config/start-up/engine-plan. `test_startup.py` is
assigned whole to 12b, but `BackgroundChecks`, `Probes` and `ListFlags` test `check_model`, `parallel_map`,
`model_settings` and engine flag probes (test_startup.py:181-272). 8b cannot be green before 12b exists, and 12b cannot
own engine probes.
Fix: move shape expansion/refusal to the config/start-up tasks, probes to the engine-flag task, and leave 12b only
registry/load-path/boot tests.
### M2. FakeBackend's contract misses the test-driver features that most ported tests need.
Task 4 lists gated load/unload/park/sleep/wake and failures (plan.md:167), but the Python fakes also hold replies
(`release`), count `generating`, record start/end/`gen` events, expose `vram`, `load_status`, `progress`, `fail`,
runtime faults and `close`; ~80 `chat_later` calls and the swap/drain tests depend on held generation. Those are in the
test classes (SwapEngine, GatedEngine), not the production `Backend` trait.
Fix: define the FakeBackend test API in task 4 (or explicitly in task 6): hold/release a response, an event log,
vram/load-status/progress hooks and one-shot faults. Otherwise the held-reply tests cannot be written.
### M3. "Each test proven to fail on a planted bug" is uncosted at ~300 tests.
§5 and §6 read as per-test mutation (plan.md:155, acceptance columns). At even 30 s per mutate/run/restore, that is
2.5+ hours of machine time plus writing 300 mutations, and it proves little more than one mutation per behaviour.
Task 14 only names 5 planted bugs, so the rule is applied inconsistently.
Fix: require one representative mutation per behaviour/task and a per-task mutation list; if per-test strength is
wanted, use `cargo-mutants` on changed functions with a time budget, not hand-written one-off mutations.
### M4. The Qwen A/B is confounded by fixed, unequal task assignment and by unpaired tasks.
§6 assigns qwen4 tasks 2a,3,5,7a,8b,9a,11b,13 (including the Core, grant algorithm, 43-test holds and 36-test
placements) and qwen3.8 tasks 1,2b,4,6,7b,11a,12b; only 8a,10,14 go to both (plan.md:162-183). Comparing per-model
averages therefore compares different work. "Alternation balanced by size and kind" cannot balance after the fixed
column is written. Review is not blind, `effort` is undefined, and wall minutes exclude only the ~35 s swap.
Fix: run calibrated identical tasks on both in separate worktrees with blind A/B labels and randomized order; record
tokens, context, sampling settings, quantisation, CPU/target-cache load and model-server state; report paired deltas,
not means; keep a small benchmark set out of the ledger-training feedback loop so later results measure the model, not
its training records.
### M5. Cutover lacks teardown, rollback triggers, config/security parity and load/soak evidence.
§10 (plan.md:232-241) says stop Python, start Flowtilla, restart Python "at the first failure". It does not say who
kills Flowtilla's child engines and waits for pids/VRAM/RAM, what happens to in-flight streams, how the same config is
proven to parse identically, how keys/key-file/Host/CORS are verified before :8000 opens, or what "failure" means. The
llm-stats/llm-serve gate needs `/metrics`, but design §6 compares `/metrics` only "by shape" and defers it to phase 4
(design.md:568-570), so the gate may fail at cutover.
Fix: write a runbook with pre/post checks (no children, cards free, RAM released, config diffed by both parsers, keys enforced), a tested rollback script, a rollback trigger and owner, and a short soak/load scenario. Pull the tool compatibility tests into phase 1-2 and compare the parsed fields, not merely shape.
### M6. The parity table can be green without testing the Rust-specific guarantees.
Generations, stale/duplicate `OpDone`, `Unsubmitted`/tombstones, actor panic/timeout supervision, bounded-channel
backpressure, invariant violations in release, pool transaction rollback, shutdown order and wake-blocked-parked are
design requirements (design.md §3, §4) with no Python twin. They are named only as prose; no task acceptance counts
them.
Fix: add explicit `new` rows to each of tasks 5, 12a, 14 and a small actor-supervision test file; treat them as
blocking acceptance, not optional extras.
### M7. The fuzz port needs a design, not a line-for-line translation.
The Python fuzz is 685 lines of seeded thread interleavings with real 10 s/2 s/4 s liveness, a worker-thread oracle and
a reference model (test_router_fuzz.py:1-25, 204-208). A proptest over Core can keep the reference model and answer
consistency, but cannot keep the worker/liveness oracles, and "10k seeds" is really 10k proptest cases with shrinking.
Fix: split task 14 into a fuzz harness/oracle, a seeded action generator, and the planted-bug proof; drop the worker
oracle; express liveness as bounded Tick deadlines; add a separate actor stress test for panic/stale-op paths.

## LOW
### L1. Paused time does not make concurrent arrival order deterministic.
Plan §9 says threads and real time become the actor under tokio's paused clock, but 80 `chat_later` calls rely on
arrival interleaving; advancing a paused clock says nothing about which Join reaches the actor first.
Fix: make the driver script an explicit ordered list of Commands/Events with clock jumps; use HTTP only where status or stream framing is the assertion.
### L2. A/B metrics need definitions before the table is filled.
"Effort", "wall minutes" and "ran out of output" are not defined; model settings may differ; ledgers tied to training
records can contaminate later measurements.
Fix: define start/stop of a run, record tokens in/out, context and sampling, and freeze the benchmark set used for the final assessment.
### L3. Crate naming and target/port conventions drift between docs and prototype.
design.md and the prototype use `basalt-*` crates while plan §3 uses `flowtilla-*`; briefs that name a crate path can
send a run to the wrong tree. The Python suite uses `port=0` (test_router.py:104); concurrent Rust runs sharing
`target/` will serialize or thrash.
Fix: choose the flowtilla names now and add the rename/mapping to task 1; mandate port 0 and `CARGO_TARGET_DIR` per
worktree in the task template.

Summary: Phase 1 is feasible, but not as 22 (let alone 13) runs at the stated size: the test-count rule splits most
rows and the real work is ~30-38 small, worktree-isolated runs with a Core owner and an integration task per batch.
The largest risks are the non-portable threaded/Service tests, the frozen-Core/parallel collision, and a cutover whose
Python reference branch has no task; the A/B needs paired, blind tasks to be a fair comparison.
