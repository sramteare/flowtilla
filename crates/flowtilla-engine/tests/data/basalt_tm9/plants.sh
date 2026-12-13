#!/usr/bin/env bash
# TM9 plants (lane F, telemetry): one plant per new or changed assertion. Commit 1's
# three plants guard tests/basalt_tm9_hooks.rs; TM9's P1-P5 guard tests/basalt_tm9.rs
# (P3/P4 retargeted in round 2); the per-field plants are brief-r1's startup-fixture
# drops (quant / kv / slot_cards / spill_total - the `engine=` override plant is
# skipped, per the round-2 brief); P10-P15 are round 2's new assertions; P16-P26 are
# round 3's (the item-4 reachable endings, the generation guards, the live count's
# clamp and read-time formula, the restart save/drop, the not-sent sites item B
# corrected, the item-6 backstop and the item-7a replacement basis); P30 is round 4's (the
# atomic per-process aggregator: a respawn swaps in a fresh one, so a late write cannot reach
# the new process - P30 reopens the in-place-zeroing window and the new test catches it).
# Round 4 also RE-ANCHORED two plants whose anchors the edits moved (same mutation): P11 (the
# request_started call is now under `if let Some(metrics) = metrics_for(..)`) and P18 (the
# ending's generation check moved from session_run_live.rs into `Tm9::metrics_for`).
# P31 is round 5's (the prefix-cache hits counter: note_figures drops its `hits` argument -
# the done-clamp test's hits assert and its read+hits assert catch it, the metrics-sum test's
# Some(2) with them). Round 5 MOVED no plant anchor: the P3 anchor
# `u64::from(seen.saturating_sub(reused))` still stands, once, inside the widened
# three-argument note_figures call - nothing needed re-anchoring.
# Round 6 adds P32/P33 (the two remaining guarded writes' stale-generation tests, brief item
# 1a/1b: a task of a superseded generation counts no request and mirrors no board), P35
# (item 3's hits cap, `.min(seen)`) and P36 (item 2's cancel-safety: the aggregator swap moved
# ahead of the BUILD.json await in `reset_for_spawn`, so a start dropped at that await cannot
# leave the cell reporting the dead process's aggregator). Round 6 MOVED one anchor: P30's
# target line `self.metrics.send_replace((generation, Arc::new(MetricsAgg::new())));` now sits
# above the await instead of below it. The anchor text is unchanged and still matches exactly
# once, so P30 needed no rewrite - same mutation, same statement, and it is now caught by the
# round-4 test AND by the new L7 test.
# Round 7 adds P37/P38 (the MEDIUM: the words' generation check made ATOMIC - the check now runs
# inside `send_if_modified` against a generation stamped INTO the watched value). P37 drops the
# stamp check from `update_line_for` and the new
# `an_info_line_of_a_stale_generation_never_reaches_the_new_map` catches it; P38 drops the early
# `set_generation` stamp from `reset_for_spawn` and the new
# `a_start_dropped_at_its_await_already_stamped_the_words` catches it. Round 7 RE-ANCHORED P14:
# its old target (the `tm9.generation.load` check in `feed_words`) is gone - the same mutation
# (the words feeder writes with NO proc check) is now made by replacing the one guarded
# `send_if_modified` write with a plain `send_modify`/`update_line`; the same e2e
# `basalt_tm9_feed_words_skips_the_stale_generation` catches it. Round 7 MOVED one further
# anchor: P36's three-line target now sits ACROSS the round-7 stamp line (the words'
# `set_generation` runs between the swap and the await); the plant's meaning is unchanged -
# the SWAP goes back behind the await, the stamp stays early (its own removal is P38's
# mutation) - and the same round-6 L7 test still catches it.
# Round 8 changes NO production code and NO plant: it makes the two dropped-start tests
# deterministic again. They used to poll `reset_for_spawn("engine", 2)` once and assume the
# start parks at the BUILD.json read, but that read (a spawn_blocking of a missing file next
# to "engine") can finish inside the one poll under load, so round 7 had traded the strict
# `is_pending` assert for a tolerant poll. The tests now point generation 2 at a directory
# whose BUILD.json is a FIFO with no writer (tests-module `ParkedBuild`): the read parks in
# its open until the test releases it, so the strict `is_pending` assert - the one that
# PROVES the drop happens AT the await - is restored, certain. P36/P38's anchors and catchers
# are unchanged.
#
# JUDGING (integrator, 2026-12-11): every plant run is judged by judge() alone -
# a compile failure or a run without tests is a SCRIPT ERROR (exit 2), a passing run
# is NOT CAUGHT (exit 1 at the end), and a failing run counts only if it names a
# failing test. Snapshots: each source is copied to target/plants/basalt_tm9/<name>.orig
# (this script's OWN folder, never target/plants directly) FRESH
# at the plant's start; a snapshot already present at the script's start is a STALE
# snapshot (exit 2, never restored from); every restore is followed by a touch (a cp
# keeps the older mtime and cargo may then skip the rebuild); every snapshot is
# deleted at the end of a clean run. The anchor must apply exactly once and must
# change the file's md5, else SCRIPT ERROR.
#
# NOT PLANTABLE (said, not faked - the round-3 report carries the full reasoning):
# - item 4's sites end_core, the next-pass spec error, finish_between_passes and
#   move_next_pass-over-a-closed-engine: no test reaches them (the report's item-4
#   table), so removing their note_ending calls catches nothing. P16/P17 are the two
#   item-4 sites a test DOES reach.
# - P-gen-start (request_started's generation check): SUPERSEDED by round 6 - the
#   in-crate harness DOES take a request under a generation mismatch now
#   (`a_task_of_a_stale_generation_starts_no_request_on_the_new_process` drives the run
#   loop's own `ctl_job` -> `add` -> `start` on a task whose cell moved to GEN+1, and ends
#   the request before the task drops, so the item-6 backstop stays quiet). That test is
#   P32's catcher. The same harness with `Task::step` is P33's.
# - P-notsent at drain_requests: the site is an associated function (no task state to
#   reach); adding figures there is a signature change, and the in-crate test calls
#   it directly - the plant would fail to COMPILE (a SCRIPT ERROR), never be caught.
# - P-notsent at the steps.rs first-pass arm: the arm is unreachable (spec_of refuses
#   a message list first; pass_spec_of refuses only those), so removing its figures
#   changes nothing observable - item B's ruling. Round 6 (brief item 1c) re-checked the
#   same site WITH ITS OWN plant (P34: bypass `metrics_for` at `note_not_sent`): it is not
#   planted, for the same reason and with the same proof - `note_not_sent` has exactly one
#   caller (session_run_steps.rs 138), whose `pass_spec_of` call can only refuse what
#   `spec_of` (106) refused first, so NO test can reach the write and P34 could only be
#   reported NOT CAUGHT. Round 6's report carries the step-by-step proof.
#
# One script: check the tree passes as it stands (a plant left on by an interrupted
# run fails this check before any baseline is recorded), then per plant: copy the
# file to target/plants/basalt_tm9/<name>.orig, plant, run the tm9 tests with plain cargo
# nextest and judge them, restore with cp, verify the md5 at the end. No git.
# The script holds no guard, no choom, no absolute path: the caller runs the whole
# script through the guard and the memory cap.
set -uo pipefail
cd "$(dirname "$0")/../../../../.."

BACKEND=crates/flowtilla-engine/src/backend.rs
SERVED=crates/flowtilla-engine/src/basalt/served.rs
AGG=crates/flowtilla-engine/src/basalt/metrics_agg.rs
LIFE=crates/flowtilla-engine/src/basalt/backend/life.rs
LIVE=crates/flowtilla-engine/src/basalt/backend/session_run_live.rs
STEPS=crates/flowtilla-engine/src/basalt/backend/session_run_steps.rs
SLEEP=crates/flowtilla-engine/src/basalt/backend/sleep.rs
BOUNDS=crates/flowtilla-engine/src/basalt/backend/session_run_bounds.rs
PASSES=crates/flowtilla-engine/src/basalt/backend/session_run_passes.rs
TEARDOWN=crates/flowtilla-engine/src/basalt/backend/session_run_teardown.rs
CTL=crates/flowtilla-engine/src/basalt/backend/session_run_ctl.rs
# This script's OWN snapshot/log folder, never target/plants directly (the integrator
# 2026-12-11 rule): its stale check, logs and cleanup see only these files.
PLANTS=target/plants/basalt_tm9
mkdir -p "$PLANTS"
fail=0
NOT_CAUGHT=""
CUR_FILE=""
CUR_ORIG=""

# The whole suite the plants are judged against: the two e2e files plus the in-crate
# tests (the flipped not-sent tests, the solo and clamp count tests, the backstop and
# the replacement-basis tests all live in the crate). The positional filters UNION
# (round 9, verified with `cargo nextest list`: 77 -> 78, the delta exactly the new
# line): `basalt` selects every test whose name carries it, and the second positional
# filter names P39's catcher - a name that carries no `basalt`, which the suite would
# otherwise skip (nextest skips every test no filter matches), leaving P39 unjudgeable.
RUN=(cargo nextest run --retries 0 -p flowtilla-engine --lib basalt scratch_dirs_carry_the_process_id --test basalt_tm9 --test basalt_tm9_hooks)

# A snapshot left by an earlier run is older than the working file: never restore
# from it, never overwrite it - stop and say so.
for stale in "$PLANTS"/*.orig; do
    if [ -e "$stale" ]; then
        echo "SCRIPT ERROR: stale snapshot $stale; compare it with the source and delete it"
        exit 2
    fi
done

# Restore the file the current plant is on, from THIS run's snapshot, and touch it:
# a cp keeps the snapshot's older mtime, and cargo may then skip the rebuild and
# test the planted build.
restore() {
    if [ -n "$CUR_FILE" ] && [ -e "$CUR_ORIG" ]; then
        cp "$CUR_ORIG" "$CUR_FILE"
        touch "$CUR_FILE"
    fi
}

# The judging rule, in one function: $1 plant name, $2 the run's log, $3 cargo's
# exit code. A compile failure or a run without tests is a SCRIPT ERROR (exit 2);
# a passing run is NOT CAUGHT (counted, exit 1 at the end); a failing run counts
# only with a named failing test.
judge() {
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then echo "SCRIPT ERROR: $1 did not compile"; restore; exit 2; fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$2" || grep -q 'no tests to run' "$2"; then echo "SCRIPT ERROR: $1 ran no tests"; restore; exit 2; fi
    if [ "$3" -eq 0 ]; then echo "$1 NOT CAUGHT"; NOT_CAUGHT="$NOT_CAUGHT $1"; return; fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then echo "SCRIPT ERROR: $1 failed with no named test"; restore; exit 2; fi
    echo "$1 caught by:"; grep -E '^\s+FAIL \[' "$2" | sort -u
}

plant() { # $1 name, $2 file, $3 old, $4 new
    local name=$1 file=$2 old=$3 new=$4
    local orig=$PLANTS/$name.orig
    local log=$PLANTS/$name.log
    local before after rc
    before=$(md5sum "$file" | cut -d' ' -f1)
    cp "$file" "$orig"
    CUR_FILE=$file
    CUR_ORIG=$orig
    if ! python3 -c '
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
n = text.count(old)
if n != 1:
    sys.exit("the plant target occurs %d times, expected exactly 1" % n)
open(path, "w").write(text.replace(old, new, 1))
' "$file" "$old" "$new"; then
        echo "SCRIPT ERROR: $name anchor did not apply exactly once"
        restore
        exit 2
    fi
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" = "$after" ]; then
        echo "SCRIPT ERROR: $name changed nothing"
        restore
        exit 2
    fi
    echo "== PLANT $name: $file; running the suite (expected: FAIL) =="
    "${RUN[@]}" > "$log" 2>&1
    rc=$?
    judge "$name" "$log" "$rc"
    restore
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" != "$after" ]; then
        echo "PLANT $name: MD5 MISMATCH ($before -> $after)"
        fail=1
    else
        echo "PLANT $name: restored, md5 $after"
    fi
}

echo "== baseline: the tree as it stands (expected: PASS) =="
"${RUN[@]}" > "$PLANTS/baseline.log" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "baseline: the tree does NOT pass (exit $rc) - a plant may be left on;"
    echo "restore it (target/plants/basalt_tm9/*.orig, or the editor) before rerunning"
    grep -E 'Summary|^\s+FAIL \[' "$PLANTS/baseline.log" | sort -u
    exit 1
fi
if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$PLANTS/baseline.log"; then
    echo "SCRIPT ERROR: baseline ran no tests"
    exit 2
fi
if grep -qE '^\s+FAIL \[' "$PLANTS/baseline.log"; then
    echo "baseline: the tree has failing tests - a plant may be left on"
    grep -E '^\s+FAIL \[' "$PLANTS/baseline.log" | sort -u
    exit 1
fi
grep -E 'Summary' "$PLANTS/baseline.log"

# --- Commit 1: the trait default and the ServedBasalt delegation ------------------------

# The trait default answers the wrong op name: the FakeBackend test fails.
plant c1_engine_info_default_op "$BACKEND" \
    'Unsupported("engine_info")' 'Unsupported("info")'

# The metrics default loses its own op name: the same test's metrics assertion fails.
plant c1_metrics_default_op "$BACKEND" \
    'Unsupported("metrics")' 'Unsupported("counters")'

# ServedBasalt answers a canned map instead of the backend's answer: the delegation
# test fails (a default body in ServedBasalt would hide the override, served.rs).
plant c1_served_canned_ok "$SERVED" \
    'self.backend.engine_info()' \
    'let _ = self.backend.metrics(); std::future::ready(Ok(serde_json::Map::new()))'

# --- TM9: P1-P5 (round 2 retargets P3 and P4) -------------------------------------------

# P1: the words answer sorted instead of in arrival order - the order goldens fail.
plant tm9_p1_sorted_map "$AGG" \
'    /// The words as they stand.
    #[must_use]
    pub fn map(&self) -> &WordMap {
        &self.words
    }' \
'    /// The words as they stand.
    #[must_use]
    pub fn map(&self) -> WordMap {
        let mut sorted: Vec<(String, serde_json::Value)> =
            self.words.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        sorted.into_iter().collect()
    }'

# P2: every value a string - the integer goldens fail.
plant tm9_p2_all_strings "$AGG" \
    'Ok(number) => serde_json::Value::Number(number.into()),' \
    'Ok(number) => serde_json::Value::String(number.to_string()),'

# P3 (retargeted): the prompt total WITHOUT subtracting the reused - the clamp, the
# multi-pass and the metrics tests fail (their reads are seen minus hits).
plant tm9_p3_no_reused_subtraction "$LIVE" \
    'u64::from(seen.saturating_sub(reused))' \
    'u64::from(seen)'

# P4 (retargeted): the generated from the producer's own count when the sink's n is
# Some - the metrics test fails (the second request's n is 7, the delivered count is
# not).
plant tm9_p4_engine_generated "$LIVE" \
    'let generated = sink_n.unwrap_or(self.delivered);' \
    'let generated = self.delivered;'

# P5: engine_info answers Some(empty) before any INFO - the Unsupported test fails.
plant tm9_p5_empty_before_info "$LIFE" \
    'None => Err(EngineError::Unsupported("engine_info")),' \
    'None => Ok(serde_json::Map::new()),'

# --- TM9 round 2: brief-r1's per-field plants (the engine= override is skipped) ---------

# One plant per field the startup fixture test names: the word never joins the map,
# the fixture's field assertion (and its byte-for-byte golden) fail.
plant tm9_p6_drop_quant "$AGG" \
    'self.words.insert(key, value);' \
    'if key != "quant" { self.words.insert(key, value); }'

plant tm9_p7_drop_kv "$AGG" \
    'self.words.insert(key, value);' \
    'if key != "kv" { self.words.insert(key, value); }'

plant tm9_p8_drop_slot_cards "$AGG" \
    'self.words.insert(key, value);' \
    'if key != "slot_cards" { self.words.insert(key, value); }'

plant tm9_p9_drop_spill_total "$AGG" \
    'self.words.insert(key, value);' \
    'if key != "spill_total" { self.words.insert(key, value); }'

# --- TM9 round 2: one plant per new assertion -------------------------------------------

# P10: a CANCELLED request's ending adds nothing - the cancel test fails, and with
# it the disconnect test (dropping the stream raises the cancel bit too -
# `leave()` ORs STOP_CANCEL, generate.rs's own doc: "the GenStream was dropped,
# cancel included") and the counting test (B is cancelled mid-decode by the
# TooSlow rule - an unpollled stream's full channel cancels the request,
# generate.rs `Producer::delta` - and a cancelled request's ending must still
# decrement the count). All three are the invariant this plant breaks.
plant tm9_p10_cancel_adds_nothing "$LIVE" \
    '        self.ending = true;' \
    '        self.ending = true;
        if self.producer.cancelled() {
            return;
        }'

# P11: the request count never RISES - `request_started` skipped at its one site, so
# the count runs low exactly as item 2's finding described: the counting test (2-1-0)
# and the during-decode test fail on their count asserts, the late-ending test fails
# its setup (`wait_processing(1)` never sees the request), and the disconnect test
# fails as a timing side effect - its `settled_metrics` polls the count to quiesce,
# sees 0 from the start, and reads the figures before the stub's late DONE lands.
# Round 4 re-anchor: the call sits in `if let Some(metrics) = metrics_for(..)` now; skip it
# with `let _ = &metrics;` so the binding stays used and the build is clean (same mutation:
# the count never rises).
plant tm9_p11_move_skips_request_started "$STEPS" \
    'metrics.request_started();' \
    'let _ = &metrics;'

# P12: the VRAM answer does NOT merge into the INFO map - the engine-level VRAM test
# fails (expert_slots never joins).
plant tm9_p12_vram_no_merge "$SLEEP" \
    'self.tm9.info.send_modify(|info| info.note_vram(figures));' \
    ''

# P13 (retargeted to item 2's save-and-rebuild): the respawn WIPES the words instead
# of saving them apart - the restart merge loses the old keys: the test's after-READY
# section compares the merge against the golden's `merged` (the old keys are in it)
# and fails.
plant tm9_p13_restart_wipes "$AGG" \
'    pub fn reset(&mut self, version: serde_json::Value) {
        self.saved = Some((std::mem::take(&mut self.words), self.saw_info));
        self.saw_info = false;
        self.spawn_engine = None;
        self.set_version(version);
    }' \
'    pub fn reset(&mut self, version: serde_json::Value) {
        self.words = WordMap::new();
        self.saw_info = false;
        self.spawn_engine = None;
        self.set_version(version);
    }'

# P14 (re-anchored in round 7, same mutation): the words feeder does not check the process
# (Python's `if self.proc is proc`, process.py 525) - the check lived in front of the
# `send_modify` until round 7 moved it INSIDE the watch's modify closure, so the plant now
# writes through plain `update_line` with no check: the old process's line lands on the new
# one's map. `basalt_tm9_feed_words_skips_the_stale_generation` catches it.
plant tm9_p14_stale_no_proc_check "$AGG" \
'        tm9.info
            .send_if_modified(|held| held.update_line_for(generation, &line.text));' \
'        let _ = generation;
        tm9.info.send_modify(|held| held.update_line(&line.text));'

# P15: the multi-pass ending reads the LAST pass's raw `reused` instead of the
# first pass's `reused0` (the item-7 bug) - the multi-pass test fails.
plant tm9_p15_multipass_last_reused "$LIVE" \
    'let last = self.passes.effective_last(self.last_done.as_ref());' \
    'let last = self.last_done.clone();'

# --- TM9 round 3: one plant per new or changed assertion --------------------------------

# P16 (item 4's stall site): the stalled stream's ending adds nothing - the stall,
# cancel and disconnect tests fail together (their stubs never answer a STOP with a
# DONE, so the ending lands on the silence bound).
plant tm9_p16_stall_ending_adds_nothing "$BOUNDS" \
'        req.note_ending(None);
        req.producer.error(EngineError::TimedOut {' \
'        req.producer.error(EngineError::TimedOut {'

# P17 (item 4's engine-error DONE site): the error DONE's ending adds nothing - the
# done-error test fails (its figures are 0 against the golden read).
plant tm9_p17_done_error_ending_adds_nothing "$PASSES" \
'                    req.last_done = Some(last);
                    req.note_ending(None);' \
'                    req.last_done = Some(last);'

# P18 (P-gen-count): the ending's generation check is LOST (Python's `if self.proc is proc`,
# process.py 525) - the late ending after a respawn adds its figures to the NEW process: the
# late-ending test fails on prompt/generated. Round 4 re-anchor: the check moved out of the
# live.rs ending into `metrics_for`'s `held.0 == generation` (one aggregator per process), so
# the plant now forces that check true - a stale ending's `metrics_for` then answers the LIVE
# aggregator and the late figures land on the new process (the same mutation, same caught test).
plant tm9_p18_ending_generation_check "$AGG" \
    '(held.0 == generation).then(|| Arc::clone(&held.1))' \
    '(true || held.0 == generation).then(|| Arc::clone(&held.1))'

# P19 (P-sat): the live count's decrement is plain instead of saturating - the
# clamp test fails (the debug build panics on the zeroed count instead of clamping).
plant tm9_p19_plain_decrement "$AGG" \
'        self.processing
            .update(Ordering::SeqCst, Ordering::SeqCst, |current: u32| {
                current.saturating_sub(1)
            });' \
'        self.processing.fetch_sub(1, Ordering::SeqCst);'

# P20 (P-active): the count goes back to the PLACEMENT count, ignoring the queue
# depth and the cap (the pre-item-1 behaviour: "nothing caps the count at the slot
# count") - the admission test fails: with the two requests placed, the raw count
# reads 2 where Python's running - waiting reads 1. A depth-only variant (subtract
# nothing, keep the cap) is masked here: the ONE-slot clamp pins the count at 1
# either way, so the plant restores the whole placement count.
plant tm9_p20_active_ignores_depth "$AGG" \
    'requests_processing: started.saturating_sub(waiting).min(total.max(1)),' \
    'requests_processing: started,'

# P21 (P-solo-guard): the waiting count loses Python's `total and` guard (S 1084) -
# the solo test fails: a solo engine (total 0) subtracts its depth and reads 0.
plant tm9_p21_solo_guard "$AGG" \
    'let waiting = if total > 0 && depth > 0 { depth } else { 0 };' \
    'let waiting = if depth > 0 { depth } else { 0 };'

# P22 (P-restart-fail): drop_saved keeps the save - a failed start's stray merge
# brings the old words back: the restart window test's failed-start section fails.
plant tm9_p22_restart_fail_keeps "$AGG" \
'    pub fn drop_saved(&mut self) {
        self.saved = None;
    }' \
'    pub fn drop_saved(&mut self) {
        // The save stands: the failed start keeps the old words.
    }'

# P23 (P-notsent, ctl_closed): the figures go BACK into the refusal over closed
# control lines - the flipped in-crate test fails (prompt 3 against 0): Python
# restarts the engine there (service.py 1882-1884) and a retry on the new session
# would count the prompt twice.
plant tm9_p23_notsent_ctl_closed "$CTL" \
'                    // retry on the new session would count the prompt twice.
                    request.producer.error(EngineError::Died {' \
'                    // retry on the new session would count the prompt twice.
                    self.note_not_sent(&request.request);
                    request.producer.error(EngineError::Died {'

# P24 (P-notsent, end_queued): the figures go BACK into the queued request's not-sent
# ending - the flipped e2e test fails (the total reads the queued prompt against the
# death ending alone): Python's fifo waiter (service.py 1826) has no busy yet.
plant tm9_p24_notsent_end_queued "$TEARDOWN" \
'            // this port ends the task and refuses it with the not-sent `Died`.
            request.producer.error(EngineError::Died {' \
'            // this port ends the task and refuses it with the not-sent `Died`.
            self.note_not_sent(&request.request);
            request.producer.error(EngineError::Died {'

# P25 (P-drop): the item-6 backstop is removed - the should-panic test fails without
# panicking: a request side dropped without its ending recorded goes unnoticed. (The
# backstop carries a `std::thread::panicking()` guard - silent while the thread is
# already unwinding, so a failing test's first panic is not masked by a destructor
# abort; the P20 run is what showed that.)
plant tm9_p25_drop_backstop "$LIVE" \
'impl Drop for RequestSide {
    fn drop(&mut self) {
        // Silent while the thread is already unwinding: a second panic inside a
        // destructor aborts the process (SIGABRT) and would mask the first failure -
        // the P20 plant run showed exactly that (the admission test asserted first,
        // then this assert, then the abort). The backstop is for the clean run: a
        // live request dropped without its ending recorded fails the test right there.
        debug_assert!(
            self.ending || std::thread::panicking(),
            "a live request was dropped without its ending recorded"
        );
    }
}' \
''

# P26 (item 7a): the ending's replacement reads the LAST NOTED pass's `reused` again
# (the pre-fix basis) - the replacement-basis test fails: an error DONE without a
# `reused` field takes the previous pass's `reused0` instead of standing as written.
plant tm9_p26_reused0_basis "$LIVE" \
    'if self.reused0.is_some() && last.reused.is_some() {' \
    'if self.replaced() {'

# --- TM9 round 4: the atomic guard (one aggregator per process) --------------------------

# P30 (round 4): a respawn goes BACK to zeroing the live aggregator IN PLACE and keeping the
# same Arc, instead of swapping a fresh one in. That reopens the window the round-4 MEDIUM
# named: an old task that had looked its generation's aggregator up (the `Arc` it holds)
# writes onto the SAME aggregator the new process now reads - the late write reaches the new
# process's counters. The new test
# `a_write_that_lands_after_a_respawn_never_reaches_the_new_process` catches it (snapshot
# 5/7 instead of zeros).
plant tm9_p30_respawn_zeroes_in_place "$AGG" \
'        self.metrics.send_replace((generation, Arc::new(MetricsAgg::new())));' \
'        self.metrics.borrow().1.reset();
        self.metrics.send_modify(|held| held.0 = generation);'

# --- TM9 round 5: the prefix-cache hits counter -------------------------------------------

# P31 (round 5): the aggregator DROPS the hits - `note_figures` ignores its `hits`
# argument, so the counter stands at 0 forever. The done-clamp test must catch it: its
# hits assert reads Some(0) against the golden's reused 2, and its read+hits assert
# reads 4 against the golden's 6; the metrics-sum test's Some(2) fails the same way.
plant tm9_p31_hits_dropped "$AGG" \
    '        self.hits.fetch_add(hits, Ordering::SeqCst);' \
    '        let _ = hits;'

# --- TM9 round 6: the two remaining stale-generation guards, the hits cap, the swap's place ---

# P32 (round 6, item 1a): the live-count site goes BACK to the aggregator the cell happens to
# hold, guard removed - a task of a superseded generation counts its request on the NEW
# process's counters. The new `a_task_of_a_stale_generation_starts_no_request_on_the_new_process`
# catches it (requests_processing 1 against 0).
plant tm9_p32_request_started_unguarded "$STEPS" \
'        if let Some(metrics) = self.tm9.metrics_for(self.generation) {
            metrics.request_started();' \
'        if let Some(metrics) = Some(std::sync::Arc::clone(&self.tm9.metrics.borrow().1)) {
            metrics.request_started();'

# P33 (round 6, item 1b): the board mirror goes back to the aggregator the cell happens to
# hold - the OLD generation's slot count then caps the new process's active count. The new
# `a_task_of_a_stale_generation_mirrors_no_board_on_the_new_process` catches it (1 against 2).
plant tm9_p33_note_queue_unguarded "$STEPS" \
'        if let Some(metrics) = self.tm9.metrics_for(self.generation) {
            metrics.note_queue(' \
'        if let Some(metrics) = Some(std::sync::Arc::clone(&self.tm9.metrics.borrow().1)) {
            metrics.note_queue('

# P34 (round 6, item 1c) is NOT planted: `note_not_sent`'s single caller is unreachable
# (header, "P-notsent at the steps.rs first-pass arm"), so bypassing the guard there is
# invisible to every test. No test is faked for it.

# P35 (round 6, item 3 / LOW L9): the hits cap removed - the ending reports the DONE's raw
# `reused`. `basalt_tm9_hits_are_capped_at_the_prompt_seen` catches it (Some(50) against the
# golden's Some(3), and its read+hits assert against the golden's 3).
plant tm9_p35_hits_uncapped "$LIVE" \
    'u64::from(reused.min(seen))' \
    'u64::from(reused)'

# P36 (round 6, item 2 / LOW L7): the aggregator swap goes BACK behind the BUILD.json await.
# A start future dropped at that await then leaves the cell naming the new generation with the
# OLD process's aggregator, so the dead process's late writes land on what `metrics()` reports.
# The new `a_start_dropped_at_its_await_already_swapped_the_aggregator` catches it. Round 7
# re-anchor: the three-line target now spans the words' `set_generation` stamp - the SWAP is
# what moves behind the await, the stamp stays early (removing it is P38's own mutation).
plant tm9_p36_swap_after_the_await "$AGG" \
'        self.generation.store(generation, Ordering::SeqCst);
        self.metrics.send_replace((generation, Arc::new(MetricsAgg::new())));
        self.info.send_modify(|words| words.set_generation(generation));
        let version = build_version(engine_bin).await;' \
'        self.generation.store(generation, Ordering::SeqCst);
        self.info.send_modify(|words| words.set_generation(generation));
        let version = build_version(engine_bin).await;
        self.metrics.send_replace((generation, Arc::new(MetricsAgg::new())));'

# --- TM9 round 7: the words' generation check, atomic ---------------------------------------

# P37 (round 7, MEDIUM): `update_line_for` IGNORES the generation - the stamp check is dropped,
# so a line naming an OLD generation merges into the new process's words: the window the
# round-7 MEDIUM named, closed at the write itself (check and write are one step under the
# watch's lock), reopened right there. The new
# `an_info_line_of_a_stale_generation_never_reaches_the_new_map` catches it (the stale line
# lands, `landed` is true); the e2e `basalt_tm9_feed_words_skips_the_stale_generation` fails
# with it.
plant tm9_p37_update_line_for_ignores_generation "$AGG" \
'    pub fn update_line_for(&mut self, generation: u64, line: &str) -> bool {
        if self.generation != generation {
            return false;
        }
        self.update_line(line);
        true
    }' \
'    pub fn update_line_for(&mut self, generation: u64, line: &str) -> bool {
        let _ = generation;
        self.update_line(line);
        true
    }'

# P38 (round 7, MEDIUM, the cancel-safety half): the early stamp is DROPPED from
# `reset_for_spawn` - the words then name a process only once `reset` runs, AFTER the
# BUILD.json await, so a start dropped at that await leaves the words un-stamped and the old
# process's late INFO lines are not refused (the words' twin of P36's window). The new
# `a_start_dropped_at_its_await_already_stamped_the_words` catches it; the other two
# generation tests fail with it.
plant tm9_p38_no_early_stamp "$AGG" \
'        self.info.send_modify(|words| words.set_generation(generation));
' \
''

# --- TM9 flake-fix F1 (round 9): the scratch-dir pid-suffix plant, judged by the suite ------
# P39 (flake-fix F1; the brief numbered it P38, but tm9_p38_no_early_stamp is already committed,
# so it takes the next free number): scratch() DROPS the pid suffix, back to the fixed `<name>`
# path, so two runs of tests/basalt_tm9.rs in one worktree delete each other's engine logs.
# Round 9 gives the plant an always-biting catcher: `scratch_dirs_carry_the_process_id` calls
# scratch("pidcheck") and asserts the final component carries the process id, so the dropped
# suffix fails that test in every process at once - no 8-copy race, no luck. P39 is routed
# through the script's plant()/judge() path like every other plant and is judged caught only
# when that named test fails. The 8-copy concurrency run is kept as an EXTRA, informational
# line: its `cargo nextest run --no-run` build is CHECKED - a non-zero exit or a missing test
# binary is a SCRIPT ERROR (exit 2), after restoring the file.
TM9_RS=crates/flowtilla-engine/tests/basalt_tm9.rs
tm9_concurrency_plant() {
    local name=tm9_p39_drop_pid_suffix
    local orig=$PLANTS/$name.orig
    local log=$PLANTS/$name.log
    local before after bin pids p i failed=0 rc
    before=$(md5sum "$TM9_RS" | cut -d' ' -f1)
    cp "$TM9_RS" "$orig"
    CUR_FILE=$TM9_RS
    CUR_ORIG=$orig
    if ! python3 -c '
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
n = text.count(old)
if n != 1:
    sys.exit("the plant target occurs %d times, expected exactly 1" % n)
open(path, "w").write(text.replace(old, new, 1))
' "$TM9_RS" \
'.join(format!("{name}-{}", std::process::id()));' \
'.join(name);'; then
        echo "SCRIPT ERROR: $name anchor did not apply exactly once"
        restore
        exit 2
    fi
    after=$(md5sum "$TM9_RS" | cut -d' ' -f1)
    if [ "$before" = "$after" ]; then
        echo "SCRIPT ERROR: $name changed nothing"
        restore
        exit 2
    fi
    echo "== PLANT $name: $TM9_RS; running the suite (expected: FAIL) =="
    "${RUN[@]}" > "$log" 2>&1
    rc=$?
    judge "$name" "$log" "$rc"
    if [ "$rc" -ne 0 ]; then
        if ! grep -qE '^\s+FAIL \[.*scratch_dirs_carry_the_process_id' "$log"; then
            echo "SCRIPT ERROR: $name failed but NOT by the catcher"
            restore
            exit 2
        fi
    fi
    echo "== EXTRA (informational): 8 copies of the planted test binary at once =="
    if ! cargo nextest run --no-run -p flowtilla-engine --test basalt_tm9 > "$PLANTS/$name.build.log" 2>&1; then
        echo "SCRIPT ERROR: $name the test binary did not build"
        restore
        exit 2
    fi
    bin=$(ls -t target/debug/deps/basalt_tm9-* | grep -v '\.d$' | head -1)
    if [ -z "$bin" ]; then
        echo "SCRIPT ERROR: $name no test binary found"
        restore
        exit 2
    fi
    pids=""
    for i in 1 2 3 4 5 6 7 8; do
        "$bin" --exact basalt_tm9_startup_fixture_answers_engine_info > "$PLANTS/$name.$i.log" 2>&1 &
        pids="$pids $!"
    done
    for p in $pids; do
        wait "$p" || failed=$((failed+1))
    done
    echo "$name (informational): $failed of 8 concurrent copies failed"
    restore
    after=$(md5sum "$TM9_RS" | cut -d' ' -f1)
    if [ "$before" != "$after" ]; then
        echo "PLANT $name: MD5 MISMATCH ($before -> $after)"
        fail=1
    else
        echo "PLANT $name: restored, md5 $after"
    fi
}
tm9_concurrency_plant

echo "== final: the restored tree, no plant (expected: PASS) =="
"${RUN[@]}" > "$PLANTS/final.log" 2>&1
rc=$?
grep -E 'Summary' "$PLANTS/final.log"
if [ "$rc" -ne 0 ]; then
    echo "final: the restored tree does NOT pass"
    fail=1
else
    echo "final: green"
fi

echo "---- md5s at the end ----"
md5sum "$BACKEND" "$SERVED" "$AGG" "$LIFE" "$LIVE" "$STEPS" "$SLEEP" "$BOUNDS" "$PASSES" "$TEARDOWN" "$CTL"

if [ "$fail" != 0 ] || [ -n "$NOT_CAUGHT" ]; then
    if [ -n "$NOT_CAUGHT" ]; then
        echo "PLANTS FAILED: not caught:$NOT_CAUGHT"
    fi
    echo "PLANTS FAILED"
    exit 1
fi
rm -f "$PLANTS"/*.orig
echo "PLANTS OK"