#!/usr/bin/env bash
# TM9 plants (lane F, telemetry): one plant per new or changed assertion. Commit 1's
# three plants guard tests/basalt_tm9_hooks.rs; TM9's P1-P5 guard tests/basalt_tm9.rs
# (P3/P4 retargeted in round 2: item 1 replaced `note_done` with `note_figures`, so
# the plants now break the code that exists); the per-field plants are brief-r1's
# startup-fixture drops (quant / kv / slot_cards / spill_total - the `engine=`
# override plant is skipped, per the round-2 brief); P10-P15 are round 2's new
# assertions (the cancel ending's figures, the request count's start, the VRAM
# merge, the restart merge, the stale-process word guard, the multi-pass `reused0`).
#
# One script: check the tree passes as it stands (a plant left on by an interrupted
# run fails this check before any baseline is recorded), then per plant: copy the
# file to target/plants/<name>.orig (a FRESH baseline - a stale .orig from an earlier
# run must never overwrite the file), plant, run the tm9 tests with plain cargo
# nextest and see them FAIL, restore with cp, verify the md5 at the end. No git.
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
PLANTS=target/plants
mkdir -p "$PLANTS"
fail=0

echo "== baseline: the tree as it stands (expected: PASS) =="
if ! cargo nextest run --retries 0 -p flowtilla-engine -E 'test(/basalt_tm9/)'; then
    echo "baseline: the tree does NOT pass - a plant may be left on;"
    echo "restore it (target/plants/*.orig, or the editor) before rerunning"
    exit 1
fi

plant() { # $1 name, $2 file, $3 old, $4 new
    local name=$1 file=$2 old=$3 new=$4
    local orig=$PLANTS/$name.orig
    local before after
    before=$(md5sum "$file" | cut -d' ' -f1)
    cp "$file" "$orig"
    if ! python3 -c '
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
n = text.count(old)
if n != 1:
    sys.exit("the plant target occurs %d times, expected exactly 1" % n)
open(path, "w").write(text.replace(old, new, 1))
' "$file" "$old" "$new"; then
        echo "PLANT $name: ABORT - the plant did not apply"
        cp "$orig" "$file"
        fail=1
        return
    fi
    echo "== PLANT $name: $file; running the tm9 tests (expected: FAIL) =="
    if cargo nextest run --retries 0 -p flowtilla-engine -E 'test(/basalt_tm9/)'; then
        echo "PLANT $name: UNEXPECTED - the tests passed with the plant"
        fail=1
    else
        echo "PLANT $name: the tests failed, as expected"
    fi
    cp "$orig" "$file"
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" = "$after" ]; then
        echo "PLANT $name: restored, md5 $after"
    else
        echo "PLANT $name: MD5 MISMATCH ($before -> $after)"
        fail=1
    fi
}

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
plant tm9_p11_move_skips_request_started "$STEPS" \
    'self.tm9.metrics.request_started();' \
    ''

# P12: the VRAM answer does NOT merge into the INFO map - the engine-level VRAM test
# fails (expert_slots never joins).
plant tm9_p12_vram_no_merge "$SLEEP" \
    'self.tm9.info.send_modify(|info| info.note_vram(figures));' \
    ''

# P13: the respawn WIPES the words (pre-fix behaviour) - the restart merge test
# fails: between the restart and the new INFO nothing answers, and the merge loses
# the old keys.
plant tm9_p13_restart_wipes "$AGG" \
    '    pub fn reset(&mut self, version: serde_json::Value) {
        self.spawn_engine = None;
        self.set_version(version);
    }' \
    '    pub fn reset(&mut self, version: serde_json::Value) {
        self.words = WordMap::new();
        self.saw_info = false;
        self.spawn_engine = None;
        self.set_version(version);
    }'

# P14: the words feeder does not check the process (Python's `if self.proc is proc`,
# process.py 525) - the stale-generation test fails: the old process's line lands on
# the new one's map.
plant tm9_p14_stale_no_proc_check "$AGG" \
    '        if tm9.generation.load(Ordering::SeqCst) != generation {
            continue;
        }' \
    ''

# P15: the multi-pass ending reads the LAST pass's raw `reused` instead of the
# first pass's `reused0` (the item-7 bug) - the multi-pass test fails.
plant tm9_p15_multipass_last_reused "$LIVE" \
    'let last = self.passes.effective_last(self.last_done.as_ref());' \
    'let last = self.last_done.clone();'

echo "== final: the restored tree, no plant (expected: PASS) =="
if cargo nextest run --retries 0 -p flowtilla-engine -E 'test(/basalt_tm9/)'; then
    echo "final: green"
else
    echo "final: the restored tree does NOT pass"
    fail=1
fi

echo "---- md5s at the end ----"
md5sum "$BACKEND" "$SERVED" "$AGG" "$LIFE" "$LIVE" "$STEPS" "$SLEEP"
if [ "$fail" = 0 ]; then
    echo "PLANTS OK"
else
    echo "PLANTS FAILED"
    exit 1
fi