#!/usr/bin/env bash
# TM10b-1 G1a plants (the G1a brief): one plant per new or changed assertion of
# tests/basalt_tm10b_engine_view.rs. P1 answers `Unsupported` again in the
# empty-info case; P2 sorts the conversation keys; P3 writes a float as an int;
# P4 changes the totals' key order; P5 writes restored_ms as an int; P6 removes
# ServedBasalt's forward (the default body answers); P7 removes the respawn's
# figure reset (start.rs, the code the reset assertion relies on); P8 writes the
# unholdable float as a bool instead of `null`; P9 drops the INFO map from the
# view.
#
# JUDGING (the TM9 script's rule): a compile failure or a run without tests is a
# SCRIPT ERROR (exit 2), a passing run is NOT CAUGHT (exit 1 at the end), and a
# failing run counts only if it names a failing test. Snapshots: each source is
# copied to target/plants/basalt_tm10b_engine_view/<name>.orig FRESH at the
# plant's start; a snapshot already present at the script's start is STALE
# (exit 2, never restored from); every restore is followed by a touch (a cp
# keeps the older mtime and cargo may then skip the rebuild); every snapshot is
# deleted at the end of a clean run. The anchor must apply exactly once and must
# change the file's md5, else SCRIPT ERROR.
#
# One script: check the tree passes as it stands (a plant left on by an
# interrupted run fails this check before any baseline is recorded), then per
# plant: copy the file to the snapshot folder, plant, run the view tests with
# plain cargo nextest and judge them, restore with cp, verify the md5 at the
# end. No git. The script holds no guard, no choom, no absolute path: the
# caller runs the whole script through the guard and the memory cap.
set -uo pipefail
cd "$(dirname "$0")/../../../../.."

LIFE=crates/flowtilla-engine/src/basalt/backend/life.rs
CONV_READ=crates/flowtilla-engine/src/basalt/backend/conv_read.rs
SERVED=crates/flowtilla-engine/src/basalt/served.rs
START=crates/flowtilla-engine/src/basalt/backend/start.rs
# This script's OWN snapshot/log folder, never target/plants directly.
PLANTS=target/plants/basalt_tm10b_engine_view
mkdir -p "$PLANTS"
fail=0
NOT_CAUGHT=""
CUR_FILE=""
CUR_ORIG=""

# The whole suite the plants are judged against: this run's test file only.
RUN=(cargo nextest run --retries 0 -p flowtilla-engine --test basalt_tm10b_engine_view)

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
    echo "restore it (target/plants/basalt_tm10b_engine_view/*.orig, or the editor) before rerunning"
    grep -E 'Summary|^\s+FAIL \[' "$PLANTS/baseline.log" | sort -u
    exit 1
fi
if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$PLANTS/baseline.log"; then
    echo "SCRIPT ERROR: baseline ran no tests"
    exit 2
fi
if grep -qE '^\s+FAIL \[' "$PLANTS/baseline.log"; then
    echo "baseline: the tree has failing tests - a plant may be left on"
    grep -E 'Summary|^\s+FAIL \[' "$PLANTS/baseline.log" | sort -u
    exit 1
fi
grep -E 'Summary' "$PLANTS/baseline.log"

# P1: the view answers `Unsupported` again before the first INFO word - the
# Ok rule is gone and Python's `version` seed (process.py 322, 330-333) is
# hidden with it: the renamed test's `view()` panics on the error.
plant tm10b1_p1_empty_info_unsupported "$LIFE" \
    '        let info = self.tm9.info.borrow().map().clone();' \
'        let info = self.tm9.info.borrow().snapshot();
        if info.is_none() {
            return std::future::ready(Err(EngineError::Unsupported("engine_view")));
        }
        let info = info.unwrap_or_default();'

# P2: the conversation keys come out SORTED instead of in first-seen order (Python's
# dict order, P532-535).
plant tm10b1_p2_keys_sorted "$CONV_READ" \
    '    for (key, value) in conversation {' \
'    let mut ordered: Vec<&(String, ConvValue)> = conversation.iter().collect();
    ordered.sort_by(|a, b| a.0.cmp(&b.0));
    for (key, value) in ordered {'

# P3: a conversation float written as an int (1.5 -> 1, no `.` in the JSON).
plant tm10b1_p3_float_as_int "$CONV_READ" \
    'serde_json::Value::from(*float),' \
    'serde_json::Value::from(*float as i64),'

# P4: the totals' key order changed (restored_tokens first). The anchor is the
# post-`cargo fmt` wrapping of the two inserts (fmt re-wrapped the long second one
# after the first plant run; the mutation is the same swap).
plant tm10b1_p4_totals_key_order "$CONV_READ" \
'        map.insert("restores".to_string(), serde_json::Value::from(totals.restores));
        map.insert(
            "restored_tokens".to_string(),
            serde_json::Value::from(totals.restored_tokens),
        );' \
'        map.insert(
            "restored_tokens".to_string(),
            serde_json::Value::from(totals.restored_tokens),
        );
        map.insert("restores".to_string(), serde_json::Value::from(totals.restores));'

# P5: restored_ms written as an int (0.0 -> 0, the float serialisation gone).
plant tm10b1_p5_restored_ms_as_int "$CONV_READ" \
    'serde_json::Value::from(totals.restored_ms)' \
    'serde_json::Value::from(totals.restored_ms as i64)'

# P6: ServedBasalt's forward removed - the default body answers (info only, the
# conversation figures hidden).
plant tm10b1_p6_served_forward_removed "$SERVED" \
    'self.backend.engine_view()' \
'        {
            let info = self.engine_info();
            async move { Ok(EngineView { info: info.await?, ..EngineView::default() }) }
        }'

# P7: the figures not reset at respawn - start.rs's per-spawn reset removed (Python's
# `__init__` re-runs on every start, P324-325, P468). The unused-import warning it
# leaves is a warning only: the run still compiles and tests the mutation.
plant tm10b1_p7_no_respawn_reset "$START" \
    '        self.conv_figures.send_modify(ConvFigures::new_process);' \
    ''

# P8: the unholdable float written as a bool instead of `null`.
plant tm10b1_p8_null_as_bool "$CONV_READ" \
    'ConvValue::Float(_) => serde_json::Value::Null,' \
    'ConvValue::Float(_) => serde_json::Value::Bool(true),'

# P9: the INFO map dropped from the view (an empty map where engine_info's words are).
plant tm10b1_p9_info_dropped "$LIFE" \
'            info,
            conversation,' \
'            info: serde_json::Map::new(),
            conversation,'

# P10-P13 (the G1a-r1 round): one plant per
# assertion of the new golden test
# `engine_view_matches_the_python_goldens_after_every_conv_line` - each must FAIL
# that test (the run names it), then restore + md5 check. P10's and P12's
# mutations are the ones the brief names (P3's and P5's, re-proved against the
# new test's assertions); P11 reverses the key order (P2 sorts it) and P13 writes
# the non-finite float as 0.0 (P8 writes a bool).
plant tm10b1_p10_conv_ms_float_as_int "$CONV_READ" \
    'serde_json::Value::from(*float),' \
    'serde_json::Value::from(*float as i64),'

plant tm10b1_p11_conv_keys_reversed "$CONV_READ" \
    '    for (key, value) in conversation {' \
    '    for (key, value) in conversation.iter().rev() {'

plant tm10b1_p12_totals_restored_ms_as_int "$CONV_READ" \
    'serde_json::Value::from(totals.restored_ms)' \
    'serde_json::Value::from(totals.restored_ms as i64)'

plant tm10b1_p13_nonfinite_as_zero "$CONV_READ" \
    'ConvValue::Float(_) => serde_json::Value::Null,' \
    'ConvValue::Float(_) => serde_json::Value::from(0.0),'

# P14 (the G1a-r2 round): `info` read through `snapshot().unwrap_or_default()`
# AGAIN - the seed the map already keeps (Python's `info` holds the BUILD.json
# `version` seed from `__init__`, basalt @ 0db0a4faa serve/engine/process.py
# 322, 330-333, NOT `{}`) is hidden before the first INFO word: the renamed
# test's golden-backed assertion must FAIL (`{}` vs `{"version":null}`).
plant tm10b1_p14_info_snapshot_again "$LIFE" \
    '        let info = self.tm9.info.borrow().map().clone();' \
    '        let info = self.tm9.info.borrow().snapshot().unwrap_or_default();'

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
md5sum "$LIFE" "$CONV_READ" "$SERVED" "$START"

if [ "$fail" != 0 ] || [ -n "$NOT_CAUGHT" ]; then
    if [ -n "$NOT_CAUGHT" ]; then
        echo "PLANTS FAILED: not caught:$NOT_CAUGHT"
    fi
    echo "PLANTS FAILED"
    exit 1
fi
rm -f "$PLANTS"/*.orig
echo "PLANTS OK"