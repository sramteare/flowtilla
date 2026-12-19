#!/usr/bin/env bash
# TM6 plants: one per new/changed assertion. Each plant breaks the code one
# test guards, runs that test's FILE, and the plant is caught ONLY when its
# INTENDED named test (named on the plant line) is among the FAIL lines; any
# other failure is not enough. The whole run is judged by judge() below:
#
#   - the build failed (could not compile / error[E / error: could not):
#     SCRIPT ERROR, restore, exit 2;
#   - no tests ran (no "Summary ... N tests run" line, or "no tests to
#     run"): SCRIPT ERROR, restore, exit 2;
#   - the run exited 0: "<plant> NOT CAUGHT", counted;
#   - otherwise a named FAIL line is required (a nonzero exit with none is a
#     SCRIPT ERROR) and the intended test must be among them, else NOT
#     CAUGHT;
#   - an anchor that changes nothing (the file's md5 is unchanged after the
#     plant) is a SCRIPT ERROR, restore, exit 2.
#
# Snapshots and logs live in this script's OWN folder, target/plants/tm6/.
# Every run copies the two sources into fresh snapshots there and restores
# only from them; a snapshot already present at start is STALE (older than
# the working file) and the script refuses to start. After every restore the
# file is touched (cp keeps the snapshot's older mtime and cargo may skip
# the rebuild). At the end every file's md5 is checked against its starting
# value; snapshots are deleted only after a clean run (all caught, md5s ok).
#
# Plain `cargo nextest run` - no wrapper, no scheduler, no absolute paths,
# and no local scratch dir. Run it from anywhere in the repo:
#
#   bash crates/flowtilla-server/tests/data/logs_tm6/plants.sh
#
#   P1  CAPACITY 2000 -> 2001          ring  the_ring_holds_the_last_capacity_lines
#   P2  read the level AFTER stripping  ring  ring_matches_python_on_the_mixed_log
#   P3  since() takes the OLDEST limit  ring  since_returns_the_newest_lines_python_returns
#   P4  tail starts at 0, not at the end tail tail_ignores_content_that_predates_it
#   P5  no reread on shrink             tail  tail_rereads_from_zero_when_the_file_shrinks
#   P6  the stream permit is forgotten  routes eight_streams_hold_the_slots_and_a_ninth_is_refused
#   P7  cut at 2000 BYTES               ring  long_lines_are_cut_at_max_line_characters
#   P8  park without polling the body   routes stream_parks_only_on_a_registered_waker
#   P9  an idle poll ends the stream    routes stream_stays_open_and_heartbeats_while_the_ring_is_silent
#   P10 the disconnect path is gone     routes eight_streams_hold_the_slots_and_a_ninth_is_refused
#   P11 the stop signal is ignored      routes stream_ends_when_the_stop_signal_flips
#   P12 a full ring channel is not counted ring a_full_ring_channel_drops_and_counts
#   P13 the tail never yields (+ add_blocking made droppable, else the planted
#       worker-thread panic hides the starvation) tail tail_yields_between_passes_on_a_current_thread_runtime
#   P14 the entry stamp is not rounded  ring  add_rounds_the_entry_timestamp_to_three_decimals
#   P15 the JSON separators are compact routes api_logs_and_sse_frame_bytes_match_python
#   P16 the layer sends DEBUG/TRACE     layer events_become_srv_lines_in_the_sink
#   P17 a FULL command channel ends the stream routes a_stream_stays_open_while_the_ring_channel_is_full
#   P18 snapshot() answers the default on a full channel ring snapshot_answers_the_real_instance_id_while_the_channel_is_full
#   P19 the frame send has no timeout   routes a_client_that_stops_reading_gives_its_slot_back
#   P20 the tail skips a file's head when it first appears tail tail_waits_for_a_missing_file
#   P21 the tail stops after its first pass that read  tail  tail_yields_between_passes_on_a_current_thread_runtime
#   P22 the tail stops partway through the blob  tail  tail_yields_between_passes_on_a_current_thread_runtime
#   P23 the old (t*1000).round()/1000   ring   the_stamp_rounding_matches_python_round
#   P24 no stop/closed check in the Full retry routes a_stream_stuck_on_a_full_channel_gives_its_slot_back_when_the_client_leaves
#   P25 a dropped snapshot reply answers the default routes a_ring_task_dying_with_a_queued_snapshot_ends_the_stream
#   P26 the tail drops on a full channel     ring a_3000_line_append_enters_the_ring_whole
#   P27 the layer has no target filter   layer  the_layer_carries_only_flowtilla_targets
#
# CONTROL (not a plant, never counted toward the caught total, judged by its
# own rule "compiled, N > 0, 0 failed = OK"):
#   P-late-probe  tail_file takes its start position 300 ms late  tail
#     (handshake tests only; the missing-file test is excluded from the
#     control run - see the control's header above the run)
#     Under the old fixed-sleep spawn this made every append-after-spawn test
#     lose its lines (the RED run); with the marker handshake every handshake
#     test PASSES, so the control is EXPECTED to be NOT caught. It is a guard
#     that the handshake really defeats a late start probe, not a bug
#     detector.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1

TL=crates/flowtilla-server/src/telemetry/logs.rs
RL=crates/flowtilla-server/src/routes/logs.rs
RING='binary(/logs_tm6_ring/)'
TAIL='binary(/logs_tm6_tail/)'
ROUTES='binary(/logs_tm6_routes/)'
LAYER='binary(/logs_tm6_layer/)'
ALL='binary(/logs_tm6/)'
PLANTS=target/plants/tm6
mkdir -p "$PLANTS" || exit 1

# A leftover snapshot is older than the working file: restoring from it
# would silently revert newer edits. Refuse to start.
for stale in "$PLANTS"/*.orig; do
    if [ -e "$stale" ]; then
        echo "SCRIPT ERROR: stale snapshot $stale; compare it with the source and delete it"
        exit 2
    fi
done

TL_SNAP="$PLANTS/telemetry_logs.rs.orig"
RL_SNAP="$PLANTS/routes_logs.rs.orig"
cp "$TL" "$TL_SNAP" || exit 2
cp "$RL" "$RL_SNAP" || exit 2
TL_START=$(md5sum "$TL" | cut -d' ' -f1)
RL_START=$(md5sum "$RL" | cut -d' ' -f1)

# Restore one file from ITS OWN run's snapshot, then touch it so cargo sees
# a newer mtime and rebuilds. On a failed cp do NOT call restore_all_and_check:
# that calls restore_one again and would recurse; print the error, run the md5
# check, and exit.
restore_one() { # $1 file, $2 snapshot
    cp "$2" "$1" || {
        echo "SCRIPT ERROR: cannot restore $1 from $2"
        md5_check
        exit 2
    }
    touch "$1"
}
restore_all() {
    restore_one "$TL" "$TL_SNAP"
    restore_one "$RL" "$RL_SNAP"
}

# Print each source's current md5 against its starting value. Kept separate
# from restore_all_and_check so restore_one's failed-cp path can report the
# md5s without recursing back into restore_one.
md5_check() {
    local f start now ok=1
    for f in "$TL" "$RL"; do
        if [ "$f" = "$TL" ]; then start=$TL_START; else start=$RL_START; fi
        now=$(md5sum "$f" | cut -d' ' -f1)
        echo "  $f $now"
        if [ "$start" != "$now" ]; then
            echo "  MISMATCH vs starting md5 $start"
            ok=0
        fi
    done
    if [ "$ok" -eq 1 ]; then
        echo "  md5 check: both files match their starting values"
    else
        echo "  md5 check: FAILED"
    fi
}

# Failure-path helper for the exit-2 paths: restore BOTH sources from this
# run's snapshots and md5-check them, so an early exit leaves the tree clean
# and says so.
restore_all_and_check() {
    restore_all
    md5_check
}

NOT_CAUGHT=0
# $1 plant, $2 log, $3 cargo exit code, $4 the intended test's name,
# $5 (optional) a text the log MUST contain for the plant to count as caught;
# when non-empty it is checked with grep -F before "caught by" is printed.
judge() {
    local plant=$1 log=$2 code=$3 want=$4 msg=${5:-} fails
    if grep -qE 'could not compile|^error\[E|^error: could not' "$log"; then
        echo "SCRIPT ERROR: $plant did not compile"
        restore_all_and_check
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$log" || grep -q 'no tests to run' "$log"; then
        echo "SCRIPT ERROR: $plant ran no tests"
        restore_all_and_check
        exit 2
    fi
    if [ "$code" -eq 0 ]; then
        echo "$plant NOT CAUGHT"
        NOT_CAUGHT=$((NOT_CAUGHT + 1))
        return 1
    fi
    fails=$(grep -E '^[[:space:]]+FAIL \[' "$log" | sort -u)
    if [ -z "$fails" ]; then
        echo "SCRIPT ERROR: $plant failed with no named test"
        restore_all_and_check
        exit 2
    fi
    if ! printf '%s\n' "$fails" | grep -qF "$want"; then
        echo "$plant NOT CAUGHT (the intended test $want did not fail)"
        printf '%s\n' "$fails"
        NOT_CAUGHT=$((NOT_CAUGHT + 1))
        return 1
    fi
    if [ -n "$msg" ] && ! grep -qF -- "$msg" "$log"; then
        echo "SCRIPT ERROR: $plant failed $want, but not with the expected message: $msg"
        restore_all_and_check
        exit 2
    fi
    echo "$plant caught by:"
    printf '%s\n' "$fails"
    if [ -n "$msg" ]; then
        echo "  message: $(grep -m1 -F -- "$msg" "$log")"
    fi
    return 0
}

# $1 label, $2 file, $3 snapshot, $4 filter, $5 intended test,
# $6 perl -0pi -e expression (one or more s///),
# $7 (optional) a message text judge() requires in the plant's log.
plant() {
    local label=$1 file=$2 snap=$3 filter=$4 want=$5 expr=$6 msg=${7:-}
    local before after code
    echo "== $label"
    before=$(md5sum "$file" | cut -d' ' -f1)
    perl -0pi -e "$expr" "$file" || {
        echo "SCRIPT ERROR: $label perl failed"
        restore_all_and_check
        exit 2
    }
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" = "$after" ]; then
        echo "SCRIPT ERROR: $label anchor did not match ($file unchanged)"
        restore_all_and_check
        exit 2
    fi
    cargo nextest run --retries 0 -p flowtilla-server -E "$filter" >"$PLANTS/plant_${label}.log" 2>&1
    code=$?
    restore_one "$file" "$snap"
    judge "$label" "$PLANTS/plant_${label}.log" "$code" "$want" "$msg"
}

# The baseline (no plant) runs first and must show tests ran, 0 failed.
echo "== baseline"
cargo nextest run --retries 0 -p flowtilla-server -E "$ALL" >"$PLANTS/baseline.log" 2>&1
code=$?
n=$(sed -n 's/.*Summary .*[^0-9]\([0-9]\+\) tests\? run.*/\1/p' "$PLANTS/baseline.log" | head -1)
if [ "$code" -ne 0 ] || [ -z "$n" ] || [ "$n" -eq 0 ] || grep -q 'no tests to run' "$PLANTS/baseline.log"; then
    echo "SCRIPT ERROR: baseline did not run cleanly (exit $code, $n tests run)"
    restore_all_and_check
    exit 2
fi
echo "  baseline: $n tests run, 0 failed"

plant P1 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_the_ring_holds_the_last_capacity_lines \
    's/pub const CAPACITY: usize = 2000;/pub const CAPACITY: usize = 2001;/' || bad=1
plant P2 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_ring_matches_python_on_the_mixed_log \
    's/\.read\(&cut\)/.read(cut.strip_prefix(SERVER_PREFIX).unwrap_or(\&cut))/' || bad=1
plant P3 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_since_returns_the_newest_lines_python_returns \
    's/&fresh\[fresh\.len\(\)\.saturating_sub\(limit\)\.\.\]/\&fresh[..limit.min(fresh.len())]/' || bad=1
plant P4 "$TL" "$TL_SNAP" "$TAIL" \
    logs_tm6_tail_ignores_content_that_predates_it \
    's/let mut pos = std::fs::metadata\(&path\)\.map_or\(0, \|m\| m\.len\(\)\);/let mut pos = 0;/' || bad=1
plant P5 "$TL" "$TL_SNAP" "$TAIL" \
    logs_tm6_tail_rereads_from_zero_when_the_file_shrinks \
    's/    if size < \*pos \{\n        \*pos = 0;\n        partial\.clear\(\);\n    \}\n//' || bad=1
plant P6 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_eight_streams_hold_the_slots_and_a_ninth_is_refused \
    's/        permit: _permit,\n    \} = job;/        permit: _permit,\n    } = job;\n    std::mem::forget(_permit);/' || bad=1
plant P7 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_long_lines_are_cut_at_max_line_characters \
    's/let cut: String = raw\.trim_end_matches\(py_isspace\)\.chars\(\)\.take\(MAX_LINE\)\.collect\(\);/let cut: String = {\n                let t = raw.trim_end_matches(py_isspace);\n                match t.char_indices().find(\|(i, _)\| \*i >= MAX_LINE) {\n                    Some((i, _)) => t[..i].to_string(),\n                    None => t.to_string(),\n                }\n            };/' || bad=1
plant P8 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_stream_parks_only_on_a_registered_waker \
    's/        match me\.frames\.poll_recv\(cx\) \{/        let _ = (\&mut me.frames, cx);\n        match Poll::<Option<String>>::Pending \{/' || bad=1
plant P9 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_stream_stays_open_and_heartbeats_while_the_ring_is_silent \
    's/            \/\/ Nothing to send on this pass \(api\/logs\.py 26-39 writes\n            \/\/ nothing when the ring is silent\)\.\n            continue;/            break;/' || bad=1
plant P10 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_eight_streams_hold_the_slots_and_a_ninth_is_refused \
    's/        \/\/ The body is gone \(the client left\): give the slot back\.\n        if frames\.is_closed\(\) \{\n            break;\n        \}\n//' || bad=1
plant P11 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_stream_ends_when_the_stop_signal_flips \
    's/        \/\/ The loop condition of api\/logs\.py 25 \(`while not\n        \/\/ handler\.server\.log_stop\.is_set\(\)`\)\.\n        if \*stop\.borrow\(\) \{\n            break;\n        \}\n//' || bad=1
plant P12 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_a_full_ring_channel_drops_and_counts \
    's/self\.dropped\.fetch_add\(1, Ordering::Relaxed\);/self.dropped.fetch_add(0, Ordering::Relaxed);/' || bad=1
plant P13 "$TL" "$TL_SNAP" "$TAIL" \
    logs_tm6_tail_yields_between_passes_on_a_current_thread_runtime \
    's/let pass_path = path\.clone\(\);.*?partial = next_partial;/let read = tail_step(\&path, \&mut pos, \&mut partial, \&ring, \&src, skip.as_ref());/s; s/tokio::task::yield_now\(\)\.await;//; s/        let _ = self\.cmd\.blocking_send\(cmd\);/        match self.cmd.try_send(cmd) {\n            Err(mpsc::error::TrySendError::Full(_)) => {\n                self.dropped.fetch_add(1, Ordering::Relaxed);\n            }\n            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}\n        }/' || bad=1
plant P14 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_add_rounds_the_entry_timestamp_to_three_decimals \
    's/now: py_round3\(now\),/now,/' || bad=1
plant P15 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_api_logs_and_sse_frame_bytes_match_python \
    's/format!\("\{\}: \{\}", py_string/format!("{}:{}", py_string/' || bad=1
plant P16 "$TL" "$TL_SNAP" "$LAYER" \
    logs_tm6_events_become_srv_lines_in_the_sink \
    's/tracing::Level::DEBUG \| tracing::Level::TRACE => return,/tracing::Level::DEBUG | tracing::Level::TRACE => format!("[server] {message}"),/' || bad=1
plant P17 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_a_stream_stays_open_while_the_ring_channel_is_full \
    's/                SnapshotReply::Full => \{\n                    if frames\.is_closed\(\) \|\| \*stop\.borrow\(\) \{\n                        return;\n                    \}\n                    tokio::time::sleep\(poll\)\.await;\n                \}/                SnapshotReply::Full => return,/' || bad=1
plant P18 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_snapshot_answers_the_real_instance_id_while_the_channel_is_full \
    's/        let \(reply, answer\) = oneshot::channel\(\);\n        let _ = self\n            \.cmd\n            \.send\(RingCmd::Snapshot \{\n                after,\n                limit,\n                instance: instance\.map\(str::to_string\),\n                reply,\n            \}\)\n            \.await;\n        answer\.await\.unwrap_or_default\(\)/        let (reply, answer) = oneshot::channel();\n        let full = self\n            .cmd\n            .try_send(RingCmd::Snapshot {\n                after,\n                limit,\n                instance: instance.map(str::to_string),\n                reply,\n            })\n            .is_err();\n        if full {\n            return Snapshot::default();\n        }\n        answer.await.unwrap_or_default()/' || bad=1
plant P19 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_a_client_that_stops_reading_gives_its_slot_back \
    's/match frames\.send_timeout\(frame, LOG_STREAM_WRITE_TIMEOUT\)\.await \{/match frames.send(frame).await \{/; s/            Err\(mpsc::error::SendTimeoutError::Closed\(_\) \| mpsc::error::SendTimeoutError::Timeout\(_\)\) => break,/            Err(mpsc::error::SendError(_)) => break,/' || bad=1
# P20: the head of a file that first appears is skipped. Anchor: `let size =
# size.len();` in tail_step (the pass that reads), where pos is still 0 for a
# file the start probe found absent: claiming *pos = size there makes the
# first read pass treat the whole file as already consumed, so the missing
# file test never sees its head lines (the rotate test is not hit: its pos
# is > 0 here, and the shrink reset sets it to 0 after this check).
# Intended catcher: tail_waits_for_a_missing_file.
plant P20 "$TL" "$TL_SNAP" "$TAIL" \
    logs_tm6_tail_waits_for_a_missing_file \
    's/    let size = size\.len\(\);\n/    let size = size.len();\n    if *pos == 0 {\n        *pos = size;\n    }\n/' || bad=1
# P21: the tail stops after its first pass that read: `yield_now` in
# tail_file's `if read` branch becomes `break`, so a tail that reads one pass
# and stops must be caught by the yield test's exact-baseline asserts (newest
# id == base + total, newest line starts with "blob-end"). Other handshake
# tests fail under it too; only the named test counts as catching it.
plant P21 "$TL" "$TL_SNAP" "$TAIL" \
    logs_tm6_tail_yields_between_passes_on_a_current_thread_runtime \
    's/            tokio::task::yield_now\(\)\.await;/            break;/' || bad=1
# P22: the tail stops PARTWAY THROUGH the blob. P21 stopped on the first
# reading pass (the marker handshake), so the yield test died at its
# `blob-start` wait and never reached its post-loop asserts. Here `tail_file`
# counts its reading passes and breaks at the 10th: the handshake passes and
# the `blob-start` pass (only a few reads happen before the blob) still run,
# while the 20 MiB blob needs ~20 one-MiB passes - so the tail quits mid-blob
# and the post-loop assert "the ring's newest id is ..." fires (the blob-end
# assert can fire too). Other tail tests may fail as well; only the named test
# counts as catching it, and the script REQUIRES the post-loop assert's own
# message (`the ring's newest id is`) in the log: if P22's intended test failed
# but not with that message, that is a SCRIPT ERROR (exit 2), not a catch.
plant P22 "$TL" "$TL_SNAP" "$TAIL" \
    logs_tm6_tail_yields_between_passes_on_a_current_thread_runtime \
    's/    let mut partial: Vec<u8> = Vec::new\(\);\n/    let mut partial: Vec<u8> = Vec::new();\n    let mut planted_passes = 0u32;\n/; s/            tokio::task::yield_now\(\)\.await;/            planted_passes += 1;\n            if planted_passes >= 10 {\n                break;\n            }\n            tokio::task::yield_now().await;/' \
    "the ring's newest id is" || bad=1
plant P23 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_the_stamp_rounding_matches_python_round \
    's/format!\("\{t:\.3\}"\)\.parse::<f64>\(\)\.unwrap_or\(t\)/(t * 1000.0).round() \/ 1000.0/' || bad=1
plant P24 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_a_stream_stuck_on_a_full_channel_gives_its_slot_back_when_the_client_leaves \
    's/                    if frames\.is_closed\(\) \|\| \*stop\.borrow\(\) \{\n                        return;\n                    \}\n//' || bad=1
plant P25 "$RL" "$RL_SNAP" "$ROUTES" \
    logs_tm6_a_ring_task_dying_with_a_queued_snapshot_ends_the_stream \
    's/                SnapshotReply::Queued\(answer\) => match answer\.await \{\n                    Ok\(data\) => break data,\n                    Err\(_\) => return,\n                \},/                SnapshotReply::Queued(answer) => break answer.await.unwrap_or_default(),/' \
    "the stream sent a frame instead of ending" || bad=1
plant P26 "$TL" "$TL_SNAP" "$RING" \
    logs_tm6_a_3000_line_append_enters_the_ring_whole \
    's/ring\.add_blocking\(src, \&text, unix_now\(\)\);/ring.add(src, \&text, unix_now());/' || bad=1
# P27: the layer's target filter line is removed, so dependency events
# (hyper/tower/h2 targets) reach the ring as `[server] ` lines - Python's
# ring never sees a dependency's log (server.py 610-611). Only the filter
# test emits non-flowtilla targets, so it is the intended catcher.
plant P27 "$TL" "$TL_SNAP" "$LAYER" \
    logs_tm6_the_layer_carries_only_flowtilla_targets \
    's/        if !event\.metadata\(\)\.target\(\)\.starts_with\("flowtilla"\) \{\n            return;\n        \}\n//' || bad=1

# P-late-probe is a CONTROL, not a bug plant: it inserts a 300 ms sleep as the
# FIRST line of tail_file's body so the tail takes its start position 300 ms
# late. It covers the HANDSHAKE tests - the ones that spawn the tail and wait
# on the marker via spawn_tail_ready:
# tail_ignores_content_that_predates_it, tail_appends_only_complete_lines,
# tail_rereads_from_zero_when_the_file_shrinks,
# tail_strips_cr_replaces_bad_bytes_and_skips_by_predicate,
# tail_yields_between_passes_on_a_current_thread_runtime - each must still
# PASS under the delay, because spawn_tail_ready keeps appending the marker
# until the tail (post-probe) echoes it. The missing-file test is EXCLUDED:
# under this control its manual poll reaches only the 300 ms sleep, not the
# probe, so the control cannot prove "the probe saw no file" for it; that test
# proves its own property by its manual poll in the honest build instead (and
# catches P20 that way). Judged ONLY by "compiled, N > 0 tests run, 0 failed =
# OK"; its outcome NEVER counts toward the caught total and never sets `bad`.
# If a covered test fails under it the handshake is not defeating a late start
# probe -> the fix is wrong, so that is a SCRIPT ERROR (exit 2), never
# "caught".
echo "== P-late-probe (control, expected NOT CAUGHT)"
clog="$PLANTS/plant_P-late-probe.log"
cbefore=$(md5sum "$TL" | cut -d' ' -f1)
perl -0pi -e 's/    let mut pos = std::fs::metadata\(&path\)\.map_or\(0, \|m\| m\.len\(\)\);/    tokio::time::sleep(std::time::Duration::from_millis(300)).await;\n    let mut pos = std::fs::metadata(&path).map_or(0, |m| m.len());/' "$TL"
cafter=$(md5sum "$TL" | cut -d' ' -f1)
if [ "$cbefore" = "$cafter" ]; then
    echo "SCRIPT ERROR: P-late-probe anchor did not match ($TL unchanged)"
    restore_all_and_check
    exit 2
fi
cargo nextest run --retries 0 -p flowtilla-server -E "$TAIL and not test(=logs_tm6_tail_waits_for_a_missing_file)" >"$clog" 2>&1
ccode=$?
restore_one "$TL" "$TL_SNAP"
if grep -qE 'could not compile|^error\[E|^error: could not' "$clog"; then
    echo "SCRIPT ERROR: P-late-probe (control) did not compile"
    restore_all_and_check
    exit 2
fi
if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$clog" || grep -q 'no tests to run' "$clog"; then
    echo "SCRIPT ERROR: P-late-probe (control) ran no tests"
    restore_all_and_check
    exit 2
fi
cn=$(sed -n 's/.*Summary .*[^0-9]\([0-9]\+\) tests\? run.*/\1/p' "$clog" | head -1)
if [ "$ccode" -ne 0 ]; then
    echo "SCRIPT ERROR: P-late-probe (control) FAILED - the handshake did not defeat the 300 ms delay"
    grep -E '^[[:space:]]+FAIL \[' "$clog" | sort -u
    restore_all_and_check
    exit 2
fi
echo "P-late-probe NOT CAUGHT (control, as expected): $cn tail tests run, 0 failed under the 300 ms delay"

echo "== md5 check"
ok=1
for f in "$TL" "$RL"; do
    case "$f" in
        "$TL") start=$TL_START ;;
        *) start=$RL_START ;;
    esac
    now=$(md5sum "$f" | cut -d' ' -f1)
    echo "  $f $now"
    if [ "$start" != "$now" ]; then
        echo "  MISMATCH vs starting md5 $start"
        ok=0
    fi
done

if [ "$ok" -eq 1 ] && [ "${bad:-0}" -eq 0 ]; then
    rm -f "$TL_SNAP" "$RL_SNAP"
    echo "PLANTS: all caught, files restored, snapshots deleted"
    exit 0
fi
echo "PLANTS: see above (not caught: $NOT_CAUGHT, md5 ok: $ok)"
exit 1