#!/usr/bin/env bash
# Plants for TM2 (lane F, telemetry): the telemetry thread, the hub and the
# registry. One script: copy the planted files to target/plants/*.orig first,
# plant, run the tests, restore with cp, and check the md5 at the end. No git.
#
# Judging (integrator rule 2026-12-11). Every plant run is judged ONLY by
# `judge`, from the run's log and exit code:
#  - the log shows a compile error -> SCRIPT ERROR, restore, exit 2;
#  - no `Summary ... N tests run` with N > 0, or "no tests to run" ->
#    SCRIPT ERROR, restore, exit 2;
#  - exit 0 -> the plant is NOT CAUGHT (counted, not fatal at that point);
#  - otherwise it is caught only if the log has a `FAIL [` line naming a
#    failing test: print "<plant> caught by:" with those lines; a nonzero
#    exit with no FAIL line is a SCRIPT ERROR (exit 2).
# An anchor that changes nothing (the file's md5 is unchanged after the
# python sub block) is a SCRIPT ERROR too, never a catch. A baseline run
# (no plant) goes first and must exit 0 with N > 0 tests run. At the end the
# files are restored, their md5s checked against the starting values, and the
# script exits 1 if any plant was NOT CAUGHT, 0 if all were caught.
#
# `set -e` is deliberately off: a plant makes the test run exit nonzero by
# design and that exit code is handed to `judge`, which is the only thing
# that decides what an error is. `-u` and `pipefail` stay on.
#
# The repo is public: this file calls plain `cargo nextest run` and keeps its
# scratch under target/plants/; run the whole script through the review guard.
set -uo pipefail
cd "$(dirname "$0")/../../../../.."

MOD=crates/flowtilla-server/src/telemetry/mod.rs
REG=crates/flowtilla-server/src/telemetry/registry.rs
DIR=target/plants
mkdir -p "$DIR"
cp "$MOD" "$DIR/tm2_mod.orig" || { echo "SCRIPT ERROR: cannot seed $DIR/tm2_mod.orig"; exit 2; }
cp "$REG" "$DIR/tm2_registry.orig" || { echo "SCRIPT ERROR: cannot seed $DIR/tm2_registry.orig"; exit 2; }
MOD_MD5=$(md5sum "$MOD" | cut -d' ' -f1)
REG_MD5=$(md5sum "$REG" | cut -d' ' -f1)

restore() { cp "$DIR/tm2_mod.orig" "$MOD"; cp "$DIR/tm2_registry.orig" "$REG"; }
trap restore EXIT

run_tests() { # $1: log file; returns the nextest exit code (75 = review window: wait and retry)
    local log=$1 rc
    while true; do
        cargo nextest run --retries 0 -p flowtilla-server --test telemetry_tm2 >"$log" 2>&1
        rc=$?
        [ "$rc" -ne 75 ] && return "$rc"
        echo "a review window is open; waiting 60 s"
        sleep 60
    done
}

show_fails() { grep -E 'FAIL|Summary|panicked|no tests to run' "$1" || true; }

judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then echo "SCRIPT ERROR: $1 did not compile"; restore; exit 2; fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$2" || grep -q 'no tests to run' "$2"; then echo "SCRIPT ERROR: $1 ran no tests"; restore; exit 2; fi
    if [ "$3" -eq 0 ]; then echo "$1 NOT CAUGHT"; NOT_CAUGHT="$NOT_CAUGHT $1"; return; fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then echo "SCRIPT ERROR: $1 failed with no named test"; restore; exit 2; fi
    echo "$1 caught by:"; grep -E '^\s+FAIL \[' "$2" | sort -u
}

check_anchor() { # $1 plant name, $2 target file, $3 md5 of the file before planting
    if [ "$(md5sum "$2" | cut -d' ' -f1)" = "$3" ]; then
        echo "SCRIPT ERROR: $1 anchor changed nothing"
        restore
        exit 2
    fi
}

NOT_CAUGHT=""

echo "== baseline: the suite is green with no plant =="
run_tests "$DIR/baseline.log"
BASELINE_RC=$?
if [ "$BASELINE_RC" -ne 0 ] || ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$DIR/baseline.log"; then
    echo "SCRIPT ERROR: baseline ran no tests or failed (rc $BASELINE_RC)"
    show_fails "$DIR/baseline.log"
    restore
    exit 2
fi
echo "baseline green:"
show_fails "$DIR/baseline.log"

echo "== P1: send() handles the message on the caller's thread =="
P1_MD5_BEFORE=$(md5sum "$MOD" | cut -d' ' -f1)
python3 - "$MOD" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()


def sub(old, new):
    global text
    assert text.count(old) == 1, f"anchor not found exactly once: {old[:70]!r}"
    text = text.replace(old, new, 1)


sub(
    """pub struct TelemetryHandle {
    tx: mpsc::Sender<TelemetryMsg>,
    dropped: Arc<AtomicU64>,
    snapshots: watch::Receiver<Arc<TelemetrySnapshot>>,
}""",
    """pub struct TelemetryHandle {
    tx: mpsc::Sender<TelemetryMsg>,
    dropped: Arc<AtomicU64>,
    snapshots: watch::Receiver<Arc<TelemetrySnapshot>>,
    planted: Arc<std::sync::Mutex<HubState>>,
}""",
)

sub(
    """        let handle = TelemetryHandle {
            tx,
            dropped: Arc::clone(&dropped),
            snapshots: latest,
        };
        let state = HubState {
            registry: Registry::new(),
            dropped,
            snapshots,
        };""",
    """        let dropped_for_handle = Arc::clone(&dropped);
        let state = Arc::new(std::sync::Mutex::new(HubState {
            registry: Registry::new(),
            dropped,
            snapshots,
        }));
        let handle = TelemetryHandle {
            tx,
            dropped: dropped_for_handle,
            snapshots: latest,
            planted: Arc::clone(&state),
        };""",
)

sub(
    """async fn hub(mut inbox: mpsc::Receiver<TelemetryMsg>, mut state: HubState, mut stop: watch::Receiver<bool>) {
    let mut join_side_gone = false;
    loop {
        if *stop.borrow() {
            break;
        }
        // `select`'s output carries the pending future, so the pinned halves
        // are bound here and outlive `outcome`.
        let recv = pin!(inbox.recv());
        let changed = pin!(stop.changed());
        let outcome = futures_util::future::select(recv, changed).await;
        match outcome {
            Either::Left((Some(msg), _)) => handle(&mut state, msg),
            Either::Left((None, _)) => break,
            Either::Right((Ok(()), _)) => {}
            Either::Right((Err(_), _)) => {
                join_side_gone = true;
                break;
            }
        }
    }
    if join_side_gone {
        // The join side was dropped without a signal: no stop can arrive
        // anymore, so serve the inbox until it closes.
        while let Some(msg) = inbox.recv().await {
            handle(&mut state, msg);
        }
    }
    inbox.close();
    while let Ok(msg) = inbox.try_recv() {
        handle(&mut state, msg);
    }
}
""",
    """async fn hub(mut inbox: mpsc::Receiver<TelemetryMsg>, state: Arc<std::sync::Mutex<HubState>>, mut stop: watch::Receiver<bool>) {
    let mut join_side_gone = false;
    loop {
        if *stop.borrow() {
            break;
        }
        // `select`'s output carries the pending future, so the pinned halves
        // are bound here and outlive `outcome`.
        let recv = pin!(inbox.recv());
        let changed = pin!(stop.changed());
        let outcome = futures_util::future::select(recv, changed).await;
        match outcome {
            Either::Left((Some(msg), _)) => {
                    let mut guard = state.lock().unwrap();
                    handle(&mut guard, msg);
                },
            Either::Left((None, _)) => break,
            Either::Right((Ok(()), _)) => {}
            Either::Right((Err(_), _)) => {
                join_side_gone = true;
                break;
            }
        }
    }
    if join_side_gone {
        // The join side was dropped without a signal: no stop can arrive
        // anymore, so serve the inbox until it closes.
        while let Some(msg) = inbox.recv().await {
            {
                    let mut guard = state.lock().unwrap();
                    handle(&mut guard, msg);
                };
        }
    }
    inbox.close();
    while let Ok(msg) = inbox.try_recv() {
        {
                    let mut guard = state.lock().unwrap();
                    handle(&mut guard, msg);
                };
    }
}
""",
)

sub(
    """    pub fn send(&self, msg: TelemetryMsg) {
        if self.tx.try_send(msg).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }""",
    """    pub fn send(&self, msg: TelemetryMsg) {
        let mut guard = self.planted.lock().unwrap();
        handle(&mut guard, msg);
    }""",
)

open(path, "w").write(text)
EOF
check_anchor P1 "$MOD" "$P1_MD5_BEFORE"
run_tests "$DIR/plant_p1.log"; judge P1 "$DIR/plant_p1.log" $?
restore

echo "== P2: send() uses blocking_send =="
P2_MD5_BEFORE=$(md5sum "$MOD" | cut -d' ' -f1)
python3 - "$MOD" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """    pub fn send(&self, msg: TelemetryMsg) {
        if self.tx.try_send(msg).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }"""
new = """    pub fn send(&self, msg: TelemetryMsg) {
        if self.tx.blocking_send(msg).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }"""
assert text.count(old) == 1, "the send body is not the try_send shape"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P2 "$MOD" "$P2_MD5_BEFORE"
run_tests "$DIR/plant_p2.log"; judge P2 "$DIR/plant_p2.log" $?
restore

echo "== P3: drop the non-finite check =="
P3_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        if !value.is_finite() || value < 0.0 {
            return;
        }
"""
assert text.count(old) == 1, "the non-finite check is not there as expected"
open(path, "w").write(text.replace(old, "", 1))
EOF
check_anchor P3 "$REG" "$P3_MD5_BEFORE"
run_tests "$DIR/plant_p3.log"; judge P3 "$DIR/plant_p3.log" $?
restore

echo "== P4: drop the unknown finish default =="
P4_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        let reason = if finish.is_empty() { "unknown" } else { finish };"""
new = """        let reason = finish;"""
assert text.count(old) == 1, "the unknown default is not there as expected"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P4 "$REG" "$P4_MD5_BEFORE"
run_tests "$DIR/plant_p4.log"; judge P4 "$DIR/plant_p4.log" $?
restore

echo "== P5: forget to bump dropped =="
P5_MD5_BEFORE=$(md5sum "$MOD" | cut -d' ' -f1)
python3 - "$MOD" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        if self.tx.try_send(msg).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }"""
new = """        if self.tx.try_send(msg).is_err() {}"""
assert text.count(old) == 1, "the drop counter bump is not there as expected"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P5 "$MOD" "$P5_MD5_BEFORE"
run_tests "$DIR/plant_p5.log"; judge P5 "$DIR/plant_p5.log" $?
restore

echo "== P6: record_counter adds with += instead of saturating_add =="
P6_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        *entry = entry.saturating_add(by);"""
new = """        *entry += by;"""
assert text.count(old) == 1, "the P6 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P6 "$REG" "$P6_MD5_BEFORE"
run_tests "$DIR/plant_p6.log"; judge P6 "$DIR/plant_p6.log" $?
restore


echo "== P7: the hub exits without draining the inbox (three runs) =="
# Round 3 item 6: the drain test holds the hub with a Gate, so the queue is
# non-empty at the stop every time and removing the drain must fail every time.
# Three runs record that; a single run could hide a race.
P7_MD5_BEFORE=$(md5sum "$MOD" | cut -d' ' -f1)
python3 - "$MOD" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """    inbox.close();
    while let Ok(msg) = inbox.try_recv() {
        handle(&mut state, msg);
    }"""
new = """    inbox.close();"""
assert text.count(old) == 1, "the P7 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P7 "$MOD" "$P7_MD5_BEFORE"
for attempt in 1 2 3; do
    run_tests "$DIR/plant_p7_run$attempt.log"; judge "P7-run$attempt" "$DIR/plant_p7_run$attempt.log" $?
done
restore


echo "== P8: shutdown ignores whether the hub thread panicked =="
P8_MD5_BEFORE=$(md5sum "$MOD" | cut -d' ' -f1)
python3 - "$MOD" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let joined = join.join().is_ok();
            let _ = done_tx.send(joined);
        });
        done_rx.recv_timeout(SHUTDOWN_JOIN_BOUND).unwrap_or(false)"""
new = """        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = join.join();
            let _ = done_tx.send(());
        });
        done_rx.recv_timeout(SHUTDOWN_JOIN_BOUND).is_ok()"""
assert text.count(old) == 1, "the P8 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P8 "$MOD" "$P8_MD5_BEFORE"
run_tests "$DIR/plant_p8.log"; judge P8 "$DIR/plant_p8.log" $?
restore


echo "== P9: record_gauge stops sorting the label pairs =="
P9_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        let mut sorted = labels;
        sorted.sort();
        self.gauges.insert((name.to_owned(), sorted), value);"""
new = """        self.gauges.insert((name.to_owned(), labels), value);"""
assert text.count(old) == 1, "the P9 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P9 "$REG" "$P9_MD5_BEFORE"
run_tests "$DIR/plant_p9.log"; judge P9 "$DIR/plant_p9.log" $?
restore


echo "== P10: record_counter overwrites instead of accumulating =="
P10_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        *entry = entry.saturating_add(by);"""
new = """        *entry = by;"""
assert text.count(old) == 1, "the P10 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P10 "$REG" "$P10_MD5_BEFORE"
run_tests "$DIR/plant_p10.log"; judge P10 "$DIR/plant_p10.log" $?
restore


echo "== P11: record_gauge keeps the first value instead of the last =="
P11_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        self.gauges.insert((name.to_owned(), sorted), value);"""
new = """        self.gauges
            .entry((name.to_owned(), sorted))
            .or_insert(value);"""
assert text.count(old) == 1, "the P11 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P11 "$REG" "$P11_MD5_BEFORE"
run_tests "$DIR/plant_p11.log"; judge P11 "$DIR/plant_p11.log" $?
restore


echo "== P12: the registry snapshot sorts the models by name =="
P12_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """            models: self
                .models
                .iter()
                .map(|(model, stats)| ModelSnapshot {
                    model: model.clone(),
                    stats: stats.snapshot(),
                })
                .collect(),"""
new = """            models: {
                let mut sorted: Vec<ModelSnapshot> = self
                    .models
                    .iter()
                    .map(|(model, stats)| ModelSnapshot {
                        model: model.clone(),
                        stats: stats.snapshot(),
                    })
                    .collect();
                sorted.sort_by(|a, b| a.model.cmp(&b.model));
                sorted
            },"""
assert text.count(old) == 1, "the P12 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P12 "$REG" "$P12_MD5_BEFORE"
run_tests "$DIR/plant_p12.log"; judge P12 "$DIR/plant_p12.log" $?
restore

echo "== P13 (P-sat): the draft counters add with += instead of saturating_add =="
P13_MD5_BEFORE=$(md5sum "$REG" | cut -d' ' -f1)
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        if let Some(offered) = drafts_offered.filter(|value| *value > 0) {
            self.drafts_offered = self.drafts_offered.saturating_add(offered);
        }
        if let Some(accepted) = drafts_accepted.filter(|value| *value > 0) {
            self.drafts_accepted = self.drafts_accepted.saturating_add(accepted);
        }"""
new = """        if let Some(offered) = drafts_offered.filter(|value| *value > 0) {
            self.drafts_offered += offered;
        }
        if let Some(accepted) = drafts_accepted.filter(|value| *value > 0) {
            self.drafts_accepted += accepted;
        }"""
assert text.count(old) == 1, "the P13 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P13 "$REG" "$P13_MD5_BEFORE"
run_tests "$DIR/plant_p13.log"; judge P13 "$DIR/plant_p13.log" $?
restore


echo "== P14 (P-panic): the PanicForTest arm does nothing =="
P14_MD5_BEFORE=$(md5sum "$MOD" | cut -d' ' -f1)
python3 - "$MOD" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        TelemetryMsg::PanicForTest => {
            panic!("telemetry: PanicForTest is a test-only message and kills the hub thread");
        }"""
new = """        TelemetryMsg::PanicForTest => {}"""
assert text.count(old) == 1, "the P14 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
check_anchor P14 "$MOD" "$P14_MD5_BEFORE"
run_tests "$DIR/plant_p14.log"; judge P14 "$DIR/plant_p14.log" $?
restore


FINAL_MOD_MD5=$(md5sum "$MOD" | cut -d' ' -f1)
FINAL_REG_MD5=$(md5sum "$REG" | cut -d' ' -f1)
echo "md5 mod orig : $MOD_MD5"
echo "md5 mod final: $FINAL_MOD_MD5"
echo "md5 reg orig : $REG_MD5"
echo "md5 reg final: $FINAL_REG_MD5"
if [ "$MOD_MD5" = "$FINAL_MOD_MD5" ] && [ "$REG_MD5" = "$FINAL_REG_MD5" ]; then
    echo "md5 OK: both files restored"
else
    echo "md5 MISMATCH"
    exit 1
fi
[ -n "$NOT_CAUGHT" ] && { echo "NOT CAUGHT:$NOT_CAUGHT"; exit 1; }
exit 0
