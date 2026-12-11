#!/usr/bin/env bash
# Plants for TM2 (lane F, telemetry): the telemetry thread, the hub and the
# registry. One script: copy the planted files to target/plants/*.orig first,
# plant, run the tests, restore with cp, and check the md5 at the end. No git.
#
# The repo is public: this file calls plain `cargo nextest run` and keeps its
# scratch under target/plants/; run the whole script through the review guard.
set -euo pipefail
cd "$(dirname "$0")/../../../../.."

MOD=crates/flowtilla-server/src/telemetry/mod.rs
REG=crates/flowtilla-server/src/telemetry/registry.rs
DIR=target/plants
mkdir -p "$DIR"
cp "$MOD" "$DIR/tm2_mod.orig"
cp "$REG" "$DIR/tm2_registry.orig"
MOD_MD5=$(md5sum "$MOD" | cut -d' ' -f1)
REG_MD5=$(md5sum "$REG" | cut -d' ' -f1)

restore() { cp "$DIR/tm2_mod.orig" "$MOD"; cp "$DIR/tm2_registry.orig" "$REG"; }
trap restore EXIT

run_tests() { # $1: log file; returns the nextest exit code (75 = review window: wait and retry)
    local log=$1 rc
    while true; do
        cargo nextest run --retries 0 -p flowtilla-server -E 'test(/telemetry_tm2/)' >"$log" 2>&1
        rc=$?
        [ "$rc" -ne 75 ] && return "$rc"
        echo "a review window is open; waiting 60 s"
        sleep 60
    done
}

show_fails() { grep -E 'FAIL|Summary|panicked|no tests to run' "$1" || true; }

echo "== P1: send() handles the message on the caller's thread =="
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
if run_tests "$DIR/plant_p1.log"; then
    echo "P1 UNEXPECTED: the tests passed with the plant"
else
    echo "P1: the tests failed as expected. which:"
    show_fails "$DIR/plant_p1.log"
fi
restore

echo "== P2: send() uses blocking_send =="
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
if run_tests "$DIR/plant_p2.log"; then
    echo "P2 UNEXPECTED: the tests passed with the plant"
else
    echo "P2: the tests failed as expected. which:"
    show_fails "$DIR/plant_p2.log"
fi
restore

echo "== P3: drop the non-finite check =="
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
if run_tests "$DIR/plant_p3.log"; then
    echo "P3 UNEXPECTED: the tests passed with the plant"
else
    echo "P3: the tests failed as expected. which:"
    show_fails "$DIR/plant_p3.log"
fi
restore

echo "== P4: drop the unknown finish default =="
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        let reason = if finish.is_empty() { "unknown" } else { finish };"""
new = """        let reason = finish;"""
assert text.count(old) == 1, "the unknown default is not there as expected"
open(path, "w").write(text.replace(old, new, 1))
EOF
if run_tests "$DIR/plant_p4.log"; then
    echo "P4 UNEXPECTED: the tests passed with the plant"
else
    echo "P4: the tests failed as expected. which:"
    show_fails "$DIR/plant_p4.log"
fi
restore

echo "== P5: forget to bump dropped =="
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
if run_tests "$DIR/plant_p5.log"; then
    echo "P5 UNEXPECTED: the tests passed with the plant"
else
    echo "P5: the tests failed as expected. which:"
    show_fails "$DIR/plant_p5.log"
fi
restore

echo "== P6: record_counter adds with += instead of saturating_add =="
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        *entry = entry.saturating_add(by);"""
new = """        *entry += by;"""
assert text.count(old) == 1, "the P6 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
if run_tests "$DIR/plant_p6.log"; then
    echo "P6 UNEXPECTED: the tests passed with the plant"
else
    echo "P6: the tests failed as expected. which:"
    show_fails "$DIR/plant_p6.log"
fi
restore


echo "== P7: the hub exits without draining the inbox (three runs) =="
# Round 3 item 6: the drain test holds the hub with a Gate, so the queue is
# non-empty at the stop every time and removing the drain must fail every time.
# Three runs record that; a single run could hide a race.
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
for attempt in 1 2 3; do
    if run_tests "$DIR/plant_p7_run$attempt.log"; then
        echo "P7 run $attempt UNEXPECTED: the tests passed with the plant"
    else
        echo "P7 run $attempt: the tests failed as expected. which:"
        show_fails "$DIR/plant_p7_run$attempt.log"
    fi
done
restore


echo "== P8: shutdown ignores whether the hub thread panicked =="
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
if run_tests "$DIR/plant_p8.log"; then
    echo "P8 UNEXPECTED: the tests passed with the plant"
else
    echo "P8: the tests failed as expected. which:"
    show_fails "$DIR/plant_p8.log"
fi
restore


echo "== P9: record_gauge stops sorting the label pairs =="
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
if run_tests "$DIR/plant_p9.log"; then
    echo "P9 UNEXPECTED: the tests passed with the plant"
else
    echo "P9: the tests failed as expected. which:"
    show_fails "$DIR/plant_p9.log"
fi
restore


echo "== P10: record_counter overwrites instead of accumulating =="
python3 - "$REG" <<'EOF'
import sys

path = sys.argv[1]
text = open(path).read()
old = """        *entry = entry.saturating_add(by);"""
new = """        *entry = by;"""
assert text.count(old) == 1, "the P10 anchor is not there exactly once"
open(path, "w").write(text.replace(old, new, 1))
EOF
if run_tests "$DIR/plant_p10.log"; then
    echo "P10 UNEXPECTED: the tests passed with the plant"
else
    echo "P10: the tests failed as expected. which:"
    show_fails "$DIR/plant_p10.log"
fi
restore


echo "== P11: record_gauge keeps the first value instead of the last =="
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
if run_tests "$DIR/plant_p11.log"; then
    echo "P11 UNEXPECTED: the tests passed with the plant"
else
    echo "P11: the tests failed as expected. which:"
    show_fails "$DIR/plant_p11.log"
fi
restore


echo "== P12: the registry snapshot sorts the models by name =="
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
if run_tests "$DIR/plant_p12.log"; then
    echo "P12 UNEXPECTED: the tests passed with the plant"
else
    echo "P12: the tests failed as expected. which:"
    show_fails "$DIR/plant_p12.log"
fi
restore

echo "== P13 (P-sat): the draft counters add with += instead of saturating_add =="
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
if run_tests "$DIR/plant_p13.log"; then
    echo "P13 UNEXPECTED: the tests passed with the plant"
else
    echo "P13: the tests failed as expected. which:"
    show_fails "$DIR/plant_p13.log"
fi
restore


echo "== P14 (P-panic): the PanicForTest arm does nothing =="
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
if run_tests "$DIR/plant_p14.log"; then
    echo "P14 UNEXPECTED: the tests passed with the plant"
else
    echo "P14: the tests failed as expected. which:"
    show_fails "$DIR/plant_p14.log"
fi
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
