#!/usr/bin/bash
# TM10b-2a P1a plants: mutate one behaviour at a time, prove the tests catch
# it, restore, verify the md5.
#
# Two files are planted: the registry body in src/telemetry/live_input.rs
# (P1, P5-P10) and the books in src/telemetry/totals.rs (P2-P4). Every plant
# runs both test binaries - the registry's own and the TM4 route one - because
# P2-P4 are caught by the accounting case of the registry's binary AND by the
# route golden's file comparison, and the other six only by the registry's.
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/tm10b2a-p1a/, this run's own folder inside the
# build's own directory (every plant script keeps its own).
#
# Judging (integrator rule, 2026-12-11, judge() below): a build error, a run
# with no tests, a nonzero exit with no named FAIL line, or an anchor that
# matches nothing is a SCRIPT ERROR (exit 2), never a plant that bit. Tests are
# selected by BINARY, never by test(): on this nextest test() matches only
# function names and can select nothing.
set -u
cd "$(git rev-parse --show-toplevel)"
LIVE=crates/flowtilla-server/src/telemetry/live_input.rs
TOTALS=crates/flowtilla-server/src/telemetry/totals.rs
OUT=target/plants/tm10b2a-p1a
SELECT=(-E 'binary(/totals_registry_tm10b2a|totals_tm4_route/)')
RUN=(cargo nextest run --retries 0 -p flowtilla-server --test totals_registry_tm10b2a --test totals_tm4_route)
mkdir -p "$OUT"
BASELINE_LIVE=$(md5sum "$LIVE" | sort)
BASELINE_TOTALS=$(md5sum "$TOTALS" | sort)

# Snapshots (integrator rule, 2026-12-11): this run copies the source it plants
# FRESH from the working file and restores only from copies it made itself. A
# snapshot left over from an earlier run is older than the working file -
# restoring from it would silently revert newer edits - so the run refuses to
# start on one; compare it with the source and delete it first.
BK="$OUT/backup"
for stale in "$OUT"/*.orig "$BK"; do
    if [ -e "$stale" ]; then
        echo "SCRIPT ERROR: stale snapshot $stale; compare it with the source and delete it"
        exit 2
    fi
done
mkdir -p "$BK"
cp "$LIVE" "$BK/live-input.rs"
cp "$TOTALS" "$BK/totals.rs"
restore_all() {
    cp "$BK/live-input.rs" "$LIVE"
    cp "$BK/totals.rs" "$TOTALS"
}
trap 'restore_all; exit 130' INT
trap 'restore_all; exit 143' TERM
trap restore_all EXIT

broken=0
not_caught=0

# The one judge (integrator rule, 2026-12-11). Sets CAUGHT=1 when a named
# test failed, CAUGHT=0 when the run passed; SCRIPT ERROR exits 2.
judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then
        echo "SCRIPT ERROR: $1 did not compile"
        restore_all
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$2" || grep -q 'no tests to run' "$2"; then
        echo "SCRIPT ERROR: $1 ran no tests"
        restore_all
        exit 2
    fi
    if [ "$3" -eq 0 ]; then
        echo "$1 NOT CAUGHT"
        not_caught=$((not_caught + 1))
        CAUGHT=0
        return
    fi
    if ! grep -qE '^[[:space:]]+FAIL \[' "$2"; then
        echo "SCRIPT ERROR: $1 failed with no named test"
        restore_all
        exit 2
    fi
    echo "$1 caught by:"
    grep -E '^[[:space:]]+FAIL \[' "$2" | sort -u
    CAUGHT=1
}

plant() { # name file sed-expression
    local name=$1 file=$2 expr=$3
    local before after rc
    before=$(md5sum "$file" | cut -d' ' -f1)
    cp "$file" "$OUT/$name.orig"
    sed -i "$expr" "$file"
    if cmp -s "$file" "$OUT/$name.orig"; then
        echo "SCRIPT ERROR: $name the anchor matched nothing - the sed changed nothing"
        cp "$OUT/$name.orig" "$file"
        restore_all
        exit 2
    fi
    "${RUN[@]}" "${SELECT[@]}" > "$OUT/$name.txt" 2>&1
    rc=$?
    CAUGHT=1
    judge "$name" "$OUT/$name.txt" "$rc"
    cp "$OUT/$name.orig" "$file"
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" != "$after" ]; then
        echo "$name: BROKEN md5 $before -> $after"
        broken=$((broken + 1))
    elif [ "$CAUGHT" -eq 1 ]; then
        echo "$name: OK caught, md5 restored $after"
    else
        echo "$name: NOT CAUGHT, md5 restored $after"
    fi
}

# Baseline (integrator rule): the un-planted tree must run the tests and be
# green before any plant is judged.
"${RUN[@]}" "${SELECT[@]}" > "$OUT/baseline.txt" 2>&1
base_rc=$?
if grep -qE 'could not compile|^error\[E|^error: could not' "$OUT/baseline.txt"; then
    echo "SCRIPT ERROR: baseline did not compile"
    exit 2
fi
if ! grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' "$OUT/baseline.txt" || grep -q 'no tests to run' "$OUT/baseline.txt"; then
    echo "SCRIPT ERROR: baseline ran no tests"
    exit 2
fi
if [ "$base_rc" -ne 0 ] || grep -qE '^[[:space:]]+FAIL \[' "$OUT/baseline.txt"; then
    echo "SCRIPT ERROR: baseline is not green"
    exit 2
fi
grep -E 'Summary' "$OUT/baseline.txt"
echo "baseline: OK"

# P1 a task per accounted call instead of the forwarder: the send goes to a
# spawned task that drops it, so the books never hear of a request. The order
# case is red - after `accounted(5)`, a reset and `accounted(1)` the books hold
# nothing, `requests` 0 and not 1 - and so is every case that reads a counter
# or a best.
plant p_spawn_per_call "$LIVE" \
    's/^        if entry\.forwarder\.send(message)\.is_err() {$/        let _per_call = tokio::spawn(async move { let _ = message; });\n        if false {/'

# P2 `account` adds 1 to `requests` instead of SETTING it (lane F's plant): the
# golden's counters test is red (`requests` 5 where the Python's 4) and so is
# the set-not-counted case (9 where the core said 8).
plant p_requests_plus_one "$TOTALS" \
    's/^        self\.requests = Value::from(number);$/        self.requests = add_number(Some(\&self.requests), \&Value::from(1));/'

# P3 `account` skips the save: the file on disk keeps the start-up's content, so
# the saves case and the golden's `file_after` are both red.
plant p_account_no_save "$TOTALS" \
    '/^    pub fn account(&mut self, number: u64, adds: &RequestAdds) {$/,/^    }$/ s/^        self\.save();$/        if false {\n            self.save();\n        }/'

# P4 the helper turns the int prompt count into a float: the golden's kinds are
# gone (`prompt` 1334.0 where the Python's 1334) and the file's bytes differ.
plant p_counters_kind "$LIVE" \
    's/^        prompt: Value::from(summary\.prompt_tokens),$/        prompt: Value::from(f64::from(summary.prompt_tokens)),/'

# P5 the reset touches the best: handler.py 737-743 zeroes the totals,
# `requests_done` and `started_at` only, so the engine's best stands - clearing
# it here makes the reset case red.
plant p_reset_touches_best "$LIVE" \
    's/^            Forward::Reset { ticket, stamped } => {$/            Forward::Reset { ticket, stamped } => {\n                book.records = Map::new();/'

# P6 the outer-cap timer line of Ticket::Hold is removed: the outer cap never
# fires, so a reset whose effect never arrives is never answered and the 503
# case runs out its own bound and is red.
plant p_no_reset_bound "$LIVE" \
    '/^                arm_timer(&tickets, ticket, epoch, outer_cap());$/d'

# P7 the hook drops an unknown model's reset silently instead of answering the
# waiting route: the ticket case is red (its 5 s bound runs out).
plant p_unknown_reset_silent "$LIVE" \
    's/^        if let Some(tickets) = &self\.inner\.tickets {$/        if let Some(tickets) = self.inner.tickets.as_ref().filter(|_| false) {/'

# P8 `>=` for the decode compare: a later request at exactly the best rate
# replaces it, so corpus case 34 (`34-best-decode-min-inclusive-and-tie`, whose
# best is r_0004 and not the tie at r_0005) is red.
plant p_note_best_ge "$LIVE" \
    's/^                if rate > best_of(&self\.records, "decode") {$/                if rate >= best_of(\&self.records, "decode") {/'

# P9 the best read does not drop the stale records: a read on another
# generation answers the old engine's best, so the generation case and corpus
# case 30 are red.
plant p_no_stale_drop_on_read "$LIVE" \
    's/^                book\.drop_stale(current);$/                let _ = current;/'

# P10 two models may share one totals file: the share refusal of server.py
# 784-787 never fires, so the spawn golden's refusals and the refused-model
# case are red.
plant p_shared_file_allowed "$LIVE" \
    's/^                    if let Some(first) = owner\.get(text) {$/                    if let Some(first) = owner.get(text).filter(|_| false) {/'

if [ "$(md5sum "$LIVE" | sort)" = "$BASELINE_LIVE" ] && [ "$(md5sum "$TOTALS" | sort)" = "$BASELINE_TOTALS" ]; then
    echo "restored: both source files match their pre-plant md5"
else
    echo "RESTORE-FAILED: a source file differs from its pre-plant md5"
    broken=$((broken + 1))
fi
echo "plants: not_caught=$not_caught md5-broken=$broken"
if [ "$not_caught" -gt 0 ] || [ "$broken" -gt 0 ]; then
    exit 1
fi
# Clean run: the snapshots of THIS run are no longer needed - delete them so
# the next run starts fresh (a stale snapshot is a SCRIPT ERROR).
trap - EXIT INT TERM
rm -f "$OUT"/*.orig
rm -rf "$BK"
echo "clean: snapshots deleted"
exit 0
