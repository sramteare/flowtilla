#!/usr/bin/env bash
# TM10b-2a round 5 (lane A) plants for the actor's park rule
# (crates/flowtilla-router/src/actor/core_task.rs): one per owed-Tick condition,
# against the two actor-level inbox-race tests of actor_totals_reset_tm10b2a.rs,
# and one per no-spin claim, against the two Driver tests that run the clock
# from Tick to Tick. Each plant breaks one thing, runs that test binary, sees the
# NAMED test among the FAIL lines with N tests run > 0, and restores the file
# from the copy taken before the first plant; the md5 of every touched file is
# checked at the end. The script calls plain `cargo nextest`; run the whole
# script through the guard and the test-slot token.
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

CORE=crates/flowtilla-router/src/actor/core_task.rs
VRAM=crates/flowtilla-router/src/schedule/vram.rs
SCHED=crates/flowtilla-router/src/schedule.rs
BACKUP=target/plants_r6
FILES="$CORE $VRAM $SCHED"

mkdir -p "$BACKUP" || exit 1
for f in $FILES; do
    cp "$f" "$BACKUP/$(basename "$f").orig" || exit 1
done

declare -A MD5
for f in $FILES; do
    MD5[$f]=$(md5sum "$f" | cut -d' ' -f1)
done

restore() {
    for f in $FILES; do
        cp "$BACKUP/$(basename "$f").orig" "$f" || return 1
    done
    touch $FILES
}

apply() {
    local file=$1 old=$2 new=$3
    python3 - "$file" "$old" "$new" <<'PY'
import sys

path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path) as handle:
    text = handle.read()
found = text.count(old)
if found != 1:
    sys.exit(f"expected 1 occurrence of the old text, found {found}")
with open(path, "w") as handle:
    handle.write(text.replace(old, new))
PY
}

# plant NAME TEST BINARY FILE OLD NEW
plant() {
    local name=$1 test=$2 binary=$3 file=$4 old=$5 new=$6
    restore || return 1
    if ! apply "$file" "$old" "$new"; then
        echo "PLANT $name: APPLY FAILED"
        restore
        return 1
    fi
    touch "$file"
    local out
    out=$(cargo nextest run --retries 0 --no-fail-fast -p flowtilla-router -E "binary(/$binary/)" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests? run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        restore
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$test"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests? run')"
    else
        echo "PLANT $name: DID NOT FAIL - $test still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests? run'
        restore
        return 1
    fi
    restore
}

FAILED=0

# The park rule ignores a pending VRAM wait: the reading handled before the
# poll's timer leaves the passed deadline to be dropped.
plant p_park_ignores_a_vram_wait \
    a_vram_wait_whose_poll_falls_due_behind_an_event_still_ends_at_its_bound actor_totals_reset_tm10b2a \
    "$CORE" \
    $'                            || !self.core.vram_wait.is_empty()\n' \
    '' || FAILED=1

# The park rule ignores a pending totals reset.
plant p_park_ignores_a_pending_reset \
    a_reset_whose_bound_falls_due_behind_an_event_is_still_swept actor_totals_reset_tm10b2a \
    "$CORE" \
    $'                            || !self.core.totals_resets.is_empty();' \
    ';' || FAILED=1

# No spin (VRAM): the poll's Tick re-arms the next poll AT now instead of ahead,
# so the kept passed deadline would bring the same Tick again.
plant p_vram_tick_arms_now \
    a_pending_vram_wait_never_leaves_a_passed_deadline_after_a_tick vram_idle_tm10b2a \
    "$VRAM" \
    $'        arm(core, now, next);' \
    $'        arm(core, now, now);' || FAILED=1

# No spin (reset): the sweep re-arms a still-pending reset at now.
plant p_sweep_arms_now \
    a_pending_reset_never_leaves_a_passed_deadline_after_a_tick accounting_tm10b2a_reset \
    "$SCHED" \
    $'            _ => at,\n        });\n    }\n    effects\n' \
    $'            _ => now,\n        });\n    }\n    effects\n' || FAILED=1

echo "== final md5s"
for f in $FILES; do
    now=$(md5sum "$f" | cut -d' ' -f1)
    if [[ "$now" != "${MD5[$f]}" ]]; then
        echo "PLANTS: MD5 MISMATCH - $f was not restored"
        exit 1
    fi
    echo "$now  $f"
done
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected"
    exit 1
fi
echo "PLANTS: all four failed as expected and every file is restored"
