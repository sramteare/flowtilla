#!/usr/bin/env bash
# TM10b-2a round 4 (lane A) router plants: one per new assertion of
# vram_idle_tm10b2a.rs, accounting_tm10b2a_reset.rs (the queued-reset test),
# setup_front_tm10b2a.rs and shown_front_tm10b2a.rs (the two new tests). Each
# plant breaks the code its assertion guards, runs that test binary, sees the
# NAMED test among the FAIL lines with N tests run > 0, and restores the file
# from the copy taken before the first plant; the md5 of every touched file is
# checked at the end. The script calls plain `cargo nextest` - the whole script
# is run through the guard and the test-slot token (rules file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

VRAM=crates/flowtilla-router/src/schedule/vram.rs
SCHED=crates/flowtilla-router/src/schedule.rs
API=crates/flowtilla-router/src/api.rs
VIEWS=crates/flowtilla-router/src/views.rs
BACKUP=target/plants_r4
FILES="$VRAM $SCHED $API $VIEWS"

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
}

apply() {
    local file=$1 old=$2 new=$3 expected=$4
    python3 - "$file" "$old" "$new" "$expected" <<'PY'
import sys

path, old, new, expected = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
with open(path) as handle:
    text = handle.read()
found = text.count(old)
if found != expected:
    sys.exit(f"expected {expected} occurrences of the old text, found {found}")
with open(path, "w") as handle:
    handle.write(text.replace(old, new))
PY
}

# plant NAME TEST BINARY FILE OLD NEW COUNT
plant() {
    local name=$1 test=$2 binary=$3 file=$4 old=$5 new=$6 count=$7
    restore || return 1
    if ! apply "$file" "$old" "$new" "$count"; then
        echo "PLANT $name: APPLY FAILED"
        restore
        return 1
    fi
    touch "$file"
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-router -E "binary(/$binary/)" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests? run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        restore
        touch "$file"
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$test"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests? run')"
    else
        echo "PLANT $name: DID NOT FAIL - $test still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests? run'
        restore
        touch "$file"
        return 1
    fi
    restore
    touch "$file"
}

FAILED=0

# M1 (the arm fold): a plain min keeps the instant that just fired, so after
# the poll's own Tick the next poll is not armed ahead.
plant p_arm_plain_min \
    a_vram_wait_whose_turn_left_keeps_a_tick_coming vram_idle_tm10b2a \
    "$VRAM" \
    $'    core.next_deadline = Some(match core.next_deadline {\n        Some(armed) if armed > now => armed.min(at),\n        _ => at,\n    });' \
    $'    let _ = now;\n    core.next_deadline = Some(core.next_deadline.map_or(at, |armed| armed.min(at)));' \
    1 || FAILED=1

# M1 (on_tick's re-arm): without it a Tick that comes before the poll is due
# leaves the poll unarmed.
plant p_vram_tick_no_rearm \
    a_vram_wait_whose_turn_left_keeps_a_tick_coming vram_idle_tm10b2a \
    "$VRAM" \
    $'    if let Some(next) = core.vram_wait.values().map(|wait| wait.next).min() {\n        arm(core, now, next);\n    }\n' \
    '' \
    1 || FAILED=1

# MEDIUM 2(a): the queued reset's start folds with a plain min behind a passed
# deadline (the second H1 site).
plant p_queued_start_plain_min \
    a_queued_reset_that_starts_replaces_a_passed_deadline accounting_tm10b2a_reset \
    "$SCHED" \
    $'        core.next_deadline = Some(match core.next_deadline {\n            Some(now_at) if now_at > now => now_at.min(at),\n            _ => at,\n        });\n        effects.push(Effect::TotalsReset {' \
    $'        core.next_deadline = Some(core.next_deadline.map_or(at, |now_at| now_at.min(at)));\n        effects.push(Effect::TotalsReset {' \
    1 || FAILED=1

# MEDIUM 2(b): each door that books a model at construction sets the front.
plant p_model_sets_no_front \
    model_sets_the_front_to_the_first_booked setup_front_tm10b2a \
    "$API" \
    $'        if self.core.front.is_none() {\n            self.core.front = Some(model);\n        }\n        (model, replica)\n    }' \
    $'        (model, replica)\n    }' \
    1 || FAILED=1

plant p_resident_sets_no_front \
    resident_sets_the_front_to_the_first_booked setup_front_tm10b2a \
    "$API" \
    $'        if self.core.front.is_none() {\n            self.core.front = Some(model);\n        }\n        (model, replica, generation)\n    }' \
    $'        (model, replica, generation)\n    }' \
    1 || FAILED=1

plant p_pool_sets_no_front \
    pool_sets_the_front_to_the_first_booked setup_front_tm10b2a \
    "$API" \
    $'        if self.core.front.is_none() {\n            self.core.front = Some(model);\n        }\n        (model, replicas.into_iter().zip(generations).collect())' \
    $'        (model, replicas.into_iter().zip(generations).collect())' \
    1 || FAILED=1

# MEDIUM 2: `shown`'s swap arm beaten by the external sleep, and the lowest-id
# fallback with no front.
plant p_shown_ignores_the_swap \
    a_swap_beats_an_external_sleep shown_front_tm10b2a \
    "$VIEWS" \
    $'        .map(|swap| swap.target)\n        .or(core.sleep.external_sleep)' \
    $'        .map(|swap| swap.target)\n        .filter(|_| false)\n        .or(core.sleep.external_sleep)' \
    1 || FAILED=1

plant p_shown_falls_back_to_the_lowest_id \
    a_model_in_the_books_without_a_front_shows_nothing shown_front_tm10b2a \
    "$VIEWS" \
    'core.front.filter(|model| core.models.contains_key(model))' \
    'core.models.keys().next().copied()' \
    1 || FAILED=1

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
echo "PLANTS: all eight failed as expected and every file is restored"
