#!/usr/bin/env bash
# TM10b-2a front plants: one per changed assertion of
# crates/flowtilla-router/tests/shown_front_tm10b2a.rs. Each plant breaks the
# code its assertion guards, runs the test file, sees it FAIL, then restores
# the broken file from the copy taken before the first plant; the md5 of each
# touched file is checked at the end. The plants touch src/views.rs (the
# lowest-id fallback and the hold filter) and src/registry.rs (the front the
# READY registration sets). The script calls plain `cargo nextest` - the whole
# script is run through the guard (rules file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

VIEWS=crates/flowtilla-router/src/views.rs
REGISTRY=crates/flowtilla-router/src/registry.rs
BACKUP=target/plants
FILTER='binary(/shown_front_tm10b2a/)'

mkdir -p "$BACKUP" || exit 1
cp "$VIEWS" "$BACKUP/shown_front_tm10b2a_views.orig" || exit 1
cp "$REGISTRY" "$BACKUP/shown_front_tm10b2a_registry.orig" || exit 1
VIEWS_MD5=$(md5sum "$VIEWS" | cut -d' ' -f1)
REGISTRY_MD5=$(md5sum "$REGISTRY" | cut -d' ' -f1)

restore() {
    cp "$BACKUP/shown_front_tm10b2a_views.orig" "$VIEWS" || return 1
    cp "$BACKUP/shown_front_tm10b2a_registry.orig" "$REGISTRY" || return 1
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

plant() {
    local name=$1 expected=$2 file=$3 old=$4 new=$5 count=$6
    restore || return 1
    if ! apply "$file" "$old" "$new" "$count"; then
        echo "PLANT $name: APPLY FAILED"
        restore
        return 1
    fi
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-router -E "$FILTER" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        restore
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$expected"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests run')"
        printf '%s\n' "$out" | grep -A 3 "panicked at"
    else
        echo "PLANT $name: DID NOT FAIL - $expected still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests run'
        restore
        return 1
    fi
    restore
}

FAILED=0

# 1: shown falls back to the lowest id again, not the front - the front case
# (first registered, not the config's first, not the lowest id) must fail.
plant p_lowest_id_fallback \
    s1_front_is_the_first_registered_model \
    "$VIEWS" \
    'core.front.filter(|model| core.models.contains_key(model))' \
    'core.models.keys().next().copied()' \
    1 || FAILED=1

# 2: on_registered never sets the front - nothing is the front for any case,
# and the front case must fail.
plant p_no_front_on_registered \
    s1_front_is_the_first_registered_model \
    "$REGISTRY" \
    'core.front = Some(model);' \
    'let _plant_front = model;' \
    1 || FAILED=1

# 3: the hold filter removed - a hold's stand-in current is shown instead of
# the front, and the CardHold case must fail.
plant p_no_hold_filter \
    s1_current_hold_shows_the_front_not_the_hold \
    "$VIEWS" \
    'if let Some(model) = target.filter(|model| core.models.contains_key(model)) {' \
    'if let Some(model) = target {' \
    1 || FAILED=1

FINAL_VIEWS_MD5=$(md5sum "$VIEWS" | cut -d' ' -f1)
FINAL_REGISTRY_MD5=$(md5sum "$REGISTRY" | cut -d' ' -f1)
echo "md5 views.rs:    $VIEWS_MD5 -> $FINAL_VIEWS_MD5"
echo "md5 registry.rs: $REGISTRY_MD5 -> $FINAL_REGISTRY_MD5"
if [[ "$FINAL_VIEWS_MD5" != "$VIEWS_MD5" || "$FINAL_REGISTRY_MD5" != "$REGISTRY_MD5" ]]; then
    echo "PLANTS: MD5 MISMATCH - a file was not restored"
    exit 1
fi
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected"
    exit 1
fi