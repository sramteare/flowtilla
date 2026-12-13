#!/usr/bin/env bash
# TM10b-2a seed run plants: one plant for the one assertion of
# crates/flowtilla-router/tests/seed_staged_tm10b2a.rs. The plant breaks the
# code the assertion guards - `Setup::seed_requests` writes only `core.models`,
# the staged branch removed - runs the test file, sees it FAIL, then restores
# the broken file from the copy taken before the plant; the md5 of the touched
# file is checked at the end. The plant touches src/api.rs. The script calls
# plain `cargo nextest` - the whole script is run through the guard (rules
# file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

API=crates/flowtilla-router/src/api.rs
BACKUP=target/plants
FILTER='binary(/seed_staged_tm10b2a/)'

mkdir -p "$BACKUP" || exit 1
cp "$API" "$BACKUP/seed_staged_tm10b2a_api.orig" || exit 1
API_MD5=$(md5sum "$API" | cut -d' ' -f1)

restore() {
    cp "$BACKUP/seed_staged_tm10b2a_api.orig" "$API" || return 1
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
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests? run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        restore
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$expected"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests? run')"
        printf '%s\n' "$out" | grep -A 3 "panicked at"
    else
        echo "PLANT $name: DID NOT FAIL - $expected still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests? run'
        restore
        return 1
    fi
    restore
}

FAILED=0

# The staged branch removed: the seed writes only core.models, so a staged
# model's seed is dropped and its first request numbers 1, not 42.
plant p_seed_models_only \
    a_seeded_staged_model_numbers_its_first_request_from_the_seed \
    "$API" \
    $'        if let Some(staged) = self.core.staged.get_mut(&model) {\n            staged.entry.requests_done = done;\n        } else if let Some(entry) = self.core.models.get_mut(&model) {\n            entry.requests_done = done;\n        }' \
    $'        if let Some(entry) = self.core.models.get_mut(&model) {\n            entry.requests_done = done;\n        }' \
    1 || FAILED=1

FINAL_API_MD5=$(md5sum "$API" | cut -d' ' -f1)
echo "md5 api.rs: $API_MD5 -> $FINAL_API_MD5"
if [[ "$FINAL_API_MD5" != "$API_MD5" ]]; then
    echo "PLANTS: MD5 MISMATCH - a file was not restored"
    exit 1
fi
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected"
    exit 1
fi
echo "PLANTS: the one plant failed as expected and the file is restored"