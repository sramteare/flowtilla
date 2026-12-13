#!/usr/bin/env bash
# PYDIGITS (lane A) plants: one per assertion of
# crates/flowtilla-config/tests/pydigits.rs. Each plant breaks the code its
# assertion guards, runs the test file, sees the NAMED test FAIL, then restores
# the file from the copy taken before the first plant; the md5 of the touched
# file is checked at the end. Every plant touches
# crates/flowtilla-config/src/pydigits.rs. The script calls plain `cargo
# nextest` - the whole script is run through the guard and the test-slot token
# (rules file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

SRC=crates/flowtilla-config/src/pydigits.rs
BACKUP=target/plants
FILTER='binary(/pydigits/)'

mkdir -p "$BACKUP" || exit 1
cp "$SRC" "$BACKUP/pydigits_pydigits.orig" || exit 1
SRC_MD5=$(md5sum "$SRC" | cut -d' ' -f1)

restore() {
    cp "$BACKUP/pydigits_pydigits.orig" "$SRC" || return 1
}

# One file, then pairs of old/new texts; each pair must occur exactly once.
apply() {
    local file=$1
    shift
    python3 - "$file" "$@" <<'PY'
import sys

path = sys.argv[1]
args = sys.argv[2:]
with open(path) as handle:
    text = handle.read()
for i in range(0, len(args), 2):
    old, new = args[i], args[i + 1]
    found = text.count(old)
    if found != 1:
        sys.exit(f"expected exactly one occurrence of {old!r}, found {found}")
    text = text.replace(old, new)
with open(path, "w") as handle:
    handle.write(text)
PY
}

plant() {
    local name=$1 expected=$2 file=$3
    shift 3
    restore || return 1
    if ! apply "$file" "$@"; then
        echo "PLANT $name: APPLY FAILED"
        restore
        return 1
    fi
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-config -E "$FILTER" 2>&1)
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

# 1: isdigit falls back to the ascii approximation it replaces - only ASCII
# digits count, so '²' and the whole non-ASCII plane of the golden refuse.
plant p_ascii_digit_instead_of_python \
    every_code_point_matches_the_goldens_isdigit_membership \
    "$SRC" \
    '!s.is_empty() && s.chars().all(|c| char_is_digit(c as u32))' \
    '!s.is_empty() && s.chars().all(|c| c.is_ascii_digit())' \
    || FAILED=1

# 2: decimal_value counts a Digit-but-not-Decimal character as a zero, where
# Python's int() raises (golden: `int` null, expected None).
plant p_digit_not_decimal_counts \
    every_code_point_matches_the_goldens_decimal_value \
    "$SRC" \
    '        let digit = decimal_digit(c as u32)?;' \
    '        let digit = decimal_digit(c as u32).or(in_digit_not_decimal(c as u32).then_some(0))?;' \
    || FAILED=1

# 3: the saturating step becomes a wrapping one - a value above u128::MAX comes
# back wrapped instead of saturated (the golden's 140 Arabic-Indic nines).
plant p_wrapping_instead_of_saturating \
    every_golden_string_matches_isdigit_and_decimal_value \
    "$SRC" \
    'value = value.saturating_mul(10).saturating_add(digit);' \
    'value = value.wrapping_mul(10).wrapping_add(digit);' \
    || FAILED=1

# 4: one run is removed from the zero table (the count line with it) - the run's
# ten code points stop being decimal digits.
plant p_one_run_removed_from_the_zero_table \
    every_code_point_matches_the_goldens_decimal_value \
    "$SRC" \
    'const DECIMAL_ZERO_CPS: [u32; 76] = [' \
    'const DECIMAL_ZERO_CPS: [u32; 75] = [' \
    '6_112, ' \
    '' \
    || FAILED=1

FINAL_SRC_MD5=$(md5sum "$SRC" | cut -d' ' -f1)
echo "md5 pydigits.rs: $SRC_MD5 -> $FINAL_SRC_MD5"
if [[ "$FINAL_SRC_MD5" != "$SRC_MD5" ]]; then
    echo "PLANTS: MD5 MISMATCH - a file was not restored"
    exit 1
fi
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected"
    exit 1
fi
echo "PLANTS: every plant failed as expected and the file is restored"