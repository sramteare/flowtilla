#!/usr/bin/bash
# TM5 plants: mutate the implementation one behaviour at a time, prove the
# monitor tests catch it, restore, verify md5.
#
# Plain cargo: this script names no runner, no guard and no memory cap - the
# caller wraps the whole script in one. Scratch copies and the per-plant test
# output live under target/plants/, the build's own directory.
set -u
cd "$(git rev-parse --show-toplevel)"
MON=crates/flowtilla-server/src/telemetry/monitor.rs
ROU=crates/flowtilla-server/src/routes/monitor.rs
OUT=target/plants
mkdir -p "$OUT"
BASELINE=$(md5sum "$MON" "$ROU" | sort)
broken=0

plant() { # name file sed-expression
    local name=$1 file=$2 expr=$3
    local before after failed
    before=$(md5sum "$file" | cut -d' ' -f1)
    cp "$file" "$OUT/$name.orig"
    sed -i "$expr" "$file"
    if cmp -s "$file" "$OUT/$name.orig"; then
        echo "$name: PLANT-NOOP the sed expression changed nothing"
        cp "$OUT/$name.orig" "$file"
        broken=$((broken + 1))
        return 1
    fi
    cargo nextest run --retries 0 -p flowtilla-server -E 'test(/monitor_tm5/)' \
        > "$OUT/$name.txt" 2>&1
    failed=$(grep -cE '^ +(FAIL|SIGABRT) ' "$OUT/$name.txt")
    cp "$OUT/$name.orig" "$file"
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" = "$after" ] && [ "$failed" -ge 1 ]; then
        echo "$name: OK caught by $failed failing test(s), md5 restored $after"
    else
        echo "$name: BROKEN caught=$failed md5 $before -> $after"
        broken=$((broken + 1))
    fi
}

# P1 `serve/monitor.py` 15 RECORDS: the ring holds 100, not 101.
plant P1-records-cap "$MON" 's/^pub const RECORDS: usize = 100;$/pub const RECORDS: usize = 101;/'
# P2 `serve/monitor.py` 117-125 clear: the in-flight records must stay.
plant P2-clear-drops-in-flight "$MON" 's/^            if record\.finished_at\.is_none() {$/            if false {/'
# P3 `serve/monitor.py` 315-322 snapshot: newest first.
plant P3-snapshot-oldest-first "$MON" 's/self\.records\.iter()\.rev()\.map(Record::summary)/self.records.iter().map(Record::summary)/'
# P4 `serve/monitor.py` 23-24 _truncate: CHARS characters, not half of them.
plant P4-truncate-by-half "$MON" 's/\.take(CHARS)\.collect();$/.take(CHARS \/ 2).collect();/'
# P5 the monitor is always on: `begin` must not record while disabled. The
# `0,/re/` address takes the first of the four `enabled` guards, `begin`'s.
plant P5-disabled-still-records "$MON" '0,/if !self\.config\.enabled {/s//if false {/'
# P6 `serve/monitor.py` 317-321 snapshot: an unknown id answers nothing, so the
# route answers 404.
plant P6-unknown-id-answers-200 "$ROU" 's/StatusCode::NOT_FOUND,/StatusCode::OK,/'
# P7 `serve/monitor.py` 127-147 finish: once it ran the record is closed, so a
# later eat/reply does nothing (golden case 13).
plant P7-closed-ignored "$MON" 's/if self\.records\[index\]\.closed {/if false {/'
# P8 `serve/monitor.py` 317-321 snapshot: an id resolves to the NEWEST record.
plant P8-find-oldest "$MON" 's/iter()\.rposition(/iter().position(/'
# P9 `serve/monitor.py` 245-247 _eat: first_token_s is the chunk's own counter
# minus the record's own clock, never a ring-wide counter.
plant P9-eat-ring-counter "$MON" 's/first_token_s = Some(py_round(stamp\.counter - record\.clock, 3))/first_token_s = Some(py_round(self.counter - record.clock, 3))/'
# P10 `serve/monitor.py` 268 json: response_truncated is assigned on every
# reply, so a short reply clears it (golden case 14).
plant P10-never-clear-response-truncated "$MON" '/^            self\.0 &= !bit;$/d'
# P11 `serve/monitor.py` 143 finish: a non-empty timings survives, a dict or not.
plant P11-timings-replaced-anyway "$MON" 's/if !py_truthy(&record\.timings) {/if record.timings.as_object().is_none_or(Map::is_empty) {/'
# P12 `serve/monitor.py` 288-296 _replied_calls: a content or output that is a
# string or a dict yields nothing but the walk goes on.
plant P12-replied-calls-bail "$MON" 's/if matches!(content, Some(Value::Bool(_) | Value::Number(_))) {/if matches!(content, Some(Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_))) {/'
# P13 `serve/monitor.py` 27-31, 268-271: str() of a float is Python's repr.
plant P13-py-str-float-display "$MON" 's/Some(float) => flowtilla_models::pyfmt::repr(float),/Some(float) => float.to_string(),/'
# P14 the same two lines: repr() of a container escapes the non-printables. The
# escape set lives in flowtilla_models::pyfmt (not this task's file), so the
# plant breaks the call site instead.
plant P14-repr-str-no-escapes "$MON" "s/return flowtilla_models::pyfmt::py_repr_str(s);/return format!(\"'{s}'\");/"
# P15 `serve/monitor.py` 29 _line: str.split() also splits on U+001C-U+001F.
plant P15-line-rust-whitespace "$MON" 's/^    c\.is_whitespace() || matches!(c, .*/    c.is_whitespace()/'

if [ "$(md5sum "$MON" "$ROU" | sort)" = "$BASELINE" ]; then
    echo "restored: both source files match their pre-plant md5s"
else
    echo "RESTORE-FAILED: a source file differs from its pre-plant md5"
    broken=$((broken + 1))
fi
echo "plants broken: $broken"
exit $((broken > 0))