#!/usr/bin/env bash
# Plants for the TM3 Prometheus golden tests (lane F).
#
# One plant per assertion the tests make: each breaks one piece of
# src/telemetry/prom.rs, runs `cargo nextest run --retries 0 -p flowtilla-server
# --test prom_tm3` (plain - this script is run through the run guard by the
# operator, never from inside), and must see a named test FAIL. Every plant
# copies the file to target/plants/tm3/<name>.orig first and restores it from that
# copy; the md5 of the file is checked at the end. Git is never used to undo a
# plant.
#
# Judging (integrator, 2026-12-11): one rule, applied to every plant by the
# single judge() function below.
#   - build failed  -> SCRIPT ERROR, exit 2
#   - no tests ran  -> SCRIPT ERROR, exit 2
#   - exit 0        -> "<plant> NOT CAUGHT"
#   - else          -> caught only if a line matches ^\s+FAIL \[ ; those lines
#                      are printed after "<plant> caught by:". A nonzero exit
#                      with no FAIL line is a SCRIPT ERROR, exit 2.
#   - anchor not found exactly once, or a replacement that changes nothing
#     (md5 unchanged) -> SCRIPT ERROR, exit 2. Never "caught".
#   - the baseline runs first and must run > 0 tests, all passing.
# Exit 1 if any plant was NOT CAUGHT, exit 0 if all were caught.
#
# Usage (from the repo root, through the guard):
#   bash crates/flowtilla-server/tests/data/prom_tm3/plants.sh
set -u

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)" || exit 1
exec python3 - "$ROOT" <<'PY'
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
src = root / "crates/flowtilla-server/src/telemetry/prom.rs"
plants_dir = root / "target/plants/tm3"
plants_dir.mkdir(parents=True, exist_ok=True)

# (name, description, old, new) - old must occur exactly once in the file.
PLANTS = [
    ("P1", "num keeps the .0 (strip removed)",
     r'match s.strip_suffix(".0") {',
     r'match Option::<&str>::None {'),
    ("P2", "hardware emitted for every entry",
     r'    if !hw_emitted {',
     r'    if true {'),
    ("P3", "finished reasons not sorted",
     r'    finished.sort();',
     ''),
    ("P4", "esc drops the quote escape",
     r'''.replace('"', "\\\"")''',
     ''),
    ("P5", "wants_prometheus ties go to JSON",
     r'best_prom > 0.0 && best_prom >= best_json',
     r'best_prom > 0.0 && best_prom > best_json'),
    ("P6", "histogram +Inf bucket uses counts[len-2]",
     r'snap.counts.last().copied().unwrap_or(0)',
     r'snap.counts.get(snap.counts.len().saturating_sub(2)).copied().unwrap_or(0)'),
    # The renderer's tier loop. The anchor carries its indentation because
    # expert_lookups_field now has a tier loop of its own (P21 plants that one).
    ("P7", "the ssd expert-lookup tier is skipped",
     r'''        for tier in ["vram", "peer", "ram", "ssd"] {''',
     r'''        for tier in ["vram", "peer", "ram"] {'''),
    ("P8", "restore seconds lose the /1000.0",
     r'Num::Float(ct.restored_ms / 1000.0),',
     r'Num::Float(ct.restored_ms),'),
    ("P9", "render_prometheus panics on Err instead of returning it",
     r'render_entries(entries).map_err(PromError::from)',
     r'''match render_entries(entries) {
        Ok(text) => Ok(text),
        Err(e) => panic!("render_prometheus: {e}"),
    }'''),
    ("P10", "CONTENT_TYPE gains one character (0.0.4 -> 0.0.5)",
     r'"text/plain; version=0.0.4; charset=utf-8"',
     r'"text/plain; version=0.0.5; charset=utf-8"'),
    ("P11", "ram_parts experts compare through f64 again",
     r'Some(prev) => experts_greater(field(rp, "experts"), field(prev, "experts"))?,',
     r'Some(prev) => float_or(field(rp, "experts"), 0.0)? > float_or(field(prev, "experts"), 0.0)?,'),
    ("P12", "the -Inf arm of num() renders +Inf",
     r'"-Inf".to_string()',
     r'"+Inf".to_string()'),
    ("P13", "the q= parameter bypasses py_float_str (Rust's parse, not Python's float())",
     r'q = param.get(2..).map_or(0.0, |text| py_float_str(text).unwrap_or(0.0));',
     r'q = param.get(2..).map_or(0.0, |text| text.parse::<f64>().unwrap_or(0.0));'),
    ("P14", "from_json's drafts_offered default diverges from Default (0 -> 1)",
     r'drafts_offered: int_or_i64(obj.get("drafts_offered"), 0)?,',
     r'drafts_offered: int_or_i64(obj.get("drafts_offered"), 1)?,'),
    ("P15", "py_repr writes true for True",
     r'"True".to_string()',
     r'"true".to_string()'),
    ("P16", "huge counters go through f64",
     r'Err(_) => Num::BigInt(u.to_string()),',
     r'Err(_) => Num::BigInt(format!("{:.0}", u as f64)),'),
    ("P17", "an expert-lookup tier whose value is None emits a line anyway",
     r'''            if let Some(count) = lookups.iter().find(|(t, _)| t == tier).map(|(_, v)| *v) {''',
     r'''            if let Some(count) = Some(lookups.iter().find(|(t, _)| t == tier).map(|(_, v)| *v).unwrap_or(0)) {'''),
    ("P18", "accept_pos None emits a position anyway",
     r'''    let Some(v) = obj.get("accept_pos").filter(|x| truthy(x)) else {
        return Ok(None);
    };''',
     r'''    let Some(v) = obj.get("accept_pos").filter(|x| truthy(x)) else {
        return Ok(Some(vec![(0, 0)]));
    };'''),
    ("P19", "a missing restored_ms defaults to 1.0 instead of 0",
     r'        restored_ms: float_or(ct.get("restored_ms"), 0.0)?,',
     r'        restored_ms: float_or(ct.get("restored_ms"), 1.0)?,'),
    # The port sets the once-per-scrape flag on every entry, as the reference
    # does inside its `if not hw_emitted:` block (serve/prometheus.py 323-343);
    # this plant sets it only for an entry that carries a hardware dict, so the
    # hw_first_entry_empty case - whose first entry has none - renders the
    # second entry's host hardware as well.
    ("P20", "hw_emitted is set only when the entry has a hardware dict",
     r'        hw_emitted = true;',
     r'''        if sub(m, "hardware").is_object() {
            hw_emitted = true;
        }'''),
    # The parser's tier loop: the reference reads only its own four keys
    # (basalt @ 0db0a4faa serve/prometheus.py 241-247), so a key outside them
    # is never looked at. This plant reads every key again, which makes the
    # snapshot_families_extra_tier golden - {"vram": 1, "x": [1]} - raise where
    # Python renders the vram sample and ignores "x".
    ("P21", "expert_lookups reads every key, not only the four tiers",
     r'''    let mut tiers = Vec::new();
    for tier in ["vram", "peer", "ram", "ssd"] {
        let Some(v) = lookups.get(tier).filter(|v| !v.is_null()) else {
            continue;
        };
        tiers.push((tier.to_string(), num_to_i64(&py_int(v)?)?));
    }''',
     r'''    let mut tiers = Vec::new();
    for (tier, v) in lookups {
        if v.is_null() {
            continue;
        }
        tiers.push((tier.clone(), num_to_i64(&py_int(v)?)?));
    }'''),
]

COMPILE_RE = re.compile(r"could not compile|^error\[E|^error: could not", re.M)
RAN_RE = re.compile(r"Summary .* [1-9][0-9]* tests? run", re.M)
NO_TESTS_RE = re.compile(r"no tests to run")
FAIL_RE = re.compile(r"^\s+FAIL \[", re.M)
FAIL_LINE_RE = re.compile(r"^\s+FAIL \[.*$", re.M)

not_caught = []


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def restore(orig: Path) -> None:
    shutil.copyfile(orig, src)


def script_error(name: str, reason: str, orig: Path) -> None:
    """A run that cannot judge the plant: restore, say so, stop."""
    restore(orig)
    print(f"SCRIPT ERROR: {name} {reason}")
    sys.exit(2)


def run_tests():
    run = subprocess.run(
        ["cargo", "nextest", "run", "--retries", "0",
         "-p", "flowtilla-server", "--test", "prom_tm3"],
        cwd=root, capture_output=True, text=True,
    )
    return run.returncode, run.stdout + run.stderr


def judge(name: str, log: str, code: int, orig: Path) -> bool:
    """The one judging rule. Returns True when the plant was caught."""
    if COMPILE_RE.search(log):
        script_error(name, "did not compile", orig)
    if not RAN_RE.search(log) or NO_TESTS_RE.search(log):
        script_error(name, "ran no tests", orig)
    if code == 0:
        print(f"{name} NOT CAUGHT")
        not_caught.append(name)
        return False
    fails = FAIL_LINE_RE.findall(log)
    if not fails:
        script_error(name, "failed with no named test", orig)
    print(f"{name} caught by:")
    for line in sorted(set(fails)):
        print(line)
    return True


original_md5 = md5_of(src)
print(f"prom.rs md5 before plants: {original_md5}")

# The baseline runs first: no plant, and it must run tests that all pass.
base_code, base_log = run_tests()
(plants_dir / "baseline.log").write_text(base_log, encoding="utf-8")
if COMPILE_RE.search(base_log):
    print("SCRIPT ERROR: baseline did not compile")
    sys.exit(2)
if not RAN_RE.search(base_log) or NO_TESTS_RE.search(base_log):
    print("SCRIPT ERROR: baseline ran no tests")
    sys.exit(2)
if base_code != 0 or FAIL_RE.search(base_log):
    print("SCRIPT ERROR: baseline is not green")
    sys.exit(2)
print(f"baseline: {RAN_RE.search(base_log).group(0).strip()}, no failures")

for name, description, old, new in PLANTS:
    orig = plants_dir / f"{name}.orig"
    shutil.copyfile(src, orig)
    text = src.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        script_error(name, f"anchor found {count} times, not exactly 1", orig)
    src.write_text(text.replace(old, new), encoding="utf-8")
    if md5_of(src) == original_md5:
        script_error(name, "anchor changed nothing (md5 unchanged)", orig)
    code, log = run_tests()
    (plants_dir / f"{name}.log").write_text(log, encoding="utf-8")
    judge(name, log, code, orig)
    restore(orig)  # restore from the copy, never from git

final_md5 = md5_of(src)
print(f"prom.rs md5 after plants:  {final_md5}")
if final_md5 != original_md5:
    print("MD5 MISMATCH - the file was not restored")
    sys.exit(1)
if not_caught:
    print(f"plants not caught: {', '.join(not_caught)}")
    sys.exit(1)
print("all plants caught and prom.rs restored")
PY