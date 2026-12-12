#!/usr/bin/env bash
# Plants for the TM10a metrics-assembly tests (lane E).
#
# One plant per assertion the tests make: each breaks one piece of
# src/telemetry/assemble.rs, runs `cargo nextest run --retries 0
# -p flowtilla-server --test metrics_tm10_corpus --test metrics_tm10`
# (plain cargo - this script is run through the run guard, the test-slot
# token and the memory cap by the operator, never from inside), and must see
# a named test FAIL. Every plant copies the file to target/plants/<name>.orig
# first and restores it from that copy; the md5 of the file is checked at the
# end, and an atexit trap restores it on any exit. Git is never used to undo
# a plant.
#
# Judging (the one rule, applied to every plant by judge() below):
#   - build failed, or a replacement that changed nothing or matched other
#     than exactly once, or zero tests run, or a nonzero exit with no named
#     FAIL line  -> SCRIPT ERROR, exit 2 (never "caught")
#   - exit 0     -> "<plant> NOT CAUGHT"
#   - else       -> caught, printing the FAIL lines
# The baseline runs first and must run > 0 tests, all passing.
# Exit 1 if any plant was NOT CAUGHT, exit 0 if all were caught.
#
# Usage (from the repo root, through the guard + slot + cap):
#   bash crates/flowtilla-server/tests/data/assemble_tm10/plants.sh
set -u

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)" || exit 1
exec python3 - "$ROOT" <<'PY'
import atexit
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
src = root / "crates/flowtilla-server/src/telemetry/assemble.rs"
plants_dir = root / "target/plants"
plants_dir.mkdir(parents=True, exist_ok=True)

# The pristine text, kept so the atexit trap can restore on any exit.
original_text = src.read_text(encoding="utf-8")
master = plants_dir / "_master.orig"
shutil.copyfile(src, master)


def restore():
    src.write_text(original_text, encoding="utf-8")


atexit.register(restore)

# (name, description, old, new) - old must occur exactly once in the file.
PLANTS = [
    ("P-requests", "REQUESTS_SHOWN is 13, so the history cut shows one too many",
     "const REQUESTS_SHOWN: usize = 12;",
     "const REQUESTS_SHOWN: usize = 13;"),
    ("P-decode-tie", "the decode-best compare is >=, so an equal rate overwrites",
     "            if decv > cur {",
     "            if decv >= cur {"),
    ("P-since-float", "totals.since rides as the started_at float, not the int",
     'totals.insert("since".to_string(), Value::from(py_int_of(svc.accounting.started_at)));',
     'totals.insert("since".to_string(), Value::from(svc.accounting.started_at));'),
    ("P-live-swap", "the live block emits prefill_tok_s_mean before phase",
     '''    live.insert(
        "phase".to_string(),
        if busy {
            s.get("phase").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    match (busy, svc.engine.prefill_tok_s_mean) {
        (true, Some(f)) => {
            asm.put_float(&mut live, "prefill_tok_s_mean", "/live/prefill_tok_s_mean", f);
        }
        (true, None) | (false, _) => {
            live.insert("prefill_tok_s_mean".to_string(), Value::Null);
        }
    }''',
     '''    match (busy, svc.engine.prefill_tok_s_mean) {
        (true, Some(f)) => {
            asm.put_float(&mut live, "prefill_tok_s_mean", "/live/prefill_tok_s_mean", f);
        }
        (true, None) | (false, _) => {
            live.insert("prefill_tok_s_mean".to_string(), Value::Null);
        }
    }
    live.insert(
        "phase".to_string(),
        if busy {
            s.get("phase").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );'''),
    ("P-nan-null", "to_text writes null where Python writes the NaN token",
     '            Some(f) if f.is_nan() => out.push_str("NaN"),',
     '            Some(f) if f.is_nan() => out.push_str("null"),'),
    ("P-exponent", "the exponent rule is > 16, so 1e16 goes positional",
     "    if !(-4..16).contains(&exp) {",
     "    if !(-4..17).contains(&exp) {"),
    ("P-unknown", "an unknown model answers with the first service, never an error",
     "    let index = service_index(input, model).ok_or_else(|| MetricsError::UnknownModel(model.to_string()))?;",
     "    let index = service_index(input, model).unwrap_or(0);"),
    ("P-model-queue", "the model_queue filter is dropped, every held turn rides",
     "        if query.model_queue && turn.model != svc.model {",
     "        if query.model_queue && false {"),
    ("P-no-reverse", "the requests stay oldest first, the [::-1] cut is gone",
     """    let mut requests = svc.history.clone();
    requests.reverse();
    requests.truncate(REQUESTS_SHOWN);""",
     """    let mut requests = svc.history.clone();
    requests.truncate(REQUESTS_SHOWN);"""),
    ("P-spill-zero", "a zero spill_experts count still answers a spill dict",
     "        Some(v) if is_int_value(v) && val_int(v).is_some_and(|x| x > 0) => {",
     "        Some(v) if is_int_value(v) && val_int(v).is_some_and(|x| x >= 0) => {"),
    ("P-merge-live-keep", "the pool merge keeps the lead service's own /live/ records over the winner's",
     'asm.nonfinite.retain(|(pointer, _)| !pointer.starts_with("/live/"));',
     "let _ = &mut asm.nonfinite;"),
    ("P-requests-ptr", "the requests carry records their pointer does not resolve to, so the holes drop",
     '&format!("/requests/{j}"),',
     '&format!("/requests/x{j}"),'),
    ("P-startup-state", "the startup state is starting even when the registry is done",
     'Value::from(if done { "ready" } else { "starting" }),',
     'Value::from("starting"),'),
    ("P-best-input", "the input's best is answered as empty, never as state",
     "        return best.clone();",
     "        return Value::Object(Map::new());"),
    ("P-raw-output", "the best entry truncates output_tokens to the int gate value",
     'rec.get("output_tokens").cloned().unwrap_or(Value::Null),',
     "Value::from(out_tok),"),
    ("P-engine-ctx", "the engine block reads the three-step context chain, so configured_ctx leaks into engine.max_context",
     "    engine.insert(\"max_context\".to_string(), Value::from(ctx2_chain(svc)));",
     "    engine.insert(\"max_context\".to_string(), Value::from(ctx_chain(svc)));"),
    ("P-queued-truncate", "the waiting merge truncates a float queued with or_int instead of keeping it a float",
     "            Some(v) if v.is_number() && !is_int_value(v) => Value::from(v.as_f64().unwrap_or(0.0) + int_as_f64(add)),",
     "            Some(v) if v.is_number() && !is_int_value(v) => Value::from(or_int(m_live.get(\"queued\")) + add),"),
    ("P-lookups-drop", "the expert_lookups merge drops the int addends once a float appears",
     "        merged.insert(tier.to_string(), total.to_value());",
     "        merged.insert(tier.to_string(), Value::from(2.5));"),
    ("P-carryable-history", "the history records carry every field, best replay's included",
     """                && !matches!(
                    *key,
                    "decode_tok_s" | "output_tokens" | "prompt_tokens" | "reused" | "prompt_ms"
                        | "id" | "time"
                )""",
     """                && !matches!(*key, "id" | "time")"""),
    # Python 3.12+ sum() compensates float rounding; a plain fold differs
    # (case 104: cpu_ccd 0.1, not 0.2).
    ("P-sum-plain", "py_sum drops Neumaier's compensation",
     "        f += c;\n",
     "        f += 0.0;\n"),
    # The first float joins the exact int total (case 106: queued 3.0).
    ("P-sum-int-entry", "py_sum drops the int total at the first float",
     "            Some(PyNum::Float(x)) => break int_as_f64(int_total) + x,",
     "            Some(PyNum::Float(x)) => break *x,"),
    # A card's infinite h2d rate is written as Infinity (case 107).
    ("P-h2d-null", "a non-finite h2d_gbps is written as a plain null with no record",
     """            Some(rate) => asm.put_float(&mut gpu, "h2d_gbps", &format!("{out_ptr}/h2d_gbps"), rate),""",
     """            Some(_rate) => {
                gpu.insert("h2d_gbps".to_string(), Value::Null);
            }"""),
]

COMPILE_RE = re.compile(r"could not compile|^error\[E|^error: could not", re.M)
RAN_RE = re.compile(r"Summary .* [1-9][0-9]* tests? run", re.M)
NO_TESTS_RE = re.compile(r"no tests to run")
FAIL_RE = re.compile(r"^\s+FAIL \[", re.M)
FAIL_LINE_RE = re.compile(r"^\s+FAIL \[.*$", re.M)

not_caught = []


def md5_of(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def script_error(name, reason):
    """A run that cannot judge the plant: restore, say so, stop."""
    restore()
    print(f"SCRIPT ERROR: {name} {reason}")
    sys.exit(2)


def run_tests():
    run = subprocess.run(
        ["cargo", "nextest", "run", "--retries", "0",
         "-p", "flowtilla-server",
         "--test", "metrics_tm10_corpus", "--test", "metrics_tm10"],
        cwd=root, capture_output=True, text=True,
    )
    return run.returncode, run.stdout + run.stderr


def judge(name, log, code):
    """The one judging rule. Returns True when the plant was caught."""
    if COMPILE_RE.search(log):
        script_error(name, "did not compile")
    if not RAN_RE.search(log) or NO_TESTS_RE.search(log):
        script_error(name, "ran no tests")
    if code == 0:
        print(f"{name} NOT CAUGHT")
        not_caught.append(name)
        return False
    fails = FAIL_LINE_RE.findall(log)
    if not fails:
        script_error(name, "failed with no named test")
    print(f"{name} caught by:")
    for line in sorted(set(fails)):
        print(line)
    return True


original_md5 = md5_of(src)
print(f"assemble.rs md5 before plants: {original_md5}")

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
        script_error(name, f"anchor found {count} times, not exactly 1")
    src.write_text(text.replace(old, new), encoding="utf-8")
    if md5_of(src) == original_md5:
        script_error(name, "anchor changed nothing (md5 unchanged)")
    code, log = run_tests()
    (plants_dir / f"{name}.log").write_text(log, encoding="utf-8")
    judge(name, log, code)
    shutil.copyfile(orig, src)  # restore from the copy, never from git

final_md5 = md5_of(src)
print(f"assemble.rs md5 after plants:  {final_md5}")
if final_md5 != original_md5:
    print("MD5 MISMATCH - the file was not restored")
    sys.exit(1)
if not_caught:
    print(f"plants not caught: {', '.join(not_caught)}")
    sys.exit(1)
print("all plants caught and assemble.rs restored")
PY