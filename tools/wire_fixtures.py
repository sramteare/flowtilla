#!/usr/bin/env python3
"""Golden fixtures for the engine wire codec: the exact string `ProcessEngine.sampling_keys` sends.

The Python reference tree is taken from the environment: `$BASALT_REF`, defaulting to
Basalt, tree basalt-slots-live.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/wire_fixtures.py

Writes crates/basalt-engine/tests/fixtures/sampling.json:

    {"entries": [{"name": <str>, "sampling": {...}, "keys": <str>}, ...]}

`keys` is what the Python returns for that `sampling` dict, so `sampling_words` in
crates/basalt-engine/src/sampling.rs has to reproduce it character for character.  The explicit cases put every key
alone on both sides of its send predicate; the last 60 come from random.Random(7).

A request's `logit_bias` reaches the engine with integer ids and float values (`normalize`, serve/api/logit_bias.py),
so a JSON object's string keys are converted here exactly as the server converts them before calling `sampling_keys`.
"""

import json
import os
import random
import sys
from pathlib import Path

_REF = os.environ.get("BASALT_REF")
if not _REF:
    print(f"usage: BASALT_REF=<Basalt checkout> python3 tools/{Path(__file__).name}", file=sys.stderr)
    sys.exit(2)
ROOT = Path(_REF)
sys.path.insert(0, str(ROOT))

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY
from serve.engine.process import ProcessEngine
from serve.prompt import REPLY_KEY

OUT = Path(__file__).resolve().parents[1] / "crates/basalt-engine/tests/fixtures/sampling.json"

# A grammar spec as serve/api/grammar.py:grammar_spec builds it: nested, with spaces inside strings (which the engine
# key escapes as \u0020, since the line is split at spaces).
GRAMMAR = {
    "kind": "json_schema",
    "schema": {
        "type": "object",
        "properties": {"answer": {"type": "string", "description": "the answer so far"}},
        "required": ["answer"],
        "additionalProperties": False,
    },
}
GRAMMAR_TOOLS = {"kind": "tools", "tools": [{"type": "function", "function": {"name": "get weather"}}], "tool_choice": "auto"}


def engine_sampling(sampling: dict) -> dict:
    """`sampling` as the engine sees it: `logit_bias` with the integer ids and float values `normalize` produces."""
    out = dict(sampling)
    bias = out.get(BIAS_KEY)
    if isinstance(bias, dict):
        try:
            out[BIAS_KEY] = {int(k): float(v) for k, v in bias.items()}
        except (TypeError, ValueError):
            pass                      # a key that is not an id: `bias_key` sends nothing, as the Python does
    return out


def keys(sampling: dict) -> str:
    return ProcessEngine.sampling_keys(engine_sampling(sampling))


# Floats whose `repr` is not the shortest human form, so the fixture pins the formatter as well as the predicate.
FLOATS = [0.1, 1 / 3, 0.30000000000000004, 1e-7, 1e16, 1234567890123456789.0, -0.0, 2.5]


def float_cases() -> list:
    """Every float key alone at each awkward value, and each gated float key behind its gate."""
    cases = []
    for key in ("temperature", "top_p", "min_p", "top_a", "tfs", "typical", "xtc_probability", "smoothing_factor",
                "relaxed_drafting"):
        for i, v in enumerate(FLOATS):
            cases.append((f"{key}-float-{i}", {key: v}))
    for i, v in enumerate(FLOATS):
        cases.append((f"xtc-threshold-float-{i}", {"xtc_probability": 0.5, "xtc_threshold": v}))
        cases.append((f"smoothing-curve-float-{i}", {"smoothing_factor": 0.3, "smoothing_curve": v}))
        cases.append((f"dyna-exp-float-{i}", {"dynatemp_min": 0.5, "dynatemp_max": 1.0, "dynatemp_exponent": v}))
    for key, v in (("top_k", 40.0), ("top_k", 2.0), ("seed", 7.0), ("seed", 0.0), ("penalty_last_n", 64.0)):
        extra = {"repetition_penalty": 1.5} if key == "penalty_last_n" else {}
        extra[key] = v
        cases.append((f"{key}-whole-float", extra))
    return cases


def explicit() -> list:
    """Every key alone, on both sides of its predicate, plus the pairs that gate a key on another."""
    cases = float_cases()

    def add(name, sampling):
        cases.append((name, sampling))

    # temperature: absent and 0 are greedy and not sent; anything > 0 is
    add("temperature-absent", {})
    add("temperature-0", {"temperature": 0})
    add("temperature-0.0", {"temperature": 0.0})
    add("temperature-0.7", {"temperature": 0.7})
    add("temperature-1", {"temperature": 1})
    add("temperature-negative", {"temperature": -0.5})
    # top_p: any number is sent, 0 and 1 included
    add("top-p-0", {"top_p": 0})
    add("top-p-0.95", {"top_p": 0.95})
    add("top-p-1", {"top_p": 1})
    # top_k and seed: only a whole number is sent
    add("top-k-0", {"top_k": 0})
    add("top-k-3", {"top_k": 3})
    add("top-k-3.5", {"top_k": 3.5})
    add("top-k-negative", {"top_k": -1})
    add("seed-0", {"seed": 0})
    add("seed-42", {"seed": 42})
    add("seed-42.5", {"seed": 42.5})
    add("seed-negative", {"seed": -7})
    # min_p
    add("min-p-0", {"min_p": 0})
    add("min-p-0.05", {"min_p": 0.05})
    # the three penalties: their no-op values are not sent, and a penalty on brings penalty_last_n with it
    add("repetition-1", {"repetition_penalty": 1})
    add("repetition-1.0", {"repetition_penalty": 1.0})
    add("repetition-1.5", {"repetition_penalty": 1.5})
    add("repetition-0.9", {"repetition_penalty": 0.9})
    add("frequency-0", {"frequency_penalty": 0})
    add("frequency-0.5", {"frequency_penalty": 0.5})
    add("frequency-negative", {"frequency_penalty": -0.25})
    add("presence-0", {"presence_penalty": 0})
    add("presence-0.5", {"presence_penalty": 0.5})
    add("presence-negative", {"presence_penalty": -1.0})
    add("penalty-last-n-alone", {"penalty_last_n": 128})
    add("penalty-last-n-with-repeat", {"repetition_penalty": 1.5, "penalty_last_n": 128})
    add("penalty-last-n-zero", {"repetition_penalty": 1.5, "penalty_last_n": 0})
    add("penalty-last-n-float", {"frequency_penalty": 0.5, "penalty_last_n": 64.9})
    add("penalty-last-n-default", {"presence_penalty": 0.5})
    add("penalties-all-three", {
        "repetition_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": -0.3, "penalty_last_n": 32,
    })
    # tfs and typical: only strictly inside (0, 1)
    add("tfs-0", {"tfs": 0})
    add("tfs-1", {"tfs": 1})
    add("tfs-1.0", {"tfs": 1.0})
    add("tfs-0.95", {"tfs": 0.95})
    add("tfs-0.5", {"tfs": 0.5})
    add("typical-0", {"typical": 0})
    add("typical-1", {"typical": 1})
    add("typical-0.5", {"typical": 0.5})
    # top_a: only > 0
    add("top-a-0", {"top_a": 0})
    add("top-a-0.05", {"top_a": 0.05})
    add("top-a-1", {"top_a": 1})
    # xtc: the threshold only travels with a probability above 0
    add("xtc-p-0", {"xtc_probability": 0})
    add("xtc-p-0.5", {"xtc_probability": 0.5})
    add("xtc-t-alone", {"xtc_threshold": 0.9})
    add("xtc-p-with-t-0", {"xtc_probability": 0.5, "xtc_threshold": 0})
    add("xtc-p-with-t", {"xtc_probability": 0.5, "xtc_threshold": 0.9})
    # dynatemp: only when lo and hi differ, and the exponent only with them
    add("dyna-equal", {"dynatemp_min": 0.8, "dynatemp_max": 0.8})
    add("dyna-differ", {"dynatemp_min": 0.5, "dynatemp_max": 1.0})
    add("dyna-differ-exp", {"dynatemp_min": 0.5, "dynatemp_max": 1.0, "dynatemp_exponent": 1.1})
    add("dyna-differ-exp-0", {"dynatemp_min": 0.5, "dynatemp_max": 1.0, "dynatemp_exponent": 0})
    add("dyna-lo-alone", {"dynatemp_min": 0.5})
    add("dyna-hi-alone", {"dynatemp_max": 1.0})
    add("dyna-exp-alone", {"dynatemp_exponent": 1.1})
    # smoothing: the curve only travels with a factor above 0, and then any number of curve (0 included)
    add("sm-f-0", {"smoothing_factor": 0})
    add("sm-f-0.3", {"smoothing_factor": 0.3})
    add("sm-c-alone", {"smoothing_curve": 0.5})
    add("sm-f-with-c-0", {"smoothing_factor": 0.3, "smoothing_curve": 0})
    add("sm-f-with-c", {"smoothing_factor": 0.3, "smoothing_curve": 0.5})
    # relaxed_drafting: false says relax=0, true says nothing, a number is sent as it is (0 is not False)
    add("relax-false", {"relaxed_drafting": False})
    add("relax-true", {"relaxed_drafting": True})
    add("relax-0.5", {"relaxed_drafting": 0.5})
    add("relax-0", {"relaxed_drafting": 0})
    # the grammar and what it gates
    add("grammar-empty", {GRAMMAR_KEY: {}})
    # the numbers and strings inside a grammar key: an int stays an int, a float is its repr, and non-ASCII is escaped
    add("grammar-numbers", {GRAMMAR_KEY: {"n": 2, "f": 2.0, "big": 12345678901234567890, "neg": -7, "z": 0.0}})
    add("grammar-unicode", {GRAMMAR_KEY: {"s": "h\u00e9llo w\u00f6rld \ud83d\ude00", "t": True, "u": None, "l": [1, "x y"]}})
    add("grammar-none", {GRAMMAR_KEY: None})
    add("grammar-object", {GRAMMAR_KEY: {"kind": "json_object"}})
    add("grammar-schema", {GRAMMAR_KEY: GRAMMAR})
    add("grammar-tools", {GRAMMAR_KEY: GRAMMAR_TOOLS})
    add("gprompt-alone", {GPROMPT_KEY: 5})
    add("gprompt-zero", {GPROMPT_KEY: 0, GRAMMAR_KEY: {"kind": "json_object"}})
    add("gprompt-with-grammar", {GPROMPT_KEY: 5, GRAMMAR_KEY: {"kind": "json_object"}})
    add("gprompt-negative", {GPROMPT_KEY: -3, GRAMMAR_KEY: {"kind": "json_object"}})
    # reply: only a positive whole count
    add("reply-0", {REPLY_KEY: 0})
    add("reply-5", {REPLY_KEY: 5})
    add("reply-5.7", {REPLY_KEY: 5.7})
    add("reply-negative", {REPLY_KEY: -2})
    # logit_bias: sorted by id, `%g`, and nothing when a key is not an id
    add("bias-one", {BIAS_KEY: {"5": 0.1}})
    add("bias-several", {BIAS_KEY: {"1000": 0.0001234567, "3": -100.0, "5": 0.1, "0": 1.5}})
    add("bias-empty", {BIAS_KEY: {}})
    add("bias-bad-key", {BIAS_KEY: {"abc": 1.0}})
    add("bias-tiny-and-big", {BIAS_KEY: {"1": 1e-9, "2": 123456789.0, "3": -0.0001234567}})
    # logprobs: 0 asks for the pick alone, a negative count or a bool nothing
    add("logprobs-0", {LOGPROBS_KEY: 0})
    add("logprobs-5", {LOGPROBS_KEY: 5})
    add("logprobs-negative", {LOGPROBS_KEY: -1})
    add("logprobs-true", {LOGPROBS_KEY: True})
    # the projection vector
    add("cvec-true", {"experimental_speed_projection": True})
    add("cvec-false", {"experimental_speed_projection": False})
    add("cvec-not-a-bool", {"experimental_speed_projection": 1})
    # several at once, to pin the order sampling_keys writes them in
    add("everything", {
        "temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05,
        "repetition_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": 0.3, "penalty_last_n": 64,
        "seed": 1234, "tfs": 0.95, "typical": 0.5, "top_a": 0.1,
        "xtc_probability": 0.5, "xtc_threshold": 0.9,
        "dynatemp_min": 0.5, "dynatemp_max": 1.0, "dynatemp_exponent": 1.1,
        "smoothing_factor": 0.3, "smoothing_curve": 0.5, "relaxed_drafting": False,
        GRAMMAR_KEY: {"kind": "json_object"}, GPROMPT_KEY: 3, REPLY_KEY: 2,
        BIAS_KEY: {"7": -100.0, "2": 0.25}, LOGPROBS_KEY: 5,
        "experimental_speed_projection": True,
    })
    add("no-ops", {
        "temperature": 0, "top_k": 3.5, "repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0,
        "seed": 4.5, "tfs": 1, "typical": 0, "top_a": 0, "xtc_probability": 0, "xtc_threshold": 0.9,
        "dynatemp_min": 1, "dynatemp_max": 1, "smoothing_factor": 0, "relaxed_drafting": True,
        GRAMMAR_KEY: {}, GPROMPT_KEY: 4, REPLY_KEY: 0, BIAS_KEY: {}, LOGPROBS_KEY: -1,
    })
    return cases


# The pool the random combinations draw from: each value sits on or near a predicate boundary, and none is a bool in
# a numeric key (`_number` refuses one, and the Rust side has no bool to put there).
POOL = {
    "temperature": [0, 0.7, 1.5, -0.2],
    "top_p": [0, 0.9, 1.0],
    "top_k": [0, 1, 40, 2.5],
    "min_p": [0, 0.05, 0.5],
    "repetition_penalty": [1, 1.1, 0.8],
    "frequency_penalty": [0, 0.5, -1.0],
    "presence_penalty": [0, -0.5, 2.0],
    "penalty_last_n": [0, 16, 64, 64.5],
    "seed": [0, 7, 999999, 1.5],
    "tfs": [0, 0.95, 1.0],
    "typical": [0, 0.5, 1],
    "top_a": [0, 0.05, 1.0],
    "xtc_probability": [0, 0.3, 1.0],
    "xtc_threshold": [0, 0.9],
    "dynatemp_min": [0.5, 1.0],
    "dynatemp_max": [0.5, 1.0, 2.0],
    "dynatemp_exponent": [0, 1.1],
    "smoothing_factor": [0, 0.3, 1.0],
    "smoothing_curve": [0, 0.5],
    "relaxed_drafting": [False, True, 0, 0.5],
    GRAMMAR_KEY: [{}, {"kind": "json_object"}, GRAMMAR],
    GPROMPT_KEY: [0, 3, 12],
    REPLY_KEY: [0, 1, 9],
    BIAS_KEY: [{}, {"4": 0.1}, {"12": -100.0, "1": 0.0001234567}, {"9": 1e-7, "2": 3.5}],
    LOGPROBS_KEY: [0, 5, -1],
    "experimental_speed_projection": [True, False],
}
NUMERIC = [k for k in POOL if k not in (GRAMMAR_KEY, BIAS_KEY, "relaxed_drafting", "experimental_speed_projection")]


def random_cases(n: int = 60) -> list:
    rng = random.Random(7)
    cases = []
    for i in range(n):
        sampling = {}
        for key in rng.sample(list(POOL), rng.randint(1, 8)):
            sampling[key] = rng.choice(POOL[key])
        if "penalty_last_n" in sampling and not (
            sampling.get("repetition_penalty", 1) != 1
            or sampling.get("frequency_penalty", 0) != 0
            or sampling.get("presence_penalty", 0) != 0
        ):
            sampling.pop("penalty_last_n")            # a window with no penalty on is never sent
        cases.append((f"random-{i}", sampling))
    return cases


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    explicit_cases, random_cases_list = explicit(), random_cases()
    assert len(explicit_cases) >= 150, f"only {len(explicit_cases)} explicit cases"
    assert len(random_cases_list) >= 60, f"only {len(random_cases_list)} random cases"
    cases = explicit_cases + random_cases_list
    entries = []
    seen = set()
    for name, sampling in cases:
        got = keys(sampling)
        blob = json.dumps(sampling, sort_keys=True)
        if blob in seen:
            continue
        seen.add(blob)
        entries.append({"name": name, "sampling": sampling, "keys": got})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"entries": entries}, indent=1) + "\n", encoding="utf-8")
    print(f"{OUT}: {len(entries)} entries ({len(explicit_cases)} explicit, {len(cases) - len(explicit_cases)} random)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())