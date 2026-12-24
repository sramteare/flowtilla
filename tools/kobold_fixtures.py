#!/usr/bin/env python3
"""Golden fixtures: the Python Basalt answers for the KoboldCpp routes.

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.7.1-70 checkout (the one with `.venv/bin/python`). There is no default path - the
tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/kobold_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every answer and route value is read from Python,
never typed.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/kobold_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.7.1-70 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/kobold_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.config import PENALTY_WINDOW_MAX
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-server/tests/data/kobold/answers.json"
REL_SCRIPT = "tools/kobold_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/kobold_fixtures.py"

SCRIPT = "Once upon a time, in a village STOP BY THE WELL, there lived a cat."
UNICODE = "Caf\u00e9 \u2615 \U0001d11e \x7f end."
STOP = "STOP BY THE WELL"
ON = {"more_samplers": True, "gbnf_grammar": True}
OFF = {}
GEN = "/api/v1/generate"
STREAM = "/api/extra/generate/stream"
COUNT = "/api/extra/tokencount"
BASE = {"prompt": "Tell me a story.", "max_length": 256}


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def run_case(case):
    tok = ByteTokenizer()
    engine = ResidentEngine(tok)
    engine.reply = MockEngine(tok, case["script"], max_context=4096)
    template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
    svc = Service(engine, tok, template, **case["flags"])
    httpd = serve(svc, port=0)
    try:
        port = httpd.server_address[1]
        del engine.reply.requests[:]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{case['path']}",
            data=json.dumps(case["body"]).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                status = response.status
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            status = error.code
            raw = error.read().decode("utf-8")
        if case["path"] == STREAM and status == 200:
            answer = [
                "[DONE]" if block[len("data: "):] == "[DONE]" else json.loads(block[len("data: "):])
                for block in raw.split("\n\n")
                if block.startswith("data: ")
            ]
        else:
            try:
                answer = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                answer = raw
        requests = engine.reply.requests
        if requests:
            ids, sampling = requests[-1]
            engine_answer = {"prompt": tok.decode(ids), "sampling": sampling}
        else:
            engine_answer = None
        return {
            "name": case["name"],
            "path": case["path"],
            "flags": case["flags"],
            "body": case["body"],
            "script": case["script"],
            "status": status,
            "answer": answer,
            "raw": raw,
            "engine": engine_answer,
        }
    finally:
        httpd.shutdown()
        httpd.server_close()
        engine.close()


def make_case(name, path, flags, extra=None, exact=False, script=None):
    if exact:
        body = extra if extra is not None else {}
    else:
        body = {**BASE, **(extra or {})}
    return {"name": name, "path": path, "flags": flags, "body": body, "script": script or SCRIPT}


CASES = [
    make_case("g_basic", GEN, ON, {"max_length": 8, "temperature": 0.7, "rep_pen": 1.1, "rep_pen_range": 512, "sampler_seed": 7}),
    make_case("g_range0", GEN, ON, {"rep_pen": 1.1, "rep_pen_range": 0}),
    make_case("g_range0_pen_one", GEN, ON, {"rep_pen": 1.0, "rep_pen_range": 0}),
    make_case("g_range0_no_pen", GEN, ON, {"rep_pen_range": 0}),
    make_case("g_stop_default", GEN, ON, {"stop_sequence": ["NO SUCH STRING", STOP]}),
    make_case("g_stop_trim_true", GEN, ON, {"stop_sequence": ["NO SUCH STRING", STOP], "trim_stop": True}),
    make_case("g_stop_trim_false", GEN, ON, {"stop_sequence": [STOP], "trim_stop": False}),
    make_case("g_trim_false_no_hit", GEN, ON, {"stop_sequence": ["NO SUCH STRING"], "trim_stop": False}),
    make_case("g_stop_partial", GEN, ON, {"stop_sequence": ["cat. The end"]}),
    make_case("g_stop_empty", GEN, ON, {"stop_sequence": []}),
    make_case("g_stop_null", GEN, ON, {"stop_sequence": None}),
    make_case("g_stop_string", GEN, ON, {"stop_sequence": "STOP"}),
    make_case("g_stop_int_item", GEN, ON, {"stop_sequence": [5]}),
    make_case("g_stop_five", GEN, ON, {"stop_sequence": ["a", "b", "c", "d", "e"]}),
    make_case("g_stop_empty_item", GEN, ON, {"stop_sequence": ["", STOP]}),
    make_case("g_trim_yes", GEN, ON, {"trim_stop": "yes"}),
    make_case("g_trim_null", GEN, ON, {"trim_stop": None}),
    make_case("g_horde", GEN, ON, {"top_a": 0.2, "tfs": 0.9, "typical": 0.8, "xtc_probability": 0.3, "xtc_threshold": 0.1, "top_k": 20, "temperature": 0.7, "dynatemp_range": 0.3, "smoothing_factor": 0.2, "smoothing_curve": 1.5}),
    make_case("g_order_enum", GEN, ON, {"sampler_order": [6, 0, 1, 3, 4, 2, 5]}),
    make_case("g_order_names", GEN, ON, {"sampler_order": ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"]}),
    make_case("g_orders_enum", GEN, ON, {"samplers_order": [6, 0, 1, 3, 4, 2, 5]}),
    make_case("g_orders_names", GEN, ON, {"samplers_order": ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"]}),
    make_case("g_order_bad_1", GEN, ON, {"sampler_order": [0, 6, 1, 3, 4, 2, 5]}),
    make_case("g_order_bad_2", GEN, ON, {"sampler_order": ["top_k", "rep_pen", "top_a", "tfs", "typical", "top_p", "temp"]}),
    make_case("g_order_bad_3", GEN, ON, {"sampler_order": [6, 0, 1, 2, 3, 4, 5]}),
    make_case("g_order_bad_4", GEN, ON, {"sampler_order": [6, 0]}),
    make_case("g_order_bad_5", GEN, ON, {"sampler_order": "6,0,1,3,4,2,5"}),
    make_case("g_order_both", GEN, ON, {"samplers_order": [6, 0, 1, 3, 4, 2, 5], "sampler_order": [6, 0]}),
    make_case("g_mirostat_1", GEN, ON, {"mirostat": 1}),
    make_case("g_mirostat_2", GEN, ON, {"mirostat": 2}),
    make_case("g_mirostat_0", GEN, ON, {"mirostat": 0}),
    make_case("g_dynatemp_crossed", GEN, ON, {"dynatemp_min": 1.5, "dynatemp_max": 0.5}),
    make_case("g_temperature_bad", GEN, ON, {"temperature": -1}),
    make_case("g_rep_pen_bad", GEN, ON, {"rep_pen": 0}),
    make_case("g_rep_pen_range_bad", GEN, ON, {"rep_pen_range": 5000}),
    make_case("g_sampler_seed_bad", GEN, ON, {"sampler_seed": "x"}),
    make_case("g_max_3", GEN, ON, {"max_length": 3}),
    make_case("g_max_float", GEN, ON, {"max_length": 3.9}),
    make_case("g_max_string", GEN, ON, {"max_length": "3"}),
    make_case("g_max_word", GEN, ON, {"max_length": "abc"}),
    make_case("g_max_true", GEN, ON, {"max_length": True}),
    make_case("g_max_negative", GEN, ON, {"max_length": -5}),
    make_case("g_max_null", GEN, ON, {"max_length": None}),
    make_case("g_grammar", GEN, ON, {"grammar": "root ::= \"yes\""}),
    make_case("g_grammar_schema", GEN, ON, {"grammar_schema": {"type": "object"}}),
    make_case("g_model_other", GEN, ON, {"model": "nope"}),
    make_case("g_prompt_missing", GEN, ON, {"max_length": 8}, exact=True),
    make_case("g_prompt_int", GEN, ON, {"prompt": 5, "max_length": 8}, exact=True),
    make_case("g_prompt_list", GEN, ON, {"prompt": ["Hi"], "max_length": 8}, exact=True),
    make_case("g_unicode", GEN, ON, {"prompt": "Hi", "max_length": 80}, exact=True, script=UNICODE),
    make_case("off_tfs", GEN, OFF, {"tfs": 0.9}),
    make_case("off_dynatemp", GEN, OFF, {"dynatemp_min": 0.5, "dynatemp_max": 1.5}),
    make_case("off_grammar", GEN, OFF, {"grammar": "root ::= \"yes\""}),
    make_case("off_plain", GEN, OFF, {"rep_pen": 1.1, "temperature": 0.7}),
    make_case("off_neutral", GEN, OFF, {"tfs": 1.0, "typical": 1.0, "top_a": 0.0, "xtc_probability": 0.0, "smoothing_factor": 0.0}),
    make_case("s_plain", STREAM, ON),
    make_case("s_max3", STREAM, ON, {"max_length": 3}),
    make_case("s_stop", STREAM, ON, {"stop_sequence": [STOP]}),
    make_case("s_stop_trim_false", STREAM, ON, {"stop_sequence": [STOP], "trim_stop": False}),
    make_case("s_stop_int_item", STREAM, ON, {"stop_sequence": [5]}),
    make_case("s_stop_five", STREAM, ON, {"stop_sequence": ["a", "b", "c", "d", "e"]}),
    make_case("s_trim_yes", STREAM, ON, {"trim_stop": "yes"}),
    make_case("s_prompt_missing", STREAM, ON, {"max_length": 8}, exact=True),
    make_case("s_order_bad", STREAM, ON, {"sampler_order": [6, 0]}),
    make_case("s_unicode", STREAM, ON, {"prompt": "Hi", "max_length": 80}, exact=True, script=UNICODE),
    make_case("t_prompt", COUNT, ON, {"prompt": "Tell me a story."}, exact=True),
    make_case("t_empty", COUNT, ON, {"prompt": ""}, exact=True),
    make_case("t_missing", COUNT, ON, {}, exact=True),
    make_case("t_int", COUNT, ON, {"prompt": 5}, exact=True),
    make_case("t_model", COUNT, ON, {"prompt": "Hi", "model": "nope"}, exact=True),
]


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: Kobold routes (basalt v0.7.1-70).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    text = dumps({
        "header": header(),
        "python_version": platform.python_version(),
        "constants": {"SCRIPT": SCRIPT, "STOP": STOP, "PENALTY_WINDOW_MAX": PENALTY_WINDOW_MAX},
        "cases": [run_case(case) for case in CASES],
    })
    if args.check:
        try:
            on_disk = OUT.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {OUT}")
        if on_disk != text:
            sys.exit(f"--check: {OUT} differs from the regenerated fixtures")
        print("--check: file matches")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
