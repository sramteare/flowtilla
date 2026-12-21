#!/usr/bin/env python3
"""Golden fixtures: the `Mistral5` dialect's attributes and pure functions (basalt v0.10.0).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must name
the Basalt v0.10.0 checkout (the one with `.venv/bin/python`). There is no default path - the
tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/mistral5_dialect_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk (exit 1 on a
difference); regenerate, never edit by hand. Every value is read from Python (`dialect_for`),
never typed: the special-token texts in the `literal_tags` controls come from the
`serve.models.mistral5` module's own constants.
"""

import argparse
import json
import os
import subprocess
import sys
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
        f"tools/mistral5_dialect_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the Basalt v0.10.0 checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/mistral5_dialect_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.models import dialect_for
from serve.models import mistral5 as mistral5_module

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/mistral5/dialect_corpus.json"
REL_SCRIPT = "tools/mistral5_dialect_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/mistral5_dialect_fixtures.py"

# `DialectSpec`'s fields, in `crates/flowtilla-engine/src/dialect_spec.rs` order.
SPEC_FIELDS = (
    "name",
    "stop_texts",
    "reasoning_close",
    "reasoning_wrap_up",
    "answer_lead",
    "reasoning_ban",
    "forced_call_ends_reply",
    "nothink_lead",
    "call_newlines",
    "thinks_in_blocks",
    "minimal_effort",
    "image_pad",
    "image_start",
    "video_pad",
    "video_marker",
    "video_max_tokens",
    "vision_layers_key",
    "marked_controls",
)


def build_spec(d):
    record = {}
    for field in SPEC_FIELDS:
        value = getattr(d, field)
        if field in ("stop_texts", "marked_controls"):
            record[field] = list(value)
        else:
            record[field] = value
    record["caps"] = dict(d.caps)
    record["none_effort"] = d.none_effort
    record["in_engine_vision"] = d.in_engine_vision
    record["uses_template_source"] = d.uses_template_source
    record["template_source"] = d.template("").source
    return record


def build_effort_level(d):
    cases = []
    for level in ["minimal", "low", "medium", "high", "xhigh", "max", "none", "", "LOW", "bogus"]:
        cases.append({"input": level, "output": d.effort_level(level)})
    for level in [7, 0]:
        try:
            d.effort_level(level)
        except ValueError as exc:
            cases.append({"input": level, "error": str(exc)})
        else:  # pragma: no cover - Python raises for every int
            cases.append({"input": level, "output": None})
    return cases


def build_format_kwargs(d):
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    cases = []
    for response_format in [
        None,
        "text",
        {},
        {"type": "text"},
        {"type": "json_object"},
        {"type": "json_schema", "json_schema": {"schema": schema}},
        {"type": "json_schema", "json_schema": {}},
        {"type": "json_schema"},
    ]:
        try:
            cases.append({"input": response_format, "output": d.format_kwargs(response_format)})
        except Exception as exc:
            cases.append({"input": response_format, "error": type(exc).__name__})
    return cases


def build_forced_opening(d):
    return [
        {"input": name, "output": d.forced_opening(name)}
        for name in [None, "", "get_weather", "na\u00efve fn"]
    ]


def build_literal_tags(d):
    controls = [
        mistral5_module.THINK,
        mistral5_module.THINK_END,
        mistral5_module.CALL,
        mistral5_module.ARGS,
        mistral5_module.EOS,
        mistral5_module.INST,
    ]
    cases = []
    for control_list in [[], controls]:
        tags = d.literal_tags(control_list)
        cases.append({"controls": list(control_list),
                      "output": [[text, ord(mark)] for text, mark in tags.items()]})
    return cases


def build_vision_check(d):
    def vision_check(vision, meta):
        # serve/engine/modelfile.py: the in-engine vision check, verbatim
        # except the dialect is the one under test, `d`, not `dialect_for`.
        if vision and d.in_engine_vision:
            if vision != "dynamic":
                raise ValueError(f"this model's images are encoded in the engine: --vision dynamic, not {vision}")
            if d.vision_layers_key:
                if not (meta.get("gguf_kv") or {}).get(d.vision_layers_key):
                    raise ValueError("this model file has no image encoder; drop --vision")

    key = d.vision_layers_key
    metas = [
        {},
        {"gguf_kv": None},
        {"gguf_kv": {}},
        {"gguf_kv": {key: 0}},
        {"gguf_kv": {key: 30}},
    ]
    cases = []
    for vision in [None, "", "dynamic", "cpu", "0", "off"]:
        for meta in metas:
            try:
                vision_check(vision, meta)
            except ValueError as exc:
                cases.append({"vision": vision, "meta": meta, "result": str(exc)})
            else:
                cases.append({"vision": vision, "meta": meta, "result": "ok"})
    return cases


def header():
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return {"generated_by": REL_SCRIPT, "command": COMMAND, "basalt_commit": commit}


def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Golden fixtures: the Mistral5 dialect (basalt v0.10.0).")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    d = dialect_for("mistral5")
    text = dumps({
        "header": header(),
        "spec": build_spec(d),
        "effort_level": build_effort_level(d),
        "format_kwargs": build_format_kwargs(d),
        "forced_opening": build_forced_opening(d),
        "literal_tags": build_literal_tags(d),
        "vision_check": build_vision_check(d),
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
