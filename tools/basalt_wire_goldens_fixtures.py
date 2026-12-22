#!/usr/bin/env python3
"""Generate the Basalt wire golden files by CALLING the Python reference.

Never re-implements Basalt logic: every expected value comes from a call into the
reference tree (serve.engine.process and the serve.api key functions it uses).

Usage:
  BASALT/.venv/bin/python -I tools/basalt_wire_goldens_fixtures.py --basalt BASALT [--check]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "crates/flowtilla-engine/tests/data/basalt"
GEN_REL = "tools/basalt_wire_goldens_fixtures.py"
COMMAND = (
    "BASALT/.venv/bin/python -I "
    "tools/basalt_wire_goldens_fixtures.py "
    "--basalt BASALT [--check]"
)

SAMPLING_FIXTURES = os.path.join(
    REPO, "prototype", "basalt-engine", "tests", "fixtures", "sampling.json"
)
PYFMT_FIXTURES = os.path.join(REPO, "prototype", "basalt-pyfmt", "tests", "fixtures.json")
LINES_RS = os.path.join(REPO, "prototype", "basalt-engine", "tests", "lines.rs")

PRIOR_LAST = {
    "generated": 7,
    "prompt_tokens": 30,
    "prompt_ms": 5.0,
    "decode_ms": 9.0,
    "finish": "length",
    "drafts_accepted": 1,
    "drafts_offered": 2,
    "windows": 3,
    "hits": 4,
    "lookups": 5,
    "offloaded": 6,
    "reused": 8,
}


def render(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=False) + "\n"


def bits_of(x):
    return int.from_bytes(struct.pack("<d", x), "little")


def float_of_bits(bits):
    return struct.unpack("<d", int(bits).to_bytes(8, "little"))[0]


def load_rs_lines():
    """The DONE/BDONE lines captured in lines.rs:55-125, as (line-number, text)."""
    with open(LINES_RS, encoding="utf-8") as fh:
        all_lines = fh.readlines()
    found = []
    for n, text in enumerate(all_lines[54:125], start=55):
        for line in re.findall(r'"((?:DONE|BDONE)[^"\n]*)"', text):
            found.append((n, line))
    return found


class Gen:
    def __init__(self, basalt):
        self.basalt = basalt
        self.commit = subprocess.run(
            ["git", "-C", basalt, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        sys.path.insert(0, basalt)
        from serve.engine.process import (
            BIAS_KEY,
            GPROMPT_KEY,
            GRAMMAR_KEY,
            LOGPROBS_KEY,
            REPLY_KEY,
            ProcessEngine,
        )

        self.ProcessEngine = ProcessEngine
        self.BIAS_KEY = BIAS_KEY
        self.GPROMPT_KEY = GPROMPT_KEY
        self.GRAMMAR_KEY = GRAMMAR_KEY
        self.LOGPROBS_KEY = LOGPROBS_KEY
        self.REPLY_KEY = REPLY_KEY

    def header(self, sources):
        return {
            "generated_by": GEN_REL,
            "command": COMMAND,
            "basalt_commit": self.commit,
            "sources": sources,
        }

    # ------------------------------------------------ sampling_keys.json

    def gen_sampling_keys(self):
        pe = self.ProcessEngine
        cases = []

        def bias_as_fed(value):
            if isinstance(value, dict) and all(
                (isinstance(k, int) and not isinstance(k, bool))
                or (isinstance(k, str) and k.isascii() and k.isdigit())
                for k in value
            ) and all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                for v in value.values()
            ):
                return {int(k): float(v) for k, v in value.items()}
            return value

        def typed(v):
            if isinstance(v, bool):
                return ["bool", v]
            if isinstance(v, int):
                return ["int", str(v)]
            if isinstance(v, float):
                return ["float", repr(v)]
            if isinstance(v, str):
                return ["str", v]
            if v is None:
                return ["null"]
            if isinstance(v, dict):
                return ["map", [[str(k), typed(val)] for k, val in v.items()]]
            if isinstance(v, list):
                return ["list", [typed(x) for x in v]]
            raise TypeError(f"unsupported type: {type(v).__name__}")

        def add(name, source, sampling):
            fed = dict(sampling)
            if self.BIAS_KEY in fed:
                fed[self.BIAS_KEY] = bias_as_fed(fed[self.BIAS_KEY])
            typed_fed = [
                [
                    k,
                    (
                        [
                            "json",
                            json.dumps(
                                v,
                                ensure_ascii=False,
                                allow_nan=False,
                                separators=(",", ":"),
                            ),
                        ]
                        if k == self.GRAMMAR_KEY
                        else typed(v)
                    ),
                ]
                for k, v in fed.items()
            ]
            keys = pe.sampling_keys(fed)
            assert isinstance(keys, str)
            cases.append(
                {
                    "name": name,
                    "source": source,
                    "sampling": sampling,
                    "typed": typed_fed,
                    "keys": keys,
                }
            )

        fx_source = "prototype/basalt-engine/tests/fixtures/sampling.json"
        with open(SAMPLING_FIXTURES, encoding="utf-8") as fh:
            entries = json.load(fh)["entries"]
        seen = set()
        for i, entry in enumerate(entries):
            name = entry["name"]
            if name in seen:
                name = f"{name}-{i}"
            seen.add(name)
            add(name, fx_source, entry["sampling"])

        P = "serve/engine/process.py:"

        def t(name, line, sampling):
            add("branch-" + name, P + line, sampling)

        t("temperature-0", "974", {"temperature": 0})
        t("temperature-0.0", "974", {"temperature": 0.0})
        t("temperature-neg-0.0", "974", {"temperature": -0.0})
        t("temperature-absent", "974", {})
        t("temperature-true", "974", {"temperature": True})
        t("temperature-0.7", "974", {"temperature": 0.7})
        t("top-k-40", "980", {"top_k": 40})
        t("top-k-40.0", "980", {"top_k": 40.0})
        t("top-k-40.5", "980", {"top_k": 40.5})
        t("repetition-alone", "986", {"repetition_penalty": 1.5})
        t("repetition-alone-with-last-n", "999", {"repetition_penalty": 1.5, "penalty_last_n": 8})
        t("repetition-1.0", "986", {"repetition_penalty": 1.0})
        t("repetition-1.0-with-last-n", "997", {"repetition_penalty": 1.0, "penalty_last_n": 8})
        t("frequency-alone", "988", {"frequency_penalty": 0.1})
        t("frequency-alone-with-last-n", "999", {"frequency_penalty": 0.1, "penalty_last_n": 8})
        t("presence-alone", "990", {"presence_penalty": 0.1})
        t("presence-alone-with-last-n", "999", {"presence_penalty": 0.1, "penalty_last_n": 8})
        t("penalties-all-three", "991", {"repetition_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": -0.3})
        t("penalties-all-three-with-last-n", "999", {"repetition_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": -0.3, "penalty_last_n": 8})
        t("penalty-last-n-true", "1000", {"repetition_penalty": 1.5, "penalty_last_n": True})
        t("seed-123", "1002", {"seed": 123})
        t("seed-123.0", "1002", {"seed": 123.0})
        t("seed-123.5", "1002", {"seed": 123.5})
        t("tfs-0", "1007", {"tfs": 0})
        t("tfs-0.5", "1007", {"tfs": 0.5})
        t("tfs-1", "1007", {"tfs": 1})
        t("typical-0", "1010", {"typical": 0})
        t("typical-0.5", "1010", {"typical": 0.5})
        t("typical-1", "1010", {"typical": 1})
        t("top-a-0.5", "1013", {"top_a": 0.5})
        t("top-a-0", "1013", {"top_a": 0})
        t("xtc-probability-alone", "1016", {"xtc_probability": 0.1})
        t("xtc-probability-with-threshold", "1019", {"xtc_probability": 0.1, "xtc_threshold": 0.2})
        t("xtc-threshold-alone", "1016", {"xtc_threshold": 0.2})
        t("dynatemp-equal", "1022", {"dynatemp_min": 0.8, "dynatemp_max": 0.8})
        t("dynatemp-equal-exponent", "1022", {"dynatemp_min": 0.8, "dynatemp_max": 0.8, "dynatemp_exponent": 1.2})
        t("dynatemp-differ", "1022", {"dynatemp_min": 0.5, "dynatemp_max": 1.5})
        t("dynatemp-differ-exponent", "1025", {"dynatemp_min": 0.5, "dynatemp_max": 1.5, "dynatemp_exponent": 1.2})
        t("smoothing-factor-alone", "1028", {"smoothing_factor": 0.5})
        t("smoothing-factor-with-curve", "1031", {"smoothing_factor": 0.5, "smoothing_curve": 1.5})
        t("relaxed-drafting-false", "1035", {"relaxed_drafting": False})
        t("relaxed-drafting-0", "1037", {"relaxed_drafting": 0})
        t("relaxed-drafting-0.25", "1037", {"relaxed_drafting": 0.25})
        t("relaxed-drafting-true", "1035", {"relaxed_drafting": True})
        t("speed-projection-true", "1050", {"experimental_speed_projection": True})
        t("speed-projection-false", "1050", {"experimental_speed_projection": False})
        t("speed-projection-1", "1050", {"experimental_speed_projection": 1})
        t("grammar-json-object", "1039", {self.GRAMMAR_KEY: {"kind": "json_object"}})
        t("gprompt-with-grammar", "1040", {self.GRAMMAR_KEY: {"kind": "json_object"}, self.GPROMPT_KEY: 7})
        t("reply-7", "1041", {self.REPLY_KEY: 7})
        t("logit-bias", "1043", {self.BIAS_KEY: {7: -100.0, 2: 0.25}})
        t("logit-bias-non-number-fed-as-strings", "1043", {self.BIAS_KEY: {"5": "x"}})
        t("logit-bias-empty", "1043", {self.BIAS_KEY: {}})
        t("logprobs-4", "1044", {self.LOGPROBS_KEY: 4})
        t(
            "all-keys",
            "968-1044",
            {
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0.05,
                "repetition_penalty": 1.1,
                "frequency_penalty": 0.2,
                "presence_penalty": 0.3,
                "penalty_last_n": 16,
                "seed": 4242,
                "tfs": 0.9,
                "typical": 0.6,
                "top_a": 0.2,
                "xtc_probability": 0.1,
                "xtc_threshold": 0.2,
                "dynatemp_min": 0.5,
                "dynatemp_max": 1.5,
                "dynatemp_exponent": 1.2,
                "smoothing_factor": 0.5,
                "smoothing_curve": 1.5,
                "relaxed_drafting": 0.25,
                self.GRAMMAR_KEY: {"kind": "json_object"},
                self.GPROMPT_KEY: 7,
                self.REPLY_KEY: 7,
                self.BIAS_KEY: {7: -100.0, 2: 0.25},
                self.LOGPROBS_KEY: 4,
                "experimental_speed_projection": True,
            },
        )

        names = [c["name"] for c in cases]
        assert len(names) == len(set(names)), "duplicate case name"
        sources = [
            "serve/engine/process.py:968-1050",
            "prototype/basalt-engine/tests/fixtures/sampling.json",
            "serve/api/grammar.py:1-90",
            "serve/api/logit_bias.py",
            "serve/api/logprobs.py",
        ]
        header = self.header(sources)
        header["input_rules"] = [
            "_logit_bias: the generator converts the map (before calling the reference) to "
            "{int(key): float(value)} only "
            "when every key is an int or an ASCII digit string and every value is a non-bool "
            "number; otherwise the map is fed unchanged, with string keys "
            "(serve/api/logit_bias.py:11-41)",
            "typed: the fed dict (after the _logit_bias conversion) in key order, each value "
            "tagged: bool, int (decimal text), float (Python repr text), str, null, map "
            "(a list of [key, value] pairs), list; _grammar is "
            "[\"json\", compact json.dumps text with ensure_ascii=False], which is what the "
            "Rust side receives as GenRequest.grammar",
        ]
        return {"header": header, "cases": cases}

    # ------------------------------------------------ pyfmt.json

    def gen_pyfmt(self):
        source = (
            'serve/engine/process.py:968-1040 (f"{float(x)!r}"); '
            'serve/api/logit_bias.py:41 (f"{b:g}")'
        )
        cases = []

        def add(name, bits, x):
            cases.append(
                {
                    "name": name,
                    "source": source,
                    "bits": str(bits),
                    "repr": repr(x),
                    "g": format(x, "g"),
                }
            )

        with open(PYFMT_FIXTURES, encoding="utf-8") as fh:
            fixture_bits = [e["bits"] for e in json.load(fh)]
        for i, bits in enumerate(fixture_bits):
            add(f"bits-{i:02d}", bits, float_of_bits(bits))

        extra = [
            ("subnormal-min", 5e-324),
            ("subnormal-max", float.fromhex("0x0.fffffffffffffp-1022")),
            ("max-finite", float.fromhex("0x1.fffffffffffffp+1023")),
            ("1e16", 1e16),
            ("1e-5", 1e-5),
            ("1e-4", 1e-4),
            ("9.999999999999999e15", 9.999999999999999e15),
            ("0.1+0.2", 0.1 + 0.2),
            ("1/3", 1 / 3),
            ("2**53", float(2**53)),
            ("2**53+2", float(2**53 + 2)),
            ("123456789.0", 123456789.0),
            ("1e22", 1e22),
            ("1e23", 1e23),
        ]
        for name, x in extra:
            add(name, bits_of(x), x)
            add(name + "-neg", bits_of(-x), -x)

        names = [c["name"] for c in cases]
        assert len(names) == len(set(names)), "duplicate case name"
        sources = [
            "serve/engine/process.py:968-1040",
            "serve/api/logit_bias.py:41",
            "prototype/basalt-pyfmt/tests/fixtures.json",
        ]
        return {"header": self.header(sources), "cases": cases}

    # ------------------------------------------------ done_lines.json

    def done_case(self, name, source, line):
        case = {"name": name, "source": source, "line": line}
        e = self.ProcessEngine.__new__(self.ProcessEngine)
        try:
            e._parse_done(line)
        except Exception as exc:
            case["error"] = type(exc).__name__
        else:
            case["last"] = e.last
        return case

    def gen_done_lines(self):
        P = "serve/engine/process.py:"
        cases = []
        tail = ["11", "12", "13", "14", "15", "16", "17", "18.5", "19", "20", "21"]
        zeros = ["0", "0", "0", "0", "0", "0", "0", "0.0", "0", "0", "0"]
        for n in range(6, 18):
            tokens = ["DONE", "5", "10", "5.0", "0.4", "stop"] + tail[: n - 6]
            cases.append(self.done_case(f"fields-{n}", P + "753-766", " ".join(tokens)))
            zero_tokens = ["DONE", "5", "10", "5.0", "0.4", "stop"] + zeros[: n - 6]
            cases.append(
                self.done_case(f"fields-{n}-zeros", P + "753-766", " ".join(zero_tokens))
            )
        for n, line in load_rs_lines():
            if line.startswith("DONE"):
                cases.append(
                    self.done_case(
                        f"lines-rs-done-{n}",
                        f"prototype/basalt-engine/tests/lines.rs:{n}",
                        line,
                    )
                )
        cases.append(
            self.done_case(
                "fake-227-cancel",
                "conformance/fake-engine/fake_batch.py:227",
                "DONE 0 12 5.0 0.0 cancel 0 0 0",
            )
        )
        cases.append(
            self.done_case(
                "fake-247",
                "conformance/fake-engine/fake_batch.py:247",
                "DONE 5 12 5.0 50.0 length 0 0 2",
            )
        )
        cases.append(
            self.done_case(
                "fake-247-windows",
                "conformance/fake-engine/fake_batch.py:246-247",
                "DONE 5 12 5.0 50.0 length 0 0 2 0 0 0 0 0.0 10 0 1",
            )
        )
        cases.append(self.done_case("floats-5.0-0.4", P + "753-754", "DONE 5 10 5.0 0.4 stop"))
        cases.append(self.done_case("floats-1500.0-12", P + "753-754", "DONE 20 3000 1500.0 12 length"))
        for fin in ("stop", "length", "cancel"):
            cases.append(self.done_case(f"finish-{fin}", P + "754", f"DONE 5 10 1.0 2.0 {fin}"))
        cases.append(self.done_case("fields-5", P + "754", "DONE 5 10 1.0 2.0"))
        cases.append(self.done_case("not-a-number", P + "753", "DONE x 10 1.0 2.0 stop"))

        names = [c["name"] for c in cases]
        assert len(names) == len(set(names)), "duplicate case name"
        sources = [
            "serve/engine/process.py:750-770",
            "prototype/basalt-engine/tests/lines.rs:55-125",
            "conformance/fake-engine/fake_batch.py:225-250",
        ]
        return {"header": self.header(sources), "cases": cases}

    # ------------------------------------------------ bdone_lines.json

    def bdone_case(self, name, source, line):
        case = {"name": name, "source": source, "line": line, "prior_last": dict(PRIOR_LAST)}
        f = line.split()
        e = self.ProcessEngine.__new__(self.ProcessEngine)
        try:
            slot = int(f[1])
            e.slot_drafts = {}
            e._note_bdone(slot, f)
            entry = e.slot_drafts[slot]
            e.last = dict(PRIOR_LAST)
            e._bdone_last(f)
        except Exception as exc:
            case["slot"] = int(f[1]) if len(f) > 1 and re.fullmatch(r"[+-]?\d+", f[1]) else None
            case["error"] = type(exc).__name__
        else:
            case["slot"] = slot
            case["note_bdone"] = [entry[0], entry[1]]
            case["last"] = e.last
        return case

    def gen_bdone_lines(self):
        P = "serve/engine/process.py:"
        cases = []
        tail = ["31", "32", "33", "34", "35", "36"]
        zeros = ["0", "0", "0", "0", "0", "0"]
        for n in range(5, 12):
            tokens = ["BDONE", "2", "12", "length", "300.0"] + tail[: n - 5]
            cases.append(self.bdone_case(f"fields-{n}", P + "1270-1285", " ".join(tokens)))
            zero_tokens = ["BDONE", "2", "12", "length", "300.0"] + zeros[: n - 5]
            cases.append(
                self.bdone_case(f"fields-{n}-zeros", P + "1270-1285", " ".join(zero_tokens))
            )
        for n, line in load_rs_lines():
            if line.startswith("BDONE"):
                cases.append(
                    self.bdone_case(
                        f"lines-rs-bdone-{n}",
                        f"prototype/basalt-engine/tests/lines.rs:{n}",
                        line,
                    )
                )
        fake = [
            ("fake-129", "BDONE 0 5 length 1.0"),
            ("fake-129-bdone-drafts", "BDONE 0 5 length 1.0 3 10"),
            ("fake-129-draft-counts", "BDONE 0 5 length 1.0 4 8"),
            ("fake-129-windows", "BDONE 0 5 length 1.0 0 0 7"),
            ("fake-129-windows-drafts", "BDONE 0 5 length 1.0 3 10 7"),
        ]
        for name, line in fake:
            cases.append(self.bdone_case(name, "conformance/fake-engine/fake_batch.py:129", line))
        cases.append(self.bdone_case("count-not-a-number", P + "1285", "BDONE 2 ? length 300.0 4 6"))
        cases.append(self.bdone_case("drafts-not-numbers", P + "1279-1280", "BDONE 2 12 length 300.0 x 6 2"))
        cases.append(self.bdone_case("fields-4", P + "1275-1276", "BDONE 2 12 length"))

        names = [c["name"] for c in cases]
        assert len(names) == len(set(names)), "duplicate case name"
        sources = [
            "serve/engine/process.py:1267-1286",
            "prototype/basalt-engine/tests/lines.rs:55-125",
            "conformance/fake-engine/fake_batch.py:100-130",
        ]
        return {"header": self.header(sources), "cases": cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    gen = Gen(os.path.abspath(args.basalt))
    files = {
        "sampling_keys.json": gen.gen_sampling_keys(),
        "pyfmt.json": gen.gen_pyfmt(),
        "done_lines.json": gen.gen_done_lines(),
        "bdone_lines.json": gen.gen_bdone_lines(),
    }

    if args.check:
        bad = []
        for name, obj in files.items():
            want = render(obj)
            path = os.path.join(OUT_DIR, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    got = fh.read()
            except OSError:
                got = None
            if got != want:
                bad.append(os.path.relpath(path, REPO))
        for path in bad:
            print(f"differs: {path}")
        if bad:
            sys.exit(1)
        print("check ok: all files match")
        sys.exit(0)

    for name, obj in files.items():
        text = render(obj)
        with open(os.path.join(OUT_DIR, name), "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {name}: {len(obj['cases'])} cases, {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
