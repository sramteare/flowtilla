#!/usr/bin/env python3
"""Golden expectations for the captured live request shapes (lane D, LD8).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/ld8_fixtures.py

For every captured request body in
`crates/flowtilla-api/tests/data/anthropic/live` and
`crates/flowtilla-api/tests/data/responses/live` (every `*.json` but `expected.json`), runs the
REAL Python translation the route runs - the very functions `tools/ld1_fixtures.py` and
`tools/ld3_fixtures.py` record, imported from those files and called unchanged, never copied -
and writes the outcome next to the requests:

    crates/flowtilla-api/tests/data/anthropic/live/expected.json
    crates/flowtilla-api/tests/data/responses/live/expected.json

    {"files": {"<file stem>": <recorded case>, ...}}

The entry's key and its `name` are the capture's file stem - the file name without its
`.json` extension - because the leak check scans these files too and a recorded `.json`
would read as a dotted name.

The Anthropic half records `ld1.record`: every step of basalt @ 0db0a4faa `serve/handler.py`
1591-1610 `_anthropic` up to `_open_live`, in the order the handler runs it - `anthropic_to_messages`
for `think_unasked` true and false, `tool_choice_of`, `forced_call`, `_checked_max_tokens`,
`anthropic_format` plus the grammar gate rewrite, `grammar_spec`, the reasoning budget, the sampling,
the logprobs and the stop - each `{"error": <ValueError text>}` or `{"value": ...}`. The Responses
half records `ld3.run_case`: `check_request`, `input_messages` (with the `_call_id`s read before the
pop), `request_tools`, `forced_call`, `template_kwargs`, `text_format`, `requested_logprobs`, the
route's own `first_error` (serve/handler.py 1243-1306) and the `rust_differs` mark `marks_for`
computes. The recorded outcome is either the translation or the first refusal, exactly as Python
answers it.

Deterministic: the same tree and the same request bodies answer the same bytes twice. The files are
walked in sorted order, the recordings are the pure functions' own, and the JSON keeps the insertion
order of every mapping - the Responses `names` map is order-sensitive (the Rust test zips it against
the translation's name map), so the keys are never sorted; the order comes from the sorted walk and
the request bodies alone.

Regenerate, never edit by hand:  BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/ld8_fixtures.py
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/ld8_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/ld8_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[0]


def _load(name: str):
    """One of the LD1/LD3 generators as a module, so its recording functions run unchanged.

    Loading executes the module's own top: each names `$BASALT_REF` itself, puts the reference tree
    on `sys.path` and imports `serve.*`. Neither runs its `main()` under a module name, so only the
    recording functions are reused - `ld1.record` for the messages route, `ld3.run_case` for the
    Responses route - and nothing of theirs is re-implemented here."""
    path = TOOLS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        sys.exit(f"tools/ld8_fixtures.py cannot load {path} as a module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ld1 = _load("ld1_fixtures")
ld3 = _load("ld3_fixtures")

LIVE = REPO / "crates/flowtilla-api/tests/data"
ANTHROPIC = LIVE / "anthropic/live"
RESPONSES = LIVE / "responses/live"
EXPECTED = "expected.json"


def live_requests(directory: Path) -> dict[str, dict]:
    """The captured request bodies of one API, by file stem, in sorted order.

    The stem - the file name without its `.json` extension - is the entry's key and
    name: a recorded key or name carrying the extension would read as a dotted
    name to `logs/tmp/ld8/leakcheck.sh`, and the expectations are scanned by it
    too. [`EXPECTED`] itself is not a captured request."""
    if not directory.is_dir():
        sys.exit(f"{directory}: no such directory")
    requests = {}
    for path in sorted(directory.iterdir()):
        if path.suffix != ".json" or path.name == EXPECTED:
            continue
        requests[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return requests


def summarize(kind: str, name: str, case: dict) -> str:
    """What the recording says about one request: the refusal's text or `translated`."""
    if kind == "anthropic":
        for step in ("on", "off", "forced", "max_tokens", "format", "grammar", "budget",
                     "sampling", "logprobs", "stop"):
            error = case[step].get("error")
            if error:
                return f"refused at {step}: {error}"
        return "translated"
    first = case["first_error"]
    if first is not None:
        return f"refused: {first['message']} (param {first['param']})"
    return "translated"


def record(requests: dict[str, dict], translate) -> dict[str, dict]:
    """One recorded outcome per request, by file stem."""
    return {name: translate(name, req) for name, req in requests.items()}


def main() -> int:
    halves = [
        ("anthropic", ANTHROPIC, lambda name, req: ld1.record(name, req)),
        ("responses", RESPONSES, lambda name, req: ld3.run_case(name, req)),
    ]
    for kind, directory, translate in halves:
        requests = live_requests(directory)
        if not requests:
            sys.exit(f"{directory}: no captured requests to record")
        cases = record(requests, translate)
        out = directory / EXPECTED
        out.write_text(json.dumps({"files": cases}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{out}: {len(cases)} entries")
        for name, case in cases.items():
            print(f"  {name}: {summarize(kind, name, case)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
