#!/usr/bin/env python3
"""TM13 layer 2: a LIVE `/metrics` capture of the real Python reference against
a LIVE Flowtilla, parsed by `llm-stats`' own code and diffed field by field.

Layer 1 (`drive_pairs.py`) diffs fixtures Python already produced. Layer 2 runs
two LIVE servers and captures what each actually answers on `/metrics`:

  * the Python reference is started the way `tools/live_routes_fixtures.py`
    starts one - a `ProcessEngine` over this repository's
    `conformance/fake-engine/fake_batch.py` behind a patched `subprocess.Popen`,
    a real `Service` over it (model alias `m`), the two start-up pieces
    `serve/server.py` does that `serve()` alone does not (`svc.logs`, and the
    API key - left off here, so no request is refused), then `serve(svc,
    port=0)` (basalt @ 0db0a4faa `serve/handler.py` 1682-1692);
  * Flowtilla is already running - `crates/flowtilla-server/tests/tool_gate.rs`
    boots the real binary over its scripted fake (one eager model, alias `m`, no
    requests) and hands this driver its port.

Both `/metrics` bodies are read over real HTTP, in the JSON branch (the tool's
own `get("/metrics")` reads it as JSON). Each is parsed by `llm-stats`' own
functions over the five families - `counters`, `records`, `load`, `live`,
`engine` - with the type-aware `eq` and the diff reporter imported from the
layer-1 driver `drive_pairs.py` (never copied), and `llm-stats` itself loaded
through the sibling gate's `load_tool` (imported from `tests/tool_gate/drive.py`,
never copied or edited). Every diff names case (the state), model, family and
field with both values.

The tool is read from the tools dir at run time only; it is never edited, copied
or vendored, and `sys.dont_write_bytecode` keeps both the tools dir and this
directory free of caches. The Python reference tree is taken from `$BASALT_REF`
and nowhere else - there is no default path.

usage (under the reference's own interpreter):
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I drive_live.py \\
        --tools-dir DIR --flowtilla-port N [--requests K] --scratch DIR --out FILE
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from typing import NoReturn
from unittest import mock

# The sibling layer-1 driver holds the five families, the type-aware `eq` and
# the diff reporter; the sibling gate's driver holds `load_tool`. Both are
# imported, never copied. `python3 -I` puts neither directory on sys.path, so
# both are added here before the imports; no bytecode is written beside them.
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tool_gate"))

from drive import load_tool  # noqa: E402  (sys.path is set up above)
import drive_pairs  # noqa: E402  (sys.path is set up above)

# The model alias both servers carry, matching the corpus and the tool gate's
# state (one loaded model, alias `m`).
MODEL = "m"

# Bounds: the reference's ring/metrics are read over HTTP until they answer.
WAIT_S = 20.0
POLL_S = 0.05


def fail(message) -> NoReturn:
    print(f"drive_live.py: {message}", file=sys.stderr)
    raise SystemExit(2)


def import_reference():
    """The reference tree's modules, from `$BASALT_REF` and nowhere else.

    The same start-up `tools/live_routes_fixtures.py` does: the tree goes on
    sys.path, its modules are imported, and a missing tree or a missing
    `.venv` is named, never guessed."""
    ref = os.environ.get("BASALT_REF")
    if not ref:
        fail("BASALT_REF is not set: it must name the basalt @ 0db0a4faa checkout")
    if not os.path.isdir(ref):
        fail(f"BASALT_REF={ref} is not a directory")
    venv = os.path.join(ref, ".venv", "bin", "python")
    if not os.path.exists(venv):
        fail(f"{ref}/.venv/bin/python does not exist: BASALT_REF must name the reference checkout")
    if os.path.realpath(sys.executable) != os.path.realpath(venv):
        # Not fatal - the driver only needs the tree importable - but the
        # recipe runs under the reference's own interpreter, so say so.
        print(f"drive_live.py: note: running under {sys.executable}, not the reference's {venv}",
              file=sys.stderr)
    sys.path.insert(0, ref)
    from serve.engine.process import ProcessEngine  # noqa: E402
    from serve.frontend import ChatTemplate  # noqa: E402
    from serve.handler import serve  # noqa: E402
    from serve.service import Service  # noqa: E402
    from serve.util.logbuf import LogBuffer  # noqa: E402
    from serve.util.text import ByteTokenizer  # noqa: E402
    return ProcessEngine, ChatTemplate, Service, LogBuffer, ByteTokenizer, serve, ref


class Reference:
    """The live Python reference of one run: its server, port and HTTP reads.

    Started exactly the way `tools/live_routes_fixtures.py` `Server` starts one
    (the recipe its module doc describes), with the model alias `m` so the state
    matches the corpus and the tool gate."""

    def __init__(self):
        (ProcessEngine, ChatTemplate, Service, LogBuffer, ByteTokenizer, serve, ref) = import_reference()
        repo = os.path.abspath(os.path.join(HERE, "..", ".."))
        fake = os.path.join(repo, "conformance", "fake-engine", "fake_batch.py")
        if not os.path.exists(fake):
            fail(f"the fake engine is missing: {fake}")
        real = subprocess.Popen
        with mock.patch.object(
            subprocess,
            "Popen",
            lambda cmd, **kw: real([sys.executable, fake, *cmd[1:]], **kw),
        ):
            self.engine = ProcessEngine("basalt", ["--max-running", "1"])
        self.svc = Service(
            self.engine,
            ByteTokenizer(),
            ChatTemplate.from_file(os.path.join(ref, "serve", "chat_template.jinja")),
            model_name=MODEL,
        )
        # The two start-up pieces `serve/server.py` does and `serve()` alone does
        # not: the ring (server.py 505) and - left at its default, empty - the
        # API key (server.py 656), so no request of this run is refused.
        self.logs = LogBuffer()
        self.svc.logs = self.logs
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if self.engine is not None:
            self.engine.unload()
            self.engine = None

    def metrics(self):
        """One `GET /metrics` over real HTTP: the body text, JSON branch."""
        deadline = time.monotonic() + WAIT_S
        last = None
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/metrics", timeout=WAIT_S) as answer:
                    return answer.read().decode("utf-8")
            except Exception as e:  # noqa: BLE001 - a not-yet-bound port is retried
                last = e
                time.sleep(POLL_S)
        raise SystemExit(f"the reference's /metrics never answered: {last}")

    def chat(self):
        """One finished chat completion over real HTTP, so the history and the
        totals carry a request: the fake engine answers `ok, done.` deterministically."""
        body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=body.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=WAIT_S) as answer:
            return answer.status, answer.read().decode("utf-8")


def fetch(port):
    """One `GET /metrics` of a live server on `port`, over real HTTP: the body text."""
    deadline = time.monotonic() + WAIT_S
    last = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=WAIT_S) as answer:
                return answer.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001 - a server that is not up yet is retried
            last = e
            time.sleep(POLL_S)
    raise SystemExit(f"the Flowtilla /metrics on port {port} never answered: {last}")


def chat_flowtilla(port):
    """One finished chat completion of the live Flowtilla, over real HTTP."""
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=WAIT_S) as answer:
        return answer.status, answer.read().decode("utf-8")


def wait_requests(read_metrics, count, who):
    """Poll a server's `/metrics` until its `requests` list carries `count`
    records: Flowtilla's telemetry hub records a finished request on its own
    thread, so the record lands a moment after the answer. The bound is [`WAIT_S`]."""
    deadline = time.monotonic() + WAIT_S
    last = None
    while time.monotonic() < deadline:
        text = read_metrics()
        try:
            body = json.loads(text)
        except Exception:  # noqa: BLE001 - a not-yet-ready body is retried
            body = None
        requests = body.get("requests") if isinstance(body, dict) else None
        if isinstance(requests, list) and len(requests) >= count:
            return text
        last = len(requests) if isinstance(requests, list) else None
        time.sleep(POLL_S)
    raise SystemExit(f"{who}'s /metrics never carried {count} request(s) (last count: {last})")


def diff_state(mod, state, model, py_text, ft_text, diffs, errors):
    """One state's diff: both bodies parsed, the five families computed with the
    tool's own functions on each, and compared field by field with the layer-1
    driver's type-aware `eq`. A body that is not JSON, or a family the tool
    raises on, is an error entry, never a crash."""
    try:
        py = json.loads(py_text)
    except Exception as e:  # noqa: BLE001 - a non-JSON body is named
        errors.append(f"{state}: python /metrics is not JSON: {type(e).__name__}: {e}")
        return
    try:
        ft = json.loads(ft_text)
    except Exception as e:  # noqa: BLE001 - a non-JSON body is named
        errors.append(f"{state}: flowtilla /metrics is not JSON: {type(e).__name__}: {e}")
        return
    py_fams = drive_pairs.families(mod, py, model)
    ft_fams = drive_pairs.families(mod, ft, model)
    for family in drive_pairs.FAMILIES:
        for side_name, value in (("python", py_fams[family]), ("flowtilla", ft_fams[family])):
            if drive_pairs.is_error(value):
                errors.append(f"{state}/{family} ({side_name}): {value['error']}")
    for family in drive_pairs.FAMILIES:
        drive_pairs.compare(family, py_fams[family], ft_fams[family], state, model, diffs)


def main():
    ap = argparse.ArgumentParser(description="live /metrics capture and diff (TM13 layer 2)")
    ap.add_argument("--tools-dir", required=True, help="the directory holding llm-stats")
    ap.add_argument("--flowtilla-port", type=int, required=True, help="the live Flowtilla's port")
    ap.add_argument("--requests", type=int, default=0,
                    help="finished requests to drive on both sides before the second capture")
    ap.add_argument("--scratch", required=True, help="a directory for the captured bodies")
    ap.add_argument("--out", required=True, help="the verdict file (one JSON object)")
    args = ap.parse_args()
    sys.dont_write_bytecode = True

    os.makedirs(args.scratch, exist_ok=True)
    if not os.path.isdir(args.tools_dir):
        fail(f"--tools-dir {args.tools_dir} is not a directory")
    try:
        mod = load_tool(os.path.join(args.tools_dir, "llm-stats"))
    except Exception as e:  # noqa: BLE001 - a tool that will not load is named
        fail(f"llm-stats does not load: {type(e).__name__}: {e}")

    reference = Reference()
    verdict = {"model": MODEL, "states": [], "captures": {}}
    try:
        # State 1: the idle state - one loaded model, no requests - the state
        # the corpus and the tool gate pin. Both bodies are read before any
        # request, so the reference's history and totals are empty here.
        py_idle = reference.metrics()
        ft_idle = fetch(args.flowtilla_port)
        verdict["captures"]["idle"] = {"python": py_idle, "flowtilla": ft_idle}
        diffs, errors = [], []
        diff_state(mod, "idle", MODEL, py_idle, ft_idle, diffs, errors)
        verdict["states"].append({"state": "idle", "model": MODEL, "diffs": diffs, "errors": errors})

        # State 2: after a few finished requests, so counters and records are
        # non-zero on both sides. The two servers run different fake engines
        # (Basalt's fake_batch.py vs the OpenAI scripted fake), so the
        # per-request figures - the token counts each engine reports and the
        # wall-clock timings - are not expected to agree; the state is captured
        # and diffed, and its differences are the harness's to name, not the
        # product's to fix. Flowtilla's telemetry hub records a finished request
        # on its own thread, so the read waits for the record to land.
        if args.requests > 0:
            for _ in range(args.requests):
                reference.chat()
                chat_flowtilla(args.flowtilla_port)
            py_after = wait_requests(reference.metrics, args.requests, "the reference")
            ft_after = wait_requests(lambda: fetch(args.flowtilla_port), args.requests, "Flowtilla")
            verdict["captures"]["after_requests"] = {"python": py_after, "flowtilla": ft_after}
            diffs, errors = [], []
            diff_state(mod, "after_requests", MODEL, py_after, ft_after, diffs, errors)
            verdict["states"].append(
                {"state": "after_requests", "model": MODEL, "diffs": diffs, "errors": errors})
    finally:
        reference.stop()

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(verdict, handle, indent=1, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    total = sum(len(s["diffs"]) for s in verdict["states"])
    errs = sum(len(s["errors"]) for s in verdict["states"])
    print(f"drive_live.py: {len(verdict['states'])} state(s), {total} diff(s), {errs} error(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
