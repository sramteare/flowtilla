#!/usr/bin/env python3
"""Golden fixtures: Python's real HTTP answers for every Anthropic and Responses corpus case.

Why: crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json (made by
tools/le4_fixtures.py from `prepare`) records what the routes translate and what
`Service.prepare` renders or refuses - not what the HTTP handler answers. The handler refuses
some requests BEFORE the render, with its own status and its own words, and the render corpus
does not record that (the reference: basalt @ 0db0a4faa serve/handler.py - the routes, the JSON
error bodies, the SSE `data:` error frames). The /v1/messages and /v1/responses goldens are
Python's HTTP answers, case by case, through the real binary; this tool records them.

What runs: the REAL Python server, `$BASALT_REF/.venv/bin/python -m serve.server --mock-engine
--port <free port> --host 127.0.0.1`, from $BASALT_REF as the working directory and WITHOUT -I,
so the `serve` package imports from that tree. The free port is picked by binding port 0; the
tool waits for `GET /v1/models` (bounded, 60 s) and always stops the server at the end -
terminate, then kill after 10 s - also on error.

What is recorded: for every render_corpus.json case whose route is `anthropic` or `responses`,
the case's `request_wire` POSTed byte for byte (Content-Type: application/json, 60 s timeout) to
/v1/messages or /v1/responses:

    "name", "route", "status"     the case and the status Python answered
    "body" (status != 200)        the answer's body, parsed as JSON when it parses, else the
                                  raw text
    "stream_error" (status 200 on a request with `"stream": true`)
                                  the `error` of the first SSE `data:` JSON frame that has an
                                  `error` key, else null; the body is read to the end

Output crates/flowtilla-engine/tests/data/basalt_le4/handler_answers.json:

    {"header": {basalt_commit, generated_by, corpus, engine}, "cases": [...]}

in corpus order, `json.dumps(..., indent=1, sort_keys=True, ensure_ascii=False)` plus a trailing
newline. `--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand:

    $BASALT_REF/.venv/bin/python tools/le4_handler_fixtures.py [--check]

$BASALT_REF must name the basalt @ 0db0a4faa checkout (the one with .venv/bin/python); there is
no default path - the tool refuses to guess one.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/le4_handler_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python tools/le4_handler_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
PYTHON = ROOT / ".venv/bin/python"
if not PYTHON.is_file():
    sys.exit(f"{REFERENCE}={ROOT} has no .venv/bin/python: it must name the basalt checkout")

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_REL = "crates/flowtilla-engine/tests/data/basalt_le4/render_corpus.json"
CORPUS = REPO_ROOT / CORPUS_REL
OUT = REPO_ROOT / "crates/flowtilla-engine/tests/data/basalt_le4/handler_answers.json"

ROUTES = {"anthropic": "/v1/messages", "responses": "/v1/responses"}
READY_TIMEOUT_S = 60.0
REQUEST_TIMEOUT_S = 60


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _drain(stream, sink):
    try:
        for chunk in iter(lambda: stream.read(4096), b""):
            sink.append(chunk)
    except (OSError, ValueError):
        pass


def start_server(port):
    proc = subprocess.Popen(
        [str(PYTHON), "-m", "serve.server", "--mock-engine",
         "--port", str(port), "--host", "127.0.0.1"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log = []
    threading.Thread(target=_drain, args=(proc.stdout, log), daemon=True).start()
    return proc, log


def wait_ready(proc, log, base):
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"the server exited before it was ready (code {proc.returncode}):\n"
                + b"".join(log).decode("utf-8", "replace")
            )
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=5):
                return
        except urllib.error.HTTPError:
            return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    raise TimeoutError("the server did not answer GET /v1/models within 60 s")


def stop_server(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def post_case(url, wire):
    req = urllib.request.Request(
        url, data=wire, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def first_stream_error(body):
    for line in body.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        try:
            frame = json.loads(line[len("data:"):].strip())
        except ValueError:
            continue
        if isinstance(frame, dict) and "error" in frame:
            return frame["error"]
    return None


def record_case(case, base):
    route = case["route"]
    wire = case["request_wire"].encode("utf-8")
    status, body = post_case(base + ROUTES[route], wire)
    rec = {"name": case["name"], "route": route, "status": status}
    if status != 200:
        text = body.decode("utf-8", "replace")
        try:
            rec["body"] = json.loads(text)
        except ValueError:
            rec["body"] = text
    elif json.loads(wire).get("stream") is True:
        rec["stream_error"] = first_stream_error(body)
    return rec


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(
        description="Record Python's real HTTP answers for the render corpus's "
        "anthropic and responses cases."
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="regenerate in memory and compare with the file (exit 1 on a difference)",
    )
    args = ap.parse_args()

    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    cases = [c for c in corpus["cases"] if c.get("route") in ROUTES]

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = None
    try:
        proc, log = start_server(port)
        wait_ready(proc, log, base)
        records = [record_case(c, base) for c in cases]
    finally:
        if proc is not None:
            stop_server(proc)

    doc = {
        "header": {
            "basalt_commit": commit,
            "generated_by": "tools/le4_handler_fixtures.py",
            "corpus": CORPUS_REL,
            "engine": "--mock-engine",
        },
        "cases": records,
    }
    data = (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")

    if args.check:
        if OUT.is_file() and OUT.read_bytes() == data:
            print(f"check ok: {OUT}")
        else:
            print(f"DIFFERS: {OUT}")
            sys.exit(1)
    else:
        OUT.write_bytes(data)
        print(f"wrote {OUT}: {len(records)} cases")


if __name__ == "__main__":
    main()