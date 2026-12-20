#!/usr/bin/env python3
"""Golden fixtures for the four live routes (lane F, TM10b-2b-1): `/api/logs`,
`/api/logs/stream`, `/api/monitor`, `/api/monitor/clear`.

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/live_routes_fixtures.py [--check]

WHAT RUNS (the REAL Python, imported from the reference tree, never copied)

The server is started the way `serve/tests/test_parallel.py` `ParallelService.start`
(basalt @ 0db0a4faa, 378-410) starts one: a `ProcessEngine` over this repository's
`conformance/fake-engine/fake_batch.py` behind a patched `subprocess.Popen`, a real `Service`
over it, then `serve(svc, port=0)` (`serve/handler.py` 1682-1692). Nothing is served, so the
fake engine never starts: the routes under test answer off the ring and the monitor, not off a
model. Two pieces of the start-up wiring `serve/server.py` does are made here, because
`serve()` alone does not do them:

  `svc.logs = LogBuffer()`            serve/server.py 505 (with the buffer of 609): the model's
                                      ring is THIS process's ring. `serve()` wraps the one
                                      service in a `Router`, and `Router.shared` IS that
                                      service (`serve/router.py` 345), so the handler's
                                      `shared.logs` (handler.py 548, 1045) and `svc.logs` are
                                      the same object; the script asserts it.
  `svc.api_key = api_key_of(KEY)`     serve/server.py 656, for the K1 cases only.

Every case then goes over REAL HTTP to that server, and the answer is recorded exactly as the
server wrote it.

THE CASES (one continuous session: one ring, the ids rising through all of them)

  L1  `GET /api/logs` on an empty ring.
  L2  three `logs.add(...)` calls - `("srv", "[server] ready http://x/v1")`,
      `("srv", "[server] warning: w")`, `("eng", "engine line")` - then `GET /api/logs`,
      `GET /api/logs?after=1` and `GET /api/logs?limit=1`.
  L3  `tail_file(logs, <file>, "eng", skip=lambda line: load_progress(line) is not None)`
      (serve/server.py 481-485) over a file that is then given four lines, two of them load
      bars; only the second and the fourth reach the ring.
  L4  `GET /api/logs/stream?limit=0` and `?after=-1` (the 400 of serve/api/logs.py 14-16) and
      the first `event: logs` frame of `GET /api/logs/stream`.
  M1  `GET /api/monitor` with no request served, and `GET /api/monitor?id=nope` (the 404 of
      handler.py 510-511).
  M2  `POST /api/monitor/clear` with a same-origin JSON body, with a foreign `Origin`, and
      `GET /api/monitor/clear`.
  K1  with an API key set: `GET /api/logs` and `GET /api/monitor` without the key.

NORMALISATION (the only fields touched, and why)

`LogBuffer.add` stamps every line with `round(time.time(), 3)` (serve/util/logbuf.py 32) and
`LogBuffer` gives itself `uuid.uuid4().hex` (logbuf.py 24), so two runs of this script cannot
produce the same bytes. Only those two fields are replaced, by the placeholders named below,
wherever they occur in a recorded answer:

  "t"            -> "<time>"         (a number in the Python; the Rust ring stamps with its own
                                     clock, so a test compares "present and a number")
  "instance_id"  -> "<instance_id>"

Nothing else is normalised, filtered, renamed or invented: ids, levels, sources, messages,
`last`, `next`, `reset`, `dropped`, the monitor's `requests`/`in_flight`/`capacity` and every
error body are the reference's own output.

One REQUEST field is not a literal either, for the same reason: the same-origin `Origin` of the
M2 clear names this server's own address and port (`serve/handler.py` 1024-1029 compares it with
the `Host` header), so the step records `"origin": "same"` and the replay sends
`Origin: http://127.0.0.1:<the port it listens on>`. `"origin": "foreign"` is the literal
`http://evil.example`; a step with no `origin` sends no `Origin` header.

The file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False`, no key
sorting, and a trailing newline:

  crates/flowtilla-server/tests/data/live_routes_tm10b2b/goldens.json

`--check` regenerates in memory and compares with the file on disk (exit 1 and name each
differing file otherwise); it also refuses a folder that holds a file generation would not
write, except `plants.sh`, which belongs to the tests.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/live_routes_fixtures.py
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/live_routes_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/live_routes_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.progress import load_progress  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.security import api_key_of  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.logbuf import LogBuffer, tail_file  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/live_routes_tm10b2b"
# This run's scratch: no /tmp, and `logs/` is git-ignored.
SCRATCH = REPO_ROOT / "logs/tmp/tm10b2b1"
FAKE_ENGINE = REPO_ROOT / "conformance/fake-engine/fake_batch.py"

# The two fields normalised, and the placeholder each takes.
PLACEHOLDER_TIME = "<time>"
PLACEHOLDER_INSTANCE = "<instance_id>"
NORMALISED = ("t", "instance_id")

# Files that live in the goldens folder and are not the generator's to write.
KNOWN = {OUT / "plants.sh"}

# The four lines the L3 engine log gets. The first and the third are load bars
# (`serve/engine/progress.py` 427-435: `basalt load: <target> <done> <total>` with the target
# `weights` or `ngram` and both figures integers), so the `skip` of serve/server.py 484 drops
# them; the fourth carries the same shape with a non-integer done, which `load_progress`
# answers `None` for, so it reaches the ring like the second.
TAIL_LINES = [
    "basalt load: weights 1 4",
    "real engine line",
    "basalt load: ngram 2 2",
    "basalt load: weights x 4",
]
# The lines of that file the ring is owed: the second and the fourth.
TAIL_KEPT = ["real engine line", "basalt load: weights x 4"]

# The API key of the K1 cases, through the reference's own `api_key_of`
# (serve/server.py 656 does the same to the `--api-key` word).
KEY = "tm10b2b1-key"

# Bounds: the ring is asked over HTTP until it carries what the case owes.
WAIT_S = 15.0
POLL_S = 0.05


class Server:
    """The real server of one session: the process's ring, the base URL, and the HTTP client."""

    def __init__(self) -> None:
        self.tmp = SCRATCH
        self.tmp.mkdir(parents=True, exist_ok=True)
        real = subprocess.Popen
        with mock.patch.object(
            subprocess,
            "Popen",
            lambda cmd, **kw: real([sys.executable, str(FAKE_ENGINE), *cmd[1:]], **kw),
        ):
            self.engine = ProcessEngine("basalt", ["--max-running", "1"])
        self.svc = Service(
            self.engine,
            ByteTokenizer(),
            ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
        )
        self.logs = LogBuffer()
        self.svc.logs = self.logs
        self.httpd = serve(self.svc, port=0)
        self.router = self.httpd.router
        # `serve()` wraps the one service in a Router whose `shared` IS that service
        # (serve/router.py 345), so the handler's `shared.logs` is the ring above.
        assert self.router.shared.logs is self.logs, "serve() did not share the model's ring"
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.port = self.httpd.server_address[1]

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if self.engine is not None:
            self.engine.unload()
            self.engine = None

    def request(self, method: str, path: str, headers=None, body=None):
        """One request over real HTTP: (status, body text). An HTTP error answer is read like any other."""
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=dict(headers or {}))
        try:
            with urllib.request.urlopen(req, timeout=WAIT_S) as answer:
                return answer.status, answer.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8")

    def json_body(self, text: str):
        return json.loads(text)

    def wait_ring(self, want, what: str) -> None:
        """Poll `GET /api/logs` until the ring carries `want` (a predicate over its lines) or the
        bound runs out. The wait is over the real route, so a case is never recorded against a
        ring that had not caught up."""
        deadline = time.monotonic() + WAIT_S
        while time.monotonic() < deadline:
            status, text = self.request("GET", "/api/logs")
            if status == 200 and want(self.json_body(text)):
                return
            time.sleep(POLL_S)
        raise SystemExit(f"the ring never carried {what} within {WAIT_S} s")


def normalise(value):
    """Replace the two wall-clock and random fields with their placeholders, everywhere."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key == "t" and isinstance(item, (int, float)) and not isinstance(item, bool):
                out[key] = PLACEHOLDER_TIME
            elif key == "instance_id":
                out[key] = PLACEHOLDER_INSTANCE
            else:
                out[key] = normalise(item)
        return out
    if isinstance(value, list):
        return [normalise(item) for item in value]
    return value


def add_step(steps, kind: str, **fields):
    """One recorded step, numbered in the order the session performs it."""
    steps.append({"step": len(steps) + 1, "kind": kind, **fields})


def sse_first_frame(server: Server, path: str):
    """The first frame of an SSE answer: (status, event, data text)."""
    req = urllib.request.Request(server.base + path)
    with urllib.request.urlopen(req, timeout=WAIT_S) as answer:
        status = answer.status
        event = None
        data = []
        for raw in answer:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line == "":
                if event is not None or data:
                    break
                continue
            if line.startswith("event: "):
                event = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        return status, event, "\n".join(data)


def build() -> dict:
    """The goldens document: one continuous session over the real server, every step recorded."""
    steps = []
    server = Server()
    try:
        # L1: the empty ring.
        add_step(steps, "request", case="L1", method="GET", path="/api/logs")
        status, text = server.request("GET", "/api/logs")
        record(steps, status, text)

        # L2: three lines of the two sources, then the three reads of the route.
        for src, line in (
            ("srv", "[server] ready http://x/v1"),
            ("srv", "[server] warning: w"),
            ("eng", "engine line"),
        ):
            server.logs.add(src, line)
            add_step(steps, "add", src=src, text=line)
        server.wait_ring(lambda body: body["last"] == 3, "the three L2 lines")
        for case, path in (
            ("L2", "/api/logs"),
            ("L2-after", "/api/logs?after=1"),
            ("L2-limit", "/api/logs?limit=1"),
        ):
            add_step(steps, "request", case=case, method="GET", path=path)
            status, text = server.request("GET", path)
            record(steps, status, text)

        # L3: the engine log tail, with the load-bar skip of serve/server.py 484.
        tail = SCRATCH / "engine.log"
        tail.write_text("", encoding="utf-8")
        threading.Thread(
            target=tail_file,
            args=(server.logs, str(tail), "eng"),
            kwargs={"skip": lambda line: load_progress(line) is not None},
            daemon=True,
        ).start()
        add_step(steps, "tail-file", src="eng", file=tail.name, lines=list(TAIL_LINES), kept=list(TAIL_KEPT))
        with open(tail, "a", encoding="utf-8") as handle:
            handle.write("".join(line + "\n" for line in TAIL_LINES))
            handle.flush()
        server.wait_ring(
            lambda body: [line["msg"] for line in body["lines"] if line["src"] == "eng"][-2:] == TAIL_KEPT,
            "the two kept engine lines",
        )
        add_step(steps, "request", case="L3", method="GET", path="/api/logs")
        status, text = server.request("GET", "/api/logs")
        record(steps, status, text)

        # L4: the stream's refusals, then its first frame.
        for case, path in (
            ("L4-limit0", "/api/logs/stream?limit=0"),
            ("L4-after-neg", "/api/logs/stream?after=-1"),
        ):
            add_step(steps, "request", case=case, method="GET", path=path)
            status, text = server.request("GET", path)
            record(steps, status, text)
        status, event, data = sse_first_frame(server, "/api/logs/stream")
        add_step(
            steps,
            "sse-frame",
            case="L4-frame",
            method="GET",
            path="/api/logs/stream",
            status=status,
            event=event,
            data=normalise(json.loads(data)),
        )

        # M1: the monitor with nothing served, and an id no model holds.
        for case, path in (
            ("M1", "/api/monitor"),
            ("M1-id-nope", "/api/monitor?id=nope"),
        ):
            add_step(steps, "request", case=case, method="GET", path=path)
            status, text = server.request("GET", path)
            record(steps, status, text)

        # M2: the clear's gates and answer. The `Origin` of the same-origin
        # request names THIS server's address, port included, so it is recorded as
        # `"origin": "same"` and the replay sends `Origin: http://127.0.0.1:<its own
        # port>`; the foreign one is a literal and is recorded as it is sent.
        add_step(
            steps,
            "request",
            case="M2-clear",
            method="POST",
            path="/api/monitor/clear",
            headers={"Content-Type": "application/json"},
            origin="same",
            body="{}",
        )
        status, text = server.request(
            "POST",
            "/api/monitor/clear",
            {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{server.port}"},
            b"{}",
        )
        record(steps, status, text)
        add_step(
            steps,
            "request",
            case="M2-foreign",
            method="POST",
            path="/api/monitor/clear",
            headers={"Content-Type": "application/json"},
            origin="foreign",
            body="{}",
        )
        status, text = server.request(
            "POST",
            "/api/monitor/clear",
            {"Content-Type": "application/json", "Origin": "http://evil.example"},
            b"{}",
        )
        record(steps, status, text)
        add_step(steps, "request", case="M2-get", method="GET", path="/api/monitor/clear")
        status, text = server.request("GET", "/api/monitor/clear")
        record(steps, status, text)

        # K1: the key on, the two reads without it.
        server.svc.api_key = api_key_of(KEY)
        add_step(steps, "api-key", key=KEY)
        for case, path in (
            ("K1-logs", "/api/logs"),
            ("K1-monitor", "/api/monitor"),
        ):
            add_step(steps, "request", case=case, method="GET", path=path)
            status, text = server.request("GET", path)
            record(steps, status, text)
    finally:
        server.stop()

    return {
        "note": (
            "Golden answers of the real basalt server for the four live routes (TM10b-2b-1). "
            "Generated by tools/live_routes_fixtures.py; never edit by hand. "
            "Only the wall-clock field \"t\" and the random \"instance_id\" are normalised, to "
            f"{PLACEHOLDER_TIME!r} and {PLACEHOLDER_INSTANCE!r}; every other field is the "
            "reference's own output. The steps are one continuous session over one server and "
            "one ring, so the log ids rise through the whole file."
        ),
        "normalised": list(NORMALISED),
        "placeholders": {"t": PLACEHOLDER_TIME, "instance_id": PLACEHOLDER_INSTANCE},
        "steps": steps,
    }


def record(steps, status: int, text: str) -> None:
    """Attach one request's answer to the step just added."""
    steps[-1]["status"] = status
    steps[-1]["body"] = normalise(json.loads(text))


def render(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the live routes (TM10b-2b-1).")
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the file on disk against a fresh generation, write nothing",
    )
    args = ap.parse_args()

    text = render(build())
    path = OUT / "goldens.json"
    cases = [step for step in json.loads(text)["steps"] if step["kind"] in ("request", "sse-frame")]
    print(f"{path.relative_to(REPO_ROOT)}: {len(cases)} cases; " + "; ".join(step["case"] for step in cases))

    if args.check:
        bad = []
        try:
            got = path.read_text(encoding="utf-8")
        except OSError:
            got = None
        if got != text:
            bad.append((path, "differs"))
        if OUT.is_dir():
            for extra in sorted(OUT.iterdir()):
                if extra != path and extra not in KNOWN:
                    bad.append((extra, "unexpected"))
        if bad:
            for item, why in bad:
                print(f"{why}: {item.relative_to(REPO_ROOT)}")
            return 1
        print("check ok: the file matches a fresh generation, nothing extra in the folder")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print("wrote 1 file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())