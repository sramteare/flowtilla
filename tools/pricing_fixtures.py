#!/usr/bin/env python3
"""Golden fixtures for the control routes `/api/pricing` and `/api/totals-reset`, and for
`Router.shown` (lane F, TM10b-2b-2 round G).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/pricing_fixtures.py [--check]

WHAT RUNS (the REAL Python, imported from the reference tree, never copied)

The server is started the way `serve/tests/test_parallel.py` `ParallelService.start`
(basalt @ 0db0a4faa, 378-410) starts one: a `ProcessEngine` over this repository's
`conformance/fake-engine/fake_batch.py` behind a patched `subprocess.Popen`, a real `Service`
over it, then `serve(svc, port=0)` (`serve/handler.py` 1682-1692). Nothing is served, so the
fake engine never starts. Three servers run in three sessions, each over its own totals file:

  session A, with a totals file (`pricing-totals.json`, seeded below): the P1 pricing cases,
    the G1 gates, and the API-key 401s.
  session B, with no totals file: the three P1B pricing cases and the R1 400.
  session C, with a totals file (`reset-totals.json`, seeded below): the R1 reset cases, so
    their goldens do not carry session A's pricing state.

The totals file is wired the way `serve/server.py` 800-801 wires it: `svc.totals_path` is set,
then `svc.load_totals()` (service.py 295-324) reads it once, before `serve()` starts. Every
case then goes over REAL HTTP to that server, and the answer is recorded exactly as the server
wrote it. The totals file's content after each call is recorded with it (the pricing route
rewrites the file through `_save_totals`, service.py 326-345, when one is configured), and for
the reset cases so is the moved `.prev.json` file's content.

`Router.shown` (router.py 748-754) runs over a real `Router` built on three hashable stub
services (the router keys services in dicts, so the stubs cannot be `types.SimpleNamespace`);
each scenario sets the attributes `shown()` reads (`swap`, `external_sleep`, `current`) on the
router and records which stub it answers with. The swap dict carries the real shape the swap
code writes (router.py 1552-1553) with a fixed `since`. The constructor is NOT too heavy to
stub, so the brief's minimal-object fallback is not used. The last S1 case (`S1-front-is-
first-registered`) builds the router the way server.py does (681-686: a `Registry` over the
config's models in order, an empty `Router`), registers the two stubs through the real
`add_service` (router.py 699-712, called at READY, server.py 806) beta-first, and records that
the front is then beta - the first service REGISTERED, not the first in the config.

THE CASES

  P1  `POST /api/pricing`, session A (with a totals file): `{}`; each of the four price fields
      alone as an int, a float and null; all four together (the body's keys out of the
      handler's canonical order, to pin `changed`); an unknown field; the four refusals -
      `true`, `"1"`, `-1`, and `NaN` sent as the raw body bytes
      `{"cost_input_per_million": NaN}`, which Python's `json.loads` accepts and `json.dumps`
      never writes; a JSON array body; an empty body.
  P1B the same route, session B (no totals file): `{}`, one valid field, one refusal.
  R1  `POST /api/totals-reset`, session C: with a totals file holding `requests: 5`; then once
      more right after (the `.prev.json` exists already, so the move replaces it); then with
      the configured path but no file behind it (the move answers null); and in session B,
      with no totals path configured at all, the 400 of handler.py 733-735.
  G1  the gates, on both routes, session A: a body over `CONTROL_BODY_MAX` (handler.py 46) ->
      413; `Content-Type: text/plain` -> 415; a foreign `Origin` -> 403 with the route's own
      sentence (`OWN_PAGE_ROUTES`, handler.py 72-82, over `_own_page`, 1016-1031); a same-host
      `Origin` -> the gate passes and the route answers; `GET` -> the reference's own answer.
      A GET on either path is NOT in `POST_ONLY_PATHS` (handler.py 50-53), so the reference
      answers its 404 arm (handler.py 612-616) - the goldens record that 404, not a 405.
      With an API key set (through the reference's own `api_key_of`, as serve/server.py 656
      does), no key -> 401. The key goes on last, so no earlier case carries it.
  S1  `Router.shown` over the stub router: a swap target set; `external_sleep` set; `current`
      set; `current` a `CardHold` (router.py 284); nothing set (the front); a swap target AND
      `current` (the swap wins); `external_sleep` AND `current`; and `S1-front-is-first-
      registered`: a two-slot config [alpha, beta] whose services register through the real
      `add_service` beta-first, so the front (router.py 707-708) is beta, the first REGISTERED,
      not the first configured.

The two totals files are seeded with fixed contents, written into the run dir before the
server starts and rewritten on every run, so the goldens never depend on what a previous run
left there:

  pricing-totals.json  {"since": 1700000000, "requests": 5, "prompt": 100, "reused": 20,
                        "written": 50, "prompt_ms": 10.0, "decode_ms": 20.0}
  reset-totals.json    {"requests": 5}

NORMALISATION (the only things touched, and why)

Only the wall-clock fields and the run dir's absolute path are normalised, nowhere else in a
recorded answer:

  "since" / "started_at"  -> "<time>"   (a number in the Python; `serve()` stamps
                                         `started_at = time.time()` at service.py 262 and
                                         `/api/totals-reset` re-stamps it, handler.py 739)
  the run dir's absolute path -> "<run>"  (the reset answer names the `.prev.json` under the
                                         run dir, handler.py 742; the path then reads
                                         "<run>/relative", i.e. relative to the run dir)

Nothing else is normalised, filtered, renamed or invented: the `0` vs `0.0` split of the price
fields, `changed`'s order, every sentence and every error body are the reference's own output.

Two request fields are not literal either, for the same reason: the same-host `Origin` names
this server's own address and port (`_own_page` compares it with the `Host` header,
handler.py 1023-1026), so a step records `"origin": "same"` and the replay sends
`Origin: http://127.0.0.1:<the port it listens on>`; `"origin": "foreign"` is the literal
`http://evil.example`. A step with no `origin` sends no `Origin` header. The over-limit body
is not written out either (64 KiB of filler in a golden is noise): a step records
`"req_oversize": {"field", "filler_len", "body_len"}` and the replay builds the JSON object
`{"<field>": "<filler_len> x"}`, which is `body_len` bytes - over `CONTROL_BODY_MAX`, so the
413 of handler.py 292-293 fires before the body is parsed.

The file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False`, no key
sorting, and a trailing newline:

  crates/flowtilla-server/tests/data/pricing_tm10b2b2/goldens.json

`--check` regenerates in memory and compares with the file on disk (exit 1 and name each
differing file otherwise); it also refuses a folder that holds a file generation would not
write. Every case's answer is checked against the status the table above owes, and every
`shown()` answer against the S1 table, so a moved reference fails here, not in the Rust runs.

Regenerate, never edit by hand:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/pricing_fixtures.py
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/pricing_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/pricing_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import CONTROL_BODY_MAX, serve  # noqa: E402
from serve.router import CardHold, Router  # noqa: E402
from serve.security import api_key_of  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.startup import Registry, Shared  # noqa: E402
from serve.util.logbuf import LogBuffer  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "crates/flowtilla-server/tests/data/pricing_tm10b2b2"
SCRATCH = REPO_ROOT / "logs/tmp/tm10b2b2-goldens"
FAKE_ENGINE = REPO_ROOT / "conformance/fake-engine/fake_batch.py"

PLACEHOLDER_TIME = "<time>"
RUN_PLACEHOLDER = "<run>"
WALL_CLOCK_FIELDS = ("since", "started_at")
KEY = "tm10b2b2-goldens-key"
FOREIGN_ORIGIN = "http://evil.example"
WAIT_S = 15.0

PRICING_SEED = (
    "pricing-totals.json",
    {"since": 1700000000, "requests": 5, "prompt": 100, "reused": 20,
     "written": 50, "prompt_ms": 10.0, "decode_ms": 20.0},
)
RESET_SEED = ("reset-totals.json", {"requests": 5})

P1_CASES = [
    ("P1-empty-obj", "{}", 200),
    ("P1-cost-input-int", '{"cost_input_per_million": 3}', 200),
    ("P1-cost-input-float", '{"cost_input_per_million": 2.75}', 200),
    ("P1-cost-input-null", '{"cost_input_per_million": null}', 200),
    ("P1-cost-output-int", '{"cost_output_per_million": 15}', 200),
    ("P1-cost-output-float", '{"cost_output_per_million": 15.5}', 200),
    ("P1-cost-output-null", '{"cost_output_per_million": null}', 200),
    ("P1-cost-cache-write-int", '{"cost_cache_write_per_million": 4}', 200),
    ("P1-cost-cache-write-float", '{"cost_cache_write_per_million": 3.25}', 200),
    ("P1-cost-cache-write-null", '{"cost_cache_write_per_million": null}', 200),
    ("P1-cost-cache-hit-int", '{"cost_cache_hit_per_million": 1}', 200),
    ("P1-cost-cache-hit-float", '{"cost_cache_hit_per_million": 0.75}', 200),
    ("P1-cost-cache-hit-null", '{"cost_cache_hit_per_million": null}', 200),
    ("P1-all-four", '{"cost_cache_hit_per_million": 0.5, "cost_input_per_million": 5,'
                    ' "cost_cache_write_per_million": 2.25, "cost_output_per_million": 15.5}', 200),
    ("P1-unknown-field", '{"nonsense_field": 42}', 200),
    ("P1-refuse-bool", '{"cost_input_per_million": true}', 400),
    ("P1-refuse-string", '{"cost_input_per_million": "1"}', 400),
    ("P1-refuse-negative", '{"cost_input_per_million": -1}', 400),
    ("P1-refuse-nan", '{"cost_input_per_million": NaN}', 400),
    ("P1-array", "[1, 2]", 400),
    ("P1-empty-body", "", 200),
]

P1B_CASES = [
    ("P1B-empty-obj", "{}", 200),
    ("P1B-valid-field", '{"cost_input_per_million": 2.5}', 200),
    ("P1B-refusal", '{"cost_input_per_million": true}', 400),
]

GATE_CASES = [
    ("G1-415-pricing", "POST", "/api/pricing", "text/plain", None, None, None, 415),
    ("G1-415-reset", "POST", "/api/totals-reset", "text/plain", None, None, None, 415),
    ("G1-403-pricing", "POST", "/api/pricing", "application/json", None, "foreign", None, 403),
    ("G1-403-reset", "POST", "/api/totals-reset", "application/json", None, "foreign", None, 403),
    ("G1-same-pricing", "POST", "/api/pricing", "application/json", None, "same", None, 200),
    ("G1-same-reset", "POST", "/api/totals-reset", "application/json", None, "same", None, 200),
    ("G1-413-pricing", "POST", "/api/pricing", "application/json", None, None, "oversize", 413),
    ("G1-413-reset", "POST", "/api/totals-reset", "application/json", None, None, "oversize", 413),
    ("G1-get-pricing", "GET", "/api/pricing", None, None, None, None, 404),
    ("G1-get-reset", "GET", "/api/totals-reset", None, None, None, None, 404),
]

KEY_CASES = [
    ("G1-401-pricing", "/api/pricing", 401),
    ("G1-401-reset", "/api/totals-reset", 401),
]

S1_CASES = [
    ("S1-swap", "beta", None, None, "beta"),
    ("S1-external-sleep", None, "beta", None, "beta"),
    ("S1-current", None, None, "beta", "beta"),
    ("S1-current-hold", None, None, "hold:worker-7", "alpha"),
    ("S1-front", None, None, None, "alpha"),
    ("S1-swap-and-current", "beta", None, "gamma", "beta"),
    ("S1-sleep-and-current", None, "beta", "gamma", "beta"),
]

HTTP_MIN = 40
SHOWN_MIN = 8


class StubService:
    """A stand-in model for the router: hashable (the router keys services in dicts),
    carrying the name `shown()`'s answer is recorded by, plus `served_names()` - what
    `Registry.ready` (startup.py 66-70), the one thing `add_service` (router.py 699-712) calls
    on the service beyond storing it, reads."""

    def __init__(self, model):
        self.model = model

    def served_names(self):
        return [self.model]


class Server:
    """The real server of one session: its totals file (if any), the base URL, the client."""

    def __init__(self, totals_seed=None):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.totals_file = None
        if totals_seed is not None:
            name, contents = totals_seed
            self.totals_file = SCRATCH / name
            self.totals_file.write_text(json.dumps(contents, indent=2), encoding="utf-8")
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
        if totals_seed is not None:
            self.svc.totals_path = str(self.totals_file)
            self.svc.load_totals()
        self.httpd = serve(self.svc, port=0)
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

    def drop_totals_file(self) -> None:
        Path(self.svc.totals_path).unlink()

    def totals_file_name(self):
        return Path(self.svc.totals_path).name if self.svc.totals_path else None

    def request(self, method: str, path: str, headers=None, body=None):
        """One request over real HTTP: (status, body text). An HTTP error answer is read like any other."""
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=dict(headers or {}))
        try:
            with urllib.request.urlopen(req, timeout=WAIT_S) as answer:
                return answer.status, answer.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8")

    def totals_after(self):
        """The totals file's content after a call: the parsed file, or None when no file is
        configured or none is on disk."""
        if not self.svc.totals_path:
            return None
        path = Path(self.svc.totals_path)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def previous_after(self):
        """The `.prev.json` the reset moved to (totals.py 97-107), parsed, or None."""
        if not self.svc.totals_path:
            return None
        prev = Path(self.svc.totals_path).with_suffix(".prev.json")
        if not prev.is_file():
            return None
        return json.loads(prev.read_text(encoding="utf-8"))


def normalise(value):
    """Replace the wall-clock fields and the run dir's absolute path, everywhere."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in WALL_CLOCK_FIELDS and isinstance(item, (int, float)) and not isinstance(item, bool):
                out[key] = PLACEHOLDER_TIME
            else:
                out[key] = normalise(item)
        return out
    if isinstance(value, list):
        return [normalise(item) for item in value]
    if isinstance(value, str):
        return value.replace(str(SCRATCH), RUN_PLACEHOLDER)
    return value


def oversized_body() -> bytes:
    """The body over CONTROL_BODY_MAX: a JSON object with one string field of 'x' filler."""
    return json.dumps({"pad": "x" * (CONTROL_BODY_MAX - 6)}).encode("utf-8")


def hit(steps, server: Server, case: str, method: str, path: str, want: int,
        content_type=None, origin=None, req_body=None, oversize=False, previous=False) -> None:
    """One recorded request: the step is added before it is sent, the answer attached after."""
    headers = {}
    if content_type is not None:
        headers["Content-Type"] = content_type
    body = None
    if req_body is not None:
        body = req_body.encode("utf-8")
    if origin == "same":
        headers["Origin"] = f"http://127.0.0.1:{server.port}"
    elif origin == "foreign":
        headers["Origin"] = FOREIGN_ORIGIN
    step = {"step": len(steps) + 1, "kind": "request", "case": case, "method": method, "path": path}
    if content_type is not None:
        step["content_type"] = content_type
    if origin is not None:
        step["origin"] = origin
    step["req_body"] = req_body
    if oversize:
        step["req_oversize"] = {"field": "pad", "filler_len": CONTROL_BODY_MAX - 6,
                                "body_len": len(oversized_body())}
        body = oversized_body()
    step["totals_file"] = server.totals_file_name()
    steps.append(step)
    status, text = server.request(method, path, headers, body)
    if status != want:
        raise SystemExit(f"{case}: the reference answered {status}, the table owes {want}")
    steps[-1]["status"] = status
    steps[-1]["body"] = normalise(json.loads(text))
    steps[-1]["totals_file_after"] = normalise(server.totals_after())
    if previous:
        steps[-1]["previous_file"] = normalise(server.previous_after())


def build() -> dict:
    """The goldens document: three sessions over the real servers, then Router.shown."""
    steps = []

    server = Server(PRICING_SEED)
    try:
        steps.append({"step": len(steps) + 1, "kind": "totals-seed",
                      "file": PRICING_SEED[0], "contents": PRICING_SEED[1]})
        for case, body, want in P1_CASES:
            hit(steps, server, case, "POST", "/api/pricing", want,
                content_type="application/json", req_body=body)
        for case, method, path, content_type, _, origin, oversize, want in GATE_CASES:
            hit(steps, server, case, method, path, want,
                content_type=content_type, origin=origin,
                req_body=None if (oversize or method == "GET") else "{}", oversize=bool(oversize))
        server.svc.api_key = api_key_of(KEY)
        steps.append({"step": len(steps) + 1, "kind": "api-key", "key": KEY})
        for case, path, want in KEY_CASES:
            hit(steps, server, case, "POST", path, want,
                content_type="application/json", req_body="{}")
    finally:
        server.stop()

    server = Server(RESET_SEED)
    try:
        steps.append({"step": len(steps) + 1, "kind": "totals-seed",
                      "file": RESET_SEED[0], "contents": RESET_SEED[1]})
        for case in ("R1-first", "R1-again"):
            hit(steps, server, case, "POST", "/api/totals-reset", 200,
                content_type="application/json", req_body="{}", previous=True)
        server.drop_totals_file()
        hit(steps, server, "R1-missing", "POST", "/api/totals-reset", 200,
            content_type="application/json", req_body="{}", previous=True)
    finally:
        server.stop()

    server = Server()
    try:
        for case, body, want in P1B_CASES:
            hit(steps, server, case, "POST", "/api/pricing", want,
                content_type="application/json", req_body=body)
        hit(steps, server, "R1-no-path", "POST", "/api/totals-reset", 400,
            content_type="application/json", req_body="{}", previous=True)
    finally:
        server.stop()

    for case, swap, sleep, current, want in S1_CASES:
        services = [StubService(model) for model in ("alpha", "beta", "gamma")]
        by_model = {svc.model: svc for svc in services}
        router = Router(services)
        if swap is not None:
            router.swap = {"svc": by_model[swap], "from": None, "olds": [],
                           "phase": "loading", "since": 0.0}
        if sleep is not None:
            router.external_sleep = by_model[sleep]
        if current is not None:
            router.current = CardHold([0], "worker-7") if current.startswith("hold:") else by_model[current]
        shown = router.shown()
        if shown.model != want:
            raise SystemExit(f"{case}: the reference answers {shown.model}, the table owes {want}")
        steps.append({
            "step": len(steps) + 1, "kind": "router-shown", "case": case,
            "setup": {
                "services": ["alpha", "beta", "gamma"],
                "front": "alpha",
                "swap": None if swap is None else {"svc": swap, "from": None, "olds": [],
                                                   "phase": "loading", "since": 0.0},
                "external_sleep": sleep,
                "current": current,
            },
            "shown": shown.model,
        })

    # S1-front-is-first-registered: the front is the first service REGISTERED - add_service
    # (router.py 699-712) appends and sets `_front` while it is still None - not the first in
    # the config. With staged start-up (server.py 681-686 builds the Registry in config order
    # and the Router empty; 806 registers each model at READY), a later-config model that
    # turns READY first is the front. Config of two slots [alpha, beta]; beta registered first.
    alpha = StubService("alpha")
    beta = StubService("beta")
    registry = Registry([("alpha", "alpha"), ("beta", "beta")])   # config order: alpha=0, beta=1
    front_router = Router([], shared=Shared(LogBuffer()), registry=registry)
    front_router.add_service(beta, 1)          # beta turns READY first: its config index is 1
    front_router.add_service(alpha, 0)
    front_setup = {
        "config_order": ["alpha", "beta"],
        "registration_order": ["beta", "alpha"],
        "swap": None,
        "external_sleep": None,
        "current": None,
    }
    if front_router.current is not None:       # `not self.multi` would have set it (router.py 709-711)
        front_router.current = None
        front_setup["current_reset"] = True
    shown = front_router.shown()
    if shown.model != "beta":
        raise SystemExit(f"S1-front-is-first-registered: the reference answers {shown.model}, "
                         "the table owes beta")
    steps.append({
        "step": len(steps) + 1, "kind": "router-shown", "case": "S1-front-is-first-registered",
        "setup": front_setup,
        "shown": shown.model,
    })

    http_cases = [step for step in steps if step["kind"] == "request"]
    shown_rows = [step for step in steps if step["kind"] == "router-shown"]
    if len(http_cases) < HTTP_MIN or len(shown_rows) < SHOWN_MIN:
        raise SystemExit(f"too few cases: {len(http_cases)} HTTP (min {HTTP_MIN}), "
                         f"{len(shown_rows)} shown (min {SHOWN_MIN})")

    return {
        "note": (
            "Golden answers of the real basalt server for /api/pricing, /api/totals-reset and "
            "Router.shown (TM10b-2b-2 round G). Generated by tools/pricing_fixtures.py; never "
            "edit by hand. Only the wall-clock fields \"since\"/\"started_at\" and the run dir's "
            "absolute path are normalised, to \"<time>\" and \"<run>\"; every other field is the "
            "reference's own output. The HTTP steps are three sessions over three servers "
            "(A: with the seeded totals file, B: none, C: the seeded reset file); a step with "
            "no \"totals_file\" ran on the server without one, and \"totals_file_after\" is the "
            "file's parsed content after the call. A GET on either path is not in "
            "POST_ONLY_PATHS (basalt @ 0db0a4faa serve/handler.py 50-53), so the reference "
            "answers its 404 arm (612-616); the G1-get steps record that 404."
        ),
        "normalised": {
            "fields": list(WALL_CLOCK_FIELDS),
            "placeholder": PLACEHOLDER_TIME,
            "run_dir_path": RUN_PLACEHOLDER,
        },
        "conventions": {
            "foreign_origin": FOREIGN_ORIGIN,
            "same_origin": "http://127.0.0.1:<the server's own port>",
            "oversize_body": "the JSON object {\"pad\": \"<filler_len> x\"}; body_len is its byte count",
            "nan_body": "sent as raw bytes; Python's json.loads accepts NaN, json.dumps never writes it",
        },
        "steps": steps,
    }


def render(doc) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def summarize(doc):
    cases = [step["case"] for step in doc["steps"] if step["kind"] == "request"]
    shown = [step["case"] for step in doc["steps"] if step["kind"] == "router-shown"]
    return f"{len(cases)} HTTP cases, {len(shown)} router-shown rows; " + "; ".join(cases + shown)


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser(description="Golden fixtures for the pricing control routes (TM10b-2b-2 round G).")
    ap.add_argument("--check", action="store_true",
                    help="compare the file on disk against a fresh generation, write nothing")
    args = ap.parse_args()

    text = render(build())
    path = OUT / "goldens.json"
    print(f"{path.relative_to(REPO_ROOT)}: {summarize(json.loads(text))}")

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
                if extra != path:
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