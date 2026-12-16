#!/usr/bin/env python3
"""The RB1 dry-run harness (docs/cutover/runbook.md section 8): the runbook's
spine - the switch, the forced rollback and the Python's return - run end to
end on one host with no GPU work.

The shape it walks, one PASS/FAIL line per step with its seconds:

  scratch            the scratch state dir is made where the rules allow it
  ports              a free loopback port is picked
  python-start       the "live" Python comes up on it: the reference tree in
                     mock mode (--basalt-ref / BASALT_REF, run on the tree's
                     own venv python) or, by default, the stdlib stand-in
                     below; the log says which ran
  baseline           its /v1/models is captured (normalised), /slots, /v1/cards
                     and /v1/status saved beside it
  precheck-strays    no process under the harness that the harness did not spawn
  stop-python        the Python's pid tree is ended, the port is free again
  flowtilla-start    Flowtilla is spawned on the same port over the fake engine
  health             /health answers 200
  chat               one scripted chat request answers 2xx
  soak               (--soak-secs) the scripted chat runs for the bound, every
                     answer 2xx
  plant-trigger      the trigger file is planted under the fake engine
  trigger-detected   the fake engine's 5xx reaches the client (runbook 6.1)
  rollback-stop-flowtilla  Flowtilla's pid tree is ended, the engine children
                     it spawned are re-enumerated by this run's marker and
                     ended, the port is free
  rollback-python-start     the Python comes back on the same port, /health 200
  rollback-models    /v1/models equals the baseline
  rollback-chat      one chat request answers 2xx
  cleanup            nothing of Flowtilla or the Python remains: no pid of
                     either group, no engine process, the port bindable, the
                     scratch dir removed

Exit 0 only when every step passed. A SIGINT or SIGTERM ends the run through
the same cleanup (own trees ended, scratch removed) and exits non-zero; the
cleanup ignores further INT/TERM so it can finish, and a second signal takes
the default action.

Rules of the run (the task rules of the repo): no /tmp unless the caller
gives --state-dir, every file under the scratch state dir (default under the
repository's ignored logs/), a state dir inside a git checkout must be
git-ignored, no pkill/pgrep and no name-pattern killing - only the process
groups this harness started, by their pids, and the engine processes this
run's unique marker (its fake-engine path under its scratch dir) finds are
ever signalled: the engines are re-enumerated by the marker at the stop and
in the cleanup, so one Flowtilla started after the snapshot is ended too, and
a pid is signalled only while its command line still carries the marker. No
request body, key or Authorization value is printed.

Usage:
  rb1_dryrun.py [--flowtilla PATH] [--basalt-ref TREE] [--state-dir DIR]
                [--soak-secs N] [--json]

--flowtilla  the Flowtilla binary (default target/release/flowtilla).
--basalt-ref the reference tree whose serve.server runs in mock mode as the
             live Python, on the tree's own venv python (.venv/bin/python or
             .venv/bin/python3); the environment's BASALT_REF is the fallback.
             With neither, the stdlib stand-in runs (fine for a dry run, named
             in the log).
--state-dir  the scratch state dir; it is created and removed by this run and
             must be absent or empty. The default is under logs/.
--soak-secs  the short soak's length in seconds (0 skips it; 300 is the dry
             run's five minutes).
--json       print the whole run as one compact JSON document instead of the
             PASS/FAIL lines.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALIAS = "dryrun-model"
CHAT_BODY = json.dumps(
    {"model": ALIAS, "messages": [{"role": "user", "content": "rb1 dry-run ping"}]}
)
# The pass bar's mask_keys (docs/cutover/pass-bar.md 1.2): clock and host values
# a restart may answer differently, masked before the baseline comparison.
MASK_KEYS = frozenset({
    "created", "created_at", "completed_at", "timings", "started", "uptime_s",
    "last_request_at", "last_timings", "machine", "percent",
})
HEALTH_WAIT = 30.0
PYTHON_WAIT = 15.0
STOP_WAIT = 30.0
KILL_WAIT = 10.0
TRIGGER_WAIT = 10.0
POLL = 0.1

STANDIN_MODELS = {
    "object": "list",
    "data": [{
        "id": ALIAS, "object": "model", "created": 0, "owned_by": "basalt",
        "root": ALIAS, "parent": None,
    }],
}
STANDIN_CHAT = {
    "id": "chatcmpl-dryrun", "object": "chat.completion", "created": 0,
    "model": ALIAS,
    "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": "pong"},
        "finish_reason": "stop",
    }],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

FAKE_ENGINE_SRC = r'''#!/usr/bin/env python3
"""The RB1 dry run's fake openai_child engine: no GPU, no model file. It
answers the profile's health probe and chat completions, and answers 500 while
the trigger file the harness plants exists (runbook section 8's forced
rollback). Args: --host H --port P --trigger PATH."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

host, port, trigger = "127.0.0.1", 0, ""
args = sys.argv[1:]
for i in range(len(args) - 1):
    if args[i] == "--host":
        host = args[i + 1]
    elif args[i] == "--port":
        port = int(args[i + 1])
if "--trigger" in args:
    trigger = args[args.index("--trigger") + 1]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.split("?")[0] != "/v1/chat/completions":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        if trigger and Path(trigger).exists():
            self._send(500, {"error": {
                "message": "rb1 dry run: planted trigger", "type": "server_error"}})
            return
        model = body.get("model") or "fake-model"
        # The openai_child backend always reads a stream from the child, even
        # when the client did not ask for one (the boot tests' fake answers the
        # same way): a plain JSON answer ends the stream early and is a 500.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        chunk = {"id": "chatcmpl-fake", "object": "chat.completion.chunk",
                 "created": 0, "model": model,
                 "choices": [{"index": 0,
                              "delta": {"content": "fake-ok"},
                              "finish_reason": None}]}
        self.wfile.write(b"data: " + json.dumps(chunk).encode()
                         + b"\n\ndata: [DONE]\n\n")
        self.wfile.flush()


ThreadingHTTPServer((host, port), Handler).serve_forever()
'''


# ------------------------------------------------------------- small helpers ----

class Interrupted(BaseException):
    """A signal ended the run: deliberately not an Exception, so it passes
    through run_step's guard and reaches the run's finally, which cleans up
    and exits non-zero."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


def http(port: int, method: str, path: str, body: str | None = None,
         timeout: float = 10.0) -> tuple[int, bytes]:
    """One request to the loopback port; (status, body), status 0 when the
    connect or read failed. Bodies are never printed by the harness."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body.encode() if body is not None else None, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()
    except OSError:
        return 0, b""


def chat(port: int) -> int:
    """The scripted chat request's status (the runbook's one request)."""
    return http(port, "POST", "/v1/chat/completions", CHAT_BODY)[0]


def normalize_models(raw: bytes) -> str:
    """The /v1/models body with the mask_keys zeroed, as the comparison key:
    two readings of the same router are equal, a restart's clock is not."""
    try:
        value = json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", "replace")

    def mask(node):
        if isinstance(node, dict):
            return {k: (0 if k in MASK_KEYS else mask(v)) for k, v in node.items()}
        if isinstance(node, list):
            return [mask(v) for v in node]
        return node

    return json.dumps(mask(value), sort_keys=True)


def read_tail(path: Path, limit: int = 400) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return data[-limit:].decode("utf-8", "replace").strip()


def free_port() -> int:
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def port_free(port: int) -> bool:
    # SO_REUSEADDR, as every real server here sets it (Python's HTTPServer and
    # the Rust listener alike): a TIME_WAIT socket from this run's own requests
    # must not read as "the port is still bound".
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def all_pids() -> list[int]:
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    return [int(n) for n in names if n.isdigit()]


def stat_fields(pid: int) -> tuple[str, int, int] | None:
    """(state, ppid, pgid) from /proc/<pid>/stat, None when unreadable."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    close = raw.rfind(")")
    if close < 0:
        return None
    fields = raw[close + 1:].split()
    try:
        return (fields[0], int(fields[1]), int(fields[2]))
    except (ValueError, IndexError):
        return None


def group_pids(pgid: int) -> list[int]:
    """Every live pid in the process group (a pid's /proc stat still counts
    while it is a zombie: the group is not gone until it is reaped)."""
    found = []
    for pid in all_pids():
        fields = stat_fields(pid)
        if fields is not None and fields[2] == pgid:
            found.append(pid)
    return found


def children_of(pid: int) -> list[int]:
    found = []
    for candidate in all_pids():
        fields = stat_fields(candidate)
        if fields is not None and fields[1] == pid:
            found.append(candidate)
    return found


def cmdline_has(pid: int, marker: str) -> bool:
    """True when /proc/<pid>/cmdline carries the marker: the identity of this
    run's engine children, so a reused pid number is never signalled."""
    if not marker:
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return marker.encode() in raw


def marker_pids(marker: str) -> list[int]:
    """Every live pid whose command line carries the marker. The marker is
    this run's fake-engine path under its scratch dir: unique to the run, so
    the scan is own-processes-only without pkill/pgrep or name patterns, and
    a zombie reads an empty cmdline and never matches."""
    if not marker:
        return []
    return [pid for pid in all_pids() if cmdline_has(pid, marker)]


def leads_own_group(pid: int) -> bool:
    fields = stat_fields(pid)
    return fields is not None and fields[2] == pid


def signal_quietly(pid: int, sig: signal.Signals, lead_group: bool) -> None:
    """End one verified pid: its own process group when it leads one (the
    engine spawner gives each engine its own group), else the pid itself.
    Only ever called on marker-verified or self-spawned pids."""
    try:
        if lead_group:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def end_marker_processes(marker: str, bound: float = KILL_WAIT) -> tuple[bool, str]:
    """End every process the marker finds - re-enumerated here, so an engine
    Flowtilla started after the snapshot is ended too - and verify the scan
    comes back empty. TERM, bounded wait, KILL the survivors, bounded wait."""
    for pid in marker_pids(marker):
        signal_quietly(pid, signal.SIGTERM, leads_own_group(pid))
    deadline = time.monotonic() + bound
    left = marker_pids(marker)
    while left and time.monotonic() < deadline:
        time.sleep(POLL)
        left = marker_pids(marker)
    for pid in left:
        signal_quietly(pid, signal.SIGKILL, leads_own_group(pid))
    deadline = time.monotonic() + KILL_WAIT
    left = marker_pids(marker)
    while left and time.monotonic() < deadline:
        time.sleep(POLL)
        left = marker_pids(marker)
    if left:
        return False, f"engine processes still alive: {left}"
    return True, "no engine process is left"


def kill_group(pgid: int, sig: signal.Signals) -> None:
    """Signal only a group this harness started, by its pid."""
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def spawn(argv: list[str], cwd: Path, log_path: Path,
          env_extra: dict[str, str] | None = None) -> subprocess.Popen:
    """Spawn in its own session, so the harness owns one process group per
    launch and can end a tree by its pid alone."""
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    with open(log_path, "ab") as log:
        return subprocess.Popen(
            argv, cwd=str(cwd), env=env, stdout=log, stderr=log,
            start_new_session=True)


def ref_python(ref_path: Path) -> Path | None:
    """The reference tree's own venv python - .venv/bin/python, then
    .venv/bin/python3 - never the harness's interpreter: the tree's packages
    live in its venv. None when the tree has no venv python."""
    for name in ("python", "python3"):
        candidate = ref_path / ".venv" / "bin" / name
        if candidate.exists():
            return candidate
    return None


def wait_health(port: int, popen: subprocess.Popen | None, timeout: float,
                err_log: Path | None = None) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout
    while True:
        if popen is not None and popen.poll() is not None:
            tail = read_tail(err_log) if err_log else ""
            return False, (f"the process exited with {popen.returncode} before "
                           "health answered 200"
                           + (f": {tail}" if tail else ""))
        status, _ = http(port, "GET", "/health", timeout=2.0)
        if status == 200:
            return True, ""
        if time.monotonic() >= deadline:
            return False, f"health did not answer 200 within {timeout:g} s"
        time.sleep(POLL)


def stop_tree(popen: subprocess.Popen, pgid: int, tag: str) -> tuple[bool, str]:
    """TERM the group, reap the launched pid, wait for the group to empty;
    past the bound, KILL the same group (still only this harness's pids) and
    say so. Returns (gone, detail)."""
    kill_group(pgid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_WAIT
    while time.monotonic() < deadline:
        popen.poll()  # reap the launched pid: a zombie still counts in its group
        if not group_pids(pgid):
            return True, f"{tag}: the pid tree is gone"
        time.sleep(POLL)
    kill_group(pgid, signal.SIGKILL)
    deadline = time.monotonic() + KILL_WAIT
    while time.monotonic() < deadline:
        popen.poll()
        if not group_pids(pgid):
            return False, f"{tag}: the tree needed a KILL to end"
        time.sleep(POLL)
    return False, f"{tag}: the group still holds {group_pids(pgid)}"


def wait_port_free(port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_free(port):
            return True
        time.sleep(POLL)
    return False


def git_stdout(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(args, check=False, cwd=str(cwd),
                              capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


# ------------------------------------------------------------ the stand-in ------

def stand_in(port: int) -> int:
    """The internal stdlib stand-in for the live Python router: the same routes
    the runbook's pre-checks and teardown read, with answers a restart repeats
    exactly (every clock value fixed at 0), so the baseline comparison is the
    router's own."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, code: int, body) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/health":
                self._send(200, {"status": "ok", "service": "basalt"})
            elif path == "/v1/models":
                self._send(200, STANDIN_MODELS)
            elif path == "/v1/status":
                self._send(200, {"service": "basalt", "status": "ok"})
            elif path == "/v1/cards":
                self._send(200, {"cards": []})
            elif path == "/slots":
                self._send(200, [])
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?")[0] == "/v1/chat/completions":
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                self._send(200, STANDIN_CHAT)
            else:
                self._send(404, {"error": "not found"})

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    return 0


# ------------------------------------------------------------------ the run -----

class DryRun:
    def __init__(self, args):
        self.args = args
        self.results: list[dict] = []
        self.info: dict = {}
        self.json_mode = args.json
        self.scratch: Path | None = None
        self.owns_scratch = False
        self.port = 0
        self.python: subprocess.Popen | None = None
        self.python_kind = ""
        self.python_ref = ""
        self.flowtilla: subprocess.Popen | None = None
        self.marker = ""
        self.engine_pids: list[int] = []
        self.baseline = ""
        self.models_restored = False
        self.interrupted = 0
        self.spawns: list[subprocess.Popen] = []

    # -- signals ----------------------------------------------------------------

    def install_signals(self) -> None:
        """INT/TERM end the run through the cleanup and exit non-zero: the
        handler raises past run_step's guard into the run's finally. A second
        signal takes the default action, so a repeated Ctrl-C still ends a run
        whose cleanup is wedged."""

        def handler(signum: int, frame) -> None:
            if self.interrupted:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
                return
            self.interrupted = signum
            raise Interrupted(signum)

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    # -- recording ------------------------------------------------------------

    def record(self, name: str, ok: bool, seconds: float, detail: str = "") -> None:
        self.results.append({
            "step": name,
            "result": "PASS" if ok else "FAIL",
            "seconds": round(seconds, 3),
            "detail": detail,
        })
        if not self.json_mode:
            line = f"{'PASS' if ok else 'FAIL'} {name} {seconds:.2f}s"
            if detail and not ok:
                line += f": {detail}"
            print(line, flush=True)

    def note(self, text: str) -> None:
        if not self.json_mode:
            print(f"rb1: {text}", flush=True)

    # -- steps ----------------------------------------------------------------

    def do_scratch(self) -> tuple[bool, str]:
        args = self.args
        if args.state_dir:
            state = Path(args.state_dir).resolve()
            given = True
        else:
            state = REPO / "logs" / f"rb1-dryrun-{os.getpid()}-{time.time_ns()}"
            given = False
        # The git root is read from the nearest existing ancestor, so a state
        # dir whose parents do not exist yet is still judged against the
        # checkout it will live in (the ignore guard must not skip it).
        probe = state
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        top = git_stdout(["git", "rev-parse", "--show-toplevel"], probe)
        if top:
            try:
                state.relative_to(Path(top))
            except ValueError:
                top = None
        if top:
            proc = subprocess.run(["git", "check-ignore", "-q", str(state)],
                                  check=False, cwd=top, capture_output=True)
            if proc.returncode != 0:
                return False, ("the state dir is inside a git checkout and not "
                               "git-ignored: state stays out of the repository")
        if not given and state.exists():
            return False, f"the default state dir exists: {state}"
        if state.exists() and any(state.iterdir()):
            return False, ("the state dir is not empty: this run owns it and "
                           "would remove it")
        state.mkdir(parents=True, exist_ok=True)
        self.scratch = state
        self.owns_scratch = True
        (state / "cache").mkdir(exist_ok=True)
        commit = git_stdout(["git", "rev-parse", "HEAD"], REPO)
        self.info["commit"] = commit
        self.note(f"state dir {state} (repo commit {commit or 'unknown'})")
        return True, ""

    def do_ports(self) -> tuple[bool, str]:
        self.port = free_port()
        if not port_free(self.port):
            return False, f"port {self.port} is not free"
        self.note(f"port {self.port}")
        return True, ""

    def do_python_start(self) -> tuple[bool, str]:
        assert self.scratch is not None
        ref = self.args.basalt_ref or os.environ.get("BASALT_REF") or ""
        if ref:
            ref_path = Path(ref).resolve()
            if not (ref_path / "serve" / "server.py").exists():
                return False, (f"--basalt-ref {ref} has no serve/server.py: "
                               "not a reference tree")
            ref_py = ref_python(ref_path)
            if ref_py is None:
                return False, (f"--basalt-ref {ref} has no venv python "
                               "(.venv/bin/python or .venv/bin/python3): the "
                               "tree's venv must be built first")
            self.python_kind = "reference (mock mode)"
            self.python_ref = str(ref_path)
            self.python = spawn(
                [str(ref_py), "-m", "serve.server", "--mock-engine",
                 "--host", "127.0.0.1", "--port", str(self.port)],
                ref_path, self.scratch / "python.out.log")
        else:
            self.python_kind = "stdlib stand-in (internal)"
            self.python = spawn(
                [sys.executable, str(Path(__file__).resolve()), "--stand-in",
                 "--port", str(self.port)],
                REPO, self.scratch / "python.out.log")
        self.spawns.append(self.python)
        self.note(f"python: {self.python_kind}"
                  + (f" at {self.python_ref}" if self.python_ref else ""))
        ok, why = wait_health(self.port, self.python, PYTHON_WAIT,
                              self.scratch / "python.out.log")
        return ok, why

    def do_baseline(self) -> tuple[bool, str]:
        assert self.scratch is not None
        status, raw = http(self.port, "GET", "/v1/models")
        if status != 200:
            return False, f"/v1/models answered {status}, not 200"
        self.baseline = normalize_models(raw)
        (self.scratch / "baseline.json").write_text(self.baseline, encoding="utf-8")
        for path, name in (("/slots", "slots"), ("/v1/cards", "cards"),
                           ("/v1/status", "status")):
            status, raw = http(self.port, "GET", path)
            (self.scratch / f"baseline-{name}.json").write_bytes(raw)
            if status != 200:
                return False, f"{path} answered {status}, not 200"
        return True, "the baseline is captured"

    def do_precheck_strays(self) -> tuple[bool, str]:
        assert self.python is not None
        spawned = {p.pid for p in self.spawns}
        kids = children_of(os.getpid())
        unexpected = [k for k in kids if k not in spawned]
        group = group_pids(self.python.pid)
        extra = [p for p in group if p != self.python.pid]
        if unexpected or extra:
            return False, (f"stray processes: harness children {unexpected}, "
                           f"python group {extra}")
        return True, ("the harness's children are the ones it spawned; the "
                      "python's group holds its pid alone")

    def do_stop_python(self) -> tuple[bool, str]:
        assert self.python is not None
        ok, why = stop_tree(self.python, self.python.pid, "python")
        if not ok:
            return False, why
        if not wait_port_free(self.port, STOP_WAIT):
            return False, f"port {self.port} is still bound after the python ended"
        return True, "the python tree is gone and the port is free"

    def do_flowtilla_start(self) -> tuple[bool, str]:
        assert self.scratch is not None
        binary = Path(self.args.flowtilla)
        if not binary.exists():
            return False, f"no flowtilla binary at {binary}"
        stat = binary.stat()
        self.info["flowtilla"] = {
            "binary": str(binary.resolve()), "size": stat.st_size,
            "mtime": int(stat.st_mtime),
        }
        self.note(f"flowtilla: {self.info['flowtilla']['binary']} "
                  f"(commit {self.info.get('commit') or 'unknown'})")
        engine = self.scratch / "fake_engine.py"
        engine.write_text(FAKE_ENGINE_SRC, encoding="utf-8")
        # The marker: this run's engine identity. Every engine child carries
        # this path in its command line, so the stop and the cleanup can find
        # and end them without pkill/pgrep or any name pattern.
        self.marker = str(engine)
        trigger = self.scratch / "trigger"
        config = {
            "version": 2, "server": {}, "engine": {},
            "profiles": [{
                "name": "fake",
                "argv": [sys.executable, str(engine), "--host", "127.0.0.1",
                         "--port", "{port}", "--trigger", str(trigger)],
                "env": [],
                "health": {"path": "/health", "loading_status": [503],
                           "ready_status": 200},
                "stop": "signals",
                "caps": {"tools": False, "grammar": False, "logprobs": False,
                         "vision": False, "prompt_cache": False,
                         "multi_card": "one"},
            }],
            "models": [{"model": "fake-model", "alias": ALIAS,
                        "backend": "openai_child", "profile": "fake"}],
        }
        config_path = self.scratch / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        try:
            self.flowtilla = spawn(
                [str(binary), "--config", str(config_path), "--host", "127.0.0.1",
                 "--port", str(self.port)],
                self.scratch, self.scratch / "flowtilla.err.log",
                {"XDG_CACHE_HOME": str(self.scratch / "cache"), "RUST_LOG": "info"})
        except OSError as err:
            return False, f"the flowtilla binary does not spawn: {err}"
        self.spawns.append(self.flowtilla)
        return True, ""

    def do_health(self) -> tuple[bool, str]:
        assert self.scratch is not None and self.flowtilla is not None
        ok, why = wait_health(self.port, self.flowtilla, HEALTH_WAIT,
                              self.scratch / "flowtilla.err.log")
        return ok, why

    def do_chat(self) -> tuple[bool, str]:
        assert self.flowtilla is not None
        # Recorded by the marker, not by one parent walk: the engines run in
        # process groups of their own (the spawner gives each its own), and
        # this record is only the first sighting - the stop and the cleanup
        # re-enumerate, so an engine started later is found too.
        self.engine_pids = sorted(marker_pids(self.marker))
        status = chat(self.port)
        if not 200 <= status < 300:
            return False, f"the chat answered {status}, not 2xx"
        return True, f"the chat answered {status}; engine pids {self.engine_pids}"

    def do_soak(self) -> tuple[bool, str]:
        count = bad = 0
        deadline = time.monotonic() + self.args.soak_secs
        while time.monotonic() < deadline:
            status = chat(self.port)
            count += 1
            if not 200 <= status < 300:
                bad += 1
            time.sleep(0.05)
        if bad:
            return False, f"{count} chat requests, {bad} non-2xx"
        return True, f"{count} chat requests, all 2xx"

    def do_plant(self) -> tuple[bool, str]:
        assert self.scratch is not None
        (self.scratch / "trigger").write_text("planted\n", encoding="utf-8")
        return True, "the trigger file is planted"

    def do_trigger(self) -> tuple[bool, str]:
        assert self.flowtilla is not None
        deadline = time.monotonic() + TRIGGER_WAIT
        asked = 0
        while time.monotonic() < deadline:
            if self.flowtilla.poll() is not None:
                return False, "flowtilla is gone before the trigger was seen"
            status = chat(self.port)
            asked += 1
            if status >= 500:
                return True, (f"the planted 5xx reached the client after "
                              f"{asked} request(s) (status {status})")
            time.sleep(0.2)
        return False, f"no 5xx within {TRIGGER_WAIT:g} s after planting"

    def do_rb_stop(self) -> tuple[bool, str]:
        assert self.flowtilla is not None
        # Record the engines while they are still alive - the stop ends them -
        # then sweep by the marker, which re-enumerates: an engine Flowtilla
        # restarted after the snapshot is ended here too, and the sweep
        # verifies the scan comes back empty.
        self.engine_pids = sorted(
            set(self.engine_pids) | set(marker_pids(self.marker)))
        ok, why = stop_tree(self.flowtilla, self.flowtilla.pid, "flowtilla")
        if not ok:
            return False, why
        eng_ok, eng_why = end_marker_processes(self.marker)
        if not wait_port_free(self.port, STOP_WAIT):
            return False, f"port {self.port} is still bound after flowtilla ended"
        if not eng_ok:
            return False, eng_why
        return True, f"the flowtilla tree is gone and the port is free; {eng_why}"

    def do_rb_python(self) -> tuple[bool, str]:
        self.python = None
        return self.do_python_start()

    def do_rb_models(self) -> tuple[bool, str]:
        status, raw = http(self.port, "GET", "/v1/models")
        if status != 200:
            return False, f"/v1/models answered {status}, not 200"
        if normalize_models(raw) != self.baseline:
            return False, "/v1/models differs from the baseline"
        self.models_restored = True
        return True, "the baseline /v1/models is back"

    def do_rb_chat(self) -> tuple[bool, str]:
        status = chat(self.port)
        if not 200 <= status < 300:
            return False, f"the chat answered {status}, not 2xx"
        return True, f"the chat answered {status}"

    # -- the cleanup ------------------------------------------------------------

    def cleanup(self) -> tuple[bool, str]:
        problems: list[str] = []
        if self.marker:
            self.engine_pids = sorted(
                set(self.engine_pids) | set(marker_pids(self.marker)))
        for popen in self.spawns:
            if popen.poll() is None:
                kill_group(popen.pid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_WAIT
        for popen in self.spawns:
            while popen.poll() is None and time.monotonic() < deadline:
                time.sleep(POLL)
            if popen.poll() is None:
                kill_group(popen.pid, signal.SIGKILL)
                # A killed pid takes a moment to leave /proc: poll it, never
                # assume the group read that follows sees the end.
                kill_deadline = time.monotonic() + KILL_WAIT
                while popen.poll() is None and time.monotonic() < kill_deadline:
                    time.sleep(POLL)
        if self.marker:
            eng_ok, eng_why = end_marker_processes(self.marker)
            if not eng_ok:
                problems.append(eng_why)
        for pgid in {p.pid for p in self.spawns}:
            left = group_pids(pgid)
            if left:
                problems.append(f"pgid {pgid} still holds {left}")
        if not port_free(self.port):
            problems.append(f"port {self.port} is still bound")
        if self.scratch is not None and self.owns_scratch:
            shutil.rmtree(self.scratch, ignore_errors=True)
            if self.scratch.exists():
                problems.append("the scratch dir is still there")
        if problems:
            return False, "; ".join(problems)
        return True, "no leftover pid, port or file"

    def run_step(self, name: str, fn) -> bool:
        start = time.monotonic()
        try:
            result = fn()
            ok, detail = result if isinstance(result, tuple) else (bool(result), "")
        # A step that raises is a failed step, not a crash. (Interrupted is a
        # BaseException on purpose: a signal reaches the run's finally.)
        except Exception as err:  # noqa: BLE001
            ok, detail = False, f"{type(err).__name__}: {err}"
        self.record(name, ok, time.monotonic() - start, detail)
        return ok

    def run(self) -> int:
        self.install_signals()
        plan = [
            ("scratch", self.do_scratch),
            ("ports", self.do_ports),
            ("python-start", self.do_python_start),
            ("baseline", self.do_baseline),
            ("precheck-strays", self.do_precheck_strays),
            ("stop-python", self.do_stop_python),
            ("flowtilla-start", self.do_flowtilla_start),
            ("health", self.do_health),
            ("chat", self.do_chat),
        ]
        if self.args.soak_secs > 0:
            plan.append(("soak", self.do_soak))
        plan += [
            ("plant-trigger", self.do_plant),
            ("trigger-detected", self.do_trigger),
            ("rollback-stop-flowtilla", self.do_rb_stop),
            ("rollback-python-start", self.do_rb_python),
            ("rollback-models", self.do_rb_models),
            ("rollback-chat", self.do_rb_chat),
        ]
        try:
            aborted = False
            for name, fn in plan:
                if aborted:
                    break
                if not self.run_step(name, fn):
                    aborted = True
        except Interrupted as intr:
            self.record("interrupt", False, 0.0,
                        f"signal {intr.signum} ended the run; the cleanup "
                        "ends what is left")
        finally:
            # The cleanup must finish: further INT/TERM are ignored while it
            # runs, so an interrupt cannot leave the trees half-ended.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            self.run_step("cleanup", self.cleanup)
        ok = all(row["result"] == "PASS" for row in self.results)
        if self.json_mode:
            doc = {
                "ok": ok,
                "interrupted": self.interrupted or None,
                "python": {"kind": self.python_kind, "ref": self.python_ref or None},
                "flowtilla": self.info.get("flowtilla"),
                "commit": self.info.get("commit"),
                "port": self.port,
                "pids": {
                    "python": self.python.pid if self.python else None,
                    "flowtilla": self.flowtilla.pid if self.flowtilla else None,
                    "engine": self.engine_pids,
                },
                "models_restored": self.models_restored,
                "steps": self.results,
            }
            print(json.dumps(doc, separators=(",", ":")), flush=True)
        else:
            total = sum(row["seconds"] for row in self.results)
            passed = sum(1 for row in self.results if row["result"] == "PASS")
            failed = len(self.results) - passed
            print(f"dry run: {'ok' if ok else 'not ok'} "
                  f"({passed} passed, {failed} failed, {total:.2f}s)", flush=True)
        return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="The RB1 dry-run harness: the runbook's spine on one host, "
                    "no GPU work (docs/cutover/runbook.md section 8).")
    parser.add_argument("--flowtilla",
                        default=str(REPO / "target" / "release" / "flowtilla"),
                        help="the Flowtilla binary (default target/release/flowtilla)")
    parser.add_argument("--basalt-ref", default=None,
                        help="the reference tree whose serve.server runs in mock "
                             "mode as the live Python, on the tree's own venv "
                             "python (env BASALT_REF is the fallback)")
    parser.add_argument("--state-dir", default=None,
                        help="the scratch state dir (created and removed by this "
                             "run; default under the repository's logs/)")
    parser.add_argument("--soak-secs", type=float, default=0.0,
                        help="the short soak's length in seconds (0 skips it)")
    parser.add_argument("--json", action="store_true",
                        help="print the run as one compact JSON document")
    parser.add_argument("--stand-in", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--port", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.stand_in:
        if not args.port:
            parser.error("--stand-in needs --port")
        return stand_in(args.port)
    return DryRun(args).run()


if __name__ == "__main__":
    sys.exit(main())