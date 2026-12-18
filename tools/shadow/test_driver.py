#!/usr/bin/env python3
"""Tests for the SH1 shadow driver, slice 1 (tools/shadow/driver.py).

Deterministic and bounded: the unit tests exercise the driver's pure helpers
(record loading, vision detection, API-key handling, config preparation,
launcher generation, path-exact engine discovery, snapshot normalization,
report privacy) with no subprocesses; the driver-level tests run the real
replay orchestration against two tiny stdlib stub routers (an HTTP server plus
a unix control socket standing in for the engine wrapper's hold protocol), so
no real Python tree, pack file, GPU or network beyond loopback is needed. One
test class drives the real engine wrapper over the scripted fake child through
the generated launcher, and the optional integration smoke launches the real
reference and Flowtilla and is skipped, visibly, unless the environment points
at them.

Scratch lives under logs/tmp/sh1-driver/ (git-ignored), never /tmp.

Run:  python3 -m unittest -v tools/shadow/test_driver.py
"""
import argparse
import http.server
import itertools
import json
import os
import pathlib
import select
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest
import unittest.mock as mock

HERE = pathlib.Path(__file__).resolve().parent
# The repository root: this file sits at <repo>/tools/shadow/test_driver.py, so
# the file path's parents[2] is the repo (compare.py's REPO_ROOT the same way).
REPO = pathlib.Path(__file__).resolve().parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare  # noqa: E402
import driver  # noqa: E402

SCRATCH = REPO / "logs" / "tmp" / "sh1-driver"

FAKE_CHILD = HERE / "wrapper" / "fake_child.py"
STUB_REAL = HERE / "wrapper" / "stub_real.py"

#: The API model name a recorded request carries.
MODEL = "stub-model"
#: The model file path the router hands its engine as ``--model <path>``. The
#: engine entries are matched by exactly this word, never by the alias.
MODEL_PATH = "/fake-models/stub-model.basalt"


# --------------------------------------------------------------------------
# Helpers: records and stub routers
# --------------------------------------------------------------------------

def make_rec(rid, start, path="/v1/chat/completions", body=None, *,
             method="POST", stream=False, model=MODEL, error=None,
             req_headers=None, end_ms=5):
    """One recorder v1 record dict. `body` defaults to a chat-completions body
    with a prompt the report-privacy tests can look for."""
    if body is None:
        body = {"model": model, "stream": stream,
                "messages": [{"role": "user", "content": "PROMPT-SECRET-%s" % rid}]}
    if isinstance(body, dict):
        body = json.dumps(body)
    rec = {"v": 1, "id": rid, "start": start, "method": method, "path": path,
           "req_headers": req_headers or [], "req_body": body, "status": 200,
           "resp_headers": [], "chunks": [], "end_ms": end_ms, "error": error,
           "truncated": False}
    return rec


def vision_body(model=MODEL):
    """An OpenAI chat body carrying an image part."""
    return {"model": model, "stream": False,
            "messages": [{"role": "user",
                          "content": [{"type": "text", "text": "hi"},
                                      {"type": "image_url",
                                       "image_url": {"url": "data:image/png;base64,AA"}}]}]}


def write_recording(path, recs):
    with open(path, "w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    return str(path)


def write_pack(path, meta=None):
    """A minimal version-2 .basalt pack carrying a ``meta`` section, in the
    format of the reference tree's tools/model_file.py - written here
    independently of the driver's reader: a 64 KiB header holding a 64-byte
    header struct (magic, version, section count, file bytes, pad) and
    128-byte section entries (name, offset, size, sha256, reserved), then the
    section bytes. `meta` None writes no sections at all."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = 64 * 1024
    body = json.dumps(meta).encode("utf-8") if meta is not None else b""
    head = bytearray(header_bytes)
    struct.pack_into("<8sIIQ40s", head, 0, b"BASALTMF", 2,
                     1 if body else 0, header_bytes + len(body), b"")
    if body:
        struct.pack_into("<64sQQ32s16s", head, 64, b"meta",
                         header_bytes, len(body), b"\0" * 32, b"\0" * 16)
    path.write_bytes(bytes(head) + body)
    return path


def default_chat_body(model=MODEL):
    return json.dumps({
        "id": "chatcmpl-abc123", "object": "chat.completion", "created": 1234567890,
        "model": model,
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": "hello"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})


SSE_BODY = (
    "event: content_block_delta\r\n"
    "data: {\"type\": \"content_block_delta\", \"delta\": {\"text\": \"hello\"}}\r\n"
    "\r\n"
    "event: message_stop\r\n"
    "data: {\"type\": \"message_stop\"}\r\n"
    "\r\n"
)
#: The same stream with one frame's event name changed: a planted SSE
#: difference that survives normalization (no id pattern or mask key touches
#: these values).
SSE_BODY_DIFFERENT = SSE_BODY.replace("content_block_delta", "content_block_start")
SSE_HEADERS = [("Content-Type", "text/event-stream")]


def default_snapshot(model=MODEL):
    """One router's four snapshot documents. ``/slots`` is a bare JSON array,
    the shape both real routers answer it with (the driver wraps a top-level
    array as ``{"slots": [...]}`` before compare.py sees it)."""
    return {
        "/slots": [],
        "/v1/cards": {"cards": [{"card": 0, "total_mib": 8192, "free_mib": 8192}]},
        "/v1/status": {"status": "ok"},
        "/v1/models": {"data": [{"id": model, "object": "model"}],
                       "models": [{"id": model, "object": "model"}]},
    }


class StubRouter:
    """A tiny stdlib stand-in for one router plus its engine wrapper.

    It runs an HTTP server answering ``/health``, the four snapshot routes and
    generation requests; a unix control socket answering ``STATUS``/``RELEASE``
    (the wrapper's hold protocol - a generation request is held at its first
    token until released); an engine-stream file the request appends to; and an
    engine entry registered in a fake-hardware state whose argv carries the
    model file path (``--model <path>``), which is what the driver discovers
    engines by. Admin routes and models the stub does not serve are answered
    at once - no engine, no hold - so those requests never stall the replay.
    Everything runs in threads of the test process; no GPU, no network beyond
    loopback. The "engine" pid is the test process's pid, which the driver's
    cleanup never signals (driver._terminate_pid guards its own pid).
    """

    def __init__(self, *, name, hw_state, engine_dir, model=MODEL,
                 model_path=MODEL_PATH,
                 response_status=200, response_body=None, response_headers=None,
                 snapshot_docs=None, snapshot_status=None,
                 stream_bytes=b"PROMPT 5\nhello\n", hold=True,
                 capacity=2, mode="batch", api_key=None):
        self.name = name
        self.model = model
        self.model_path = model_path
        self.capacity = int(capacity)
        self.mode = mode
        self.api_key = api_key
        self._killed = False
        self._loaded = {}
        self._mibs = {}
        self._engine_seq = 0
        self.hw_state = pathlib.Path(hw_state)
        self.engine_dir = pathlib.Path(engine_dir)
        self.engine_dir.mkdir(parents=True, exist_ok=True)
        self.pid = os.getpid()
        self.control_sock = self.engine_dir / ("ctl.%d.sock" % self.pid)
        self.stream_file = self.engine_dir / ("stream.%d.bin" % self.pid)
        self.response_status = response_status
        self.response_body = (default_chat_body(model) if response_body is None
                              else response_body)
        self.response_headers = ([("Content-Type", "application/json")]
                                 if response_headers is None else response_headers)
        self.snapshot_docs = (default_snapshot(model) if snapshot_docs is None
                              else snapshot_docs)
        #: route -> a status other than 200 the snapshot GETs answer with.
        self.snapshot_status = snapshot_status or {}
        self.stream_bytes = stream_bytes
        self.hold = hold
        self._hold_lock = threading.Lock()
        self._hold_cv = threading.Condition(self._hold_lock)
        self._held_slots = {}
        self._next_slot = 0
        self._active_lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self._stopping = threading.Event()
        self._register_engine()
        self._start()

    # -- fake-hardware registration ----------------------------------------
    def _path_for(self, alias):
        if alias == self.model:
            return self.model_path
        return "/fake-models/%s.basalt" % alias

    def _write_engines(self):
        doc = driver.read_state_doc(self.hw_state)
        entries = []
        for alias, model_path in self._loaded.items():
            entries.append({
                "pid": self.pid, "child_pid": self.pid + 1, "cards": [0],
                "mib": int(self._mibs.get(alias, 1024)),
                "argv": (["--serve", "--model", model_path]
                         + (["--max-running", str(self.capacity)]
                            if self.mode == "batch" else [])),
                "started": "2026-12-17T00:00:00.%06dZ" % self._engine_seq})
        doc["engines"] = entries
        self.hw_state.write_text(json.dumps(doc), encoding="utf-8")

    def _register_engine(self):
        self._loaded[self.model] = self.model_path
        self._mibs[self.model] = 1024
        self._write_engines()

    def _admin_load(self, alias):
        self._killed = False
        doc = driver.read_state_doc(self.hw_state)
        ram = doc.get("ram") if isinstance(doc.get("ram"), dict) else {}
        available = ram.get("MemAvailable")
        if isinstance(available, (int, float)) and available < 1024 * 1024:
            return (503, [("Content-Type", "application/json"),
                          ("Retry-After", "5")],
                    json.dumps({"error": {"type": "server_error",
                                          "message": "RAM below floor"}}))
        if alias is not None and alias not in self._loaded:
            self._loaded.clear()
            self._mibs.clear()
        if alias is not None:
            self._loaded[alias] = self._path_for(alias)
            self._mibs[alias] = 1024
        self._engine_seq += 1
        self._write_engines()
        return 200, [("Content-Type", "application/json")], "{}"

    def _admin_unload(self, alias=None):
        if alias is None:
            self._loaded.clear()
            self._mibs.clear()
        else:
            self._loaded.pop(alias, None)
            self._mibs.pop(alias, None)
        self._engine_seq += 1
        self._write_engines()
        return 200, [("Content-Type", "application/json")], "{}"

    def _admin_sleep(self):
        for alias in list(self._loaded):
            self._mibs[alias] = 0
        self._write_engines()
        return 200, [("Content-Type", "application/json")], "{}"

    def _admin_wake(self):
        for alias in list(self._loaded):
            self._mibs[alias] = 1024
        self._write_engines()
        return 200, [("Content-Type", "application/json")], "{}"

    # -- servers ------------------------------------------------------------
    def _start(self):
        self._http = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), self._make_handler())
        self.port = self._http.server_address[1]
        threading.Thread(target=self._http.serve_forever, daemon=True).start()
        self._ctl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._ctl.bind(str(self.control_sock))
        os.chmod(str(self.control_sock), 0o600)
        self._ctl.listen(8)
        threading.Thread(target=self._ctl_loop, daemon=True).start()

    def _make_handler(self):
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def _send(self, status, headers, body):
                self.send_response(status)
                for key, value in headers:
                    self.send_header(key, value)
                if status == 204:
                    # 204 carries no body and no Content-Length.
                    self.end_headers()
                    return
                data = body.encode("utf-8") if isinstance(body, str) else body
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                route = self.path.split("?", 1)[0]
                allowed_hosts = ("127.0.0.1:%d" % stub.port,
                                 "localhost:%d" % stub.port)
                if (stub.api_key is None
                        and self.headers.get("Host", "") not in allowed_hosts):
                    self._send(403, [("Content-Type", "application/json")],
                               json.dumps({"error": "Host not allowed"}))
                    return
                if (stub.api_key is not None and route.startswith("/v1/")
                        and self.headers.get("Authorization")
                        != "Bearer " + stub.api_key):
                    self._send(401, [("Content-Type", "application/json")],
                               json.dumps({"error": "unauthorized"}))
                    return
                if route == "/health":
                    self._send(200, [("Content-Type", "application/json")], "{}")
                elif route in stub.snapshot_docs:
                    forced = stub.snapshot_status.get(route)
                    if forced is not None and forced != 200:
                        self._send(forced, [("Content-Type", "application/json")],
                                   json.dumps({"error": "forced snapshot failure"}))
                    else:
                        self._send(200, [("Content-Type", "application/json")],
                                   json.dumps(stub.snapshot_docs[route]))
                else:
                    self._send(404, [("Content-Type", "application/json")], "{}")

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                route = self.path.split("?", 1)[0]
                allowed_hosts = ("127.0.0.1:%d" % stub.port,
                                 "localhost:%d" % stub.port)
                if (stub.api_key is None
                        and self.headers.get("Host", "") not in allowed_hosts):
                    self._send(403, [("Content-Type", "application/json")],
                               json.dumps({"error": "Host not allowed"}))
                    return
                if (stub.api_key is not None and route.startswith("/v1/")
                        and self.headers.get("Authorization")
                        != "Bearer " + stub.api_key):
                    self._send(401, [("Content-Type", "application/json")],
                               json.dumps({"error": "unauthorized"}))
                    return
                if driver.is_admin("POST", route):
                    try:
                        admin_body = json.loads(raw.decode("utf-8", "replace")) if raw else {}
                    except ValueError:
                        admin_body = {}
                    alias = admin_body.get("model") if isinstance(admin_body, dict) else None
                    if route == "/v1/load":
                        status, headers, body = stub._admin_load(alias)
                        self._send(status, headers, body)
                    elif route == "/v1/unload":
                        status, headers, body = stub._admin_unload(alias)
                        self._send(status, headers, body)
                    elif route == "/sleep":
                        status, headers, body = stub._admin_sleep()
                        self._send(status, headers, body)
                    elif route == "/wake":
                        status, headers, body = stub._admin_wake()
                        self._send(status, headers, body)
                    elif route == "/v1/cards":
                        busy = bool(stub._held_map())
                        self._send(202 if busy else 200,
                                   [("Content-Type", "application/json")],
                                   json.dumps({"status": "pending" if busy else "ok"}))
                    else:
                        self._send(200, [("Content-Type", "application/json")], "{}")
                    return
                named = None
                obj = None
                try:
                    obj = json.loads(raw.decode("utf-8", "replace"))
                    if isinstance(obj, dict):
                        named = obj.get("model")
                except ValueError:
                    named = None
                if named != stub.model:
                    # A model the stub does not serve: answered at once, no
                    # engine involved (as the real routers answer a model they
                    # cannot load).
                    self._send(404, [("Content-Type", "application/json")],
                               json.dumps({"error": "model not found",
                                           "model": named}))
                    return
                if route in ("/v1/chat/completions", "/v1/messages") and not (
                        isinstance(obj, dict) and isinstance(obj.get("messages"), list)):
                    self._send(400, [("Content-Type", "application/json")],
                               json.dumps({"error": "missing messages"}))
                    return
                with stub._active_lock:
                    stub._active += 1
                    stub.max_active = max(stub.max_active, stub._active)
                try:
                    # A generation request auto-loads an unloaded model.
                    if stub.model not in stub._loaded:
                        stub._killed = False
                        stub._loaded[stub.model] = stub.model_path
                        stub._mibs[stub.model] = 1024
                        stub._engine_seq += 1
                        stub._write_engines()
                    messages = obj.get("messages") if isinstance(obj, dict) else None
                    continuation = (isinstance(messages, list)
                                    and len(messages) > 1
                                    and any(isinstance(m, dict)
                                            and m.get("role") == "assistant"
                                            for m in messages))
                    suffix = b"PMATCH 1 1:5\n" if continuation else b""
                    with open(stub.stream_file, "ab") as handle:
                        handle.write(stub.stream_bytes + suffix)
                    if stub.hold:
                        _slot, released = stub._begin_hold()
                        released.wait(timeout=30)
                    if stub._killed:
                        self._send(500, [("Content-Type", "application/json")],
                                   json.dumps({"error": {
                                       "type": "server_error",
                                       "message": "engine died"}}))
                        return
                    body = stub.response_body
                    if continuation:
                        try:
                            value = json.loads(body)
                        except (ValueError, TypeError):
                            value = None
                        if isinstance(value, dict):
                            usage = value.setdefault("usage", {})
                            if isinstance(usage, dict):
                                usage["prompt_tokens_details"] = {"cached_tokens": 5}
                            body = json.dumps(value)
                    self._send(stub.response_status, stub.response_headers, body)
                finally:
                    with stub._active_lock:
                        stub._active -= 1

        return Handler

    def _begin_hold(self):
        """Register one held request and return its slot and release event.
        A request's hold exists in STATUS until RELEASE; in batch mode at most
        `capacity` requests hold at once (the rest queue until a slot frees),
        and in solo mode one request holds the solo token."""
        with self._hold_cv:
            limit = 1
            if self.mode == "batch":
                limit = max(1, self.capacity)
            while len(self._held_slots) >= limit and not self._stopping.is_set():
                self._hold_cv.wait(timeout=0.05)
            slot = self._next_slot
            self._next_slot += 1
            released = threading.Event()
            self._held_slots[slot] = released
            return slot, released

    def _held_map(self):
        with self._hold_lock:
            return dict(self._held_slots)

    def _release_slots(self, slot=None):
        with self._hold_cv:
            if slot is None:
                slots = list(self._held_slots)
            elif slot in self._held_slots:
                slots = [slot]
            else:
                slots = []
            events = [self._held_slots.pop(s) for s in slots]
        for event in events:
            event.set()
        with self._hold_cv:
            self._hold_cv.notify_all()
        return slots

    def _ctl_loop(self):
        while not self._stopping.is_set():
            try:
                conn, _ = self._ctl.accept()
            except OSError:
                break
            threading.Thread(target=self._ctl_handle, args=(conn,),
                             daemon=True).start()

    def _ctl_handle(self, conn):
        try:
            reader = conn.makefile("rb")
            while True:
                line = reader.readline()
                if not line:
                    break
                words = line.decode("utf-8", "replace").split()
                head = words[0].upper() if words else ""
                if head == "STATUS":
                    held = self._held_map()
                    if self.mode == "solo":
                        status = {"mode": "solo", "solo_held": bool(held),
                                  "solo_held_lines": 1 if held else 0,
                                  "slots": {}, "pending_slots": {},
                                  "released_slots": [],
                                  "child_pid": self.pid + 1,
                                  "child_alive": True, "wrapper_pid": self.pid}
                    else:
                        status = {"mode": "batch", "solo_held": False,
                                  "solo_held_lines": 0,
                                  "slots": {str(slot): 1 for slot in sorted(held)},
                                  "pending_slots": {}, "released_slots": [],
                                  "child_pid": self.pid + 1,
                                  "child_alive": True, "wrapper_pid": self.pid}
                    conn.sendall(("OK " + json.dumps(status)).encode() + b"\n")
                elif head == "RELEASE":
                    if len(words) == 2 and words[1].isdigit():
                        self._release_slots(int(words[1]))
                    else:
                        self._release_slots()
                    conn.sendall(b"OK\n")
                elif head == "KILL":
                    # The stub is the test process: never signal it. Mark the
                    # fake engine dead, remove its registered entry (as the
                    # real wrapper does when its child dies), and release the
                    # held request so both routers answer with the failure.
                    self._killed = True
                    self._loaded.clear()
                    self._mibs.clear()
                    self._engine_seq += 1
                    self._write_engines()
                    self._release_slots()
                    conn.sendall(b"OK killing SIGKILL\n")
                else:
                    conn.sendall(b"ERR unknown control command\n")
        except (OSError, ValueError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def stop(self):
        self._stopping.set()
        with self._hold_cv:
            self._hold_cv.notify_all()
        self._release_slots()
        try:
            self._http.shutdown()
        except OSError:
            pass
        self._http.server_close()
        try:
            self._ctl.close()
        except OSError:
            pass
        try:
            os.unlink(str(self.control_sock))
        except OSError:
            pass


class DriverHarness:
    """Two stub routers wired as the shadow's two sides, with a ReplaySession
    and a ShadowReport ready to run a record set.

    The config carries one model under an alias; the ModelMap built from it
    resolves the request's model field to the model file path the engines are
    registered with, exactly as the driver does for a real prepared config.

    The engine directories are one level deep (``e``/``f``) and the scratch is
    short: an AF_UNIX control-socket path is capped at 107 chars on Linux, so
    the whole ``scratch/e/ctl.<pid>.sock`` path has to stay under it (the real
    driver guards this too - see ``driver.check_sock_path``)."""

    def __init__(self, test, *, python_kw=None, flowtilla_kw=None,
                 api_key=None):
        self.scratch = test._scratch
        self.scratch.mkdir(parents=True, exist_ok=True)
        states = driver.write_router_states(self.scratch, driver.default_hw_state())
        self.py_state = states["python"]
        self.ft_state = states["flowtilla"]
        self.py_engines = self.scratch / "e"
        self.ft_engines = self.scratch / "f"
        driver.check_sock_path(self.py_engines)
        driver.check_sock_path(self.ft_engines)
        py_kw = dict(python_kw or {})
        ft_kw = dict(flowtilla_kw or {})
        if api_key is not None:
            py_kw.setdefault("api_key", api_key)
            ft_kw.setdefault("api_key", api_key)
        self.python_stub = StubRouter(
            name="python", hw_state=self.py_state,
            engine_dir=self.py_engines, **py_kw)
        self.flowtilla_stub = StubRouter(
            name="flowtilla", hw_state=self.ft_state,
            engine_dir=self.ft_engines, **ft_kw)
        self.reference = driver.Server(
            "python", host="127.0.0.1", port=self.python_stub.port,
            hw_state=self.py_state, engine_dir=self.py_engines, proc=None,
            api_key=api_key)
        self.flowtilla = driver.Server(
            "flowtilla", host="127.0.0.1", port=self.flowtilla_stub.port,
            hw_state=self.ft_state, engine_dir=self.ft_engines, proc=None,
            api_key=api_key)
        self.cfg = {"version": 2, "models": [{"model": MODEL_PATH, "alias": MODEL}]}
        self.model_map = driver.ModelMap.from_config(self.cfg)
        self.report = driver.ShadowReport(
            reference_commit="refcommit", flowtilla_commit="ftcommit",
            recording={"start": "2026-12-17T10:00:00.000Z",
                       "end": "2026-12-17T10:00:01.000Z", "count": 1})
        self.session = driver.ReplaySession(
            reference=self.reference, flowtilla=self.flowtilla,
            normalizer=compare.Normalizer.load_rules(), timeout=15.0,
            pace="asap", report=self.report, model_map=self.model_map,
            api_key=api_key)

    def close(self):
        self.python_stub.stop()
        self.flowtilla_stub.stop()
        shutil.rmtree(self.scratch, ignore_errors=True)


_scratch_counter = itertools.count(1)


class DriverTest(unittest.TestCase):
    """Base: a per-test scratch under the ignored logs tree. The name is short
    (``t<counter>``): the driver-level tests bind AF_UNIX control sockets under
    it, and those paths are capped at 107 chars."""

    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self._scratch = SCRATCH / ("t%d" % next(_scratch_counter))
        self._scratch.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self._scratch, ignore_errors=True)


# --------------------------------------------------------------------------
# Unit tests: records, vision, headers
# --------------------------------------------------------------------------

class TestRecords(DriverTest):
    def test_load_sorts_by_start(self):
        path = write_recording(self._scratch / "r.jsonl", [
            make_rec("late", "2026-12-17T10:00:05.000Z"),
            make_rec("early", "2026-12-17T10:00:01.000Z"),
            make_rec("mid", "2026-12-17T10:00:03.000Z")])
        loaded = driver.load_records([path])
        self.assertEqual([r.id for r in loaded], ["early", "mid", "late"])
        self.assertEqual([r.offset for r in loaded], [0.0, 2.0, 4.0])

    def test_vision_shapes_detected(self):
        cases = [
            ({"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "x"}}]}]}, True),
            ({"messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64",
                                             "media_type": "image/png",
                                             "data": "AA"}}]}]}, True),
            ({"input": [{"type": "input_image", "image_url": "x"}]}, True),
            ({"messages": [{"role": "user", "content": [
                {"type": "video", "video": {"url": "x"}}]}]}, True),
            ({"messages": [{"role": "user", "content": "plain text"}]}, False),
            ({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "hi"}]}]}, False),
        ]
        for body, expected in cases:
            self.assertEqual(driver._has_vision(body), expected, body)

    def test_vision_record_flagged_and_kind(self):
        path = write_recording(self._scratch / "v.jsonl",
                               [make_rec("v1", "2026-12-17T10:00:01.000Z",
                                         body=vision_body())])
        loaded = driver.load_records([path])
        self.assertTrue(loaded[0].is_vision)
        self.assertEqual(loaded[0].api, "openai-chat")

    def test_build_request_headers(self):
        headers = driver.build_request_headers(
            [["Content-Type", "application/json"],
             ["Authorization", "<redacted>"],
             ["Host", "example.com"],
             ["Accept-Encoding", "gzip"],
             ["Origin", "http://allowed"]], "KEY123")
        self.assertIn(("Content-Type", "application/json"), headers)
        self.assertIn(("Origin", "http://allowed"), headers)
        self.assertIn(("Authorization", "Bearer KEY123"), headers)
        self.assertNotIn(("Host", "example.com"), headers)
        # accept-encoding is skipped too: a recorded gzip body must never
        # diverge from the plain one the driver asks for.
        self.assertFalse(any(name.lower() == "accept-encoding"
                             for name, _ in headers))
        self.assertFalse(any(name == "authorization" and value == "<redacted>"
                             for name, value in headers))

    def test_body_bytes(self):
        self.assertEqual(driver.body_bytes({"req_body": "aGVsbG8=",
                                            "req_body_b64": True}), b"hello")
        self.assertEqual(driver.body_bytes({"req_body": "hello"}), b"hello")
        self.assertEqual(driver.body_bytes({}), b"")

    def test_request_kind(self):
        streamed = make_rec("s", "2026-12-17T10:00:01.000Z", stream=True)
        unstreamed = make_rec("u", "2026-12-17T10:00:01.000Z", stream=False)
        cancelled = make_rec("c", "2026-12-17T10:00:01.000Z", stream=True,
                             error="client disconnected")
        admin = make_rec("a", "2026-12-17T10:00:01.000Z", path="/v1/load")
        self.assertEqual(driver.request_kind(streamed, "openai-chat"), "streamed")
        self.assertEqual(driver.request_kind(unstreamed, "openai-chat"), "unstreamed")
        self.assertEqual(driver.request_kind(cancelled, "openai-chat"), "cancelled")
        self.assertEqual(driver.request_kind(admin, "/v1/load"), "admin")

    def test_invalid_record_rejected(self):
        path = self._scratch / "bad.jsonl"
        path.write_text(json.dumps({"v": 2, "id": "x"}) + "\n", encoding="utf-8")
        with self.assertRaises(driver.DriverError):
            driver.load_records([str(path)])

    def test_api_for_path(self):
        self.assertEqual(driver.api_for_path("/v1/messages?x=1"), "anthropic-messages")
        self.assertEqual(driver.api_for_path("/v1/responses"), "responses")
        self.assertEqual(driver.api_for_path("/v1/load"), "/v1/load")


# --------------------------------------------------------------------------
# Unit tests: the API key (environment-only, scrubbed everywhere)
# --------------------------------------------------------------------------

class TestApiKey(DriverTest):
    def test_clean_api_key(self):
        self.assertIsNone(driver.clean_api_key(None))
        self.assertEqual(driver.clean_api_key("  KEY12345678  "), "KEY12345678")
        self.assertEqual(driver.clean_api_key("abc12345"), "abc12345")  # exactly 8

    def test_clean_api_key_refusals_never_carry_the_key(self):
        bad = ["", "   ", "KEY1234\n678", "KEY1234\x7f678",
               'KEY"1234567', "KEY\\1234567", "abc1234"]
        for value in bad:
            with self.assertRaises(driver.DriverError) as ctx:
                driver.clean_api_key(value)
            cleaned = value.strip().strip('"\\')
            if cleaned:
                self.assertNotIn(cleaned, str(ctx.exception))

    def test_scrub(self):
        self.assertEqual(driver.scrub("failed with KEY12345678", "KEY12345678"),
                         "failed with <key>")
        self.assertEqual(driver.scrub(None, "KEY12345678"), None)
        self.assertEqual(driver.scrub("", "KEY12345678"), "")
        self.assertEqual(driver.scrub("no key here", "KEY12345678"), "no key here")
        self.assertEqual(driver.scrub("no key here", None), "no key here")

    def test_key_file(self):
        key = "KEY12345678"
        path = driver.write_key_file(self._scratch, key)
        self.assertEqual(path, self._scratch / "api-key")
        self.assertEqual(path.read_text(encoding="utf-8"), key)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        driver.remove_key_file(self._scratch)
        self.assertFalse(path.exists())
        driver.remove_key_file(self._scratch)  # best effort: no error

    def test_router_argv_api_key_file(self):
        argv = ["router", "--config", "c.json", "--port", "1234"]
        # No key file: nothing appended, the argv unchanged.
        self.assertEqual(driver.router_argv(argv, None), argv)
        self.assertEqual(driver.router_argv(argv), argv)
        # A key file: --api-key-file <path> appended - the path, never the key.
        key_file = driver.write_key_file(self._scratch, "KEY12345678")
        out = driver.router_argv(argv, key_file)
        self.assertEqual(out, argv + ["--api-key-file", str(key_file)])
        self.assertNotIn("KEY12345678", json.dumps(out))
        # The original list is never mutated.
        self.assertEqual(argv, ["router", "--config", "c.json", "--port", "1234"])

    def test_http_roundtrip_value_error_is_scrubbed(self):
        key = "SECRET-KEY-12345678"

        class _BadConnection:
            def __init__(self, *args, **kwargs):
                pass

            def putrequest(self, *args, **kwargs):
                raise ValueError("invalid header value carrying %s" % key)

            def close(self):
                pass

        with mock.patch("http.client.HTTPConnection", _BadConnection):
            resp = driver.http_roundtrip("127.0.0.1", 1, "GET", "/",
                                         headers=[("X-Key", key)], api_key=key)
        self.assertEqual(resp.status, 0)
        error = resp.error
        if error is None:
            self.fail("the transport failure carried no error")
        self.assertIn("<key>", error)
        self.assertNotIn(key, error)

    def test_http_roundtrip_transport_failure(self):
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        resp = driver.http_roundtrip("127.0.0.1", port, "GET", "/")
        self.assertEqual(resp.status, 0)
        self.assertIsNotNone(resp.error)


# --------------------------------------------------------------------------
# Unit tests: the model map and the path-exact engine discovery
# --------------------------------------------------------------------------

class TestModelMap(DriverTest):
    def test_alias_basename_stem(self):
        cfg = {"models": [
            {"model": "/fake-models/m.basalt", "alias": "m"},
            {"model": "/fake-models/m-instruct.basalt"}]}
        mapping = driver.ModelMap.from_config(cfg)
        self.assertEqual(mapping.path_for("m"), "/fake-models/m.basalt")
        self.assertEqual(mapping.path_for("m.basalt"), "/fake-models/m.basalt")
        self.assertEqual(mapping.path_for("m-instruct.basalt"),
                         "/fake-models/m-instruct.basalt")
        self.assertIsNone(mapping.path_for("nope"))
        self.assertIsNone(mapping.path_for(None))
        self.assertIsNone(mapping.path_for(5))

    def test_prefix_names_stay_distinct(self):
        cfg = {"models": [
            {"model": "/fake-models/m.basalt", "alias": "m"},
            {"model": "/fake-models/m-instruct.basalt", "alias": "m-instruct"}]}
        mapping = driver.ModelMap.from_config(cfg)
        self.assertEqual(mapping.path_for("m"), "/fake-models/m.basalt")
        self.assertEqual(mapping.path_for("m-instruct"),
                         "/fake-models/m-instruct.basalt")

    def test_entries_without_model_skipped(self):
        cfg = {"models": [{"alias": "x"}, {"model": "  "}, "junk",
                          {"model": "/fake-models/ok.basalt"}]}
        mapping = driver.ModelMap.from_config(cfg)
        self.assertEqual(mapping.path_for("ok.basalt"), "/fake-models/ok.basalt")
        self.assertIsNone(mapping.path_for("x"))

    def test_pack_default_name_when_no_alias(self):
        # A config entry without an alias: the routers report it under the
        # pack metadata's name (Basalt: spec.alias or meta.get("name") or
        # "basalt"), so a recording naming that default must resolve.
        pack = write_pack(self._scratch / "models" / "m.basalt",
                          {"name": "pack-default-name"})
        mapping = driver.ModelMap.from_config({"models": [{"model": str(pack)}]})
        self.assertEqual(mapping.path_for("pack-default-name"), str(pack))
        # The alias/basename/stem keys still work.
        self.assertEqual(mapping.path_for("m.basalt"), str(pack))
        self.assertEqual(mapping.path_for("m"), str(pack))
        self.assertIsNone(mapping.path_for("nope"))

    def test_pack_default_name_fallback_and_unreadable(self):
        # A readable pack whose meta carries no name: both routers' last
        # resort is "basalt".
        bare = write_pack(self._scratch / "models" / "bare.basalt", {"gguf_kv": {}})
        mapping = driver.ModelMap.from_config({"models": [{"model": str(bare)}]})
        self.assertEqual(mapping.path_for("basalt"), str(bare))
        # An unreadable pack contributes no key and never errors; the
        # basename/stem keys still work and unknown stays unknown.
        missing = self._scratch / "models" / "gone.basalt"
        mapping2 = driver.ModelMap.from_config({"models": [{"model": str(missing)}]})
        self.assertIsNone(mapping2.path_for("basalt"))
        self.assertEqual(mapping2.path_for("gone.basalt"), str(missing))
        self.assertIsNone(mapping2.path_for("nope"))

    def test_alias_wins_over_pack_default_name(self):
        # Basalt's own precedence is `spec.alias or meta name`, so an alias
        # never loses to another entry's pack default name.
        pack = write_pack(self._scratch / "models" / "a.basalt",
                          {"name": "shared-name"})
        other = self._scratch / "models" / "b.basalt"
        mapping = driver.ModelMap.from_config(
            {"models": [{"model": str(pack)},
                        {"model": str(other), "alias": "shared-name"}]})
        self.assertEqual(mapping.path_for("shared-name"), str(other))
        self.assertEqual(mapping.path_for("a.basalt"), str(pack))

    def test_pack_default_name_reader(self):
        named = write_pack(self._scratch / "p.basalt", {"name": "  my-name  "})
        self.assertEqual(driver.pack_default_name(named), "my-name")
        self.assertEqual(driver.pack_default_name(write_pack(self._scratch / "q.basalt", {})),
                         "basalt")
        self.assertIsNone(driver.pack_default_name(write_pack(self._scratch / "r.basalt", None)))
        self.assertIsNone(driver.pack_default_name(self._scratch / "nope.basalt"))
        junk = self._scratch / "junk.basalt"
        junk.write_bytes(b"not a pack at all" * 10)
        self.assertIsNone(driver.pack_default_name(junk))


class TestDiscovery(DriverTest):
    def _state_with(self, pid, model=MODEL_PATH):
        return {"v": 1, "cards": [], "outside": [], "engines": [
            {"pid": pid, "child_pid": pid + 1, "cards": [0], "mib": 10,
             "argv": ["--serve", "--model", model]}]}

    def test_discover_live_engine(self):
        state = self._state_with(os.getpid())
        found = driver.discover_engine(state, self._scratch, MODEL_PATH)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].pid, os.getpid())
        self.assertEqual(found[0].control_sock,
                         self._scratch / ("ctl.%d.sock" % os.getpid()))
        self.assertEqual(found[0].stream_file,
                         self._scratch / ("stream.%d.bin" % os.getpid()))

    def test_discover_all_without_model_path(self):
        state = self._state_with(os.getpid(), model="other.basalt")
        self.assertEqual(len(driver.discover_engine(state, self._scratch, None)), 1)

    def test_discover_dead_pid_skipped(self):
        state = self._state_with(2 ** 30 - 1)  # a pid that is not alive
        self.assertEqual(driver.discover_engine(state, self._scratch, MODEL_PATH), [])

    def test_discover_model_filter_is_exact(self):
        state = self._state_with(os.getpid(), model="/fake-models/other.basalt")
        self.assertEqual(driver.discover_engine(state, self._scratch, MODEL_PATH), [])
        self.assertEqual(len(driver.discover_engine(state, self._scratch, None)), 1)

    def test_a_zombie_counts_as_gone(self):
        # A zombie has already terminated; _pid_alive says gone, as the
        # wrapper's state._alive does.
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        self.assertGreater(pid, 0)
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    with open("/proc/%d/stat" % pid, "rb") as f:
                        field = f.read().rsplit(b")", 1)[1].split()[0]
                except OSError:
                    field = b"Z"
                if field == b"Z":
                    break
                time.sleep(0.01)
            self.assertFalse(driver._pid_alive(pid))
        finally:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass

    def test_engine_model_arg(self):
        self.assertEqual(
            driver.engine_model_arg(["--serve", "--model", "/x/m.basalt"]),
            "/x/m.basalt")
        self.assertEqual(driver.engine_model_arg(["--model=/x/m.basalt"]),
                         "/x/m.basalt")
        self.assertIsNone(driver.engine_model_arg(["--serve"]))
        self.assertIsNone(driver.engine_model_arg(["--model"]))
        self.assertIsNone(driver.engine_model_arg([]))
        self.assertIsNone(driver.engine_model_arg(None))

    def test_model_path_matches_is_never_a_substring(self):
        self.assertTrue(driver._model_path_matches("/fake/m.basalt", "/fake/m.basalt"))
        # An equal basename matches even when the spellings differ...
        self.assertTrue(driver._model_path_matches("models/m.basalt", "/fake/m.basalt"))
        # ...but a shared prefix is not a match: m must not match m-instruct,
        # and a path that happens to be a substring of another's is not either.
        self.assertFalse(driver._model_path_matches("/fake/m-instruct.basalt",
                                                    "/fake/m.basalt"))
        self.assertFalse(driver._model_path_matches("/fake/m.basalt",
                                                    "/fake/m.basalt-quant"))
        self.assertFalse(driver._model_path_matches("/fake/m", "/fake/m-instruct"))
        self.assertFalse(driver._model_path_matches(None, "/fake/m.basalt"))
        self.assertFalse(driver._model_path_matches("/fake/m.basalt", None))

    def test_same_basename_in_different_dirs_never_pairs(self):
        # Two different absolute paths sharing a basename are two different
        # files: canonical realpath equality is required, never the basename.
        self.assertFalse(driver._model_path_matches("/opt/models/m.basalt",
                                                    "/data/models/m.basalt"))
        self.assertFalse(driver._model_path_matches("/opt/models/m.basalt",
                                                    "/opt/other/m.basalt"))
        # The same file spelled two ways still matches.
        self.assertTrue(driver._model_path_matches("/opt/models/./m.basalt",
                                                   "/opt/models/m.basalt"))
        self.assertTrue(driver._model_path_matches("/opt/models/../models/m.basalt",
                                                   "/opt/models/m.basalt"))

    def test_discover_same_basename_different_dir_not_paired(self):
        state = self._state_with(os.getpid(), model="/data/models/stub-model.basalt")
        self.assertEqual(
            driver.discover_engine(state, self._scratch,
                                   "/opt/models/stub-model.basalt"), [])

    def test_is_held_and_slots(self):
        self.assertFalse(driver.is_held(None))
        self.assertFalse(driver.is_held({"solo_held": False, "slots": {},
                                         "pending_slots": {}}))
        # A pre-first-BT pending_slots prefix is NOT a hold: the wrapper
        # forwards that prefix's first token group atomically and a RELEASE
        # before it is a no-op, so counting it would snapshot and release
        # prematurely.
        self.assertFalse(driver.is_held({"solo_held": False, "slots": {},
                                         "pending_slots": {"1": 1}}))
        self.assertTrue(driver.is_held({"solo_held": True, "slots": {},
                                        "pending_slots": {}}))
        self.assertTrue(driver.is_held({"solo_held": False, "slots": {"0": 2},
                                        "pending_slots": {}}))
        self.assertEqual(driver.held_slots({"slots": {"0": 1, "2": 2}}), [0, 2])
        self.assertEqual(driver.held_slots(None), [])
        self.assertEqual(driver.held_slots({}), [])


class TestStreamWindow(DriverTest):
    def test_window_from_offset(self):
        handle = driver.EngineHandle(
            pid=1, control_sock=self._scratch / "c",
            stream_file=self._scratch / "s.bin")
        handle.stream_file.write_bytes(b"first\n")
        self.assertEqual(driver.stream_offset(handle), 6)
        with open(handle.stream_file, "ab") as handle_file:
            handle_file.write(b"second\n")
        self.assertEqual(driver.stream_offset(handle), 13)
        self.assertEqual(driver.stream_window(handle, 6), b"second\n")

    def test_missing_file(self):
        handle = driver.EngineHandle(
            pid=1, control_sock=self._scratch / "c",
            stream_file=self._scratch / "missing.bin")
        self.assertEqual(driver.stream_offset(handle), 0)
        self.assertEqual(driver.stream_window(handle, 0), b"")

    def test_wait_quiet_streams_skips_none(self):
        # A side with no engine must not stall the quiet wait.
        driver.wait_quiet_streams([None, None], quiet=0.01)

    def test_wait_quiet_streams_waits_for_stability(self):
        handle = driver.EngineHandle(
            pid=1, control_sock=self._scratch / "c",
            stream_file=self._scratch / "s.bin")
        handle.stream_file.write_bytes(b"x")
        start = time.monotonic()
        driver.wait_quiet_streams([handle], quiet=0.15)
        self.assertGreaterEqual(time.monotonic() - start, 0.1)


# --------------------------------------------------------------------------
# Unit tests: snapshot normalization and per-route problems
# --------------------------------------------------------------------------

class TestSnapshotNormalization(DriverTest):
    def test_top_level_array_is_wrapped(self):
        # The real /slots answer is a bare JSON array; compare.py only finds
        # containers under dict keys, so the driver wraps it.
        self.assertEqual(driver._snapshot_value_for_compare('[{"slot": 0}]'),
                         {"slots": [{"slot": 0}]})
        self.assertEqual(driver._snapshot_value_for_compare("[]"), {"slots": []})

    def test_other_bodies_pass_through(self):
        self.assertEqual(driver._snapshot_value_for_compare('{"a": 1}'), {"a": 1})
        self.assertEqual(driver._snapshot_value_for_compare("not json"), "not json")

    def test_route_snapshot_issue(self):
        self.assertEqual(driver._route_snapshot_issue(None),
                         "the route did not answer")
        issue = driver._route_snapshot_issue(
            {"status": 0, "body": "", "error": "Connection refused"})
        if issue is None:
            self.fail("a status-0 route answer carries no issue")
        self.assertIn("did not answer", issue)
        self.assertEqual(
            driver._route_snapshot_issue({"status": 500, "body": "{}", "error": None}),
            "the route answered 500")
        self.assertEqual(
            driver._route_snapshot_issue({"status": 200, "body": "", "error": None}),
            "the route answered 200 with no body")
        self.assertEqual(
            driver._route_snapshot_issue({"status": 200, "body": "nope", "error": None}),
            "the route answered 200 with a body that is not valid JSON")
        self.assertIsNone(
            driver._route_snapshot_issue({"status": 200, "body": "{}", "error": None}))


# --------------------------------------------------------------------------
# Unit tests: config preparation
# --------------------------------------------------------------------------

class TestDriverHelpers(DriverTest):
    def test_cancel_cut_limit_counts_chunk_bytes(self):
        rec = {"error": "client disconnected",
               "chunks": [[0, "abcd"], [1, "ef"]], "chunks_b64": False}
        self.assertEqual(driver.cancel_cut_limit(rec), 6)
        rec_b64 = {"error": "client disconnected", "chunks_b64": True,
                   "chunks": [[0, "YWJj"]]}
        self.assertEqual(driver.cancel_cut_limit(rec_b64), 3)
        self.assertIsNone(driver.cancel_cut_limit({"error": None, "chunks": []}))

    def test_cached_fake_engine_persists_conversation_across_restart(self):
        import select
        cache = self._scratch / "conv-cache"
        fake = HERE / "fakehw" / "fake_batch_cached.py"

        def start():
            return subprocess.Popen(
                [sys.executable, str(fake), "--max-running", "2",
                 "--conversation-cache-dir", str(cache.resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE)

        def read_until(proc, predicate):
            lines = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if not hasattr(proc, "_rbuf"):
                    proc._rbuf = b""
                while b"\n" in proc._rbuf:
                    raw, proc._rbuf = proc._rbuf.split(b"\n", 1)
                    line = raw.decode("utf-8", "replace")
                    lines.append(line)
                    if predicate(line):
                        return lines
                ready, _, _ = select.select([proc.stdout], [], [], 0.5)
                if not ready:
                    continue
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                proc._rbuf += chunk
            raise AssertionError("fake engine produced no matching line: %r" % lines)

        def send(proc, text):
            proc.stdin.write((text + "\n").encode())
            proc.stdin.flush()

        first = start()
        try:
            read_until(first, lambda l: l.startswith("READY"))
            send(first, "BGEN 0 1 104,101,108,108,111")
            lines = read_until(first, lambda l: l.startswith("BADM 0"))
            self.assertTrue(any(l.startswith("DONE ") for l in lines), lines)
            send(first, "QUIT")
            first.wait(timeout=5)
        finally:
            if first.poll() is None:
                first.kill()
                first.wait(timeout=5)
            for stream in (first.stdin, first.stdout, first.stderr):
                try:
                    stream.close()
                except OSError:
                    pass
        saved = json.loads((cache / "shadow-conversations.json").read_text())
        self.assertIn("0", saved["held_slot"])
        second = start()
        try:
            read_until(second, lambda l: l.startswith("READY"))
            second.stdin.write(b"PROMPT 7\n")
            second.stdin.flush()
            second.stdin.write(b"hellokX")
            second.stdin.flush()
            read_until(second, lambda l: l.startswith("PROMPT "))
            send(second, "PMATCH 1")
            pmatch = read_until(second, lambda l: l.startswith("PMATCH "))
            self.assertIn("PMATCH 1", pmatch[-1])
            self.assertNotEqual(pmatch[-1].split()[2], "0:5")
            send(second, "BGEN 0 1 104,101,108,108,111,107,88")
            lines = read_until(second, lambda l: l.startswith("BADM 0"))
            done = [l for l in lines if l.startswith("DONE ")][-1]
            self.assertNotEqual(done.split()[8], "0")
            send(second, "QUIT")
            second.wait(timeout=5)
        finally:
            if second.poll() is None:
                second.kill()
                second.wait(timeout=5)
            for stream in (second.stdin, second.stdout, second.stderr):
                try:
                    stream.close()
                except OSError:
                    pass

    def test_engine_label_hides_model_basename_and_collisions(self):
        handle = driver.EngineHandle(1, pathlib.Path("/x/ctl"), pathlib.Path("/x/s"),
                                     ["--serve", "--model", "/private/secret-name.basalt"])
        label = driver.ReplaySession._engine_label(handle)
        self.assertNotIn("secret-name", label)
        self.assertNotIn("private", label)
        other = driver.EngineHandle(2, pathlib.Path("/x/ctl2"), pathlib.Path("/x/s2"),
                                    ["--serve", "--model", "/private/other/secret-name.basalt"])
        self.assertNotEqual(label, driver.ReplaySession._engine_label(other))

class TestConfig(DriverTest):
    def _write_cfg(self, cfg):
        cfg_dir = self._scratch / "origcfg"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        path = cfg_dir / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path

    def test_resolve_paths(self):
        cfg = {"version": 2, "server": {"tokenizer": "pack/tok"},
               "models": [{"model": "models/m.basalt"}]}
        path = self._write_cfg(cfg)
        base = path.resolve().parent
        driver.resolve_config_paths(cfg, base)
        self.assertTrue(pathlib.Path(cfg["models"][0]["model"]).is_absolute())
        self.assertTrue(pathlib.Path(cfg["server"]["tokenizer"]).is_absolute())

    def test_conversation_dirs_rewritten(self):
        cfg = {"version": 2,
               "engine": {"conversation-cache-dir": "/live/conversations"},
               "models": [{"model": "m.basalt"}, {"model": "n.basalt"}]}
        path = self._write_cfg(cfg)
        record = driver.rewrite_conversation_dirs(
            cfg, lambda i, model: str(self._scratch / "conv" / str(i)))
        self.assertNotIn("conversation-cache-dir", cfg.get("engine", {}))
        self.assertEqual(cfg["models"][0]["conversation-cache-dir"],
                         str(self._scratch / "conv" / "0"))
        self.assertEqual(cfg["models"][1]["conversation-cache-dir"],
                         str(self._scratch / "conv" / "1"))
        self.assertEqual(record["rewrote"], ["models[0]", "models[1]"])

    def test_idle_overrides_under_engine(self):
        cfg = {"version": 2, "models": [{"model": "m.basalt"}]}
        driver.apply_idle_overrides(cfg, idle_unload=30.0, idle_sleep=60.0)
        self.assertEqual(cfg["engine"]["idle-unload"], 30.0)
        self.assertEqual(cfg["engine"]["idle-sleep"], 60.0)

    def test_prepare_config_writes_and_reports(self):
        path = self._write_cfg({"version": 2, "models": [{"model": "m.basalt"}]})
        out, overrides, cfg = driver.prepare_config(
            path, "python", self._scratch, idle_unload=15.0)
        self.assertTrue(out.exists())
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        written = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(written["engine"]["idle-unload"], 15.0)
        self.assertTrue(pathlib.Path(written["models"][0]["conversation-cache-dir"]).is_absolute())
        self.assertEqual(overrides["idle_overrides"]["idle-unload"], 15.0)
        self.assertEqual(cfg, written)

    def test_prepare_config_writes_no_api_key_key(self):
        # Both routers refuse any api-key* key in a config file, so the copy
        # must carry none - not even an api-key-file entry (the key goes to
        # the router as --api-key-file on the command line instead).
        path = self._write_cfg({"version": 2, "models": [{"model": "m.basalt"}]})
        driver.write_key_file(self._scratch, "KEY12345678")
        out, overrides, _ = driver.prepare_config(path, "python", self._scratch)
        written = json.loads(out.read_text(encoding="utf-8"))

        def api_key_keys(value):
            found = []
            if isinstance(value, dict):
                for key, item in value.items():
                    if driver.norm_key(key).replace("-", "").startswith("apikey"):
                        found.append(key)
                    found.extend(api_key_keys(item))
            elif isinstance(value, list):
                for item in value:
                    found.extend(api_key_keys(item))
            return found

        self.assertEqual(api_key_keys(written), [])
        self.assertNotIn("api-key", out.read_text(encoding="utf-8"))
        # prepare_config says nothing about the key: the run stamps the report.
        self.assertNotIn("api_key", overrides)

    def test_bad_version_rejected(self):
        path = self._write_cfg({"version": 3, "models": [{"model": "m.basalt"}]})
        with self.assertRaises(driver.DriverError):
            driver.prepare_config(path, "python", self._scratch)

    def test_no_models_rejected(self):
        path = self._write_cfg({"version": 2, "models": []})
        with self.assertRaises(driver.DriverError):
            driver.prepare_config(path, "python", self._scratch)


# --------------------------------------------------------------------------
# Unit tests: report privacy, shape and the recording metadata
# --------------------------------------------------------------------------

class TestReport(DriverTest):
    def test_complete_g1_false_and_sections(self):
        report = driver.ShadowReport(
            reference_commit="a", flowtilla_commit="b",
            recording={"start": "s", "end": "e"},
            config_overrides={"python": {"idle_overrides": {}}})
        report.vision_skipped = 2
        data = report.to_dict()
        self.assertFalse(data["complete_g1"])
        self.assertEqual(data["vision_skipped"], 2)
        self.assertIn("config_overrides", data)
        self.assertIn("limitations", data)
        markdown = report.render_markdown()
        self.assertIn("G1 complete: **no**", markdown)
        self.assertIn("Vision requests skipped: 2", markdown)

    def test_report_never_carries_a_body(self):
        report = driver.ShadowReport(reference_commit="a", flowtilla_commit="b",
                                     recording={"start": "s", "end": "e"})
        secret = "PROMPT-SECRET-should-not-appear"
        report.add_request(("openai-chat", MODEL), kind="streamed",
                           request_id="r1", matched=True)
        report.add_mismatch(compare.Mismatch(
            "json-body", ("openai-chat", MODEL), "req:r1", "$.choices",
            "value differs"))
        data = json.dumps(report.to_dict())
        self.assertNotIn(secret, data)
        self.assertNotIn(secret, report.render_markdown())
        # the mismatch is reported by kind/path only
        self.assertIn("json-body", data)


class TestRecordingMeta(DriverTest):
    def test_recording_meta_end_is_the_last_answer_end(self):
        path = write_recording(self._scratch / "r.jsonl", [
            make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=8000),
            make_rec("b", "2026-12-17T10:00:05.000Z", end_ms=100)])
        records = driver.load_records([path])
        meta = driver.recording_meta(records, [path])
        self.assertEqual(meta["count"], 2)
        self.assertEqual(meta["files"], ["r.jsonl"])
        self.assertEqual(meta["start"], "2026-12-17T10:00:01.000Z")
        # The window closes when the last ANSWER ended (a's start + 8 s), not
        # when the last request began (b's start).
        self.assertEqual(meta["end"], "2026-12-17T10:00:09.000Z")

    def test_recording_meta_without_end_ms(self):
        rec = make_rec("a", "2026-12-17T10:00:01.000Z")
        rec.pop("end_ms")
        path = write_recording(self._scratch / "r.jsonl", [rec])
        records = driver.load_records([path])
        meta = driver.recording_meta(records, [path])
        self.assertEqual(meta["end"], "2026-12-17T10:00:01.000Z")

    def test_write_report_files(self):
        report = driver.ShadowReport(
            reference_commit="a", flowtilla_commit="b",
            recording={"start": "s", "end": "e", "count": 1, "files": ["r.jsonl"]})
        report.add_request(("openai-chat", MODEL), kind="streamed",
                           request_id="r1", matched=True)
        args = argparse.Namespace(report=str(self._scratch / "report.md"),
                                  json=str(self._scratch / "report.json"))
        driver._write_report(report, args)
        md = (self._scratch / "report.md").read_text(encoding="utf-8")
        data = json.loads((self._scratch / "report.json").read_text(encoding="utf-8"))
        self.assertIn("Shadow report", md)
        self.assertFalse(data["complete_g1"])
        self.assertNotIn("PROMPT-SECRET", md + json.dumps(data))
        self.assertEqual((self._scratch / "report.md").stat().st_mode & 0o777, 0o644)
        self.assertEqual((self._scratch / "report.json").stat().st_mode & 0o777, 0o644)
        # No temp file is left behind beside the reports.
        self.assertEqual(sorted(p.name for p in self._scratch.iterdir()),
                         ["report.json", "report.md"])

    def test_write_report_replaces_atomically(self):
        # The report is written through a temp file in the same directory and
        # os.replace'd into place: a preexisting file is replaced whole, and a
        # symlink swapped in after the check would be replaced, not followed.
        report = driver.ShadowReport(reference_commit="a", flowtilla_commit="b")
        out = self._scratch / "report.md"
        out.write_text("stale", encoding="utf-8")
        args = argparse.Namespace(report=str(out), json=None)
        driver._write_report(report, args)
        text = out.read_text(encoding="utf-8")
        self.assertIn("Shadow report", text)
        self.assertNotIn("stale", text)
        self.assertEqual([p.name for p in self._scratch.iterdir()], ["report.md"])

    def test_write_report_symlink_refused(self):
        report = driver.ShadowReport(reference_commit="a", flowtilla_commit="b")
        target = self._scratch / "target.md"
        target.write_text("x", encoding="utf-8")
        link = self._scratch / "report.md"
        os.symlink(str(target), str(link))
        args = argparse.Namespace(report=str(link), json=None)
        with self.assertRaises(driver.DriverError):
            driver._write_report(report, args)

    def test_write_report_inside_blocked_store_refused(self):
        report = driver.ShadowReport(reference_commit="a", flowtilla_commit="b")
        store = self._scratch / "store"
        store.mkdir(parents=True)
        args = argparse.Namespace(report=str(store / "report.md"), json=None)
        with self.assertRaises(driver.DriverError):
            driver._write_report(report, args, blocked=[str(store)])


class TestAnswerComparison(DriverTest):
    def _answer(self, status=200, body=None, headers=(("Content-Type", "application/json"),)):
        resp = driver.Response(
            status=status, headers=headers,
            body=default_chat_body() if body is None else body)
        return resp.answer()

    def test_identical_answers_match(self):
        normalizer = compare.Normalizer.load_rules()
        mismatches = compare.compare_answers(self._answer(), self._answer(), normalizer)
        self.assertEqual(mismatches, [])

    def test_status_difference_is_a_status_mismatch(self):
        normalizer = compare.Normalizer.load_rules()
        mismatches = compare.compare_answers(
            self._answer(), self._answer(status=500), normalizer,
            cell=("openai-chat", MODEL), event="req:r1")
        self.assertEqual([m.kind for m in mismatches], ["status"])
        self.assertEqual(mismatches[0].event, "req:r1")

    def test_id_and_mask_keys_normalized(self):
        normalizer = compare.Normalizer.load_rules()
        left = json.loads(default_chat_body())
        right = json.loads(default_chat_body())
        right["id"] = "chatcmpl-def456"      # a different id, same pattern
        right["created"] = 9999999999        # a mask_key
        left_resp = driver.Response(200, (), json.dumps(left)).answer()
        right_resp = driver.Response(200, (), json.dumps(right)).answer()
        self.assertEqual(compare.compare_answers(left_resp, right_resp, normalizer), [])


# --------------------------------------------------------------------------
# Unit tests: launcher
# --------------------------------------------------------------------------

class TestLauncher(DriverTest):
    def test_launcher_exports_and_execs(self):
        out = self._scratch / "bin"
        path = driver.write_launcher(
            out, router="python", hw_state=self._scratch / "py.json",
            engine_dir=self._scratch / "pyeng", fake_engine=driver.FAKE_ENGINE,
            real_engine=None, python=sys.executable)
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("#!/bin/sh"))
        self.assertIn("SHADOW_HW_STATE=", text)
        self.assertIn("SHADOW_STREAM_FILE=", text)
        self.assertIn("SHADOW_CONTROL_SOCK=", text)
        self.assertIn("SHADOW_FAKE_ENGINE=", text)
        self.assertNotIn("SHADOW_REAL_ENGINE", text)
        self.assertIn("stream.$$.bin", text)
        self.assertIn("ctl.$$.sock", text)
        self.assertIn('exec "', text)
        self.assertIn(str(driver.WRAPPER_BIN), text)
        self.assertTrue(os.access(path, os.X_OK))
        # The engine directory the per-pid sockets live in is created.
        self.assertTrue((self._scratch / "pyeng").is_dir())

    def test_launcher_real_engine_resolved_absolute(self):
        real = self._scratch / "real-engine"
        real.write_text("#!/bin/sh\n", encoding="utf-8")
        real.chmod(0o755)
        link = self._scratch / "real-link"
        os.symlink(str(real), str(link))
        path = driver.write_launcher(
            self._scratch / "bin", router="flowtilla",
            hw_state=self._scratch / "ft.json",
            engine_dir=self._scratch / "fteng", fake_engine=driver.FAKE_ENGINE,
            real_engine=link, python=sys.executable)
        text = path.read_text(encoding="utf-8")
        # The resolved absolute target, not the symlink spelling: the router
        # runs the launcher from its own cwd.
        self.assertIn('export SHADOW_REAL_ENGINE="%s"' % link.resolve(), text)

    def test_launcher_unsafe_path_rejected(self):
        with self.assertRaises(driver.DriverError):
            driver.write_launcher(
                self._scratch / "bin", router="python",
                hw_state=self._scratch / 'bad".json',
                engine_dir=self._scratch / "eng", fake_engine=driver.FAKE_ENGINE,
                real_engine=None, python=sys.executable)

    def test_launcher_paths_absolute(self):
        path = driver.write_launcher(
            self._scratch / "bin", router="python",
            hw_state=self._scratch / "py.json",
            engine_dir=self._scratch / "pyeng", fake_engine=driver.FAKE_ENGINE,
            real_engine=None, python=sys.executable)
        text = path.read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("export SHADOW_"):
                value = line.split('"')[1]
                self.assertTrue(pathlib.Path(value).is_absolute(), line)


# --------------------------------------------------------------------------
# Unit tests: scratch safety, ports and the refusals
# --------------------------------------------------------------------------

class TestSafety(DriverTest):
    def test_free_port_is_free_and_never_live(self):
        port = driver.free_port()
        self.assertTrue(driver.port_free(port))
        self.assertNotEqual(port, driver.LIVE_PORT)

    def test_busy_port_refused(self):
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        self.assertFalse(driver.port_free(port))
        blocker.close()

    def test_scratch_under_logs_allowed(self):
        target = SCRATCH / "allowed-case"
        target.mkdir(parents=True, exist_ok=True)
        resolved = driver.ensure_scratch_safe(target)
        self.assertTrue(resolved.is_absolute())
        shutil.rmtree(target, ignore_errors=True)

    def test_scratch_overlapping_blocked_refused(self):
        blocked = self._scratch / "store"
        blocked.mkdir(parents=True)
        with self.assertRaises(driver.DriverError):
            driver.ensure_scratch_safe(blocked / "scratch", blocked=[str(blocked)])

    def test_scratch_inside_git_refused(self):
        # A fake git checkout outside the repository's ignored logs/ tree: the
        # driver must refuse to write its scratch there. REPO_ROOT is pointed at
        # a scratch-local root so the logs/ exception does not cover it.
        fake_root = self._scratch / "fakerepo"
        fake_root.mkdir(parents=True)
        gitroot = self._scratch / "gitcheckout"
        (gitroot / "nested").mkdir(parents=True)
        (gitroot / ".git").write_text("gitdir: nowhere\n", encoding="utf-8")
        real_root = driver.REPO_ROOT
        try:
            driver.REPO_ROOT = fake_root
            with self.assertRaises(driver.DriverError):
                driver.ensure_scratch_safe(gitroot / "nested")
        finally:
            driver.REPO_ROOT = real_root

    def test_sock_path_too_deep_refused(self):
        deep = self._scratch / ("d" * 90)
        with self.assertRaises(driver.DriverError):
            driver.check_sock_path(deep)
        self.assertTrue(driver.check_sock_path(self._scratch / "e"))

    def test_resolve_real_engine(self):
        exe = self._scratch / "exe"
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(0o755)
        self.assertEqual(driver._resolve_real_engine(exe), exe.resolve())
        with self.assertRaises(driver.DriverError):
            driver._resolve_real_engine(None)
        with self.assertRaises(driver.DriverError):
            driver._resolve_real_engine(self._scratch / "nope")
        noexec = self._scratch / "noexec"
        noexec.write_text("x", encoding="utf-8")
        noexec.chmod(0o644)
        with self.assertRaises(driver.DriverError):
            driver._resolve_real_engine(noexec)

    def _full_args(self, **over):
        cfg = self._scratch / "config.json"
        cfg.write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt"}]}),
                       encoding="utf-8")
        # The recording sits in its own store directory: the scratch (a sibling
        # under this test's scratch) must not overlap it, or ensure_scratch_safe
        # refuses the run before the port check is reached.
        store = self._scratch / "store"
        store.mkdir(parents=True, exist_ok=True)
        rec = store / "rec.jsonl"
        rec.write_text(json.dumps(make_rec("r1", "2026-12-17T10:00:01.000Z")) + "\n",
                       encoding="utf-8")
        base = dict(
            config=str(cfg), basalt_ref=str(self._scratch), flowtilla="/bin/true",
            real_engine=sys.executable, recording=[str(rec)], store=[], date=[],
            report=None, json=None, scratch=str(self._scratch / "run"),
            port=None, timeout=5.0, pace="asap", speed=1.0, hw_state=None,
            idle_unload=None, idle_sleep=None)
        base.update(over)
        return argparse.Namespace(**base)

    def test_live_port_refused(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(driver.API_KEY_ENV, None)
            with self.assertRaises(driver.DriverError) as ctx:
                driver.run_shadow(self._full_args(port=driver.LIVE_PORT))
        self.assertIn("live router", str(ctx.exception))

    def test_busy_port_refused_by_run(self):
        blocker = socket.socket()
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        try:
            with mock.patch.dict(os.environ):
                os.environ.pop(driver.API_KEY_ENV, None)
                with self.assertRaises(driver.DriverError) as ctx:
                    driver.run_shadow(self._full_args(port=port))
        finally:
            blocker.close()
        self.assertIn("busy", str(ctx.exception))

    def test_key_file_removed_on_setup_failure(self):
        # The key file is created before the per-router config copies; a setup
        # failure after that point (here: a version-3 config prepare_config
        # refuses) must still remove it - every exit path after key creation
        # runs the cleanup.
        cfg = self._scratch / "v3.json"
        cfg.write_text(json.dumps({"version": 3, "models": [{"model": "m.basalt"}]}),
                       encoding="utf-8")
        with mock.patch.dict(os.environ, {driver.API_KEY_ENV: "KEY12345678"}):
            with self.assertRaises(driver.DriverError) as ctx:
                driver.run_shadow(self._full_args(config=str(cfg),
                                                  port=driver.free_port()))
        self.assertIn("version-2", str(ctx.exception))
        self.assertFalse((self._scratch / "run" / "api-key").exists())


# --------------------------------------------------------------------------
# Unit tests: the router launch
# --------------------------------------------------------------------------

class TestLaunchRouter(DriverTest):
    def test_health_failure_stops_the_router(self):
        # A process that exits at once: /health never answers 200, so
        # launch_router raises - and stops the process tree on the way out,
        # never leaving a router that never became ready running.
        states = driver.write_router_states(self._scratch, driver.default_hw_state())
        meminfo = driver.runtime.write_meminfo(
            self._scratch / "meminfo", driver.default_hw_state()["ram"])
        with self.assertRaises(driver.DriverError):
            driver.launch_router(
                name="python",
                argv=[sys.executable, "-c", "import sys; sys.exit(3)"],
                cwd=self._scratch, env=dict(os.environ), scratch=self._scratch,
                meminfo=meminfo, hw_state=states["python"],
                engine_dir=self._scratch / "e", port=driver.free_port())
        # Nothing was registered, and nothing is left behind.
        self.assertEqual(driver.read_state_doc(states["python"])["engines"], [])


# --------------------------------------------------------------------------
# Unit tests: CLI
# --------------------------------------------------------------------------

class TestCli(DriverTest):
    def test_real_engine_required(self):
        with self.assertRaises(SystemExit):
            driver.parse_args(["--config", "c", "--basalt-ref", "r",
                               "--flowtilla", "f", "--recording", "x"])

    def test_parse_args_full_g1_default_and_sequential_flag(self):
        argv = ["--config", "c", "--basalt-ref", "r", "--flowtilla", "f",
                "--real-engine", "/bin/true"]
        args = driver.parse_args(argv)
        self.assertFalse(args.sequential)
        self.assertEqual(args.scripted_runs, 5)
        args = driver.parse_args(argv + ["--sequential", "--scripted-runs", "2"])
        self.assertTrue(args.sequential)
        self.assertEqual(args.scripted_runs, 2)

    def test_parse_args_store_date_must_pair(self):
        with self.assertRaises(SystemExit):
            driver.parse_args(["--config", "c", "--basalt-ref", "r",
                               "--flowtilla", "f", "--real-engine", "e",
                               "--store", "s"])

    def test_main_missing_config_returns_2(self):
        code = driver.main(["--config", str(self._scratch / "nope.json"),
                            "--basalt-ref", str(self._scratch),
                            "--flowtilla", "/bin/true",
                            "--real-engine", sys.executable,
                            "--recording", str(self._scratch / "nope.jsonl")])
        self.assertEqual(code, 2)

    def test_main_missing_recording_returns_2(self):
        cfg = self._scratch / "config.json"
        cfg.write_text(json.dumps({"version": 2, "models": [{"model": "m"}]}),
                       encoding="utf-8")
        code = driver.main(["--config", str(cfg), "--basalt-ref", str(self._scratch),
                            "--flowtilla", "/bin/true",
                            "--real-engine", sys.executable,
                            "--recording", str(self._scratch / "nope.jsonl")])
        self.assertEqual(code, 2)


# --------------------------------------------------------------------------
# Driver-level tests: two stub routers, clean
# --------------------------------------------------------------------------

class TestDriverClean(DriverTest):
    def test_clean_run_zero_mismatches(self):
        harness = DriverHarness(self)
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z", stream=True)])
            records = driver.load_records([path])
            results = harness.session.run(records)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].mismatches, [])
            # the wrapper hold/release path ran: both sides held at the first
            # token and were released before the answers completed
            self.assertTrue(results[0].held_ref)
            self.assertTrue(results[0].held_flow)
            self.assertEqual(results[0].ref_answer.status, 200)
            self.assertEqual(results[0].flow_answer.status, 200)
            data = harness.report.to_dict()
            self.assertFalse(data["complete_g1"])
            cell = data["cells"]["openai-chat / %s" % MODEL]
            self.assertEqual(cell["matched"], 1)
            self.assertEqual(cell["total"], 1)
            self.assertEqual(cell["kinds"], ["streamed"])
            self.assertEqual(data["mismatches"], [])
            # privacy: the request prompt and the answer bodies never reach the
            # report, in either rendering
            blob = json.dumps(data) + harness.report.render_markdown()
            self.assertNotIn("PROMPT-SECRET-r1", blob)
            self.assertNotIn("chatcmpl-abc123", blob)
        finally:
            harness.close()

    def test_sequential_auto_loads_engine_after_request_starts(self):
        harness = DriverHarness(self)
        try:
            for stub in (harness.python_stub, harness.flowtilla_stub):
                stub._loaded.clear()
                stub._mibs.clear()
                stub._write_engines()
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].mismatches, [])
            self.assertTrue(results[0].ref_answer.status, 200)
        finally:
            harness.close()

    def test_client_disconnect_cut_at_recorded_bytes_credits_cancel(self):
        harness = DriverHarness(self,
                                python_kw={"response_body": "0123456789"},
                                flowtilla_kw={"response_body": "0123456789"})
        try:
            rec = make_rec("c1", "2026-12-17T10:00:01.000Z", stream=True,
                           error="client disconnected")
            rec["chunks"] = [[0, "01234"]]
            path = write_recording(harness.scratch / "rec.jsonl", [rec])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].mismatches, [])
            self.assertEqual(results[0].ref_answer.body, "01234")
            cell = harness.report.to_dict()["cells"]["openai-chat / %s" % MODEL]
            self.assertIn("client-cancel", cell["kinds"])
            self.assertEqual(cell["matched"], 1)
        finally:
            harness.close()

    def test_vision_counted_and_skipped(self):
        harness = DriverHarness(self)
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("v1", "2026-12-17T10:00:01.000Z", body=vision_body()),
                make_rec("r1", "2026-12-17T10:00:02.000Z")])
            records = driver.load_records([path])
            results = harness.session.run(records)
            self.assertEqual(harness.report.vision_skipped, 1)
            self.assertEqual(len(results), 1)  # only the non-vision replayed
            self.assertEqual(results[0].record.id, "r1")
            data = harness.report.to_dict()
            self.assertEqual(data["vision_skipped"], 1)
            # the vision request is counted as a cell request, unmatched
            cell = data["cells"]["openai-chat / %s" % MODEL]
            self.assertEqual(cell["total"], 2)
            self.assertEqual(cell["matched"], 1)
        finally:
            harness.close()

    def test_admin_route_needs_no_engine(self):
        harness = DriverHarness(self)
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a1", "2026-12-17T10:00:01.000Z", path="/v1/load",
                         body={"action": "load"})])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].mismatches, [])
            # no engine is expected on an admin route: no hold, no stall
            self.assertFalse(results[0].held_ref)
            self.assertFalse(results[0].held_flow)
            self.assertEqual(results[0].ref_answer.status, 200)
            cell = harness.report.to_dict()["cells"]["/v1/load / -"]
            self.assertEqual(cell["kinds"], ["admin"])
        finally:
            harness.close()

    def test_unknown_model_needs_no_engine(self):
        harness = DriverHarness(self)
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("u1", "2026-12-17T10:00:01.000Z",
                         model="no-such-model")])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(results[0].mismatches, [])
            self.assertEqual(results[0].ref_answer.status, 404)
            self.assertFalse(results[0].held_ref)
            self.assertFalse(results[0].held_flow)
            cell = harness.report.to_dict()["cells"]["openai-chat / no-such-model"]
            self.assertEqual(cell["matched"], 1)
        finally:
            harness.close()

    def test_sse_answers_compared(self):
        harness = DriverHarness(self,
                                python_kw={"response_headers": SSE_HEADERS,
                                           "response_body": SSE_BODY},
                                flowtilla_kw={"response_headers": SSE_HEADERS,
                                              "response_body": SSE_BODY})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("s1", "2026-12-17T10:00:01.000Z", stream=True)])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(results[0].mismatches, [])
            self.assertEqual(results[0].ref_answer.status, 200)
        finally:
            harness.close()

    def test_204_answers_clean(self):
        harness = DriverHarness(self,
                                python_kw={"response_status": 204},
                                flowtilla_kw={"response_status": 204})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("n1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(results[0].mismatches, [])
            self.assertEqual(results[0].ref_answer.status, 204)
            self.assertEqual(results[0].ref_answer.body, "")
            self.assertEqual(results[0].flow_answer.status, 204)
        finally:
            harness.close()


class TestDriverConcurrent(DriverTest):
    """The concurrent replay (SH1 slice 2): overlapping recorded requests stay
    in flight together, each holds its own batch slot, a release frees only its
    request's slot, and snapshots/engine-stream windows are compared per event."""

    def _concurrent_session(self, harness):
        harness.session.overlap = True
        harness.session.timeout = 10.0

    def test_overlapping_requests_are_in_flight_together(self):
        harness = DriverHarness(self)
        try:
            self._concurrent_session(harness)
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=1000),
                make_rec("b", "2026-12-17T10:00:01.100Z", end_ms=1000),
            ])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual([r.record.id for r in results], ["a", "b"])
            self.assertTrue(all(not r.mismatches for r in results))
            self.assertGreaterEqual(harness.python_stub.max_active, 2)
            self.assertGreaterEqual(harness.flowtilla_stub.max_active, 2)
            self.assertTrue(all(r.held_ref and r.held_flow for r in results))
            data = harness.report.to_dict()
            cell = data["cells"]["openai-chat / %s" % MODEL]
            self.assertEqual(cell["matched"], 2)
            self.assertEqual(cell["total"], 2)
        finally:
            harness.close()

    def test_non_overlapping_requests_stay_sequential(self):
        harness = DriverHarness(self)
        try:
            self._concurrent_session(harness)
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=100),
                make_rec("b", "2026-12-17T10:00:02.000Z", end_ms=100),
            ])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(len(results), 2)
            self.assertTrue(all(not r.mismatches for r in results))
            self.assertEqual(harness.python_stub.max_active, 1)
            self.assertEqual(harness.flowtilla_stub.max_active, 1)
        finally:
            harness.close()

    def test_concurrent_planted_answer_mismatch_is_reported(self):
        harness = DriverHarness(self,
                                flowtilla_kw={"response_body": default_chat_body(MODEL).replace("hello", "bye")})
        try:
            self._concurrent_session(harness)
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=1000),
                make_rec("b", "2026-12-17T10:00:01.100Z", end_ms=1000),
            ])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual(len(results), 2)
            self.assertTrue(any(r.mismatches for r in results))
            self.assertTrue(all(r.mismatches for r in results))
            report = harness.report.to_dict()
            self.assertEqual(len(report["mismatches"]), 2)
        finally:
            harness.close()

    def test_concurrent_engine_stream_window_mismatch_is_reported(self):
        harness = DriverHarness(self, flowtilla_kw={"stream_bytes": b"PROMPT 5\nDIFFERENT\n"})
        try:
            self._concurrent_session(harness)
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=1000),
                make_rec("b", "2026-12-17T10:00:01.100Z", end_ms=1000),
            ])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for r in results for m in r.mismatches]
            self.assertIn("engine-stream", kinds)
            report = harness.report.to_dict()
            cell = report["cells"]["openai-chat / %s" % MODEL]
            self.assertEqual(cell["matched"], 0)
        finally:
            harness.close()


# --------------------------------------------------------------------------
# Driver-level tests: two stub routers, planted mismatches
# --------------------------------------------------------------------------

    def test_solo_engine_queues_overlap_without_deadlock(self):
        harness = DriverHarness(self, python_kw={"mode": "solo"},
                                flowtilla_kw={"mode": "solo"})
        try:
            self._concurrent_session(harness)
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=1000),
                make_rec("b", "2026-12-17T10:00:01.100Z", end_ms=1000),
            ])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual([r.record.id for r in results], ["a", "b"])
            self.assertTrue(all(not r.mismatches for r in results),
                            [r.mismatches for r in results])
            self.assertTrue(all(r.held_ref and r.held_flow for r in results))
        finally:
            harness.close()

    def test_saturated_batch_engine_queues_overlap_without_deadlock(self):
        harness = DriverHarness(self,
                                python_kw={"capacity": 2},
                                flowtilla_kw={"capacity": 2})
        try:
            self._concurrent_session(harness)
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("a", "2026-12-17T10:00:01.000Z", end_ms=1000),
                make_rec("b", "2026-12-17T10:00:01.100Z", end_ms=1000),
                make_rec("c", "2026-12-17T10:00:01.200Z", end_ms=1000),
            ])
            results = harness.session.run(driver.load_records([path]))
            self.assertEqual([r.record.id for r in results], ["a", "b", "c"])
            self.assertTrue(all(not r.mismatches for r in results),
                            [r.mismatches for r in results])
            self.assertTrue(all(r.held_ref and r.held_flow for r in results))
            self.assertGreaterEqual(harness.python_stub.max_active, 3)
        finally:
            harness.close()

class TestDriverPlanted(DriverTest):
    def test_planted_status_mismatch(self):
        harness = DriverHarness(self, flowtilla_kw={"response_status": 500})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for m in results[0].mismatches]
            self.assertIn("status", kinds)
            events = {m.event for m in results[0].mismatches if m.kind == "status"}
            self.assertEqual(events, {"req:r1"})
        finally:
            harness.close()

    def test_planted_snapshot_resident_mismatch(self):
        empty_models = default_snapshot()
        empty_models["/v1/models"] = {"data": [], "models": []}
        harness = DriverHarness(self, flowtilla_kw={"snapshot_docs": empty_models})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for m in results[0].mismatches]
            self.assertIn("snapshot-resident", kinds)
            resident = [m for m in results[0].mismatches
                        if m.kind == "snapshot-resident"]
            self.assertTrue(all("/v1/models" in str(m.path) for m in resident))
        finally:
            harness.close()

    def test_planted_slots_array_difference_is_seen(self):
        # The real /slots answer is a bare top-level array: unwrapped it would
        # compare as nothing at all and its difference would be silently
        # missed. The driver wraps it, so the difference is reported.
        busy = default_snapshot()
        busy["/slots"] = [{"slot": 0, "model": MODEL, "state": "busy"}]
        harness = DriverHarness(self, flowtilla_kw={"snapshot_docs": busy})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for m in results[0].mismatches]
            self.assertIn("snapshot-resident", kinds)
            slots = [m for m in results[0].mismatches
                     if m.kind == "snapshot-resident" and "/slots" in str(m.path)]
            self.assertTrue(slots)
            # The arrival and the post-completion snapshot are distinguishable
            # in the report by their events.
            self.assertEqual({m.event for m in slots}, {"req:r1", "req:r1:done"})
        finally:
            harness.close()

    def test_planted_engine_stream_mismatch(self):
        harness = DriverHarness(self, flowtilla_kw={"stream_bytes": b"PROMPT 9\nworld\n"})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for m in results[0].mismatches]
            self.assertIn("engine-stream", kinds)
        finally:
            harness.close()

    def test_planted_sse_mismatch(self):
        harness = DriverHarness(self,
                                python_kw={"response_headers": SSE_HEADERS,
                                           "response_body": SSE_BODY},
                                flowtilla_kw={"response_headers": SSE_HEADERS,
                                              "response_body": SSE_BODY_DIFFERENT})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("s1", "2026-12-17T10:00:01.000Z", stream=True)])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for m in results[0].mismatches]
            self.assertIn("sse-frame", kinds)
        finally:
            harness.close()

    def test_planted_snapshot_route_non200(self):
        # A snapshot route that did not answer 200 is a mismatch, never a
        # silent skip - on both the arrival and the post-completion snapshot.
        harness = DriverHarness(self,
                                flowtilla_kw={"snapshot_status": {"/v1/cards": 500}})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            cards = [m for m in results[0].mismatches
                     if m.kind == "snapshot" and m.path == "/v1/cards:flowtilla"]
            self.assertTrue(cards)
            self.assertIn("answered 500", cards[0].detail)
            # One per snapshot window, distinguishable by their events.
            self.assertEqual({m.event for m in cards}, {"req:r1", "req:r1:done"})
        finally:
            harness.close()

    def test_planted_transport_mismatch_one_side(self):
        harness = DriverHarness(self)
        try:
            harness.flowtilla_stub.stop()  # the Flowtilla port goes dead
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            transport = [m for m in results[0].mismatches
                         if m.kind == "transport"]
            self.assertEqual(len(transport), 1)
            self.assertEqual(transport[0].path, "flowtilla")
            self.assertEqual(transport[0].event, "req:r1")
        finally:
            harness.close()

    def test_transport_both_sides_failing_is_never_a_match(self):
        harness = DriverHarness(self)
        try:
            harness.python_stub.stop()
            harness.flowtilla_stub.stop()
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            transport = [m for m in results[0].mismatches
                         if m.kind == "transport"]
            # Two sides failing at once is never a match: one transport
            # mismatch per side, and the request is unmatched.
            self.assertEqual(len(transport), 2)
            self.assertEqual({m.path for m in transport}, {"reference", "flowtilla"})
            data = harness.report.to_dict()
            self.assertEqual(
                data["cells"]["openai-chat / %s" % MODEL]["matched"], 0)
        finally:
            harness.close()

    def test_planted_ambiguous_engines(self):
        harness = DriverHarness(self)
        try:
            doc = driver.read_state_doc(harness.py_state)
            doc["engines"].append(dict(doc["engines"][0]))  # a second wrapper
            harness.py_state.write_text(json.dumps(doc), encoding="utf-8")
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            results = harness.session.run(driver.load_records([path]))
            kinds = [m.kind for m in results[0].mismatches]
            self.assertIn("engine-ambiguous", kinds)
            ambiguous = [m for m in results[0].mismatches
                         if m.kind == "engine-ambiguous"]
            # Reported, never a silent pick: the mismatch names the side.
            self.assertEqual(len(ambiguous), 1)
            self.assertEqual(ambiguous[0].path, "reference")
            self.assertIn("2 engines", ambiguous[0].detail)
            # The rest of the request still compares clean.
            self.assertEqual(len(results[0].mismatches), 1)
        finally:
            harness.close()

    def test_planted_mismatch_reported_in_report(self):
        harness = DriverHarness(self, flowtilla_kw={"response_status": 500})
        try:
            path = write_recording(harness.scratch / "rec.jsonl", [
                make_rec("r1", "2026-12-17T10:00:01.000Z")])
            harness.session.run(driver.load_records([path]))
            data = harness.report.to_dict()
            self.assertTrue(any(m["kind"] == "status" for m in data["mismatches"]))
            cell = data["cells"]["openai-chat / %s" % MODEL]
            self.assertEqual(cell["matched"], 0)
        finally:
            harness.close()


# --------------------------------------------------------------------------
# Driver-level test: the real wrapper over the scripted fake child, through
# the generated launcher (no stub: the actual engine_bin.py serves)
# --------------------------------------------------------------------------

class TestRealWrapper(DriverTest):
    """The generated launcher, the real engine wrapper and the scripted fake
    child (fake_child.py's ``sleeper``: silent, lives until its stdin ends):
    the wrapper registers in the fake-hardware state under its own pid, the
    driver discovers it by its exact ``--model`` word, the control socket
    answers STATUS, the router's stdin is recorded into the per-pid engine
    stream, a wrapped command is answered by the wrapper (never reaching the
    child), and ``--list-flags`` relays from the real engine binary."""

    def _launch(self, argv, scenario="sleeper"):
        state_path = self._scratch / "state.json"
        state_path.write_text(json.dumps(driver.default_hw_state()), encoding="utf-8")
        engine_dir = self._scratch / "e"
        launcher = driver.write_launcher(
            self._scratch / "bin", router="python", hw_state=state_path,
            engine_dir=engine_dir, fake_engine=FAKE_CHILD,
            real_engine=STUB_REAL, python=sys.executable)
        env = dict(os.environ)
        env["FAKE_SCENARIO"] = scenario
        env.pop("CUDA_VISIBLE_DEVICES", None)
        proc = subprocess.Popen([str(launcher), *argv],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env)
        return state_path, engine_dir, proc

    def _wait_registration(self, state_path, engine_dir, model_path, proc,
                           timeout=15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            handles = driver.discover_engine(driver.read_state_doc(state_path),
                                             engine_dir, model_path)
            if handles:
                return handles[0]
            if proc.poll() is not None:
                raise AssertionError("the wrapper exited %s before registering"
                                     % proc.returncode)
            time.sleep(0.02)
        raise AssertionError("the wrapper did not register within %g s" % timeout)

    def _wait_stream(self, handle, needle, timeout=10.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if needle in handle.stream_file.read_bytes():
                return
            time.sleep(0.02)
        raise AssertionError("the engine stream never carried %r" % needle)

    def test_wrapper_registers_and_serves(self):
        state_path, engine_dir, proc = self._launch(
            ["--serve", "--model", MODEL_PATH])
        stdin = proc.stdin
        stdout = proc.stdout
        if stdin is None or stdout is None:
            raise AssertionError("the launched wrapper has no pipes")
        try:
            handle = self._wait_registration(state_path, engine_dir, MODEL_PATH, proc)
            # The launcher's $$ survives the exec: the registered pid is the
            # process the driver launched, and the per-pid socket/stream names
            # match what the driver computes.
            self.assertEqual(handle.pid, proc.pid)
            doc = driver.read_state_doc(state_path)
            self.assertEqual(len(doc["engines"]), 1)
            self.assertEqual(driver.engine_model_arg(doc["engines"][0]["argv"]),
                             MODEL_PATH)
            self.assertEqual(
                handle.control_sock, engine_dir / ("ctl.%d.sock" % proc.pid))
            self.assertEqual(
                handle.stream_file, engine_dir / ("stream.%d.bin" % proc.pid))
            # Discovery is by the exact --model word: a different model finds
            # nothing (no substring).
            self.assertEqual(
                driver.discover_engine(doc, engine_dir,
                                       "/fake-models/stub-model-x.basalt"), [])
            # The control socket answers STATUS: a silent engine holds nothing.
            status = driver.wrapper_status(handle.control_sock)
            if status is None:
                self.fail("the control socket did not answer STATUS")
            self.assertEqual(status["mode"], "solo")
            self.assertFalse(driver.is_held(status))
            # The router's stdin is recorded into the engine-stream file.
            stdin.write(b"hello\n")
            stdin.flush()
            self._wait_stream(handle, b"hello\n")
            # A wrapped command is answered by the wrapper itself (the silent
            # child never sees it) and still recorded.
            stdin.write(b"VRAM expert_slots=2\n")
            stdin.flush()
            ready, _, _ = select.select([stdout], [], [], 10)
            self.assertTrue(ready, "the wrapper did not answer the VRAM command")
            line = stdout.readline()
            self.assertTrue(line.startswith(b"VRAM expert_slots="), line)
            self._wait_stream(handle, b"VRAM expert_slots=2")
        finally:
            try:
                stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self.assertEqual(proc.returncode, 0)
        # The wrapper took its state entry out when it exited.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if not driver.read_state_doc(state_path)["engines"]:
                break
            time.sleep(0.02)
        self.assertEqual(driver.read_state_doc(state_path)["engines"], [])

    def test_launcher_list_flags_relay(self):
        launcher = driver.write_launcher(
            self._scratch / "bin", router="python",
            hw_state=self._scratch / "state.json",
            engine_dir=self._scratch / "e", fake_engine=FAKE_CHILD,
            real_engine=STUB_REAL, python=sys.executable)
        env = dict(os.environ)
        env.pop("STUB_FLAGS", None)
        env.pop("STUB_CODE", None)
        proc = subprocess.run([str(launcher), "--list-flags"], env=env,
                              capture_output=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", "replace"))
        self.assertIn(b"--serve --model", proc.stdout)


# --------------------------------------------------------------------------
# Optional integration smoke (env-gated; skipped visibly otherwise)
# --------------------------------------------------------------------------

class TestIntegrationSmoke(unittest.TestCase):
    """Launches the real reference Python router and Flowtilla over the fake
    engine wrapper and fake hardware, replays a recording and writes a report.
    Skipped, with a visible reason, unless SHADOW_DRIVER_SMOKE=1 and the
    environment names a config (SHADOW_SMOKE_CONFIG), a recording
    (SHADOW_SMOKE_RECORDING), a hw-state template (SHADOW_SMOKE_HW_STATE), a
    reference tree (SHADOW_SMOKE_BASALT_REF), a Flowtilla binary
    (SHADOW_SMOKE_FLOWTILLA) and a real engine binary
    (SHADOW_SMOKE_REAL_ENGINE). No private path is committed."""

    REQUIRED = ("SHADOW_SMOKE_CONFIG", "SHADOW_SMOKE_RECORDING",
                "SHADOW_SMOKE_HW_STATE", "SHADOW_SMOKE_BASALT_REF",
                "SHADOW_SMOKE_FLOWTILLA", "SHADOW_SMOKE_REAL_ENGINE")

    def test_smoke(self):
        if os.environ.get("SHADOW_DRIVER_SMOKE") != "1":
            self.skipTest("SHADOW_DRIVER_SMOKE is not 1")
        missing = [name for name in self.REQUIRED if not os.environ.get(name)]
        if missing:
            self.skipTest("not set: " + ", ".join(missing))
        scratch = SCRATCH / "smoke"
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        code = driver.main([
            "--config", os.environ["SHADOW_SMOKE_CONFIG"],
            "--basalt-ref", os.environ["SHADOW_SMOKE_BASALT_REF"],
            "--flowtilla", os.environ["SHADOW_SMOKE_FLOWTILLA"],
            "--real-engine", os.environ["SHADOW_SMOKE_REAL_ENGINE"],
            "--recording", os.environ["SHADOW_SMOKE_RECORDING"],
            "--hw-state", os.environ["SHADOW_SMOKE_HW_STATE"],
            "--scratch", str(scratch),
            "--report", str(scratch / "report.md"),
            "--json", str(scratch / "report.json"),
            "--timeout", "120", "--pace", "asap"])
        # 0 (clean) or 1 (completed with mismatches) both prove the machinery
        # ran end to end; the verdict lives in the report. 2 is a refusal.
        self.assertIn(code, (0, 1), "the smoke run refused (exit %s)" % code)
        self.assertTrue((scratch / "report.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)