#!/usr/bin/env python3
"""
The SH1 shadow driver - slice 2: concurrent recorded replay, synthetic
coverage and scripted rows (docs/cutover/shadow.md, pass bar §1).

It launches the reference Python router and Flowtilla on free loopback ports,
both over the engine wrapper (tools/shadow/wrapper) and the fake hardware
(tools/shadow/fakehw), replays a recorded request set on its recorded timeline
(overlapping requests are in flight together), fills coverage gaps with
synthetic requests, runs the pass-bar scripted rows, compares answers, engine
streams and per-event snapshots, and writes a privacy-safe report.

Design boundaries (nothing over-claimed):

- **Vision is left out** (shadow.md §5 decision 3): a recorded request carrying
  an image/video part is counted and skipped, never replayed, because the
  wrapper refuses ``ENC``.
- **Fake hardware and fake engines only.** Nothing touches a GPU, the live
  ``:8000`` server (its port is never bound or picked), or the network beyond
  loopback. The live unit is never stopped or restarted.
- **Privacy** (pass bar §1.4): the report carries counts, kinds, mismatch paths,
  register rows and commits only - never a request or response body, prompt or
  answer. Router stdout/stderr go to scratch log files. The API key is read from
  the environment (:func:`clean_api_key` validates it) and handed to the routers
  as ``--api-key-file <path>`` naming a mode-0600 scratch file - a config file
  refuses any ``api-key*`` key, and the key itself never sits in a config, in
  argv, in the report or in a log - scrubbed from every stored error string.
- **``--sequential``** restores slice-1 mode (one request at a time, no
  synthetic fill or scripted rows, never complete G1). The default is full G1;
  ``complete_g1`` becomes true only when the report verdict passes (every cell
  and scripted row meets its minimum and no unexplained mismatch remains).

How a recorded request is driven (shadow.md §2): the same request goes to both
routers; the driver waits for each router's engine wrapper to hold it at its
first token (a batch slot or the solo hold), takes an after-arrival snapshot,
releases only that request's hold token, reads the answers to completion, takes
a post-completion snapshot and compares the answers, per-event engine-stream
windows and snapshots with ``compare.py``. A transport failure on either side
(status 0, a dead connection, a bad header) and a snapshot route that did not
answer 200 with a JSON body are structured mismatches - never a silent match.
Overlapping recorded requests stay held together; each release frees only its
own slot, so one request never ends early because another was released.

The exit code is 0 when G1 passes (or, in ``--sequential`` mode, when the replay
has no mismatches), 1 when the run completed with mismatches or an incomplete
verdict, and 2 on a refusal.

Python 3 standard library only. No GPU, no live engine, no network beyond
loopback. Scratch lives under ``logs/tmp/sh1-driver/`` (git-ignored), never
``/tmp``.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import http.client
import importlib.util
import json
import os
import pathlib
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare  # noqa: E402  (the shadow comparison library, same directory)

#: Load the fake-hardware runtime under a unique module name: a plain
#: ``import runtime`` could pick up an unrelated module of that name.
def _load_runtime():
    path = HERE / "fakehw" / "runtime.py"
    spec = importlib.util.spec_from_file_location("shadow_driver_runtime", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["shadow_driver_runtime"] = module
    spec.loader.exec_module(module)
    return module


runtime = _load_runtime()

# --------------------------------------------------------------------------
# Constants and small helpers
# --------------------------------------------------------------------------

DRIVER_VERSION = "sh1-slice2"
#: The declared shadow-only idle-unload override (shadow.md §5 decision 2);
#: the driver applies it to both routers unless --idle-unload names another.
SHADOW_IDLE_UNLOAD_S = 2.0

DEFAULT_SCRATCH = REPO_ROOT / "logs" / "tmp" / "sh1-driver"
WRAPPER_BIN = HERE / "wrapper" / "engine_bin.py"
FAKE_ENGINE = REPO_ROOT / "tools" / "shadow" / "fakehw" / "fake_batch_cached.py"

POLL = 0.05
#: The quiet wait after a hold is seen (shadow.md §2: 200 ms without an engine
#: byte), so the snapshot is taken once the request has settled at its hold.
QUIET_WAIT = 0.2
HEALTH_WAIT = 60.0
STOP_WAIT = 20.0
KILL_WAIT = 10.0

#: Headers never sent (hop-by-hop, the ones the connection manages, and
#: ``accept-encoding`` so a recorded gzip body never diverges from a plain one),
#: as tools/recorder/replay.py skips them plus accept-encoding.
SKIP_HEADERS = frozenset([
    "host", "content-length", "connection", "keep-alive",
    "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
    "accept-encoding",
])

#: The API-key environment variable (tools/recorder/replay.py's convention).
API_KEY_ENV = "FLOWTILLA_REPLAY_KEY"

#: The four snapshot routes, in the order the report lists them.
SNAPSHOT_ROUTES = compare.SNAPSHOT_ROUTES

#: The API surfaces whose requests reach an engine (and so expect one). The
#: Anthropic token-count route, admin/router routes and the read-only routes do
#: not: a request on those never waits for an engine.
GENERATION_APIS = frozenset([
    "openai-chat", "openai-completions", "anthropic-messages", "responses",
])

#: The live router's port. The driver never binds it and never picks it, so a
#: shadow run can never collide with (or be mistaken for) the live server.
LIVE_PORT = 8000


class DriverError(Exception):
    """A refusal or a run failure the CLI reports and exits non-zero on."""


def log(msg: str) -> None:
    """Progress on stderr; never a body, prompt or key."""
    sys.stderr.write("shadow-driver: %s\n" % msg)
    sys.stderr.flush()


def clean_api_key(raw):
    """Validate the API key exactly as tools/recorder/replay.py's
    ``clean_api_key`` does: stripped, non-empty, no control characters, no
    double quote or backslash, at least 8 characters. Returns the cleaned key,
    or None when `raw` is None; raises DriverError on a bad key (the message
    never carries the key)."""
    if raw is None:
        return None
    key = raw.strip()
    if not key:
        raise DriverError("%s is empty after stripping" % API_KEY_ENV)
    if any(ch < " " or ch == "\x7f" for ch in key):
        raise DriverError("%s contains control characters" % API_KEY_ENV)
    if '"' in key or "\\" in key:
        raise DriverError("%s contains a double quote or backslash" % API_KEY_ENV)
    if len(key) < 8:
        raise DriverError("%s is shorter than 8 characters" % API_KEY_ENV)
    return key


def scrub(text, api_key):
    """`text` with the API key replaced by ``<key>``: an error string taken off
    a transport failure can carry a request line or header, so the key never
    reaches a report or a log through it."""
    if not text:
        return text
    if api_key and api_key in text:
        return text.replace(api_key, "<key>")
    return text


def _canon_path(path) -> str:
    """The canonical form a model path is matched by: its realpath (symlinks
    resolved, non-existent paths normalised), falling back to abspath."""
    text = str(path)
    try:
        return os.path.realpath(text)
    except (OSError, ValueError):
        return os.path.abspath(text)


def write_key_file(scratch, api_key) -> pathlib.Path:
    """Write the API key to ``<scratch>/api-key`` mode 0600 and return the path.
    A config file refuses an api-key and the key must never sit in argv, the
    report or a log, so both routers read it from this file (``--api-key-file``).
    The open refuses to follow a symlink at the path (O_NOFOLLOW)."""
    path = pathlib.Path(scratch) / "api-key"
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(path), flags, 0o600)
    except OSError as exc:
        raise DriverError("cannot write the API key file %s: %s" % (path, exc)) from exc
    try:
        os.write(fd, api_key.encode("utf-8"))
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    return path


def remove_key_file(scratch) -> None:
    """Delete the scratch's API key file at the end of a run (best effort)."""
    try:
        (pathlib.Path(scratch) / "api-key").unlink()
    except OSError:
        pass


def free_port() -> int:
    """A loopback port nothing is listening on: bind an ephemeral socket and
    hand its port back (the OS guarantees it was free at bind time). The live
    router's port (:8000) is never handed back: a shadow run must not collide
    with it, so a candidate of 8000 is redrawn."""
    while True:
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        if port != LIVE_PORT:
            return port


def port_free(port: int) -> bool:
    """True when the port can be bound (SO_REUSEADDR, as every real server
    here sets it, so this run's own TIME_WAIT sockets do not read as busy)."""
    probe = socket.socket()
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def git_commit(path: pathlib.Path) -> str | None:
    """``git rev-parse HEAD`` at `path`, or None when git is unavailable or
    `path` is not a checkout. Read-only: the driver never writes with git."""
    if shutil.which("git") is None:
        return None
    try:
        proc = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _inside(path: pathlib.Path, parent: pathlib.Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def ensure_scratch_safe(scratch: pathlib.Path, blocked=()) -> pathlib.Path:
    """Refuse a scratch directory that would write inside a git checkout's
    recorded state or live conversation dirs.

    The scratch is this run's own directory. A path inside a git worktree is
    refused unless it sits under the repository's git-ignored ``logs/`` tree
    (where the default scratch lives); any path inside a blocked directory - a
    recording store or a live conversation directory the caller names - is
    refused outright. Returns the resolved scratch path.
    """
    real = pathlib.Path(scratch).resolve()
    for entry in blocked:
        block_real = pathlib.Path(entry).resolve()
        if _inside(real, block_real) or _inside(block_real, real):
            raise DriverError(
                "refusing scratch %s: it overlaps the protected path %s "
                "(recorded state / live conversation dirs are never written)"
                % (scratch, entry))
    candidate = real
    while True:
        if (candidate / ".git").exists():
            logs_dir = (REPO_ROOT / "logs").resolve()
            if _inside(real, logs_dir):
                return real
            raise DriverError(
                "refusing scratch %s: it is inside the git checkout %s but not "
                "under the ignored logs/ tree; pick a scratch outside git or "
                "under logs/tmp/" % (scratch, candidate))
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    return real


def iso_utc(moment: float) -> str:
    """An ISO 8601 UTC stamp with milliseconds, ending Z (the recorder's)."""
    dt = datetime.fromtimestamp(moment, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + ".%03dZ" % (dt.microsecond // 1000)


# --------------------------------------------------------------------------
# Records: loading, vision detection, request shaping
# --------------------------------------------------------------------------

#: The request-body part types that mark a vision request (shadow.md §2: any
#: request carrying an image part). OpenAI uses ``image_url``, Anthropic
#: ``image``, the Responses API ``input_image``; video forms are included.
VISION_TYPES = frozenset([
    "image", "image_url", "input_image", "video", "input_video", "video_url",
])

#: The admin/router routes the recording may carry. This slice keeps and
#: replays them (they hold no engine and carry no hold); the soak's skip rule
#: (pass bar §3) is a later slice's concern.
ADMIN_PATHS = frozenset([
    "/v1/load", "/v1/unload", "/load", "/unload",
    "/models/load", "/models/unload", "/sleep", "/wake",
    "/v1/models", "/health", "/v1/status", "/slots", "/v1/cards",
    "/props", "/metrics", "/tokenize", "/detokenize", "/apply-template",
])


def api_for_path(path: str) -> str:
    """The API surface a request path belongs to (the coverage cell's first
    part); the path itself for admin/router routes."""
    base = path.split("?", 1)[0]
    return {
        "/v1/chat/completions": "openai-chat",
        "/v1/completions": "openai-completions",
        "/v1/messages": "anthropic-messages",
        "/v1/messages/count_tokens": "anthropic-count-tokens",
        "/v1/responses": "responses",
    }.get(base, base)


def is_admin(method: str, path: str) -> bool:
    base = path.split("?", 1)[0]
    if base in ADMIN_PATHS:
        return True
    return base == "/v1/cards" and method in ("POST", "DELETE")


def _has_vision(obj: Any) -> bool:
    """True when a parsed request body carries an image/video part in any of
    the three API shapes: a part whose ``type`` is a vision type, a part
    carrying an ``image_url``/``video_url``, or an Anthropic ``source`` whose
    ``media_type`` is an image/video."""
    if isinstance(obj, dict):
        kind = obj.get("type")
        if isinstance(kind, str) and kind in VISION_TYPES:
            return True
        if "image_url" in obj or "video_url" in obj:
            return True
        source = obj.get("source")
        if isinstance(source, dict):
            media = source.get("media_type")
            if isinstance(media, str) and (media.startswith("image/")
                                           or media.startswith("video/")):
                return True
        return any(_has_vision(value) for value in obj.values())
    if isinstance(obj, list):
        return any(_has_vision(item) for item in obj)
    return False


def body_bytes(rec: dict) -> bytes:
    """The request body as bytes: the recorded text, or the base64 decoded
    when ``req_body_b64`` says so (tools/recorder/README.md)."""
    raw = rec.get("req_body")
    if raw is None:
        return b""
    if rec.get("req_body_b64"):
        return base64.b64decode(raw)
    return raw.encode("utf-8")


def build_request_headers(req_headers, api_key: str | None) -> list:
    """The headers to send: the recorded ones minus hop-by-hop and redacted
    auth, plus ``Authorization: Bearer <key>`` from the environment when a key
    is given. A redacted value is never sent (the real one stays in the
    recording)."""
    out = []
    for item in req_headers or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        name, value = item[0], item[1]
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        if name.lower() in SKIP_HEADERS:
            continue
        if value == "<redacted>":
            continue
        out.append((name, value))
    if api_key:
        out.append(("Authorization", "Bearer " + api_key))
    return out


def request_model(rec: dict) -> str | None:
    """The model a request names, from its JSON body when it parses."""
    data = body_bytes(rec)
    if not data:
        return None
    try:
        obj = json.loads(data.decode("utf-8", "replace"))
    except ValueError:
        return None
    if isinstance(obj, dict):
        model = obj.get("model")
        if isinstance(model, str):
            return model
    return None


def request_kind(rec: dict, api: str) -> str:
    """The kind metadata for the report's cell count: streamed or not, a client
    cancel, or an admin/router route."""
    if is_admin(rec.get("method", ""), rec.get("path", "")):
        return "admin"
    data = body_bytes(rec)
    streamed = False
    if data:
        try:
            obj = json.loads(data.decode("utf-8", "replace"))
            streamed = isinstance(obj, dict) and obj.get("stream") is True
        except ValueError:
            streamed = False
    if rec.get("error") == "client disconnected":
        return "cancelled" if streamed else "cancelled-unstreamed"
    return "streamed" if streamed else "unstreamed"


def cancel_cut_limit(rec: dict):
    """The recorded byte count at which a client-disconnected stream is cut
    (`tools/recorder/README.md`: the replay cuts the answer at the bytes the
    recorder captured). None for any other record."""
    if rec.get("error") != "client disconnected":
        return None
    import base64
    total = 0
    b64 = bool(rec.get("chunks_b64"))
    for item in rec.get("chunks") or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        piece = item[1]
        if not isinstance(piece, str):
            continue
        if b64:
            try:
                total += len(base64.b64decode(piece, validate=True))
            except Exception:
                total += len(piece.encode("utf-8"))
        else:
            total += len(piece.encode("utf-8"))
    return total


@dataclasses.dataclass
class Record:
    """One loaded recording record, ready to replay: the request bytes and
    headers, its place in the recorded timeline, and its cell metadata."""

    path: str
    lineno: int
    rec: dict
    start: float | None
    offset: float | None
    method: str
    path_url: str
    headers: list
    body: bytes
    is_vision: bool
    model: str | None
    api: str
    kind: str
    admin: bool
    #: A synthetic coverage request (pass bar §1.3): counted with the
    #: synthetic flag and allowed to carry a cell other than (api, model).
    synthetic: bool = False
    cell_override: tuple | None = None
    #: Send the body with Transfer-Encoding: chunked (synthetic security row).
    chunked: bool = False
    #: A recorded client-disconnected stream is cut here (bytes read before
    #: closing the client socket), None otherwise.
    cancel_after: int | None = None

    @property
    def id(self):
        return self.rec.get("id")

    def report_cell(self):
        """The coverage cell this request counts in. An admin/router route is
        never per model, even when its body names one."""
        if self.cell_override:
            return self.cell_override
        if self.admin:
            return (self.api, "-")
        return (self.api, self.model or "-")


def _parse_start(value):
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_record_file(path: str) -> list:
    """The v1 records of one JSONL file, in file order, each validated."""
    entries = []
    try:
        fh = open(path, "r", encoding="utf-8")
    except OSError as exc:
        raise DriverError("cannot open %s: %s" % (path, exc)) from exc
    with fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                raise DriverError("%s line %d: not valid JSON" % (path, lineno))
            if not isinstance(rec, dict) or rec.get("v") != 1:
                raise DriverError("%s line %d: not a v=1 record" % (path, lineno))
            entries.append((path, lineno, rec))
    return entries


def build_record(path: str, lineno: int, rec: dict, api_key: str | None) -> Record:
    """Shape one validated record into a :class:`Record`."""
    method = str(rec.get("method", "GET")).upper()
    path_url = str(rec.get("path", "/"))
    headers = build_request_headers(rec.get("req_headers"), api_key)
    body = body_bytes(rec)
    data = None
    if body:
        try:
            data = json.loads(body.decode("utf-8", "replace"))
        except ValueError:
            data = None
    is_vision = _has_vision(data) if data is not None else False
    api = api_for_path(path_url)
    return Record(
        path=path, lineno=lineno, rec=rec,
        start=_parse_start(rec.get("start")), offset=None,
        method=method, path_url=path_url, headers=headers, body=body,
        is_vision=is_vision, model=request_model(rec), api=api,
        kind=request_kind(rec, api), admin=is_admin(method, path_url),
        cancel_after=cancel_cut_limit(rec))


def load_records(paths: list, api_key: str | None = None) -> list:
    """Load every record file, sort by recorded start (files are in end order),
    and stamp each record its offset from the first start. Records without a
    parseable start sort last. A vision request is flagged, not dropped here -
    the replay counts and skips it."""
    entries = []
    for path in paths:
        entries.extend(load_record_file(path))
    records = [build_record(path, lineno, rec, api_key)
               for path, lineno, rec in entries]
    records.sort(key=lambda r: (r.start is None, r.start if r.start is not None else 0.0,
                                r.path, r.lineno))
    first = next((r.start for r in records if r.start is not None), None)
    if first is not None:
        for rec in records:
            rec.offset = None if rec.start is None else rec.start - first
    return records


# --------------------------------------------------------------------------
# Config preparation
# --------------------------------------------------------------------------

def norm_key(key) -> str:
    """The config key normalisation both routers apply (serve/config.py
    ``config_name``): strip, lower, ``_`` to ``-``, drop a leading ``--``."""
    return str(key).strip().lower().replace("_", "-").removeprefix("--")


CONFIG_PATH_KEYS = frozenset(["model", "tokenizer", "image-dir"])


def _resolve_path_value(value, base: pathlib.Path):
    """One config path value (string, or a list of strings) resolved against
    `base` when relative; a non-path value passes through."""
    if isinstance(value, str) and value:
        candidate = pathlib.Path(os.path.expanduser(value))
        if not candidate.is_absolute():
            candidate = base / candidate
        return str(candidate)
    if isinstance(value, list):
        return [_resolve_path_value(item, base) for item in value]
    return value


def resolve_config_paths(cfg: dict, base_dir: pathlib.Path) -> dict:
    """Resolve the relative model/tokenizer/image-dir paths against the
    original config directory, so a copy elsewhere still finds the model files.
    Returns a record of what was rewritten (for the report header)."""
    changes = []
    server = cfg.get("server")
    if isinstance(server, dict):
        for key in list(server):
            if norm_key(key) in ("tokenizer", "image-dir"):
                before = server[key]
                after = _resolve_path_value(before, base_dir)
                if after != before:
                    server[key] = after
                    changes.append("server.%s" % key)
    for i, entry in enumerate(cfg.get("models", []) or []):
        if not isinstance(entry, dict):
            continue
        for key in list(entry):
            if norm_key(key) == "model":
                before = entry[key]
                after = _resolve_path_value(before, base_dir)
                if after != before:
                    entry[key] = after
                    changes.append("models[%d].model" % i)
    return {"rewrote": changes}


def _drop_key(section: dict, wanted: str) -> None:
    for key in list(section):
        if norm_key(key) == wanted:
            del section[key]


def rewrite_conversation_dirs(cfg: dict, dir_for) -> dict:
    """Give every model its own conversation-cache directory (``dir_for(index,
    model)``), so no engine ever writes a live router's cache (shadow.md §1:
    the engine's store deletes block files it does not know). Any shared
    ``conversation-cache-dir`` under ``engine`` is dropped in favour of the
    per-model one. Returns a record of the rewrite."""
    engine = cfg.get("engine")
    if isinstance(engine, dict):
        _drop_key(engine, "conversation-cache-dir")
    rewritten = []
    for i, entry in enumerate(cfg.get("models", []) or []):
        if not isinstance(entry, dict):
            continue
        _drop_key(entry, "conversation-cache-dir")
        model = entry.get("model")
        entry["conversation-cache-dir"] = dir_for(i, model)
        rewritten.append("models[%d]" % i)
    return {"rewrote": rewritten}


def apply_idle_overrides(cfg: dict, idle_unload, idle_sleep) -> dict:
    """Apply the declared shadow-only idle-timer overrides (shadow.md §5
    decision 2), the same values in both routers. ``idle-sleep``/``idle-unload``
    are model options, so they go under ``engine`` (shared by every model).
    Returns a record of what was set."""
    applied = {}
    engine = cfg.setdefault("engine", {})
    if not isinstance(engine, dict):
        raise DriverError('the config\'s "engine" section must be an object')
    if idle_unload is not None:
        _drop_key(engine, "idle-unload")
        engine["idle-unload"] = idle_unload
        applied["idle-unload"] = idle_unload
    if idle_sleep is not None:
        _drop_key(engine, "idle-sleep")
        engine["idle-sleep"] = idle_sleep
        applied["idle-sleep"] = idle_sleep
    return {"applied": applied}


def prepare_config(config_path: pathlib.Path, router: str, scratch: pathlib.Path,
                   *, idle_unload=None, idle_sleep=None) -> tuple:
    """Build one router's config copy under `scratch`: resolve the model paths
    against the original config dir, give every model a fresh conversation-cache
    dir under the scratch, and apply the idle-timer overrides. Returns
    ``(config_path_in_scratch, overrides_record, cfg)``; the copy is written
    mode 0600.

    The API key is never put in the copy: both routers refuse any ``api-key*``
    key in a config file (Basalt serve/config.py, Flowtilla's config schema),
    so the caller hands the key to the router as ``--api-key-file <path>`` on
    the command line instead (see :func:`router_argv`)."""
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DriverError("cannot read the config %s: %s" % (config_path, exc)) from exc
    if not isinstance(cfg, dict):
        raise DriverError("the config %s is not a JSON object" % config_path)
    version = cfg.get("version")
    if version not in (None, 2):
        raise DriverError("the config %s is v%s; this driver reads a version-2 config"
                          % (config_path, version))
    if not isinstance(cfg.get("models"), list) or not cfg["models"]:
        raise DriverError("the config %s names no models" % config_path)
    base_dir = config_path.resolve().parent
    scratch = pathlib.Path(scratch).resolve()
    path_record = resolve_config_paths(cfg, base_dir)
    conv_root = scratch / router / "conversations"
    conv_record = rewrite_conversation_dirs(
        cfg, lambda i, model: str(conv_root / ("model-%d" % i)))
    idle_record = apply_idle_overrides(cfg, idle_unload, idle_sleep)
    # Card holds (pass-bar §1.3's router/admin row and its scripted row) need
    # co-residency; the live server option defaults off, so the shadow copy
    # declares the same override on both sides (reported in the header).
    server = cfg.setdefault("server", {})
    if not isinstance(server, dict):
        raise DriverError('the config\'s "server" section must be an object')
    if server.get("co-resident") is not True:
        _drop_key(server, "co-resident")
        server["co-resident"] = True
        coresident_record = {"co-resident": True}
    else:
        coresident_record = {"co-resident": True}
    out_dir = scratch / router
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "config.json"
    out_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    os.chmod(out_path, 0o600)
    overrides = {
        "config": str(config_path),
        "model_paths": path_record["rewrote"],
        "conversation_dirs": "fresh per-model dir under the scratch (%s)" % conv_root,
        "conversation_rewritten": conv_record["rewrote"],
        "idle_overrides": idle_record["applied"],
        "server_overrides": coresident_record,
    }
    return out_path, overrides, cfg


def router_argv(argv: list, key_file=None) -> list:
    """The router's argv with ``--api-key-file <path>`` appended when - and
    only when - a key file is in play. Both routers read the key from the
    first line of that file (a config file refuses any ``api-key*`` key, and
    the key itself must never sit in argv, the report or a log); the value
    here is the scratch file's path, never the key."""
    out = list(argv)
    if key_file is not None:
        out += ["--api-key-file", str(key_file)]
    return out


# --------------------------------------------------------------------------
# Fake-hardware state and the engine launcher
# --------------------------------------------------------------------------

def default_hw_state() -> dict:
    """The fake-hardware state a run starts from when no ``--hw-state`` template
    is given: two fake cards, no outside holders, a fresh-engine claim, the VRAM
    and host-RAM figures the wrappers and the fake meminfo read, and no
    ``--gpu-plan`` rules.

    ASSUMPTION (slice 1): ``gpu_plan_rules`` is empty. The wrapper fails loudly
    on a ``--gpu-plan`` argv it has no rule for (wrapper README), so a real
    Basalt run whose router places models must supply rules through the
    ``--hw-state`` template; until then such a run stops at the first plan
    probe. This slice's tests use stub engines that ask no plan."""
    return {
        "v": 1,
        "cards": [
            {"index": 0, "total_mib": 8192, "smi": 0,
             "token": "GPU-fake-00000000-0000-0000-0000-000000000000"},
            {"index": 1, "total_mib": 16384, "smi": 1,
             "token": "GPU-fake-11111111-1111-1111-1111-111111111111"},
        ],
        "outside": [],
        "engines": [],
        "engine_claim_mib": 4096,
        "vram": {"expert_slots": 7},
        "trace": {},
        "gpu_plan_rules": [],
        "ram": {"MemTotal": 33554432, "MemFree": 16777216, "MemAvailable": 16777216},
    }


def load_hw_state_template(path: pathlib.Path) -> dict:
    """The ``--hw-state`` template: a JSON object merged over the defaults (the
    template's keys win). It supplies the cards, outside holders,
    engine_claim_mib, vram, gpu_plan_rules and ram for both routers."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DriverError("cannot read the hw-state template %s: %s" % (path, exc)) from exc
    if not isinstance(data, dict):
        raise DriverError("the hw-state template %s is not a JSON object" % path)
    state = default_hw_state()
    state.update(data)
    state["engines"] = []
    return state


def write_router_states(scratch: pathlib.Path, state: dict) -> dict:
    """Write the two per-router fake-hardware state files (python.json,
    flowtilla.json) from one base document. The card totals, outside holders,
    engine_claim_mib, gpu_plan_rules, vram and ram are the same for both; the
    engine lists start empty and diverge as each router's wrappers register in
    their own (shadow.md §1: the routers count memory by matching NVML pids
    against their own engines'). Returns ``{router: path}``."""
    out = {}
    for router in ("python", "flowtilla"):
        doc = json.loads(json.dumps(state))
        doc["engines"] = []
        path = scratch / ("%s.json" % router)
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        os.chmod(path, 0o600)
        out[router] = path
    return out


#: The AF_UNIX socket-path cap on Linux: the wrapper's control sockets bind an
#: AF_UNIX path, which fails to bind when it is longer than this (wrapper
#: README: "keep it short").
SOCK_PATH_MAX = 107


def check_sock_path(engine_dir, pid_digits: int = 7) -> bool:
    """Refuse an engine directory whose control-socket path
    (``<engine_dir>/ctl.<pid>.sock``) would exceed the AF_UNIX path cap: the
    wrapper could not bind it and the run would fail at the first engine.
    ``pid_digits`` bounds the pid the check assumes (Linux pids reach seven
    digits). Returns True when the path fits."""
    engine_dir = pathlib.Path(engine_dir)
    limit = len(str(engine_dir)) + len("/ctl.") + pid_digits + len(".sock")
    if limit > SOCK_PATH_MAX:
        raise DriverError(
            "the engine directory %s is too deep for the wrapper's control "
            "socket: the path would reach %d chars, over the AF_UNIX limit of "
            "%d; use a shorter --scratch" % (engine_dir, limit, SOCK_PATH_MAX))
    return True


def _shell_safe(value: str, what: str) -> str:
    """A path that can sit inside the generated launcher's double quotes: no
    quote, backslash, backtick, dollar or newline (the ``$$`` the launcher adds
    is the only dollar it carries)."""
    if any(ch in value for ch in '"\\`$\n\r'):
        raise DriverError("the %s %r cannot go in the launcher: it carries a "
                          "quote, backslash, backtick, dollar or newline" % (what, value))
    return value


def write_launcher(path: pathlib.Path, *, router: str, hw_state: pathlib.Path,
                   engine_dir: pathlib.Path, fake_engine: pathlib.Path,
                   real_engine: pathlib.Path | None, python: str) -> pathlib.Path:
    """Generate one router's engine-wrapper launcher: a small executable shell
    script the routers run as their ``--engine-bin``.

    ``SHADOW_CONTROL_SOCK`` and ``SHADOW_STREAM_FILE`` are single paths in the
    wrapper's environment, so each engine process gets its own, keyed by ``$$``
    - the shell's pid, which ``exec`` makes the wrapper's pid, matching the
    wrapper's own ``engines`` entry in the fake-hardware state. The launcher
    exports the per-process control socket and stream file, the fake-hardware
    state, the fake engine and (when given) the real engine, then execs the
    wrapper. No global path, no pkill: the driver tracks pids."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Absolute paths: the router runs the launcher from its own cwd, so a
    # relative path here would resolve against the wrong directory.
    engine_dir = pathlib.Path(engine_dir).resolve()
    engine_dir.mkdir(parents=True, exist_ok=True)
    hw_state_s = _shell_safe(str(pathlib.Path(hw_state).resolve()), "fake-hardware state")
    engine_dir_s = _shell_safe(str(engine_dir), "engine directory")
    fake_engine_s = _shell_safe(str(pathlib.Path(fake_engine).resolve()), "fake engine")
    python_s = _shell_safe(str(pathlib.Path(python).resolve()), "python")
    wrapper_s = _shell_safe(str(WRAPPER_BIN.resolve()), "engine wrapper")
    lines = [
        "#!/bin/sh",
        "# SH1 shadow engine launcher - the %s router's --engine-bin." % router,
        "# Generated by tools/shadow/driver.py; do not edit. Per-process control",
        "# socket and engine-stream record: $$ is this shell's pid, which exec",
        "# makes the wrapper's pid (the pid the hw-state engine entry carries).",
        'export SHADOW_HW_STATE="%s"' % hw_state_s,
        'export SHADOW_STREAM_FILE="%s/stream.$$.bin"' % engine_dir_s,
        'export SHADOW_CONTROL_SOCK="%s/ctl.$$.sock"' % engine_dir_s,
        'export SHADOW_FAKE_ENGINE="%s"' % fake_engine_s,
    ]
    if real_engine is not None:
        # Resolved absolute, like the other paths: the router runs the launcher
        # from its own cwd, and the wrapper relays --list-flags from this binary.
        lines.append('export SHADOW_REAL_ENGINE="%s"'
                     % _shell_safe(str(pathlib.Path(real_engine).resolve()), "real engine"))
    lines.append('exec "%s" "%s" "$@"' % (python_s, wrapper_s))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


# --------------------------------------------------------------------------
# Engine discovery over the fake-hardware state
# --------------------------------------------------------------------------

@dataclasses.dataclass
class EngineHandle:
    """One live engine wrapper of one router: its pid, the control socket the
    driver releases holds over, and the stream file the wrapper tees the
    router's stdin into."""

    pid: int
    control_sock: pathlib.Path
    stream_file: pathlib.Path
    argv: list = dataclasses.field(default_factory=list)


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness of a pid. A zombie counts as gone, as
    wrapper/state.py's ``_alive`` does: it has already terminated (its VRAM is
    released, its entry is stale), it is merely not yet reaped. A pid we may not
    signal (PermissionError) counts as there - better to keep a live entry than
    prune it on a failed read."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        with open("/proc/%d/stat" % pid, "rb") as f:
            state = f.read().rsplit(b")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state != b"Z"


def engine_model_arg(argv):
    """The model file path an engine argv carries as ``--model <path>`` or
    ``--model=<path>``, or None when it names none. This is the exact word the
    router hands its engine (serve/engine/modelfile.py ``args = ["--model",
    path]``), so it - not the API alias - is what an engine entry is matched
    by."""
    for i, word in enumerate(argv or []):
        if not isinstance(word, str):
            continue
        if word == "--model" and i + 1 < len(argv):
            return argv[i + 1]
        if word.startswith("--model="):
            return word[len("--model="):]
    return None


def _model_path_matches(engine_model, model_path) -> bool:
    """Whether an engine's ``--model`` word is exactly `model_path`: equal
    canonical realpath (symlinks resolved, ``..`` normalised). Two different
    absolute paths that happen to share a basename are two different files and
    are never paired; the basename fallback is kept only for a relative
    spelling, whose canonical form depends on the working directory and so
    cannot be trusted to disagree. Never a substring match - ``m`` must not
    match ``m-instruct``."""
    if engine_model is None or model_path is None:
        return False
    engine_text = str(engine_model)
    model_text = str(model_path)
    if _canon_path(engine_text) == _canon_path(model_text):
        return True
    if os.path.isabs(engine_text) and os.path.isabs(model_text):
        return False
    return pathlib.Path(engine_text).name == pathlib.Path(model_text).name


def discover_engine(state: dict, engine_dir: pathlib.Path, model_path=None) -> list:
    """The live engine wrappers of one router: all of them when `model_path` is
    None, else those whose ``--model`` word is exactly `model_path` (canonical
    realpath or basename, never substring). One :class:`EngineHandle` per entry,
    keyed by the entry's pid (the launcher's ``$$``). Empty when none is
    registered or alive."""
    engine_dir = pathlib.Path(engine_dir)
    out = []
    for entry in state.get("engines", []):
        pid = entry.get("pid")
        if not isinstance(pid, int) or not _pid_alive(pid):
            continue
        if model_path is not None and not _model_path_matches(
                engine_model_arg(entry.get("argv")), model_path):
            continue
        out.append(EngineHandle(
            pid=pid,
            control_sock=engine_dir / ("ctl.%d.sock" % pid),
            stream_file=engine_dir / ("stream.%d.bin" % pid),
            argv=list(entry.get("argv") or [])))
    return out


class ModelMap:
    """Maps the API model names a request can carry to the model file path the
    router hands its engine as ``--model <path>``.

    The routers report a model under its config ``alias`` when it has one, and
    under a default name when it has none: Basalt uses the pack metadata's
    ``name`` (serve/engine/modelfile.py ``spec.alias or meta.get("name") or
    "basalt"``) and Flowtilla the model file's basename, each falling back to
    ``"basalt"``. The engine argv carries the model *file path* - so a
    request's ``model`` field cannot be matched against an engine entry
    directly. This map is built from a prepared config's model entries: every
    name a request might use (the alias, the pack's default name when the pack
    reads, the path's filename and stem) keys the entry's model path. Two
    models whose names share a prefix (``m`` and ``m-instruct``) stay distinct
    because every key is matched exactly. An alias keys first, so it never
    loses to another entry's pack default name (Basalt's own precedence:
    ``spec.alias or meta name``).
    """

    def __init__(self, entries):
        self._by_name = {}
        for names, model_path in entries:
            for name in names:
                self._by_name.setdefault(name, model_path)

    @classmethod
    def from_config(cls, cfg) -> "ModelMap":
        aliased = []
        others = []
        for entry in (cfg.get("models") or []):
            if not isinstance(entry, dict):
                continue
            model = entry.get("model")
            if not isinstance(model, str) or not model.strip():
                continue
            names = set()
            path = pathlib.Path(model)
            names.add(path.name)
            if path.stem:
                names.add(path.stem)
            pack_name = pack_default_name(model)
            if pack_name:
                names.add(pack_name)
            alias = entry.get("alias")
            if isinstance(alias, str) and alias.strip():
                aliased.append(({alias.strip()}, model))
            others.append((names, model))
        return cls(aliased + others)

    def path_for(self, api_name):
        """The model file path `api_name` (a request's ``model`` field) names,
        or None when the name is unknown to the config."""
        if not isinstance(api_name, str):
            return None
        return self._by_name.get(api_name)


#: The .basalt model-file format (the reference tree's tools/model_file.py,
#: include/basalt/core/model_format.hpp): a 64 KiB header - a 64-byte header
#: struct, then up to 511 128-byte section entries - then the sections
#: themselves, each 2 MiB aligned. The reader below mirrors ModelFile's: it
#: trusts the header's own section table and reads only the small `meta`
#: section, never the model body.
PACK_HEADER = struct.Struct("<8sIIQ40s")    # magic, version, count, file bytes, pad
PACK_ENTRY = struct.Struct("<64sQQ32s16s")  # name, offset, size, sha256, reserved
PACK_MAGIC = b"BASALTMF"
PACK_VERSION = 2
PACK_HEADER_BYTES = 64 << 10
#: A meta section is a small JSON object; a size beyond this is not one.
PACK_MAX_META_BYTES = 16 << 20


def pack_default_name(model_path):
    """The model name a config entry without an alias is reported under: the
    pack metadata's ``name`` (Basalt: ``spec.alias or meta.get("name") or
    "basalt"``, serve/engine/modelfile.py), else ``"basalt"`` when the pack
    reads cleanly but its meta carries no name (both routers' last resort),
    else None when the pack does not read (not there, not a version-2 .basalt
    file, no meta section, meta not a JSON object). Stdlib-only and
    best-effort: an unreadable pack contributes no key, never an error."""
    try:
        with open(str(model_path), "rb") as fh:
            head = fh.read(PACK_HEADER_BYTES)
            magic, version, count = PACK_HEADER.unpack_from(head, 0)[:3]
            if magic != PACK_MAGIC or version != PACK_VERSION:
                return None
            meta = None
            for i in range(count):
                name, offset, size = PACK_ENTRY.unpack_from(
                    head, PACK_HEADER.size + i * PACK_ENTRY.size)[:3]
                if name.rstrip(b"\0") == b"meta":
                    if not 0 <= size <= PACK_MAX_META_BYTES:
                        return None
                    fh.seek(offset)
                    meta = json.loads(fh.read(size).decode("utf-8", "replace"))
                    break
            if not isinstance(meta, dict):
                return None
            name = meta.get("name")
            if isinstance(name, str) and name.strip():
                return name.strip()
            return "basalt"
    except (OSError, ValueError, struct.error):
        return None


def read_state_doc(path: pathlib.Path) -> dict:
    """The fake-hardware state document at `path`, or an empty skeleton."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"engines": []}


# --------------------------------------------------------------------------
# The control socket and the engine-stream record
# --------------------------------------------------------------------------

def control_call(sock_path, command: str, timeout: float = 5.0) -> str:
    """One line to a wrapper control socket and the one line back (wrapper
    README: the reply goes out before the command's effect)."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(sock_path))
        sock.sendall(command.encode("utf-8") + b"\n")
        chunk = sock.makefile("rb").readline()
        return chunk.decode("utf-8", "replace").strip()
    except OSError as exc:
        raise DriverError("control socket %s: %s" % (sock_path, exc)) from exc
    finally:
        sock.close()


def wrapper_status(sock_path) -> dict | None:
    """The wrapper's ``STATUS`` as a dict, or None when the wrapper does not
    answer (no socket, a bad reply)."""
    try:
        reply = control_call(sock_path, "STATUS")
    except DriverError:
        return None
    if not reply.startswith("OK "):
        return None
    try:
        return json.loads(reply[3:])
    except ValueError:
        return None


def is_held(status: dict | None) -> bool:
    """True when a wrapper's STATUS shows an answer actually held at its first
    token: a solo hold or a held batch slot. A pre-first-BT ``pending_slots``
    prefix is deliberately NOT a hold - the wrapper forwards that prefix's first
    token group atomically and a ``RELEASE`` before it is a no-op, so counting
    it would snapshot and release prematurely."""
    if not status:
        return False
    return bool(status.get("solo_held") or status.get("slots"))


def held_slots(status: dict | None) -> list:
    """The batch slot numbers a STATUS shows held (the ones a ``RELEASE <slot>``
    drains)."""
    if not status:
        return []
    return [int(slot) for slot in (status.get("slots") or {})]


def stream_offset(handle: EngineHandle) -> int:
    """The current size of an engine's stream file: where this request's window
    begins. 0 when the file is not there yet (a freshly started engine)."""
    try:
        return handle.stream_file.stat().st_size
    except OSError:
        return 0


def stream_window(handle: EngineHandle, offset: int) -> bytes:
    """The engine-stream bytes an engine's wrapper wrote from `offset` on."""
    try:
        data = handle.stream_file.read_bytes()
    except OSError:
        return b""
    return data[offset:]


def wait_quiet_streams(handles, quiet: float = QUIET_WAIT, bound: float | None = None) -> None:
    """Wait until **every** engine's stream file has been stable for `quiet`
    seconds (shadow.md §2's no-engine-byte window), so a snapshot is taken once
    both routers have settled. `handles` may contain None (a side with no engine),
    which is skipped; with no engine at all this returns at once. Bounded by
    `bound` (default ``quiet + 2``) so a busy engine cannot stall the run."""
    handles = [h for h in handles if h is not None]
    if not handles:
        return
    if bound is None:
        bound = quiet + 2.0
    deadline = time.monotonic() + bound
    keys = [str(h.stream_file) for h in handles]
    last = {k: stream_offset(h) for k, h in zip(keys, handles)}
    stable = {k: time.monotonic() for k in keys}
    while time.monotonic() < deadline:
        time.sleep(POLL)
        now = time.monotonic()
        ready = True
        for key, handle in zip(keys, handles):
            size = stream_offset(handle)
            if size != last[key]:
                last[key] = size
                stable[key] = now
                ready = False
            elif now - stable[key] < quiet:
                ready = False
        if ready:
            return


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

@dataclasses.dataclass
class Response:
    """One server's answer: the status, the headers as sent, and the body as
    text. `error` names a transport failure (status 0)."""

    status: int
    headers: tuple = ()
    body: str = ""
    error: str | None = None

    def answer(self) -> compare.Answer:
        return compare.Answer(status=self.status, headers=self.headers, body=self.body)


def http_roundtrip(host: str, port: int, method: str, path: str,
                   headers=(), body: bytes | None = None,
                   timeout: float = 60.0, api_key: str | None = None,
                   chunked: bool = False, cut_after: int | None = None) -> Response:
    """One request to a loopback port, the answer read to completion. Bodies are
    never printed. A transport failure answers status 0 with the error (scrubbed
    of the API key).

    The headers go out as given (order and repeats kept, via putheader), plus
    ``Connection: close`` so a streamed answer's read ends when the server ends
    it; the recorded hop-by-hop headers (and ``accept-encoding``) are already
    filtered by :func:`build_request_headers`. A body is sent with its own
    Content-Length. A bad header value (an ``http.client``/``ValueError``) is a
    transport failure like any other, never an exception that could carry the
    key out of the worker.
    """
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        # A synthetic host-refusal request carries its own Host header; let it
        # be the only one (the default Host auto-header is skipped then).
        has_host = any(str(name).lower() == "host" for name, _ in headers)
        conn.putrequest(method, path, skip_host=has_host, skip_accept_encoding=True)
        if chunked:
            conn.putheader("Transfer-Encoding", "chunked")
        elif body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.putheader("Connection", "close")
        for name, value in headers:
            conn.putheader(name, value)
        if chunked:
            conn.endheaders()
            payload = body or b""
            for start in range(0, len(payload), 8192):
                part = payload[start:start + 8192]
                conn.send(("%X\r\n" % len(part)).encode("ascii") + part + b"\r\n")
            conn.send(b"0\r\n\r\n")
        else:
            conn.endheaders(body)
        resp = conn.getresponse()
        if cut_after is None:
            data = resp.read()
        else:
            # A recorded client disconnect: read exactly the recorded number
            # of body bytes and close the socket, so the server sees the
            # client leave mid-stream (tools/recorder/README.md).
            parts = []
            left = max(0, int(cut_after))
            while left > 0:
                chunk = resp.read1(min(65536, left))
                if not chunk:
                    break
                parts.append(chunk)
                left -= len(chunk)
            data = b"".join(parts)
        return Response(status=resp.status,
                        headers=tuple((name, value) for name, value in resp.getheaders()),
                        body=data.decode("utf-8", "surrogateescape"))
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return Response(status=0, error=scrub("%s: %s" % (type(exc).__name__, exc), api_key))
    finally:
        conn.close()


def fetch_snapshot(host: str, port: int, timeout: float = 10.0,
                   api_key: str | None = None) -> dict:
    """The four snapshot routes of one router: route -> ``{"status", "body",
    "error"}``. The status and the transport error are kept (not collapsed to a
    body) so the comparison can report a route that did not answer, answered
    non-200, answered without a body, or answered with a body that is not JSON -
    instead of silently skipping it."""
    out = {}
    auth = [("Authorization", "Bearer " + api_key)] if api_key else []
    for route in SNAPSHOT_ROUTES:
        resp = http_roundtrip(host, port, "GET", route, headers=auth,
                              timeout=timeout, api_key=api_key)
        out[route] = {"status": resp.status, "body": resp.body, "error": resp.error}
    return out


def _route_snapshot_issue(route_answer) -> str | None:
    """The problem with one side's snapshot route answer, or None when it is a
    clean HTTP 200 with a JSON body. ``route_answer`` is a
    :func:`fetch_snapshot` entry (or None when the route did not answer)."""
    if route_answer is None:
        return "the route did not answer"
    status = route_answer.get("status")
    if status == 0:
        return "the route did not answer (%s)" % (route_answer.get("error") or "transport failure")
    if status != 200:
        return "the route answered %s" % status
    body = route_answer.get("body")
    if not body:
        return "the route answered 200 with no body"
    try:
        json.loads(body)
    except ValueError:
        return "the route answered 200 with a body that is not valid JSON"
    return None


def _snapshot_value_for_compare(body):
    """A snapshot body as the value :func:`compare.compare_snapshots` sees: the
    parsed JSON, with a **top-level array wrapped as ``{"slots": [...]}```. The
    real ``/slots`` answer is a bare JSON array, and compare.py's container
    discovery only finds containers under dict keys, so unwrapped it would be
    compared as nothing at all and its differences silently missed. compare.py
    is not modified; the wrap happens here, and a body that is not JSON passes
    through so compare.py still reports the parse error."""
    try:
        value = json.loads(body)
    except ValueError:
        return body
    if isinstance(value, list):
        return {"slots": value}
    return value


# --------------------------------------------------------------------------
# A server side: a launched router (or a stub), its state and its wrappers
# --------------------------------------------------------------------------

class Server:
    """One side of the shadow. In a real run it wraps a launched router process
    (under bwrap, over the fake hardware) together with that router's
    fake-hardware state, engine directory and log; the engine wrappers the
    router starts register in the state and expose a control socket and a stream
    file under the engine directory. In a test it can wrap an already-running
    stub (``proc=None``) pointed at the same state and engine directory."""

    def __init__(self, name: str, *, host: str, port: int,
                 hw_state: pathlib.Path, engine_dir: pathlib.Path,
                 proc: subprocess.Popen | None = None,
                 log_path: pathlib.Path | None = None,
                 api_key: str | None = None):
        self.name = name
        self.host = host
        self.port = port
        self.hw_state = pathlib.Path(hw_state)
        self.engine_dir = pathlib.Path(engine_dir)
        self.proc = proc
        self.log_path = log_path
        #: the API key, used only to scrub it out of transport-error strings
        self.api_key = api_key

    # -- engine discovery ---------------------------------------------------
    def engines(self) -> list:
        """Every live engine wrapper registered in this router's state (the
        cleanup path uses it to find leftovers)."""
        return discover_engine(read_state_doc(self.hw_state), self.engine_dir)

    def engines_for_path(self, model_path) -> list:
        """The live engine wrappers whose ``--model`` word is exactly
        `model_path` (canonical realpath or basename, never substring). Empty
        when the engine has not loaded yet; more than one is an ambiguity the
        caller reports, never a silent pick."""
        return discover_engine(read_state_doc(self.hw_state), self.engine_dir, model_path)

    def wait_engine_for_path(self, model_path, timeout: float,
                             done: threading.Event | None = None) -> list:
        """Poll until an engine for `model_path` registers (the router loads it
        on the first request), the request finishes without one (`done` set), the
        router process exits, or the bound passes. Returns the matches (possibly
        empty, possibly more than one - the caller reports ambiguity)."""
        deadline = time.monotonic() + timeout
        while True:
            found = self.engines_for_path(model_path)
            if found:
                return found
            if done is not None and done.is_set():
                return []
            if self.proc is not None and self.proc.poll() is not None:
                return []
            if time.monotonic() >= deadline:
                return []
            time.sleep(POLL)

    # -- the wrapper control socket ----------------------------------------
    def status(self, handle: EngineHandle) -> dict | None:
        try:
            return wrapper_status(handle.control_sock)
        except DriverError:
            return None

    def wait_held(self, handle: EngineHandle, timeout: float,
                  done: threading.Event | None = None) -> bool:
        """Wait until the wrapper holds an answer at its first token. Returns as
        soon as `done` is set (the answer finished without holding - an error or
        a route with no engine), so such a request is not waited out. The quiet
        wait is the caller's (across **both** routers' engines, so the snapshot
        is taken once both have settled)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if is_held(self.status(handle)):
                return True
            if done is not None and done.is_set():
                return False
            time.sleep(POLL)
        return False

    def release(self, handle: EngineHandle):
        """Release every hold this wrapper shows (solo, and each held batch
        slot), so no hold is ever left held. Returns ``(error, replies)``: a
        control-socket failure is reported, not raised, so one stuck release
        never aborts the run before the report is written - the caller turns the
        error into a mismatch and cleanup still runs."""
        replies = []
        try:
            status = self.status(handle)
            if not status:
                return None, replies
            if status.get("solo_held"):
                replies.append(control_call(handle.control_sock, "RELEASE"))
            for slot in held_slots(status):
                replies.append(control_call(handle.control_sock, "RELEASE %d" % slot))
        except DriverError as exc:
            return scrub(str(exc), self.api_key), replies
        return None, replies

    def hold_tokens(self, handle: EngineHandle) -> set:
        """The holds this wrapper currently shows as immutable tokens: the
        solo hold as ``("solo", None)`` and each held batch slot as
        ``("slot", n)``. Used by the concurrent replay to map one request to
        the one hold that appeared for it and release only that hold."""
        try:
            status = self.status(handle)
        except DriverError:
            return set()
        if not status:
            return set()
        tokens = {("solo", None)} if status.get("solo_held") else set()
        tokens.update(("slot", slot) for slot in held_slots(status))
        return tokens

    def wait_new_hold(self, handle: EngineHandle, before: set,
                      timeout: float, done: threading.Event | None = None):
        """Wait for one new hold token on `handle` beyond `before`. Returns
        the token, or None when the request finished without holding (`done`)
        or the bound passed. This is the concurrent replay's hold wait: the
        sequential :meth:`wait_held` only needs to know that some hold exists."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            new = self.hold_tokens(handle) - set(before)
            if new:
                return sorted(new)[0]
            if done is not None and done.is_set():
                return None
            time.sleep(POLL)
        return None

    def release_token(self, handle: EngineHandle, token):
        """Release exactly one hold token (``("solo", None)`` or
        ``("slot", n)``). Returns ``(error, reply)`` like :meth:`release`; an
        already-gone hold or a failed socket is reported, not raised."""
        if token is None or handle is None:
            return None, None
        if token[0] == "solo":
            command = "RELEASE"
        elif token[0] == "slot" and isinstance(token[1], int):
            command = "RELEASE %d" % token[1]
        else:
            return "unknown hold token %r" % (token,), None
        try:
            return None, control_call(handle.control_sock, command)
        except DriverError as exc:
            return scrub(str(exc), self.api_key), None

    # -- the engine-stream record ------------------------------------------
    def stream_window(self, handle: EngineHandle | None, offset: int) -> bytes:
        if handle is None:
            return b""
        return stream_window(handle, offset)

    # -- HTTP ---------------------------------------------------------------
    def request(self, method: str, path: str, headers, body: bytes | None,
                timeout: float, chunked: bool = False,
                cut_after: int | None = None) -> Response:
        return http_roundtrip(self.host, self.port, method, path,
                              headers=headers, body=body, timeout=timeout,
                              api_key=self.api_key, chunked=chunked,
                              cut_after=cut_after)

    def snapshot(self, timeout: float = 10.0) -> dict:
        return fetch_snapshot(self.host, self.port, timeout=timeout,
                              api_key=self.api_key)

    # -- lifecycle ----------------------------------------------------------
    def stop(self) -> None:
        """End the router process tree (TERM, bounded wait, KILL by pid), then
        the engine wrappers still registered in this router's state (TERM,
        bounded wait, KILL). Never by name pattern; only pids this run spawned
        or that registered in this run's state."""
        if self.proc is not None:
            _stop_tree(self.proc)
        for handle in self.engines():
            _terminate_pid(handle.pid)


def _stat_fields(pid: int):
    try:
        raw = pathlib.Path("/proc/%d/stat" % pid).read_text()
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


def _group_pids(pgid: int) -> list:
    found = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return found
    for name in names:
        if not name.isdigit():
            continue
        fields = _stat_fields(int(name))
        if fields is not None and fields[2] == pgid:
            found.append(int(name))
    return found


def _signal_quietly(pid: int, sig) -> None:
    if pid == os.getpid():
        return  # never signal the driver itself (a stub "engine" may be it)
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _stop_tree(proc: subprocess.Popen) -> None:
    """TERM a spawned process group, reap it, wait for the group to empty; past
    the bound, KILL the same group (only pids this run started)."""
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        _signal_quietly(pgid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_WAIT
    while time.monotonic() < deadline:
        proc.poll()
        if not _group_pids(pgid):
            return
        time.sleep(POLL)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        _signal_quietly(pgid, signal.SIGKILL)
    deadline = time.monotonic() + KILL_WAIT
    while time.monotonic() < deadline:
        proc.poll()
        if not _group_pids(pgid):
            return
        time.sleep(POLL)


def _terminate_pid(pid: int) -> None:
    """TERM one pid, bounded wait, KILL it, then bounded wait again: the
    leftover-engine cleanup. The post-KILL wait lets the kernel finish tearing
    the process down (and its PDEATHSIG children with it) before the run moves
    on, so no process is left mid-death."""
    if pid == os.getpid():
        return  # never terminate the driver itself
    _signal_quietly(pid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_WAIT
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(POLL)
    _signal_quietly(pid, signal.SIGKILL)
    deadline = time.monotonic() + KILL_WAIT
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return
        time.sleep(POLL)


# --------------------------------------------------------------------------
# Launching the two routers
# --------------------------------------------------------------------------

def ref_python(ref: pathlib.Path) -> pathlib.Path:
    """The reference tree's own venv python (.venv/bin/python, then python3):
    the tree's packages live in its venv."""
    for name in ("python", "python3"):
        candidate = ref / ".venv" / "bin" / name
        if candidate.exists():
            return candidate
    raise DriverError("--basalt-ref %s has no venv python (.venv/bin/python or "
                      ".venv/bin/python3); build the tree's venv first" % ref)


def wait_health(server: Server, timeout: float, extra: str = "") -> None:
    """Wait until the router's /health answers 200; fail clearly (naming the
    router and the log tail, never a body) when it exits or the bound passes."""
    deadline = time.monotonic() + timeout
    while True:
        if server.proc is not None and server.proc.poll() is not None:
            raise DriverError("the %s router exited with %s before /health "
                              "answered 200%s" % (server.name, server.proc.returncode, extra))
        resp = http_roundtrip(server.host, server.port, "GET", "/health", timeout=2.0)
        if resp.status == 200:
            return
        if time.monotonic() >= deadline:
            raise DriverError("the %s router's /health did not answer 200 within %g s%s"
                              % (server.name, timeout, extra))
        time.sleep(POLL)


def launch_router(*, name: str, argv: list, cwd: pathlib.Path, env: dict,
                  scratch: pathlib.Path, meminfo: pathlib.Path,
                  hw_state: pathlib.Path, engine_dir: pathlib.Path,
                  port: int, host: str = "127.0.0.1",
                  api_key: str | None = None) -> Server:
    """Launch one router under bwrap (the fake /proc/meminfo mounted over the
    real one), in its own session, logging stdout/stderr to a scratch file. The
    command runs through ``runtime.meminfo_bwrap``, which fails clearly when
    bwrap is absent."""
    log_path = scratch / ("%s.log" % name)
    try:
        command = runtime.meminfo_bwrap(argv, meminfo, extra_args=["--die-with-parent"])
    except RuntimeError as exc:
        # bwrap absent (or the mount refused): fail clearly, never a traceback.
        raise DriverError("cannot run the %s router in the fake-meminfo namespace: %s"
                          % (name, exc)) from exc
    try:
        with open(log_path, "ab") as handle:
            proc = subprocess.Popen(command, cwd=str(cwd), env=env,
                                    stdout=handle, stderr=handle,
                                    start_new_session=True)
    except OSError as exc:
        raise DriverError("cannot launch the %s router: %s" % (name, exc)) from exc
    server = Server(name, host=host, port=port, hw_state=hw_state,
                    engine_dir=engine_dir, proc=proc, log_path=log_path,
                    api_key=api_key)
    try:
        wait_health(server, HEALTH_WAIT,
                    extra=" (log: %s)" % log_path if log_path else "")
    except BaseException:
        # Never leave a router that never became ready running: stop its process
        # tree and any engine wrapper it already registered, so no orphan is left.
        server.stop()
        raise
    return server


# --------------------------------------------------------------------------
# The replay session
# --------------------------------------------------------------------------

@dataclasses.dataclass
class RequestResult:
    """One replayed request's outcome: the two answers, the two engine-stream
    windows, the two snapshots and the mismatches found between them."""

    record: Record
    ref_answer: Response
    flow_answer: Response
    ref_stream: bytes
    flow_stream: bytes
    ref_snapshot: dict
    flow_snapshot: dict
    mismatches: list
    held_ref: bool
    held_flow: bool


class ReplaySession:
    """Drives a recorded replay through both routers: concurrent (the default
    slice-2 timeline, overlapping requests held at once) or sequential
    (`overlap=False`, the slice-1 path). Answers, per-event engine-stream
    windows and snapshots are compared and recorded in a :class:`ShadowReport`.

    ``model_map`` resolves a request's ``model`` field (an API alias) to the
    model file path its engine is started with, so an engine is found by its
    exact ``--model`` word and never by a substring. ``api_key`` is used only to
    scrub the key out of transport-error strings.
    """

    def __init__(self, *, reference: Server, flowtilla: Server,
                 normalizer: compare.Normalizer, timeout: float,
                 pace: str = "asap", speed: float = 1.0,
                 report: "ShadowReport", quiet: float = QUIET_WAIT,
                 model_map: ModelMap | None = None, api_key: str | None = None,
                 overlap: bool = False):
        self.reference = reference
        self.flowtilla = flowtilla
        self.normalizer = normalizer
        self.timeout = timeout
        self.pace = pace
        self.speed = speed if speed and speed > 0 else 1.0
        self.report = report
        self.quiet = quiet
        self.model_map = model_map
        self.api_key = api_key
        self.overlap = overlap
        self._t0 = time.monotonic()
        self._lock = threading.Lock()

    # -- pacing -------------------------------------------------------------
    def _wait_pace(self, record: Record) -> None:
        """Hold a request until its recorded offset (compressed by ``speed``)
        has passed. Sequential slice: overlaps are serialized - the request
        still runs to completion before the next begins."""
        if self.pace != "recorded" or record.offset is None:
            return
        target = self._t0 + record.offset / self.speed
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def _record_coverage(self, record: Record, answer, matched: bool,
                         request_id) -> None:
        """Count the request in its coverage cell(s) with the kinds its own
        answer actually exhibited. Recorded errors/security also earn their
        non-per-model cell; the count is only credited when the request matched
        (an unmatched request gets no kinds)."""
        try:
            import g1
        except Exception:
            self.report.add_request(record.report_cell(), kind=record.kind,
                                    synthetic=record.synthetic,
                                    request_id=request_id, matched=matched)
            return
        known = set(self.model_map._by_name) if self.model_map else None
        tags = g1.coverage_tags(record, answer, known_models=known)
        self.report.add_request(tags["cell"], kinds=tags["kinds"],
                                synthetic=record.synthetic,
                                request_id=request_id, matched=matched)
        for cell, kind in tags["extras"]:
            self.report.add_request(cell, kind=kind, synthetic=False,
                                    request_id=request_id, matched=matched)

    # -- one request --------------------------------------------------------
    def replay_one(self, record: Record) -> RequestResult:
        self._wait_pace(record)
        cell = record.report_cell()
        event = "req:%s" % (record.id if record.id is not None else record.lineno)
        mismatches = []

        # Resolve the request's model to the model file path its engine is
        # started with. A generation request whose model the config knows expects
        # an engine; anything else - an admin route, the token-count route, an
        # unknown model - never waits for one and never stalls.
        model_path = self.model_map.path_for(record.model) if self.model_map else None
        expect_engine = (record.api in GENERATION_APIS and model_path is not None
                         and not record.admin)

        # Engines already loaded: their stream windows begin here. More than one
        # engine for a model is an ambiguity, reported - never a silent pick.
        ref_matches = self.reference.engines_for_path(model_path) if expect_engine else []
        flow_matches = self.flowtilla.engines_for_path(model_path) if expect_engine else []
        mismatches.extend(self._ambiguity_mismatches(ref_matches, flow_matches, cell, event))
        ref_engine = ref_matches[0] if ref_matches else None
        flow_engine = flow_matches[0] if flow_matches else None
        ref_offset = stream_offset(ref_engine) if ref_engine else 0
        flow_offset = stream_offset(flow_engine) if flow_engine else 0

        ref_box: dict = {}
        flow_box: dict = {}
        ref_done = threading.Event()
        flow_done = threading.Event()

        def serve(server: Server, box: dict, done: threading.Event):
            try:
                box["answer"] = server.request(
                    record.method, record.path_url, record.headers,
                    record.body, self.timeout, chunked=record.chunked,
                    cut_after=record.cancel_after)
            except Exception as exc:  # a bad header must not leak a key or abort
                box["answer"] = Response(
                    status=0,
                    error=scrub("%s: %s" % (type(exc).__name__, exc), self.api_key))
            finally:
                done.set()

        threads = [
            threading.Thread(target=serve, args=(self.reference, ref_box, ref_done), daemon=True),
            threading.Thread(target=serve, args=(self.flowtilla, flow_box, flow_done), daemon=True),
        ]
        for thread in threads:
            thread.start()

        # Wait for the engines (only when one is expected) and for the holds.
        ref_handle = ref_engine
        flow_handle = flow_engine
        if expect_engine:
            if ref_handle is None:
                found = self.reference.wait_engine_for_path(model_path, self.timeout, ref_done)
                mismatches.extend(self._ambiguity_mismatches(found, [], cell, event))
                ref_handle = found[0] if found else None
            if flow_handle is None:
                found = self.flowtilla.wait_engine_for_path(model_path, self.timeout, flow_done)
                mismatches.extend(self._ambiguity_mismatches([], found, cell, event))
                flow_handle = found[0] if found else None
        held_ref = self.reference.wait_held(ref_handle, self.timeout, ref_done) if ref_handle else False
        held_flow = self.flowtilla.wait_held(flow_handle, self.timeout, flow_done) if flow_handle else False

        # Quiet across BOTH engines, then the arrival snapshot.
        wait_quiet_streams([ref_handle, flow_handle], self.quiet)
        ref_snapshot = self.reference.snapshot()
        flow_snapshot = self.flowtilla.snapshot()

        # Release the holds. A control-socket failure is a mismatch, not an
        # abort: the run must still reach the report and the cleanup.
        for side, server, handle in (("reference", self.reference, ref_handle),
                                     ("flowtilla", self.flowtilla, flow_handle)):
            if handle is None:
                continue
            error, _ = server.release(handle)
            if error:
                mismatches.append(compare.Mismatch(
                    "control", cell, event, side, "release failed: %s" % error))

        # Read both answers to completion.
        for thread in threads:
            thread.join(timeout=self.timeout)
        ref_answer = ref_box.get("answer", Response(status=0, error="no answer"))
        flow_answer = flow_box.get("answer", Response(status=0, error="no answer"))

        # Post-completion: quiet across both engines again, then the second
        # snapshot (the state once the request has ended).
        wait_quiet_streams([ref_handle, flow_handle], self.quiet)
        ref_snapshot_done = self.reference.snapshot()
        flow_snapshot_done = self.flowtilla.snapshot()

        ref_stream = self.reference.stream_window(ref_handle, ref_offset)
        flow_stream = self.flowtilla.stream_window(flow_handle, flow_offset)

        mismatches.extend(self._compare(record, cell, event,
                                        ref_answer, flow_answer,
                                        ref_stream, flow_stream,
                                        ref_snapshot, flow_snapshot,
                                        ref_snapshot_done, flow_snapshot_done))
        with self._lock:
            request_id = (record.id if record.id is not None
                          else "%s:%d" % (record.path, record.lineno))
            self._record_coverage(record, ref_answer, not mismatches, request_id)
            for mismatch in mismatches:
                self.report.add_mismatch(mismatch)
        return RequestResult(record=record, ref_answer=ref_answer,
                             flow_answer=flow_answer, ref_stream=ref_stream,
                             flow_stream=flow_stream, ref_snapshot=ref_snapshot,
                             flow_snapshot=flow_snapshot, mismatches=mismatches,
                             held_ref=held_ref, held_flow=held_flow)

    @staticmethod
    def _ambiguity_mismatches(ref_matches, flow_matches, cell, event) -> list:
        out = []
        if len(ref_matches) > 1:
            out.append(compare.Mismatch(
                "engine-ambiguous", cell, event, "reference",
                "%d engines serve the model on the reference side" % len(ref_matches)))
        if len(flow_matches) > 1:
            out.append(compare.Mismatch(
                "engine-ambiguous", cell, event, "flowtilla",
                "%d engines serve the model on the Flowtilla side" % len(flow_matches)))
        return out

    def _compare(self, record, cell, event, ref_answer, flow_answer,
                 ref_stream, flow_stream,
                 ref_snapshot, flow_snapshot,
                 ref_snapshot_done, flow_snapshot_done) -> list:
        """The comparisons of one request (pass bar §1.1): the answer, the
        engine-stream window and the snapshots (arrival and post-completion).

        A transport failure on either side - status 0, a dead connection, a bad
        header - is a structured ``transport`` mismatch and marks the request
        unmatched; two sides failing at once is never a match. The engine-stream
        pairing is by the request's model (the same engine id keys both sides).
        The snapshots compare with the ``SnapshotSchema`` defaults; each side's
        per-route problems are reported, and a route both sides fail is still a
        mismatch, never a silent skip. The arrival snapshot's mismatches carry
        the event as given; the post-completion pair's carry ``<event>:done``,
        so the two snapshot windows are distinguishable in the report.
        """
        out = []
        ref_bad = ref_answer.status == 0 or ref_answer.error is not None
        flow_bad = flow_answer.status == 0 or flow_answer.error is not None
        if ref_bad:
            out.append(compare.Mismatch(
                "transport", cell, event, "reference",
                scrub(ref_answer.error or "no answer", self.api_key)))
        if flow_bad:
            out.append(compare.Mismatch(
                "transport", cell, event, "flowtilla",
                scrub(flow_answer.error or "no answer", self.api_key)))
        if not ref_bad and not flow_bad:
            out.extend(compare.compare_answers(
                ref_answer.answer(), flow_answer.answer(), self.normalizer,
                request_headers=record.headers, cell=cell, event=event))
        engine = record.model or "-"
        out.extend(compare.compare_engine_streams(
            {engine: [ref_stream]}, {engine: [flow_stream]},
            cell=cell, event=event))
        out.extend(self._compare_snapshots(ref_snapshot, flow_snapshot, cell, event))
        out.extend(self._compare_snapshots(ref_snapshot_done, flow_snapshot_done,
                                           cell, "%s:done" % event))
        return out

    def _compare_snapshots(self, ref_snapshot, flow_snapshot, cell, event) -> list:
        """One snapshot pair: each side's per-route problems (did not answer,
        non-200, no body, bad JSON) become mismatches, and the clean routes
        compare residents and holds through compare.py (a top-level ``/slots``
        array wrapped so its differences are seen)."""
        out = []
        clean_ref = {}
        clean_flow = {}
        for route in SNAPSHOT_ROUTES:
            ref_answer_route = ref_snapshot.get(route)
            flow_answer_route = flow_snapshot.get(route)
            ref_issue = _route_snapshot_issue(ref_answer_route)
            flow_issue = _route_snapshot_issue(flow_answer_route)
            if ref_issue is None and flow_issue is None:
                clean_ref[route] = _snapshot_value_for_compare(ref_answer_route["body"])
                clean_flow[route] = _snapshot_value_for_compare(flow_answer_route["body"])
            else:
                clean_ref[route] = None
                clean_flow[route] = None
                if ref_issue:
                    out.append(compare.Mismatch(
                        "snapshot", cell, event, "%s:reference" % route, ref_issue))
                if flow_issue:
                    out.append(compare.Mismatch(
                        "snapshot", cell, event, "%s:flowtilla" % route, flow_issue))
        out.extend(compare.compare_snapshots(
            clean_ref, clean_flow, self.normalizer, cell=cell, event=event))
        return out

    # -- concurrent replay --------------------------------------------------
    @staticmethod
    def _engine_label(handle) -> str:
        """A privacy-safe, collision-resistant engine label: a digest of the
        canonical model path, never its file name (which can be private) and
        never just a basename that collides across model directories."""
        import hashlib
        model = engine_model_arg(handle.argv)
        if not model:
            return "engine"
        try:
            canonical = os.path.realpath(model)
        except OSError:
            canonical = model
        return "engine-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def _engine_marks(cls, server: "Server") -> dict:
        """The current stream file and byte offset of every live engine of one
        router, grouped by a privacy-safe engine label. The concurrent replay
        takes one mark set before each event and compares the bytes appended
        by each side through the event's quiet wait."""
        marks = {}
        for handle in server.engines():
            label = cls._engine_label(handle)
            marks.setdefault(label, []).append((handle.stream_file, stream_offset(handle)))
        return marks

    @staticmethod
    def _read_stream_bytes(path, offset: int) -> bytes:
        try:
            data = pathlib.Path(path).read_bytes()
        except OSError:
            return b""
        return data[offset:]

    @classmethod
    def _event_streams(cls, before: dict, server: "Server") -> dict:
        """The bytes each engine label appended since `before`: the marked
        files from their offsets, plus every engine file that appeared after
        the marks (a load during the event starts at zero)."""
        after = cls._engine_marks(server)
        out = {}
        for label in set(before) | set(after):
            parts = []
            seen = set()
            for path, offset in before.get(label, []):
                path = pathlib.Path(path)
                parts.append(cls._read_stream_bytes(path, offset))
                seen.add(path)
            for path, _offset in after.get(label, []):
                path = pathlib.Path(path)
                if path not in seen:
                    parts.append(cls._read_stream_bytes(path, 0))
            out[label] = b"".join(parts)
        return out

    def _compare_event_streams(self, ref_before: dict, flow_before: dict,
                               ref_cell: str, event: str) -> list:
        """Compare the engine-stream window of one event across both sides,
        per engine label and without comparing the order across engines."""
        ref_windows = self._event_streams(ref_before, self.reference)
        flow_windows = self._event_streams(flow_before, self.flowtilla)
        out = []
        for label in sorted(set(ref_windows) | set(flow_windows)):
            out.extend(compare.compare_engine_streams(
                {label: [ref_windows.get(label, b"")]},
                {label: [flow_windows.get(label, b"")]},
                cell=ref_cell, event=event))
        return out

    def _event_snapshot(self, cell: str, event: str) -> list:
        """Take and compare the four snapshot routes for one event; returns the
        structured mismatches."""
        ref_snapshot = self.reference.snapshot()
        flow_snapshot = self.flowtilla.snapshot()
        return self._compare_snapshots(ref_snapshot, flow_snapshot, cell, event)

    def _stream_handles(self, extra=()) -> list:
        """Every live engine wrapper of both sides (plus any explicit handles),
        for the quiet wait across all engine streams."""
        handles = list(self.reference.engines()) + list(self.flowtilla.engines())
        for handle in extra:
            if handle is not None and handle not in handles:
                handles.append(handle)
        return handles

    @staticmethod
    def _event_name(record: Record) -> str:
        return "req:%s" % (record.id if record.id is not None else record.lineno)

    @staticmethod
    def _engine_capacity(handle) -> int | None:
        """The fake engine's concurrent batch slot count from its serve argv.
        A solo engine (or one with no --max-running/--fit >= 2) exposes one
        token, so a second overlapping request must wait for it to be freed."""
        argv = list(getattr(handle, "argv", None) or ())
        for flag in ("--max-running", "--fit"):
            if flag in argv:
                index = argv.index(flag)
                if index + 1 < len(argv):
                    try:
                        value = int(argv[index + 1])
                    except (TypeError, ValueError):
                        continue
                    if value >= 2:
                        return value
        return None

    def _can_wait_for_hold(self, server, handle, tokens_before) -> bool:
        """Whether a new arrival can expect a free hold now. A solo engine
        already holding its one token, or a batch engine whose slots are all
        occupied, must not block the event loop waiting for a release that only
        a later event can send."""
        status = server.status(handle)
        mode = (status or {}).get("mode", "batch")
        if mode == "solo":
            return not (status or {}).get("solo_held") and not tokens_before
        capacity = self._engine_capacity(handle)
        if capacity is not None and len(tokens_before) >= capacity:
            return False
        return True

    def _launch_concurrent(self, record: Record, allow_block: bool = True) -> dict:
        """Start one recorded request on both sides without waiting for its
        body to end. When `allow_block` is False (another request is already in
        flight) an unavailable engine slot is left unclaimed: `_reconcile_holds`
        assigns its token when a release event frees one. The request threads
        block on the held first token; this returns the per-request state."""
        cell = record.report_cell()
        event = self._event_name(record)
        mismatches = []
        model_path = self.model_map.path_for(record.model) if self.model_map else None
        expect_engine = (record.api in GENERATION_APIS and model_path is not None
                         and not record.admin)
        ref_matches = self.reference.engines_for_path(model_path) if expect_engine else []
        flow_matches = self.flowtilla.engines_for_path(model_path) if expect_engine else []
        mismatches.extend(self._ambiguity_mismatches(ref_matches, flow_matches, cell, event))
        handles = {
            "reference": ref_matches[0] if ref_matches else None,
            "flowtilla": flow_matches[0] if flow_matches else None,
        }
        hold_before = {
            "reference": self.reference.hold_tokens(handles["reference"]) if handles["reference"] else set(),
            "flowtilla": self.flowtilla.hold_tokens(handles["flowtilla"]) if handles["flowtilla"] else set(),
        }

        ref_box: dict = {}
        flow_box: dict = {}
        ref_done = threading.Event()
        flow_done = threading.Event()

        def serve(server: Server, box: dict, done: threading.Event):
            try:
                box["answer"] = server.request(
                    record.method, record.path_url, record.headers,
                    record.body, self.timeout, chunked=record.chunked,
                    cut_after=record.cancel_after)
            except Exception as exc:  # a bad header must not leak a key or abort
                box["answer"] = Response(
                    status=0,
                    error=scrub("%s: %s" % (type(exc).__name__, exc), self.api_key))
            finally:
                done.set()

        threads = [
            threading.Thread(target=serve, args=(self.reference, ref_box, ref_done), daemon=True),
            threading.Thread(target=serve, args=(self.flowtilla, flow_box, flow_done), daemon=True),
        ]
        for thread in threads:
            thread.start()

        if expect_engine and allow_block:
            for side, server, done in (
                    ("reference", self.reference, ref_done),
                    ("flowtilla", self.flowtilla, flow_done)):
                if handles[side] is None:
                    found = server.wait_engine_for_path(model_path, self.timeout, done)
                    mismatches.extend(self._ambiguity_mismatches(
                        found if side == "reference" else [],
                        found if side == "flowtilla" else [], cell, event))
                    handles[side] = found[0] if found else None

        holds = {"reference": None, "flowtilla": None}
        held_flags = {"reference": False, "flowtilla": False}
        if expect_engine:
            for side, server, done in (
                    ("reference", self.reference, ref_done),
                    ("flowtilla", self.flowtilla, flow_done)):
                handle = handles[side]
                if handle is None:
                    continue
                if not allow_block and not self._can_wait_for_hold(
                        server, handle, hold_before[side]):
                    continue
                token = server.wait_new_hold(handle, hold_before[side], self.timeout, done)
                holds[side] = token
                held_flags[side] = token is not None

        return {
            "record": record, "cell": cell, "event": event,
            "threads": threads, "boxes": {"reference": ref_box, "flowtilla": flow_box},
            "dones": {"reference": ref_done, "flowtilla": flow_done},
            "handles": handles, "holds": holds, "held": held_flags,
            "mismatches": mismatches, "model_path": model_path,
            "expect_engine": expect_engine, "order": 0,
        }

    def _reconcile_holds(self, active_by_index: dict) -> None:
        """Assign newly appeared engine handles and free hold tokens to queued
        active requests, in arrival order. This is what makes solo-token reuse
        and saturating overlap work: no event blocks until a release event has
        freed a token."""
        for side, server in (("reference", self.reference),
                             ("flowtilla", self.flowtilla)):
            groups = {}
            for index in sorted(active_by_index):
                active = active_by_index[index]
                if not active.get("expect_engine"):
                    continue
                handle = active["handles"][side]
                if handle is None and active.get("model_path") is not None:
                    found = server.engines_for_path(active["model_path"])
                    if found:
                        handle = found[0]
                        active["handles"][side] = handle
                        if len(found) > 1:
                            active["mismatches"].extend(
                                self._ambiguity_mismatches(
                                    found if side == "reference" else [],
                                    found if side == "flowtilla" else [],
                                    active["cell"], active["event"]))
                if handle is None:
                    continue
                groups.setdefault(str(handle.control_sock), []).append(
                    (index, active, handle))
            for items in groups.values():
                handle = items[0][2]
                tokens = server.hold_tokens(handle)
                assigned = set()
                for _index, active, _handle in items:
                    token = active["holds"][side]
                    if token is not None and token in tokens:
                        assigned.add(token)
                free = set(tokens) - assigned
                for index, active, _handle in items:
                    if active["holds"][side] is not None:
                        continue
                    if active["dones"][side].is_set() or not free:
                        continue
                    token = sorted(free)[0]
                    active["holds"][side] = token
                    active["held"][side] = True
                    free.remove(token)

    def _answer_only(self, active: dict, ref_answer, flow_answer) -> list:
        """The pass-bar answer comparison (status, tracked/CORS headers, body)
        without the snapshots or engine-stream windows, which the event loop
        accounts per event."""
        out = []
        cell = active["cell"]
        event = active["event"]
        record = active["record"]
        ref_bad = ref_answer.status == 0 or ref_answer.error is not None
        flow_bad = flow_answer.status == 0 or flow_answer.error is not None
        if ref_bad:
            out.append(compare.Mismatch(
                "transport", cell, event, "reference",
                scrub(ref_answer.error or "no answer", self.api_key)))
        if flow_bad:
            out.append(compare.Mismatch(
                "transport", cell, event, "flowtilla",
                scrub(flow_answer.error or "no answer", self.api_key)))
        if not ref_bad and not flow_bad:
            out.extend(compare.compare_answers(
                ref_answer.answer(), flow_answer.answer(), self.normalizer,
                request_headers=record.headers, cell=cell, event=event))
        return out

    def _finish_concurrent(self, active: dict, ref_before: dict, flow_before: dict) -> RequestResult:
        """Release one request's own hold tokens, wait for its two answers,
        take the post-completion snapshot and compare everything left. The
        release event's engine-stream window is compared against the marks
        taken just before the release; mismatches from the arrival event are
        already in ``active["mismatches"]``."""
        record = active["record"]
        cell = active["cell"]
        event = active["event"]
        mismatches = active["mismatches"]

        # Release only the holds that appeared for this request (a batch slot
        # number or the solo hold), never another in-flight request's slot.
        for side, server in (("reference", self.reference), ("flowtilla", self.flowtilla)):
            handle = active["handles"][side]
            token = active["holds"][side]
            if handle is None or token is None:
                continue
            error, _reply = server.release_token(handle, token)
            active["holds"][side] = None
            if error:
                mismatches.append(compare.Mismatch(
                    "control", cell, event, side, "release failed: %s" % error))

        for thread in active["threads"]:
            thread.join(timeout=self.timeout)
        ref_answer = active["boxes"]["reference"].get("answer", Response(status=0, error="no answer"))
        flow_answer = active["boxes"]["flowtilla"].get("answer", Response(status=0, error="no answer"))

        wait_quiet_streams(self._stream_handles(active["handles"].values()), self.quiet)
        mismatches.extend(self._event_snapshot(cell, "%s:done" % event))
        mismatches.extend(self._answer_only(active, ref_answer, flow_answer))
        mismatches.extend(self._compare_event_streams(
            ref_before, flow_before, cell, "%s:done" % event))

        with self._lock:
            request_id = (record.id if record.id is not None
                          else "%s:%d" % (record.path, record.lineno))
            self._record_coverage(record, ref_answer, not mismatches, request_id)
            for mismatch in mismatches:
                self.report.add_mismatch(mismatch)
        ref_snap = active.get("ref_snapshot") or {}
        flow_snap = active.get("flow_snapshot") or {}
        return RequestResult(record=record, ref_answer=ref_answer,
                             flow_answer=flow_answer, ref_stream=b"",
                             flow_stream=b"", ref_snapshot=ref_snap,
                             flow_snapshot=flow_snap, mismatches=mismatches,
                             held_ref=active["held"]["reference"],
                             held_flow=active["held"]["flowtilla"])

    def run_concurrent(self, records: list) -> list:
        """Replay recorded requests on their recorded timeline: overlapping
        requests are in flight together, each held at its first token until its
        own release event; snapshots are taken after every arrival and release
        event and engine-stream windows are compared per event."""
        events = []
        results_by_index = {}
        vision = []
        for index, record in enumerate(records):
            if record.is_vision:
                vision.append((index, record))
                self.report.vision_skipped += 1
                self.report.add_request(
                    (record.api, record.model or "-"), kind="vision-skipped",
                    request_id=record.id if record.id is not None
                    else "%s:%d" % (record.path, record.lineno),
                    matched=False)
                continue
            start = record.offset if record.offset is not None else 0.0
            end_ms = record.rec.get("end_ms")
            if not isinstance(end_ms, (int, float)) or isinstance(end_ms, bool) or end_ms < 0:
                duration = 0.0
            else:
                duration = end_ms / 1000.0
            events.append((start, 0, index, "arrive", record))
            events.append((start + duration, 1, index, "release", record))
        events.sort(key=lambda item: (item[0], item[1], item[2]))
        active_by_index = {}
        for when, _order, index, kind, record in events:
            if self.pace == "recorded":
                target = self._t0 + when / self.speed
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            if kind == "arrive":
                event = self._event_name(record)
                cell = record.report_cell()
                log("replaying %s %s" % (record.method, record.path_url.split("?", 1)[0]))
                ref_before = self._engine_marks(self.reference)
                flow_before = self._engine_marks(self.flowtilla)
                active = self._launch_concurrent(
                    record, allow_block=not active_by_index)
                active["order"] = index
                active_by_index[index] = active
                self._reconcile_holds(active_by_index)
                wait_quiet_streams(self._stream_handles(active["handles"].values()), self.quiet)
                active["mismatches"].extend(self._event_snapshot(cell, event))
                active["mismatches"].extend(
                    self._compare_event_streams(ref_before, flow_before, cell, event))
                # A previously queued request may have acquired a handle/token
                # while this arrival settled; record it for its own release.
                self._reconcile_holds(active_by_index)
            else:
                self._reconcile_holds(active_by_index)
                active = active_by_index.pop(index, None)
                if active is None:
                    continue
                event = active["event"]
                cell = active["cell"]
                ref_before = self._engine_marks(self.reference)
                flow_before = self._engine_marks(self.flowtilla)
                # The release itself writes the answer's tail; take the marks
                # before releasing so the whole release window is compared once,
                # before the request's matched count and mismatches are reported.
                result = self._finish_concurrent(active, ref_before, flow_before)
                results_by_index[index] = result
        results = []
        for index in sorted(results_by_index):
            results.append(results_by_index[index])
        # Vision indices have no result (as in the sequential slice); results
        # stay in record order for the non-vision records.
        _ = vision
        return results

    # -- the run ------------------------------------------------------------
    def run(self, records: list) -> list:
        """Replay `records`; vision requests are counted and skipped. Returns
        the per-request results in record order."""
        if self.overlap:
            return self.run_concurrent(records)
        results = []
        for record in records:
            if record.is_vision:
                self.report.vision_skipped += 1
                self.report.add_request(
                    (record.api, record.model or "-"), kind="vision-skipped",
                    request_id=record.id if record.id is not None
                    else "%s:%d" % (record.path, record.lineno),
                    matched=False)
                log("skipped a vision request (%s)" % record.api)
                continue
            log("replaying %s %s" % (record.method, record.path_url.split("?", 1)[0]))
            results.append(self.replay_one(record))
        return results


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

SLICE_LIMITATIONS = [
    "no two-snapshots-a-timer-period-apart equality check and no full decision-timer "
    "margins (shadow.md §2's quiet rule is approximated by a short stream "
    "quiet-wait, not the full timer-aware settle)",
    "client-cancel streams are cut at the recorded byte count by closing the "
    "client socket; the router's own disconnect handling is compared through "
    "answers/snapshots/engine streams, but the cancel record has no separate "
    "timing trace",
    "vision requests are counted and skipped, not compared (G2 window)",
    "the fake hardware scripts no --gpu-plan rules by default: a real Basalt "
    "run must supply them through --hw-state or the run stops at the first "
    "plan probe",
    "engine streams are paired by the request's model (one engine per model per "
    "router); a model served by several engines at once is reported as an "
    "ambiguity, not compared",
    "the unit clean/planted tests drive stub routers: they prove the driver's "
    "replay and comparison logic, not the real wrapper / fake-hardware "
    "integration, which the env-gated real smoke covers",
    "scripted rows and synthetic coverage requests run after the recorded "
    "replay, not interleaved into its event timeline; a scripted row whose "
    "config lacks the models/cards it needs is reported unmatched",
]


class ShadowReport:
    """A thin, privacy-safe wrapper around :class:`compare.Report`.

    It keeps the comparison report's counts, kinds, mismatch paths, register
    rows and commits, and adds what this slice states but ``Report`` does not
    carry: the config-override header, the recording file names and count, the
    vision-skipped count, the limitations, and ``complete_g1`` (true only when
    the coverage/scripted verdict passes in full-G1 mode off the slice-1
    sequential path). It never renders a body, prompt or answer.
    """

    def __init__(self, *, reference_commit=None, flowtilla_commit=None,
                 recording=None, config_overrides=None, limitations=None,
                 coverage=None, required_scripted=None, scripted_min=5, g1=False):
        self.report = compare.Report(reference_commit=reference_commit,
                                     flowtilla_commit=flowtilla_commit,
                                     recording=recording or {},
                                     coverage=coverage,
                                     scripted_min=scripted_min,
                                     required_scripted=required_scripted)
        self.config_overrides = config_overrides or {}
        self.limitations = list(limitations if limitations is not None else SLICE_LIMITATIONS)
        self.vision_skipped = 0
        self.g1_enabled = bool(g1)
        self.complete_g1 = False

    def add_request(self, cell, **kwargs):
        self.report.add_request(cell, **kwargs)

    def add_kind(self, cell, kind):
        self.report.add_kind(cell, kind)

    def refresh_g1(self):
        """Set complete_g1 from the configured verdict; a verdict without a
        coverage table (the slice-1 sequential mode) can never be complete."""
        self.complete_g1 = bool(self.g1_enabled and self.report.verdict()["pass"])

    def add_scripted_row(self, row, *, matched=0, runs=0):
        self.report.add_scripted_row(row, matched=matched, runs=runs)

    def add_mismatch(self, mismatch, register_row=None, scripted_row=None):
        self.report.add_mismatch(mismatch, register_row=register_row,
                                 scripted_row=scripted_row)

    def to_dict(self) -> dict:
        data = self.report.to_dict()
        data["complete_g1"] = self.complete_g1
        data["driver"] = DRIVER_VERSION
        data["config_overrides"] = self.config_overrides
        data["vision_skipped"] = self.vision_skipped
        data["limitations"] = self.limitations
        return data

    def render_markdown(self) -> str:
        lines = [self.report.render_markdown()]
        lines.append("## Shadow driver slice")
        lines.append("")
        lines.append("- Driver: `%s`" % DRIVER_VERSION)
        lines.append("- G1 complete: **%s**" % ("yes" if self.complete_g1 else "no"))
        lines.append("- Vision requests skipped: %d" % self.vision_skipped)
        lines.append("")
        lines.append("### Config overrides")
        lines.append("")
        if self.config_overrides:
            lines.append("```json")
            lines.append(json.dumps(self.config_overrides, indent=1, sort_keys=True))
            lines.append("```")
        else:
            lines.append("none")
        lines.append("")
        lines.append("### Remaining for later slices")
        lines.append("")
        for item in self.limitations:
            lines.append("- %s" % item)
        lines.append("")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------

def recording_meta(records: list, paths: list) -> dict:
    """The report's recording header: the file names, the record count, the
    start and end stamps, and the vision-skipped count. The end is the latest
    answer's end - a record's start plus its ``end_ms`` - not the latest start:
    a recording's window closes when its last answer ended, not when its last
    request began."""
    starts = [r.start for r in records if r.start is not None]
    ends = []
    for r in records:
        if r.start is None:
            continue
        end_ms = r.rec.get("end_ms")
        if isinstance(end_ms, (int, float)) and not isinstance(end_ms, bool) and end_ms >= 0:
            ends.append(r.start + end_ms / 1000.0)
        else:
            ends.append(r.start)
    return {
        "files": [str(pathlib.Path(p).name) for p in paths],
        "count": len(records),
        "start": iso_utc(min(starts)) if starts else None,
        "end": iso_utc(max(ends)) if ends else None,
    }


def _resolve_real_engine(real_engine) -> pathlib.Path:
    """The real engine binary the wrapper relays ``--list-flags`` from: it must
    be given, exist and be executable. Returns its resolved absolute path (the
    launcher embeds that, since the router runs the launcher from its own cwd).
    """
    if not real_engine:
        raise DriverError("--real-engine is required: the wrapper relays "
                          "--list-flags from the real engine binary")
    path = pathlib.Path(real_engine)
    if not path.exists():
        raise DriverError("--real-engine %s does not exist" % real_engine)
    if not os.access(path, os.X_OK):
        raise DriverError("--real-engine %s is not executable" % real_engine)
    return path.resolve()


def run_shadow(args) -> int:
    """The whole run: setup, replay, report, cleanup. Returns the process exit
    code - **0** when the replay completed with no mismatches, **1** when it
    completed with mismatches (the report carries them), **2** on a refusal
    (DriverError). Every exit path stops the routers and the leftover engines
    and removes the scratch's API key file."""
    config_path = pathlib.Path(args.config)
    if not config_path.exists():
        raise DriverError("--config %s does not exist" % config_path)
    recording_paths = list(args.recording)
    for store, date in zip(args.store, args.date):
        recording_paths.append(os.path.join(store, date + ".jsonl"))
    if not recording_paths:
        raise DriverError("no recording: give --recording FILE or --store/--date")
    for path in recording_paths:
        if not pathlib.Path(path).exists():
            raise DriverError("recording %s does not exist" % path)

    real_engine = _resolve_real_engine(args.real_engine)

    scratch = ensure_scratch_safe(pathlib.Path(args.scratch),
                                  blocked=[str(pathlib.Path(p).parent) for p in recording_paths])
    scratch.mkdir(parents=True, exist_ok=True)
    # The wrapper's control sockets bind AF_UNIX paths, capped at 107 chars:
    # refuse a scratch deep enough that they could not bind.
    check_sock_path(scratch / "python" / "engines")
    check_sock_path(scratch / "flowtilla" / "engines")

    api_key = clean_api_key(os.environ.get(API_KEY_ENV))
    records = load_records(recording_paths, api_key)
    if not records:
        raise DriverError("the recording set is empty")

    reference_commit = git_commit(pathlib.Path(args.basalt_ref))
    flowtilla_commit = git_commit(REPO_ROOT)

    # Ports: refuse the live router's port and a busy one, else pick a free
    # loopback port per router (free_port never hands back the live port).
    ports = []
    for requested in (args.port, None):
        if requested is not None:
            if requested == LIVE_PORT:
                raise DriverError("port %d is the live router's port; the shadow "
                                  "never binds it" % LIVE_PORT)
            if not port_free(requested):
                raise DriverError("port %d is busy" % requested)
            ports.append(requested)
        else:
            ports.append(free_port())
    py_port, ft_port = ports

    # Fake hardware + per-router state + meminfo.
    try:
        fake = runtime.build_fake_hardware(scratch / "fakehw")
    except RuntimeError as exc:
        # a compiler failure (BuildError) or a missing source: fail clearly.
        raise DriverError("cannot build the fake hardware: %s" % exc) from exc
    state = (load_hw_state_template(pathlib.Path(args.hw_state))
             if args.hw_state else default_hw_state())
    states = write_router_states(scratch, state)
    try:
        meminfo = runtime.write_meminfo(scratch / "meminfo", state.get("ram", {}))
    except ValueError as exc:
        raise DriverError("the fake-hardware state's ram is not usable: %s" % exc) from exc

    # The API key file (mode 0600): both routers refuse any api-key* key in a
    # config file, and the key must never sit in argv, the report or a log, so
    # each router reads it from this file via --api-key-file.
    key_file = write_key_file(scratch, api_key) if api_key else None

    servers = []
    try:
        # Per-router config copies and engine launchers.
        effective_idle_unload = (args.idle_unload if args.idle_unload is not None
                                 else SHADOW_IDLE_UNLOAD_S)
        py_config, py_overrides, py_cfg = prepare_config(
            config_path, "python", scratch,
            idle_unload=effective_idle_unload, idle_sleep=args.idle_sleep)
        ft_config, ft_overrides, _ = prepare_config(
            config_path, "flowtilla", scratch,
            idle_unload=effective_idle_unload, idle_sleep=args.idle_sleep)
        if key_file is not None:
            note = ("the key file %s (mode 0600), handed to the router as "
                    "--api-key-file; the key itself never sits in a config, in "
                    "argv, in the report or in a log" % key_file)
            py_overrides["api_key"] = note
            ft_overrides["api_key"] = note
        model_map = ModelMap.from_config(py_cfg)
        py_launcher = write_launcher(
            scratch / "python" / "engine-bin", router="python",
            hw_state=states["python"], engine_dir=scratch / "python" / "engines",
            fake_engine=FAKE_ENGINE, real_engine=real_engine, python=sys.executable)
        ft_launcher = write_launcher(
            scratch / "flowtilla" / "engine-bin", router="flowtilla",
            hw_state=states["flowtilla"], engine_dir=scratch / "flowtilla" / "engines",
            fake_engine=FAKE_ENGINE, real_engine=real_engine, python=sys.executable)

        py_env = runtime.router_env(fake, states["python"])
        py_server = launch_router(
            name="python",
            argv=router_argv(
                [str(ref_python(pathlib.Path(args.basalt_ref))), "-m", "serve.server",
                 "--config", str(py_config), "--engine-bin", str(py_launcher),
                 "--port", str(py_port), "--host", "127.0.0.1"], key_file),
            cwd=pathlib.Path(args.basalt_ref), env=py_env, scratch=scratch,
            meminfo=meminfo, hw_state=states["python"],
            engine_dir=scratch / "python" / "engines", port=py_port, api_key=api_key)
        servers.append(py_server)

        ft_env = runtime.router_env(fake, states["flowtilla"])
        ft_server = launch_router(
            name="flowtilla",
            argv=router_argv(
                [str(pathlib.Path(args.flowtilla)), "--config", str(ft_config),
                 "--engine-bin", str(ft_launcher), "--port", str(ft_port),
                 "--host", "127.0.0.1"], key_file),
            cwd=scratch, env=ft_env, scratch=scratch, meminfo=meminfo,
            hw_state=states["flowtilla"],
            engine_dir=scratch / "flowtilla" / "engines", port=ft_port, api_key=api_key)
        servers.append(ft_server)

        normalizer = compare.Normalizer.load_rules()
        full_g1 = not getattr(args, "sequential", False)
        import g1
        model_info = g1.config_models(py_cfg)
        coverage = g1.coverage_spec(model_info) if full_g1 else None
        report = ShadowReport(
            reference_commit=reference_commit, flowtilla_commit=flowtilla_commit,
            recording=recording_meta(records, recording_paths),
            config_overrides={"python": py_overrides, "flowtilla": ft_overrides},
            coverage=coverage,
            required_scripted=g1.SCRIPTED_ROWS if full_g1 else None,
            g1=full_g1)
        session = ReplaySession(
            reference=py_server, flowtilla=ft_server, normalizer=normalizer,
            timeout=args.timeout, pace=args.pace, speed=args.speed, report=report,
            model_map=model_map, api_key=api_key, overlap=full_g1)
        results = session.run(records)

        if full_g1:
            # Synthetic coverage fills each cell's shortfall (never more than
            # half a cell, except the error cells), then the scripted rows run
            # against the same running routers and fake hardware.
            context = g1.server_context(py_cfg)
            context["cards"] = state.get("cards") or []
            # Under an API key the Host check is moot in both routers
            # (Python handler.py 205; Flowtilla gates.rs): fill every kind the
            # keyed profile can observe and leave Host-not-allowed (kind_min=5)
            # to the keyless profile below, reserving synthetic allowance for
            # it so profile A cannot consume the cumulative half.
            if api_key is not None:
                host_min = (coverage.get(("security", "-"), {}) or {}).get("kind_min", 5)
                context["skip_kinds"] = {"host-not-allowed"}
                context["reserve_synthetic"] = {"security": host_min}
            else:
                # A keyless live config can observe Host refusal but not API
                # key refusal; keep Host in this profile and skip auth kinds.
                context["skip_kinds"] = set(g1.SECURITY_KINDS) - {"host-not-allowed"}
            g1.fill_coverage(session, coverage, report, model_info,
                             context=context)
            scripted = g1.ScriptedRunner(
                session, models=model_info, hw_states=states, meminfo=meminfo,
                base_state=state, idle_unload=effective_idle_unload,
                runs=getattr(args, "scripted_runs", 5))
            scripted.run()
            if api_key is not None:
                # The pass bar's security cell has one pair of kinds that
                # cannot coexist in one server config: auth refusals need a
                # key, Host-not-allowed needs no key. Run the same two routers
                # in a declared second keyless profile for the Host kind; both
                # routers see the same config profile, so parity is unchanged.
                for server in servers:
                    server.stop()
                servers.clear()
                b_scratch = scratch / "security-keyless"
                check_sock_path(b_scratch / "python" / "engines")
                check_sock_path(b_scratch / "flowtilla" / "engines")
                b_scratch.mkdir(parents=True, exist_ok=True)
                b_py_config, b_py_over, b_py_cfg = prepare_config(
                    config_path, "python", b_scratch,
                    idle_unload=effective_idle_unload, idle_sleep=args.idle_sleep)
                b_ft_config, b_ft_over, _ = prepare_config(
                    config_path, "flowtilla", b_scratch,
                    idle_unload=effective_idle_unload, idle_sleep=args.idle_sleep)
                b_states = write_router_states(b_scratch, state)
                b_py_launcher = write_launcher(
                    b_scratch / "python" / "engine-bin", router="python",
                    hw_state=b_states["python"],
                    engine_dir=b_scratch / "python" / "engines",
                    fake_engine=FAKE_ENGINE, real_engine=real_engine,
                    python=sys.executable)
                b_ft_launcher = write_launcher(
                    b_scratch / "flowtilla" / "engine-bin", router="flowtilla",
                    hw_state=b_states["flowtilla"],
                    engine_dir=b_scratch / "flowtilla" / "engines",
                    fake_engine=FAKE_ENGINE, real_engine=real_engine,
                    python=sys.executable)
                b_py_port = free_port()
                b_ft_port = free_port()
                while b_ft_port == b_py_port:
                    b_ft_port = free_port()
                b_py = launch_router(
                    name="python-keyless",
                    argv=router_argv(
                        [str(ref_python(pathlib.Path(args.basalt_ref))), "-m",
                         "serve.server", "--config", str(b_py_config),
                         "--engine-bin", str(b_py_launcher), "--port",
                         str(b_py_port), "--host", "127.0.0.1"]),
                    cwd=pathlib.Path(args.basalt_ref),
                    env=runtime.router_env(fake, b_states["python"]),
                    scratch=b_scratch, meminfo=meminfo,
                    hw_state=b_states["python"],
                    engine_dir=b_scratch / "python" / "engines",
                    port=b_py_port, api_key=None)
                servers.append(b_py)
                b_ft = launch_router(
                    name="flowtilla-keyless",
                    argv=router_argv(
                        [str(pathlib.Path(args.flowtilla)), "--config",
                         str(b_ft_config), "--engine-bin", str(b_ft_launcher),
                         "--port", str(b_ft_port), "--host", "127.0.0.1"]),
                    cwd=scratch, env=runtime.router_env(fake, b_states["flowtilla"]),
                    scratch=b_scratch, meminfo=meminfo,
                    hw_state=b_states["flowtilla"],
                    engine_dir=b_scratch / "flowtilla" / "engines",
                    port=b_ft_port, api_key=None)
                servers.append(b_ft)
                b_session = ReplaySession(
                    reference=b_py, flowtilla=b_ft, normalizer=normalizer,
                    timeout=args.timeout, pace="asap", speed=args.speed,
                    report=report, model_map=model_map, api_key=None,
                    overlap=False)
                context_b = dict(context)
                context_b["skip_kinds"] = set(g1.SECURITY_KINDS) - {"host-not-allowed"}
                context_b["reserve_synthetic"] = {}
                g1.fill_coverage(b_session, coverage, report, model_info,
                                 context=context_b)
                report.config_overrides["security_profile_b"] = {
                    "reason": "Host-not-allowed is active only without an API key; "
                              "the keyed profile covers the auth kinds",
                    "api_key": "none",
                    "server_overrides": b_py_over.get("server_overrides"),
                    "idle_overrides": b_py_over.get("idle_overrides"),
                }
            report.refresh_g1()
        else:
            # The slice-1 report never claims G1 complete without a coverage
            # table or scripted rows; its exit code stays the mismatch count.
            report.complete_g1 = False

        _write_report(report, args,
                      blocked=[str(pathlib.Path(p).parent) for p in recording_paths])
        total = len(report.to_dict()["mismatches"])
        verdict = report.report.verdict()
        log("done: %d requests replayed, %d vision skipped, %d mismatches, G1=%s"
            % (len(results), report.vision_skipped, total,
               "pass" if report.complete_g1 else "incomplete"))
        if full_g1:
            return 0 if verdict["pass"] else 1
        return 0 if total == 0 else 1
    finally:
        for server in servers:
            server.stop()
        remove_key_file(scratch)


def _write_report(report: ShadowReport, args, blocked=()) -> None:
    """Write the Markdown and JSON reports (counts, paths, commits only). The
    output paths are guarded: a symlink is never followed and a path inside a
    recording store is refused. Each file is written through a temp file in its
    own directory and moved into place with ``os.replace`` (atomic, and it
    replaces a symlink node instead of following it), mode 0644 - so a symlink
    swapped in after the check cannot be written through."""
    outputs = []
    if getattr(args, "report", None):
        outputs.append((args.report, report.render_markdown()))
    if getattr(args, "json", None):
        outputs.append((args.json, json.dumps(report.to_dict(), indent=1) + "\n"))
    for out, text in outputs:
        path = pathlib.Path(out)
        if path.is_symlink():
            raise DriverError("refusing to write %s: it is a symlink" % out)
        real = path.resolve()
        for entry in blocked:
            block = pathlib.Path(entry).resolve()
            if _inside(real, block):
                raise DriverError("refusing to write %s: it is inside the "
                                  "recording store %s" % (out, entry))
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".%s." % path.name, dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                fd = -1  # the file object owns the descriptor from here
                handle.write(text)
            os.chmod(tmp, 0o644)
            os.replace(tmp, path)
        except BaseException:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="driver.py",
        description="The SH1 shadow driver: concurrent replay of a recording "
                    "set plus synthetic coverage and scripted rows into the "
                    "reference Python router and Flowtilla over the fake engine "
                    "wrapper and fake hardware.",
        epilog="The API key is taken from the environment variable "
               "FLOWTILLA_REPLAY_KEY (as tools/recorder/replay.py does) and sent "
               "as 'Authorization: Bearer <key>'; it is never logged, never "
               "written to the report, and never a command-line argument. "
               "Recorded auth headers are redacted and not resent.")
    ap.add_argument("--config", required=True, metavar="PATH",
                    help="the version-2 config both routers read (a copy is "
                         "made per router under the scratch)")
    ap.add_argument("--basalt-ref", required=True, metavar="DIR",
                    help="the reference Python router tree (its .venv/bin/python "
                         "runs serve.server)")
    ap.add_argument("--flowtilla", required=True, metavar="BIN",
                    help="the Flowtilla binary under test")
    ap.add_argument("--real-engine", required=True, metavar="BIN",
                    help="the real engine binary the wrapper relays --list-flags "
                         "from; it must exist and be executable (the wrapper's "
                         "--list-flags fails without it)")
    ap.add_argument("--recording", action="append", default=[], metavar="FILE",
                    help="a recorded request set, JSONL v1 (repeatable)")
    ap.add_argument("--store", action="append", default=[], metavar="DIR",
                    help="a record store directory (repeatable, pairs with --date)")
    ap.add_argument("--date", action="append", default=[], metavar="YYYY-MM-DD",
                    help="a record date (repeatable, pairs with --store)")
    ap.add_argument("--report", metavar="FILE", default=None,
                    help="write the Markdown report here")
    ap.add_argument("--json", metavar="FILE", default=None,
                    help="write the JSON report here")
    ap.add_argument("--scratch", metavar="DIR", default=str(DEFAULT_SCRATCH),
                    help="this run's scratch directory (default under the "
                         "repository's ignored logs/tmp/sh1-driver)")
    ap.add_argument("--port", type=int, default=None, metavar="N",
                    help="the Python router's port (a free loopback port is "
                         "chosen when omitted; Flowtilla always gets its own)")
    ap.add_argument("--timeout", type=float, default=120.0, metavar="S",
                    help="the per-request bound (default 120 s)")
    ap.add_argument("--pace", choices=["recorded", "asap"], default="asap",
                    help="replay at the recorded offsets or as fast as possible")
    ap.add_argument("--speed", type=float, default=1.0, metavar="F",
                    help="compress the recorded offsets by a factor (with "
                         "--pace recorded)")
    ap.add_argument("--hw-state", metavar="FILE", default=None,
                    help="a fake-hardware state template (cards, outside "
                         "holders, gpu_plan_rules, ram); documented defaults "
                         "are used when omitted")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="S",
                    help="the shadow-only idle-unload override, both routers")
    ap.add_argument("--idle-sleep", type=float, default=None, metavar="S",
                    help="the shadow-only idle-sleep override, both routers")
    ap.add_argument("--sequential", action="store_true",
                    help="replay one request at a time without coverage or "
                         "scripted rows (the slice-1 mode; never complete G1)")
    ap.add_argument("--scripted-runs", type=int, default=5, metavar="N",
                    help="runs per scripted row (the pass bar needs 5)")
    args = ap.parse_args(argv)
    if len(args.store) != len(args.date):
        ap.error("--store and --date must appear in equal numbers")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        return run_shadow(args)
    except DriverError as exc:
        log("error: %s" % exc)
        return 2
    except KeyboardInterrupt:
        log("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())