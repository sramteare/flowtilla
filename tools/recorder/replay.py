"""Replay recorded requests against a target server and record responses.

A recorded body is sent byte-equal unless an option changes it; when an
option changes the body, it is re-serialized with json.dumps using its
default separators, so byte-equality with the recorded body holds only
when no option modified it.
"""

import argparse
import base64
import http.client
import json
import os
import socket
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import NoReturn
from urllib.parse import urlsplit

SKIP_HEADERS = frozenset([
    "host", "content-length", "connection", "keep-alive",
    "proxy-connection", "te", "trailer", "transfer-encoding", "upgrade",
])
ADMIN_PATHS = frozenset([
    "/v1/load", "/v1/unload", "/load", "/unload",
    "/models/load", "/models/unload", "/sleep", "/wake",
])


def fail(msg) -> NoReturn:
    sys.stderr.write("replay.py: error: %s\n" % scrub(msg))
    sys.exit(2)


_API_KEY = None


def scrub(text):
    if _API_KEY and _API_KEY in text:
        return text.replace(_API_KEY, "<key>")
    return text


def clean_api_key(raw):
    if raw is None:
        return None
    key = raw.strip()
    if not key:
        fail("FLOWTILLA_REPLAY_KEY is empty after stripping")
    if any(ch < " " or ch == "\x7f" for ch in key):
        fail("FLOWTILLA_REPLAY_KEY contains control characters")
    if '"' in key or "\\" in key:
        fail("FLOWTILLA_REPLAY_KEY contains a double quote or backslash")
    if len(key) < 8:
        fail("FLOWTILLA_REPLAY_KEY is shorter than 8 characters")
    return key


def check_out_dir(path):
    candidate = os.path.realpath(path)
    while True:
        if os.path.lexists(os.path.join(candidate, ".git")):
            fail("refusing --out %s: a .git entry exists at %s; "
                 "results must stay outside git checkouts and worktrees"
                 % (path, candidate))
        parent = os.path.dirname(candidate)
        if parent == candidate:
            return
        candidate = parent


def parse_args(argv):
    ap = argparse.ArgumentParser(
        prog="replay.py",
        description="Replay recorded requests against a target server.")
    ap.add_argument("--target", required=True,
                    help="base URL of the target server, e.g. http://HOST:PORT")
    ap.add_argument("--out", required=True, help="results JSONL file")
    ap.add_argument("--file", action="append", default=[],
                    help="record file (repeatable)")
    ap.add_argument("--store", action="append", default=[],
                    help="record store directory (repeatable, pairs with --date)")
    ap.add_argument("--date", action="append", default=[],
                    help="record date YYYY-MM-DD (repeatable, pairs with --store)")
    ap.add_argument("--pace", choices=["recorded", "asap"], default="recorded")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--skip-admin", action="store_true")
    ap.add_argument("--nonce", action="store_true")
    ap.add_argument("--include-usage", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--timeout", type=float, default=600.0)
    return ap.parse_args(argv)


def load_records(paths):
    entries = []
    for path in paths:
        try:
            fh = open(path, "r", encoding="utf-8")
        except OSError as exc:
            fail("cannot open %s: %s" % (path, exc))
        with fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    fail("%s line %d: not valid JSON" % (path, lineno))
                if not isinstance(rec, dict) or rec.get("v") != 1:
                    fail("%s line %d: not a v=1 record" % (path, lineno))
                if rec.get("req_body_b64"):
                    raw = rec.get("req_body")
                    if isinstance(raw, str):
                        try:
                            base64.b64decode(raw, validate=True)
                        except ValueError:
                            fail("%s line %d: req_body is not valid base64"
                                 % (path, lineno))
                entries.append((path, lineno, rec))
    return entries


def parse_start(value):
    if not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def is_admin(method, path):
    base = path.split("?", 1)[0]
    if base in ADMIN_PATHS:
        return True
    if base == "/v1/cards" and method in ("POST", "DELETE"):
        return True
    return False


def build_headers(req_headers, api_key):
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


def body_bytes(rec):
    raw = rec.get("req_body")
    if raw is None:
        raw = ""
    if rec.get("req_body_b64"):
        return base64.b64decode(raw)
    return raw.encode("utf-8")


def apply_nonce(obj, base, run_id):
    prefix = "run " + run_id + "\n"
    if base == "/v1/chat/completions":
        msgs = obj.get("messages")
        if not isinstance(msgs, list):
            return False
        for msg in msgs:
            if isinstance(msg, dict) and msg.get("role") == "system":
                content = msg.get("content")
                if isinstance(content, str):
                    msg["content"] = prefix + content
                    return True
                if isinstance(content, list):
                    for part in content:
                        if (isinstance(part, dict) and part.get("type") == "text"
                                and isinstance(part.get("text"), str)):
                            part["text"] = prefix + part["text"]
                            return True
                return False
        msgs.insert(0, {"role": "system", "content": "run " + run_id})
        return True
    if base in ("/v1/messages", "/v1/messages/count_tokens"):
        system = obj.get("system")
        if isinstance(system, str):
            obj["system"] = prefix + system
            return True
        if isinstance(system, list):
            for block in system:
                if (isinstance(block, dict) and block.get("type") == "text"
                        and isinstance(block.get("text"), str)):
                    block["text"] = prefix + block["text"]
                    return True
            return False
        if "system" not in obj:
            obj["system"] = "run " + run_id
            return True
        return False
    if base == "/v1/responses":
        instructions = obj.get("instructions")
        if isinstance(instructions, str):
            obj["instructions"] = prefix + instructions
            return True
        if "instructions" not in obj:
            obj["instructions"] = "run " + run_id
            return True
        return False
    return False


def cut_limit(rec):
    if rec.get("error") != "client disconnected":
        return None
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
            except ValueError:
                total += len(piece.encode("utf-8"))
        else:
            total += len(piece.encode("utf-8"))
    return total


def transform_body(rec, model, include_usage, run_id):
    data = body_bytes(rec)
    base = rec.get("path", "").split("?", 1)[0]
    obj = None
    if data:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            obj = parsed
    changed = False
    nonce_state = None
    if run_id is not None:
        nonce_state = False
        if obj is not None:
            nonce_state = apply_nonce(obj, base, run_id)
            if nonce_state:
                changed = True
    if obj is not None:
        if model is not None and "model" in obj and obj["model"] != model:
            obj["model"] = model
            changed = True
        if (include_usage and obj.get("stream") is True
                and base == "/v1/chat/completions"):
            stream_options = obj.get("stream_options")
            if not isinstance(stream_options, dict):
                stream_options = {}
                obj["stream_options"] = stream_options
            if stream_options.get("include_usage") is not True:
                stream_options["include_usage"] = True
                changed = True
    if changed:
        return json.dumps(obj).encode("utf-8"), nonce_state
    return data, nonce_state


class Replayer:
    def __init__(self, args, records, run_id, api_key, conn_cls, host, port,
                 out):
        self.args = args
        self.records = records
        self.run_id = run_id
        self.api_key = api_key
        self.conn_cls = conn_cls
        self.host = host
        self.port = port
        self.out = out
        self.lock = threading.Lock()
        self.error_count = 0
        self.t0 = time.monotonic()
        self.base_dt = parse_start(records[0].get("start")) if records else None

    def write_row(self, row):
        line = scrub(json.dumps(row, ensure_ascii=False))
        with self.lock:
            self.out.write(line + "\n")
            self.out.flush()
            if row.get("error") is not None:
                self.error_count += 1

    def base_row(self, rec):
        return {
            "id": rec.get("id"),
            "path": rec.get("path"),
            "status": None,
            "skipped": None,
            "run": self.run_id,
            "t_send_ms": None,
            "t_first_byte_ms": None,
            "t_end_ms": None,
            "bytes": 0,
            "body": None,
            "body_b64": False,
            "error": None,
            "cut": False,
            "nonce": None,
        }

    def wait_for_pace(self, rec):
        if self.args.pace != "recorded":
            return
        dt = parse_start(rec.get("start"))
        if self.base_dt is None or dt is None:
            return
        offset = (dt - self.base_dt).total_seconds()
        if offset <= 0:
            return
        target = self.t0 + offset
        while True:
            remain = target - time.monotonic()
            if remain <= 0:
                return
            time.sleep(min(0.005, remain))

    def process(self, rec):
        row = self.base_row(rec)
        path = rec.get("path", "")
        method = rec.get("method", "GET")
        if self.args.skip_admin and is_admin(method, path):
            row["skipped"] = "admin"
            row["t_send_ms"] = (time.monotonic() - self.t0) * 1000.0
            self.write_row(row)
            return
        headers = build_headers(rec.get("req_headers"), self.api_key)
        recorded_content_length = False
        for item in rec.get("req_headers") or []:
            if (isinstance(item, (list, tuple)) and len(item) >= 2
                    and isinstance(item[0], str)
                    and item[0].lower() == "content-length"):
                recorded_content_length = True
                break
        body, nonce_state = transform_body(rec, self.args.model,
                                           self.args.include_usage,
                                           self.run_id)
        row["nonce"] = nonce_state
        if not body:
            body = None
        self.wait_for_pace(rec)
        t_sent = time.monotonic()
        row["t_send_ms"] = (t_sent - self.t0) * 1000.0
        timeout_at = t_sent + self.args.timeout

        def remaining():
            left = timeout_at - time.monotonic()
            if left <= 0:
                raise TimeoutError("the request deadline passed")
            return left

        try:
            conn = self.conn_cls(self.host, self.port, timeout=remaining())
            timer = None
            try:
                conn.putrequest(method, path, skip_host=True,
                                skip_accept_encoding=True)
                conn.putheader("Host", "%s:%d" % (self.host, self.port))
                for name, value in headers:
                    conn.putheader(name, value)
                if body is not None:
                    conn.putheader("Content-Length", str(len(body)))
                elif recorded_content_length:
                    conn.putheader("Content-Length", "0")
                conn.connect()
                sock = conn.sock

                def kill():
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass

                timer = threading.Timer(
                    max(0.0, timeout_at - time.monotonic()), kill)
                timer.daemon = True
                timer.start()
                sock.settimeout(remaining())
                conn.endheaders(body)
                sock.settimeout(remaining())
                resp = conn.getresponse()
                row["status"] = resp.status
                limit = cut_limit(rec)
                first = None
                times = []
                raws = []
                acc = 0
                try:
                    while limit is None or acc < limit:
                        left = remaining()
                        if sock.fileno() >= 0:
                            sock.settimeout(left)
                        chunk = resp.read1(65536)
                        if not chunk:
                            if time.monotonic() >= timeout_at:
                                raise TimeoutError("the request deadline passed")
                            break
                        now = (time.monotonic() - t_sent) * 1000.0
                        if first is None:
                            first = now
                        if limit is not None and acc + len(chunk) > limit:
                            chunk = chunk[:limit - acc]
                        times.append(now)
                        raws.append(chunk)
                        acc += len(chunk)
                finally:
                    data = b"".join(raws)
                    row["t_first_byte_ms"] = first
                    row["t_end_ms"] = (time.monotonic() - t_sent) * 1000.0
                    row["bytes"] = len(data)
                    all_text = True
                    texts = []
                    for raw in raws:
                        try:
                            texts.append(raw.decode("utf-8"))
                        except UnicodeDecodeError:
                            all_text = False
                            texts.append(None)
                    if all_text:
                        row["chunks"] = [[t, s] for t, s in zip(times, texts)]
                        row["chunks_b64"] = False
                    else:
                        row["chunks"] = [
                            [t, base64.b64encode(raw).decode("ascii")]
                            for t, raw in zip(times, raws)]
                        row["chunks_b64"] = True
                    try:
                        row["body"] = data.decode("utf-8")
                    except UnicodeDecodeError:
                        row["body"] = base64.b64encode(data).decode("ascii")
                        row["body_b64"] = True
                    if limit is not None and acc >= limit:
                        row["cut"] = True
            finally:
                if timer is not None:
                    timer.cancel()
                    timer.join()
                conn.close()
        except (TimeoutError, socket.timeout):
            row["error"] = "timeout"
        except Exception as exc:
            if time.monotonic() >= timeout_at:
                row["error"] = "timeout"
            else:
                row["error"] = str(exc) if str(exc) else exc.__class__.__name__
        if row["error"] == "timeout" and row["t_end_ms"] is None:
            row["t_end_ms"] = (time.monotonic() - t_sent) * 1000.0
        self.write_row(row)

    def safe_process(self, rec):
        try:
            self.process(rec)
        except Exception as exc:
            row = self.base_row(rec)
            row["error"] = str(exc) if str(exc) else exc.__class__.__name__
            row["t_send_ms"] = (time.monotonic() - self.t0) * 1000.0
            self.write_row(row)

    def run(self):
        workers = max(1, self.args.concurrency)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for rec in self.records:
                pool.submit(self.safe_process, rec)
        return 1 if self.error_count else 0


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    check_out_dir(args.out)
    if args.concurrency < 1:
        fail("--concurrency must be >= 1")
    if args.timeout <= 0:
        fail("--timeout must be > 0")
    if len(args.store) != len(args.date):
        fail("--store and --date must appear in equal numbers")
    paths = list(args.file)
    for store, date in zip(args.store, args.date):
        paths.append(os.path.join(store, date + ".jsonl"))
    try:
        parts = urlsplit(args.target)
        scheme = (parts.scheme or "http").lower()
        host = parts.hostname
        port = parts.port
    except ValueError as exc:
        fail("bad --target: %s" % exc)
    if scheme not in ("http", "https"):
        fail("bad --target: unsupported scheme %r" % parts.scheme)
    if not host:
        fail("bad --target: no host")
    if port is None:
        port = 443 if scheme == "https" else 80
    conn_cls = (http.client.HTTPSConnection if scheme == "https"
                else http.client.HTTPConnection)
    global _API_KEY
    _API_KEY = clean_api_key(os.environ.get("FLOWTILLA_REPLAY_KEY"))
    api_key = _API_KEY
    entries = load_records(paths)
    records = [rec for _, _, rec in entries]
    if args.pace == "recorded":
        timed = []
        for path, lineno, rec in entries:
            dt = parse_start(rec.get("start"))
            if dt is None:
                fail("%s line %d: record has no valid start" % (path, lineno))
            timed.append((dt, rec))
        timed.sort(key=lambda item: item[0])
        records = [rec for _, rec in timed]
    run_id = uuid.uuid4().hex if args.nonce else None
    if os.path.islink(args.out):
        fail("refusing --out %s: it is a symlink" % args.out)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(args.out, flags, 0o600)
    except OSError as exc:
        fail("cannot open %s: %s" % (args.out, exc))
    try:
        os.fchmod(fd, 0o600)
        out = os.fdopen(fd, "w", encoding="utf-8")
    except OSError as exc:
        os.close(fd)
        fail("cannot open %s: %s" % (args.out, exc))
    try:
        replayer = Replayer(args, records, run_id, api_key, conn_cls,
                            host, port, out)
        return replayer.run()
    finally:
        out.close()


if __name__ == "__main__":
    sys.exit(main())