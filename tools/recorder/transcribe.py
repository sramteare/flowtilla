#!/usr/bin/env python3
"""Replay recorded requests through the reference's Python service over the conformance
fake engine and write, per record, the engine command stream the router would produce.

Run with the reference's interpreter and the checkout named by BASALT_REF (no default):

    BASALT_REF=<checkout> <checkout>/.venv/bin/python -I transcribe.py \
        --records FILE.jsonl... --out TRANSCRIPTS.jsonl [--slots N]

The service is started in-process the way serve/tests/test_parallel.py does it (ProcessEngine
over the fake engine, ByteTokenizer, ChatTemplate, Service, serve on port 0), with the engine
command steered to engine_tee.py, which records the engine's stdin into a file. Around each
replayed request the file's size is sampled; the bytes it grew by are that request's engine
command stream. Transcripts hold prompts, so --out is refused inside a git checkout.

basalt @ 0db0a4faa
"""
import argparse
import base64
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

USAGE = ("usage: BASALT_REF=<checkout> <checkout>/.venv/bin/python -I transcribe.py "
         "--records FILE.jsonl... --out TRANSCRIPTS.jsonl [--slots N]")

ENGINE_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"})
HERE = Path(__file__).resolve().parent
TEE = HERE / "engine_tee.py"
SETTLE_S = 0.2


def in_git_tree(path_str):
    p = Path(path_str)
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    return any((cand / ".git").exists() for cand in (p, *p.parents))


def is_engine_request(rec):
    path = str(rec.get("path", "")).split("?", 1)[0]
    return str(rec.get("method", "")).upper() == "POST" and path in ENGINE_PATHS


def request_body(rec):
    body = rec.get("req_body", "")
    if rec.get("req_body_b64"):
        return base64.b64decode(body)
    return str(body).encode("utf-8")


def content_type_only(rec):
    headers = {}
    for name, value in rec.get("req_headers", []):
        if str(name).lower() == "content-type":
            headers["Content-Type"] = str(value)
    return headers


def send(rec, host, port, timeout=120):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(str(rec.get("method", "GET")).upper(), rec.get("path", "/"),
                     body=request_body(rec), headers=content_type_only(rec))
        resp = conn.getresponse()
        resp.read()
        return resp.status, None
    except Exception as exc:
        return None, str(exc)
    finally:
        conn.close()


def as_text_or_b64(data):
    try:
        return data.decode("utf-8"), False
    except UnicodeDecodeError:
        return base64.b64encode(data).decode("ascii"), True


def main():
    basalt_ref = os.environ.get("BASALT_REF")
    if not basalt_ref:
        sys.stderr.write(USAGE + "\n")
        return 2

    parser = argparse.ArgumentParser(prog="transcribe.py", add_help=False)
    parser.add_argument("--records", nargs="+", required=True, metavar="FILE.jsonl")
    parser.add_argument("--out", required=True, metavar="TRANSCRIPTS.jsonl")
    parser.add_argument("--slots", type=int, default=1)
    args = parser.parse_args()

    if in_git_tree(args.out):
        sys.stderr.write("transcribe.py: --out must be outside every git checkout and worktree\n")
        return 2
    if os.path.islink(args.out):
        sys.stderr.write("transcribe.py: refusing --out %s: it is a symlink\n" % args.out)
        return 2

    records = []
    for rec_file in args.records:
        with open(rec_file, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
    records.sort(key=lambda r: str(r.get("start", "")))

    work = tempfile.mkdtemp()
    recording = os.path.join(work, "engine_stdin.bin")
    Path(recording).write_bytes(b"")
    os.environ["RC1_TEE_FILE"] = recording

    sys.path.insert(0, str(Path(basalt_ref)))
    from serve.frontend import ChatTemplate
    from serve.engine.process import ProcessEngine
    from serve.handler import serve
    from serve.service import Service
    from serve.util.text import ByteTokenizer

    real_popen = subprocess.Popen

    def patched(cmd, **kw):
        return real_popen([sys.executable, str(TEE), *cmd[1:]], **kw)

    subprocess.Popen = patched
    try:
        engine = ProcessEngine("basalt", ["--max-running", str(args.slots)])
    finally:
        subprocess.Popen = real_popen

    svc = Service(engine, ByteTokenizer(),
                  ChatTemplate.from_file(Path(basalt_ref) / "serve" / "chat_template.jinja"))
    httpd = serve(svc, port=0)
    host, port = "127.0.0.1", httpd.server_address[1]

    rows = []
    failed = False
    try:
        for rec in records:
            if not is_engine_request(rec):
                rows.append({"v": 1, "id": rec.get("id"), "path": rec.get("path"), "status": None,
                             "engine_stdin": "", "error": None, "skipped": "no engine"})
                continue
            before = os.path.getsize(recording)
            status, error = send(rec, host, port)
            time.sleep(SETTLE_S)
            after = os.path.getsize(recording)
            with open(recording, "rb") as fh:
                fh.seek(before)
                data = fh.read(after - before)
            text, b64 = as_text_or_b64(data)
            row = {"v": 1, "id": rec.get("id"), "path": rec.get("path"), "status": status,
                   "engine_stdin": text, "error": error}
            if b64:
                row["engine_stdin_b64"] = True
            if error is not None:
                failed = True
            rows.append(row)
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        except OSError:
            pass
        try:
            engine.unload()
        except OSError:
            pass
        shutil.rmtree(work, ignore_errors=True)

    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(args.out, flags, 0o600)
    except OSError as exc:
        sys.stderr.write("transcribe.py: cannot open %s: %s\n" % (args.out, exc))
        return 2
    try:
        os.fchmod(fd, 0o600)
        out = os.fdopen(fd, "w", encoding="utf-8")
    except OSError as exc:
        os.close(fd)
        sys.stderr.write("transcribe.py: cannot open %s: %s\n" % (args.out, exc))
        return 2
    with out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())