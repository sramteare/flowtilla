"""TM10b-2a fix run S (lane A): the golden for tests/totals_reset_tm10b2a.rs.

Recorded from the REAL reference (basalt @ 0db0a4faa), calling only its public
entry points in the order a real request makes them: a Service over
MockEngine, `serve`d on port 0 (serve/tests/test_concurrency.py 49-58), three
chats, then the golden's sequence - a non-empty directory at the `.prev.json`
name and a POST /api/totals-reset (which the real reference answers with NO
response: its do_POST has no generic except, handler.py 852 is `except
EngineError`, so the rename's OSError escapes; see the golden's `rust_differs`
note), a chat, the directory removed and the reset again (the 200 of
handler.py 744), a chat.

Run it:

    BASALT_REF=/path/to/basalt-live-main python3 -I <this script>

with `--check` to regenerate and compare against the recorded golden.json.
BASALT_REF has no default; the script exits when it is unset.

The totals file lives in a `scratch` directory NEXT TO this script and is
removed at the end. The script changes into this directory first, so every
path the reference records is relative to it: golden.json holds relative
paths only, never a local absolute one.
"""

import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = os.environ.get("BASALT_REF")
if not REF:
    sys.exit("BASALT_REF is not set: point it at the basalt-live-main tree")
os.chdir(HERE)
sys.path.insert(0, REF)

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(REF) / "serve" / "chat_template.jinja"
SCRATCH = Path("scratch")
TOTALS = SCRATCH / "totals.json"
PREV = SCRATCH / "totals.prev.json"
GOLDEN = Path("golden.json")
CHAT = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200}


def post(port, path):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=b"",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def chat(port):
    body = json.dumps(CHAT).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as answer:
        assert answer.status == 200, answer.status
        json.loads(answer.read())


def record():
    tok = ByteTokenizer()
    engine = MockEngine(tok, "t</think>\n\nhello")
    svc = Service(engine, tok, ChatTemplate.from_file(TEMPLATE))
    svc.totals_path = str(TOTALS)
    SCRATCH.mkdir(exist_ok=True)
    httpd = serve(svc, port=0)
    port = httpd.server_address[1]
    out = {}
    try:
        for _ in range(3):
            chat(port)
        snap = json.loads(TOTALS.read_text())
        out["after_three"] = {"requests": snap["requests"], "requests_done": svc.requests_done}

        PREV.mkdir()
        (PREV / "blocker").write_text("a non-empty directory makes the rename raise")
        try:
            status, body = post(port, "/api/totals-reset")
            out["failed_reset"] = {"status": status, "body": body}
        except OSError as error:
            # What the real run gave: do_POST has NO generic except (handler.py
            # 852 is `except EngineError`), so the rename's IsADirectoryError
            # escapes it and the connection closes without a response. Recorded
            # as given; the port answers (500, server_error) from its own
            # `TotalsState::reset` shape (rust_differs, below).
            out["failed_reset"] = {
                "status": None,
                "transport_error": type(error).__name__,
                "rust_differs": (
                    "the reference's do_POST has no generic except (handler.py 852 "
                    "`except EngineError`): the rename's OSError escapes it and the "
                    "connection closes without a response; the Rust port answers "
                    "(500, server_error) from TotalsState::reset's own shape"
                ),
            }
        after_failed = {"requests_done": svc.requests_done}
        chat(port)
        after_failed["next_id"] = svc.history[-1]["id"]
        after_failed["requests"] = json.loads(TOTALS.read_text())["requests"]
        out["after_failed_reset"] = after_failed

        shutil.rmtree(PREV)
        status, body = post(port, "/api/totals-reset")
        out["ok_reset"] = {"status": status, "body_keys": sorted(body)}
        chat(port)
        snap = json.loads(TOTALS.read_text())
        out["after_ok_reset"] = {
            "next_id": svc.history[-1]["id"],
            "requests": snap["requests"],
            "prompt": snap["prompt"],
        }
        return out
    finally:
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(SCRATCH, ignore_errors=True)


def main():
    golden = record()
    text = json.dumps(golden, indent=2) + "\n"
    if "--check" in sys.argv[1:]:
        recorded = GOLDEN.read_text() if GOLDEN.exists() else None
        if recorded != text:
            sys.exit("--check: the recorded golden differs from the real reference:\n" + text)
        print("--check: the golden matches the real reference")
        return
    GOLDEN.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()