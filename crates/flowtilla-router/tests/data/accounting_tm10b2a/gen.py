#!/usr/bin/env python3
"""TM10b-2a goldens: the accounted-request numbers, recorded from the real
Python.

Three things, all from the reference's public entry points:

1. the history row's id string `f"r_{n:04d}"` (`basalt @ 0db0a4faa
   serve/service.py` 2326: `"id": f"r_{account.requests_done:04d}"`) for the
   numbers 1, 7, 10000 and 12345 - Python pads to four digits and never cuts,
   so 10000 and 12345 keep every digit;

2. the restart seed: a totals file written through the real
   `serve.totals.totals_write_file` (`serve/totals.py` 73) carrying
   `requests: 41`, a real `serve.service.Service` built the way the reference's
   own tests build one (`serve/tests/test_billing_stamp.py` 67:
   `Service(MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate.from_file(...))`),
   its `totals_path` set (`serve/tests/test_security.py` 380), the public
   `load_totals(set())` called (`serve/service.py` 295, which sets
   `self.requests_done = merged["requests"]` at 310-311), and the `requests_done`
   it restored together with the next row's id `f"r_{requests_done + 1:04d}"`.

3. the settle order: a real server over `MockEngine` (built the way
   `serve/tests/test_concurrency.py` 49-58 builds one, `serve` from
   `serve.handler`, the POST body of `chat` at 70-72) serving two concurrent
   requests - "alpha" with a 60-word reply, then, once the engine is busy,
   "bravo" with a short one - and the `svc.history` rows read back in history
   order. Python numbers and appends the row in ONE step when the request
   settles (`serve/service.py` 2304 `account.requests_done += 1`, 2325
   `self.history.append(...)`), so the history is in settle order, which is
   number order: the request that settles first is `r_0001`.

The totals file is written next to this script and removed again, so nothing
lands outside the tree. Run it with the reference tree from the environment -
no default, no home:

    BASALT_REF=/path/to/basalt-live-main python3 -I gen.py

`--check` regenerates and compares against the goldens already on disk, exiting
1 on any difference. The goldens land next to this script (`golden.json`).
"""

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

# --- the reference tree: the env var only, no default path -------------------

ref = os.environ.get("BASALT_REF")
if not ref:
    sys.exit("BASALT_REF is not set: point it at the basalt tree (commit 0db0a4faa)")

check = "--check" in sys.argv[1:]

out_dir = Path(__file__).resolve().parent
golden_path = out_dir / "golden.json"

sys.path.insert(0, ref)

from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.totals import totals_write_file  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

CTX = 4096
template_path = Path(ref) / "serve" / "chat_template.jinja"
if not template_path.is_file():
    sys.exit(f"no chat template under the reference tree: {template_path}")

# --- 1. the id strings, as Python prints them --------------------------------

ids = {str(n): f"r_{n:04d}" for n in (1, 7, 10000, 12345)}

# --- 2. the restart seed, through the real totals file and the real Service ---

seed_written = 41
totals_file = out_dir / "seed.totals.json"
totals_write_file(totals_file, {"requests": seed_written})
try:
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate.from_file(template_path))
    svc.totals_path = str(totals_file)
    svc.load_totals(set())
    requests_done = svc.requests_done
finally:
    totals_file.unlink(missing_ok=True)

if requests_done != seed_written:
    sys.exit(f"load_totals restored {requests_done}, the file carried {seed_written}")

seed = {"requests_done": requests_done, "next_id": f"r_{requests_done + 1:04d}"}

# --- 3. the settle order, through a real server and two concurrent requests ---

# The server is built the way the reference's own tests build one
# (`basalt @ 0db0a4faa serve/tests/test_concurrency.py` 49-58): MockEngine
# with batch 2 and delay 0.02, a route that picks the script by the first word
# of the prompt, a real Service over it, and `serve(svc, port=0)`. The POST
# body is the one `chat` sends (70-72), `max_tokens: 200`.
alpha_words = " ".join(f"word{i}" for i in range(1, 61))
scripts = {"alpha": alpha_words, "bravo": "short"}

tok = ByteTokenizer()
words = list(scripts)
engine = MockEngine(
    tok,
    ["t</think>\n\n" + scripts[w] for w in words],
    batch=2,
    delay_s=0.02,
    route=lambda ids: next((i for i, w in enumerate(words) if w.encode() in bytes(x & 255 for x in ids)), 0),
)
svc = Service(engine, tok, ChatTemplate.from_file(template_path))
httpd = serve(svc, port=0)
port = httpd.server_address[1]

errors = {}


def post(word):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(
            {"model": "basalt", "messages": [{"role": "user", "content": word}], "max_tokens": 200}
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            json.loads(r.read())
    except BaseException as exc:  # noqa: BLE001 - reported below, not swallowed
        errors[word] = exc


try:
    first = threading.Thread(target=post, args=("alpha",), daemon=True)
    first.start()
    end = time.time() + 5.0
    while engine.busy < 1:
        if time.time() > end:
            sys.exit("the engine never went busy: alpha's request did not reach it")
        time.sleep(0.01)
    second = threading.Thread(target=post, args=("bravo",), daemon=True)
    second.start()
    first.join(20)
    second.join(20)
    if first.is_alive() or second.is_alive():
        sys.exit("a request worker did not finish within 20 s")
    if errors:
        sys.exit(f"a request failed: {errors}")

    # The history in its own order, each row's word told apart by its
    # output_tokens: bravo's reply is the short one, so its count is the
    # smaller. Recorded exactly as the rows carry it - id and output_tokens
    # are the reference's, the word is the only label added.
    rows = [{"id": row["id"], "output_tokens": row["output_tokens"]} for row in svc.history]
    counts = {row["output_tokens"] for row in rows}
    if len(counts) != len(rows):
        sys.exit(f"the two replies generated the same token count, bravo's must be smaller: {rows}")
    bravo_tokens = min(counts)
    settle_order = [
        {
            "id": row["id"],
            "word": "bravo" if row["output_tokens"] == bravo_tokens else "alpha",
            "output_tokens": row["output_tokens"],
        }
        for row in rows
    ]
finally:
    httpd.shutdown()
    httpd.server_close()

golden = {"ids": ids, "seed": seed, "settle_order": settle_order}

# --- write or check -----------------------------------------------------------

text = json.dumps(golden, indent=2, sort_keys=True) + "\n"
if check:
    if not golden_path.is_file():
        sys.exit(f"the goldens do not exist yet: {golden_path}")
    with open(golden_path, encoding="utf-8") as handle:
        on_disk = json.load(handle)
    if on_disk != golden:
        print("the goldens differ from what the reference produces:")
        print(json.dumps(on_disk, indent=2, sort_keys=True))
        print("against:")
        print(json.dumps(golden, indent=2, sort_keys=True))
        sys.exit(1)
    print("the goldens match the reference")
    sys.exit(0)

with open(golden_path, "w", encoding="utf-8") as handle:
    handle.write(text)
print(f"wrote {golden_path}")