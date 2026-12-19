#!/usr/bin/env python3
"""The paced fake OpenAI engine of the telemetry overhead harness (lane F, TM12).

It answers the two calls the generic adapter makes of a child engine
(`crates/flowtilla-engine/src/openai_child/`): `GET /health` for the readiness
probe and `POST /v1/chat/completions` for the data plane, streamed or not. The
pacing is the point: every content piece arrives `--step-ms` after the one
before it and the first arrives `--first-ms` after the request, so a client-side
measurement of decode tok/s and TTFT reads a known rate and the cost a router
adds shows as a difference against this baseline, never as noise.

The counts in the answer's `usage` are the fake's own: `completion_tokens` is
`--tokens`, `prompt_tokens` the request body's length in bytes over four (at
least one), the way an engine estimates a prompt it did not tokenize. A client
that hangs up mid-stream ends the request quietly - a broken pipe is the
cancellation path, not an error. A daemon watchdog thread polls `os.getppid()`
every half second and shuts the fake down when its parent dies, so an engine
child that Flowtilla spawned in its own process group is never left orphaned.

usage:
    python3 fake_openai_engine.py --port P [--tokens N] [--step-ms S] [--first-ms F]
        [--pid-file PATH]

Defaults: N 64, S 5, F 20. `--port` is required; the harness hands it the
`{port}` placeholder of the profile's argv, so the engine never picks one.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

DEFAULT_TOKENS = 64
DEFAULT_STEP_MS = 5
DEFAULT_FIRST_MS = 20
WATCHDOG_POLL_S = 0.5

HEALTH_PATH = "/health"
COMPLETIONS_PATH = "/v1/chat/completions"
DONE_FRAME = "data: [DONE]\n\n"


def chunk_json(model: str, index: int, piece: str | None, finish: str | None) -> str:
    """One `chat.completion.chunk` line's JSON, in the shape the fake sends."""
    delta: dict[str, object] = {} if piece is None else {"content": piece}
    return json.dumps(
        {
            "id": "fake",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


def usage_json(prompt_tokens: int, completion_tokens: int) -> dict[str, int]:
    """The counts the fake reports: the estimate, the pieces, and their sum."""
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def pieces(tokens: int) -> list[str]:
    """The `tokens` content pieces, numbered from zero, each with its space."""
    return [f"t{i} " for i in range(tokens)]


class FakeServer(ThreadingHTTPServer):
    """The listener carrying the pacing, readable from a handler."""

    daemon_threads = True
    tokens: int = DEFAULT_TOKENS
    step_ms: int = DEFAULT_STEP_MS
    first_ms: int = DEFAULT_FIRST_MS


class FakeHandler(BaseHTTPRequestHandler):
    """The two routes, plus a 404 JSON for anything else."""

    protocol_version = "HTTP/1.1"
    server_version = "fake-openai-engine/1.0"
    sys_version = ""

    def log_message(self, format, *args) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == HEALTH_PATH:
            self._reply_json(200, {"status": "ok"})
            return
        self._reply_json(404, not_found(self.path))

    def do_POST(self) -> None:
        raw = self._read_body()
        if self.path != COMPLETIONS_PATH:
            self._reply_json(404, not_found(self.path))
            return
        request = parse_request(raw)
        prompt_tokens = max(1, len(raw) // 4)
        if request.get("stream") is True:
            self._reply_stream(prompt_tokens)
        else:
            self._reply_completion(prompt_tokens)

    def _read_body(self) -> bytes:
        header = self.headers.get("Content-Length")
        try:
            length = int(header) if header else 0
        except ValueError:
            length = 0
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _reply_json(self, status: int, body: dict[str, object]) -> None:
        text = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(text)))
        self.end_headers()
        try:
            self.wfile.write(text)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _reply_stream(self, prompt_tokens: int) -> None:
        engine = cast(FakeServer, self.server)
        tokens = engine.tokens
        step_s = engine.step_ms / 1000.0
        first_s = engine.first_ms / 1000.0
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.wfile.flush()
        if not self._sleep(first_s):
            return
        for index, piece in enumerate(pieces(tokens)):
            frame = f"data: {chunk_json('m', index, piece, None)}\n\n"
            if not self._write(frame):
                return
            if index + 1 < tokens and not self._sleep(step_s):
                return
        usage = usage_json(prompt_tokens, tokens)
        finish = json.loads(chunk_json("m", tokens, None, "stop"))
        finish["usage"] = usage
        if not self._write(f"data: {json.dumps(finish)}\n\n"):
            return
        self._write(DONE_FRAME)

    def _reply_completion(self, prompt_tokens: int) -> None:
        engine = cast(FakeServer, self.server)
        tokens = engine.tokens
        wait_s = engine.first_ms / 1000.0 + tokens * engine.step_ms / 1000.0
        if not self._sleep(wait_s):
            return
        content = "".join(pieces(tokens))
        body = {
            "id": "fake",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage_json(prompt_tokens, tokens),
        }
        self._reply_json(200, body)

    def _sleep(self, seconds: float) -> bool:
        """Sleep for `seconds`; the return is always True - a client that hangs up is caught at the next write, not here."""
        if seconds > 0:
            time.sleep(seconds)
        return True

    def _write(self, text: str) -> bool:
        """One frame out and flushed; False on a broken pipe, quietly."""
        try:
            self.wfile.write(text.encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            return False
        return True


def parse_request(raw: bytes) -> dict[str, object]:
    """The request body as a dict; an unreadable body reads as an empty one."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def not_found(path: str) -> dict[str, object]:
    """The 404 body of a path the fake does not serve."""
    return {"error": {"message": f"no route for {path}", "type": "invalid_request_error", "code": None}}


def build_server(port: int, tokens: int, step_ms: int, first_ms: int) -> FakeServer:
    """The listening server, paced by the three figures."""
    server = FakeServer(("127.0.0.1", port), FakeHandler)
    server.tokens = tokens
    server.step_ms = step_ms
    server.first_ms = first_ms
    return server


def parent_watchdog(parent_pid: int, server: FakeServer) -> None:
    """Shut the fake down when its parent dies, so it is never orphaned.

    A parent that is gone shows as a different `os.getppid()`; the watchdog
    polls it every `WATCHDOG_POLL_S` and, once it differs, asks the server to
    stop. Flowtilla spawns its engine child in its own process group, so a
    kill of the server's group never reaches this process - the watchdog is
    what ends it.
    """
    while os.getppid() == parent_pid:
        time.sleep(WATCHDOG_POLL_S)
    server.shutdown()


def main(argv: list[str] | None = None) -> int:
    parent_pid = os.getppid()
    parser = argparse.ArgumentParser(description="the paced fake OpenAI engine")
    parser.add_argument("--port", type=int, required=True, help="the loopback port to listen on")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="content pieces per answer")
    parser.add_argument("--step-ms", type=int, default=DEFAULT_STEP_MS, help="ms between two pieces")
    parser.add_argument("--first-ms", type=int, default=DEFAULT_FIRST_MS, help="ms before the first piece")
    parser.add_argument("--pid-file", help="where to write this process's pid at start")
    args = parser.parse_args(argv)
    server = build_server(args.port, args.tokens, args.step_ms, args.first_ms)
    threading.Thread(target=parent_watchdog, args=(parent_pid, server), daemon=True).start()
    if args.pid_file:
        with open(args.pid_file, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")
    print(
        f"fake engine: pid={os.getpid()} port={args.port} tokens={args.tokens} "
        f"step-ms={args.step_ms} first-ms={args.first_ms}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())