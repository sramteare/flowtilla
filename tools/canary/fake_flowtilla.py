#!/usr/bin/env python3
"""Fake flowtilla for the upgrade canary: --config FILE --port P.

Behaviour comes from the model's "engine-bin" path, a small JSON knob file:
{"decode_tok_s": 200, "ttft_ms": 50, "drop_tool_call": false,
 "vision": true, "finish": "length", "never_ready": false,
 "usage_chunk": true}
Timings are real sleeps but tiny.
"""
import argparse, base64, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KNOBS_DEFAULT = {"decode_tok_s": 200, "ttft_ms": 50, "drop_tool_call": False,
                 "vision": True, "finish": "length", "never_ready": False,
                 "usage_chunk": True}

def load_knobs(config):
    knobs = dict(KNOBS_DEFAULT)
    try:
        with open(config, encoding="utf-8") as f:
            cfg = json.load(f)
        model = (cfg.get("models") or [{}])[0]
        path = model.get("engine-bin")
        if path:
            with open(path, encoding="utf-8") as f:
                knobs.update(json.load(f))
    except Exception:
        pass
    return knobs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    knobs = load_knobs(args.config)
    if knobs.get("never_ready"):
        while True:
            time.sleep(3600)
    alias = "upgrade-canary"
    try:
        with open(args.config, encoding="utf-8") as f:
            alias = json.load(f)["models"][0].get("alias", alias)
    except Exception:
        pass
    sessions = {}
    lock = threading.Lock()

    def prompt_tokens(body):
        text = ""
        for m in body.get("messages") or []:
            c = m.get("content")
            if isinstance(c, str):
                text += c
            elif isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        text += part["text"]
        return max(1, len(text) // 4)

    def completion_count(body):
        mt = int(body.get("max_tokens") or 16)
        if mt >= 256:
            return 20
        if knobs.get("finish") == "length":
            return mt
        return min(12, mt)

    def usage(pt, ct, cached=0):
        return {"prompt_tokens": pt, "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {"cached_tokens": cached}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def send_json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok", "images": bool(knobs.get("vision"))})
            elif self.path.startswith("/v1/models"):
                self.send_json(200, {"object": "list", "data": [{"id": alias, "object": "model"}]})
            elif self.path.startswith("/props"):
                self.send_json(200, {"model_alias": alias, "is_sleeping": False,
                                     "modalities": {"vision": bool(knobs.get("vision")), "video": False}})
            else:
                self.send_json(404, {"error": "not found"})
        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                self.send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                body = {}
            sid = self.headers.get("x-session-id") or ""
            with lock:
                turn = sessions.get(sid, 0) + 1 if sid else 1
                if sid:
                    sessions[sid] = turn
            has_image = any(isinstance(m.get("content"), list) and
                            any(isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"])
                            for m in (body.get("messages") or []) if isinstance(m, dict))
            if has_image and not knobs.get("vision"):
                self.send_json(400, {"error": "this server was started without image input"})
                return
            pt = prompt_tokens(body)
            ct = completion_count(body)
            cached = pt // 2 if turn >= 2 else 0
            tools = body.get("tools")
            want_tool = bool(tools) and not knobs.get("drop_tool_call") and body.get("tool_choice") in ("required", "auto")
            if want_tool and isinstance(tools, list) and tools:
                tname = (tools[0].get("function") or {}).get("name", "get_weather")
            else:
                tname = None
            if body.get("stream"):
                self.handle_stream(body, pt, ct, cached, tname)
            else:
                msg: dict = {"role": "assistant", "content": "" if tname else "Hello there."}
                if tname:
                    msg["tool_calls"] = [{"id": "call_1", "type": "function",
                                          "function": {"name": tname,
                                                       "arguments": json.dumps({"city": "Paris"})}}]
                self.send_json(200, {"id": "chatcmpl-fake", "object": "chat.completion",
                                     "model": alias, "choices": [{"index": 0, "message": msg,
                                        "finish_reason": "tool_calls" if tname else ("length" if knobs.get("finish") == "length" else "stop")}],
                                     "usage": usage(pt, ct, cached)})
        def sse(self, obj):
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            self.wfile.flush()
        def handle_stream(self, body, pt, ct, cached, tname):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": alias}
            def chunk(delta, finish=None):
                c = dict(base)
                c["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
                return c
            self.sse(chunk({"role": "assistant", "content": ""}))
            if tname:
                time.sleep(knobs.get("ttft_ms", 50) / 1000.0)
                self.sse(chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                "function": {"name": tname, "arguments": json.dumps({"city": "Paris"})}}]}))
                self.sse(chunk({}, finish="tool_calls"))
            else:
                time.sleep(knobs.get("ttft_ms", 50) / 1000.0)
                interval = 1.0 / max(1.0, float(knobs.get("decode_tok_s") or 200))
                words = ["Hello", "world", "from", "the", "fake", "engine", "here."]
                decode_start = time.monotonic()
                for i in range(ct):
                    wait = decode_start + i * interval - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    self.sse(chunk({"content": words[i % len(words)] + " "}))
                self.sse(chunk({}, finish="length" if knobs.get("finish") == "length" else "stop"))
            if body.get("stream_options", {}).get("include_usage") and knobs.get("usage_chunk", True):
                u = dict(base)
                u["choices"] = []
                u["usage"] = usage(pt, ct, cached)
                self.sse(u)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()

if __name__ == "__main__":
    main()
