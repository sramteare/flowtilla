#!/usr/bin/env python3
"""Fake flowtilla for the upgrade canary: --config FILE --port P.

Behaviour comes from the model's "engine-bin" path, a small JSON knob file:
{"decode_tok_s": 200, "ttft_ms": 200, "decode_scale": 1.0,
 "drop_tool_call": false, "vision": true, "finish": "length",
 "never_ready": false, "usage_chunk": true, "no_wire_tap": false}
 "tool_thinks": 0 reasoning tokens before a tool call; a tool request whose max_tokens is
below it ends at finish_reason "length" with reasoning only and no call.
Timings are real sleeps, sized so scheduler jitter is far below 10%.
"""
import argparse, base64, json, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KNOBS_DEFAULT = {"decode_tok_s": 200, "ttft_ms": 200, "decode_scale": 1.0,
                 "drop_tool_call": False, "vision": True, "finish": "length",
                 "never_ready": False, "usage_chunk": True,
                 "props_missing": False, "no_modalities": False,
                 "no_finish": False,                  "perf_no_usage": False,
                 "perf_fail_first": False, "spawn_stubborn_child": False,
                 "hang_health": False, "no_wire_tap": False, "tool_thinks": 0}

def load_knobs(config):
    knobs = dict(KNOBS_DEFAULT)
    knob_vision_forced_off = False
    try:
        with open(config, encoding="utf-8") as f:
            cfg = json.load(f)
        model = (cfg.get("models") or [{}])[0]
        path = model.get("engine-bin")
        if path:
            with open(path, encoding="utf-8") as f:
                given = json.load(f)
            if given.get("vision") is False:
                knob_vision_forced_off = True
            knobs.update(given)
        # A knob "vision": false only forces OFF; otherwise the config
        # "vision" wins, so a knob "vision": true cannot turn an "off"
        # config on.
        if not knob_vision_forced_off and "vision" in model:
            v = model.get("vision")
            if isinstance(v, bool):
                knobs["vision"] = v
            elif v is None or (isinstance(v, str) and v.strip().lower() == "off"):
                knobs["vision"] = False
            elif isinstance(v, (int, float)) or (isinstance(v, str) and v.strip().lower() in ("dynamic", "cpu")):
                knobs["vision"] = True
            elif isinstance(v, str) and v.strip().isdigit():
                knobs["vision"] = True
            else:
                knobs["vision"] = False
    except Exception:
        pass
    return knobs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    knobs = load_knobs(args.config)
    if knobs.get("spawn_stubborn_child"):
        child_code = ("import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN);"
                      "time.sleep(3600)  # STUBBORN_CANARY_CHILD")
        subprocess.Popen([sys.executable, "-c", child_code],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if knobs.get("never_ready"):
        while True:
            time.sleep(3600)
    alias = "upgrade-canary"
    wire_tap = None
    try:
        with open(args.config, encoding="utf-8") as f:
            model = json.load(f)["models"][0]
            alias = model.get("alias", alias)
            wire_tap = model.get("wire-tap")
    except Exception:
        pass
    if wire_tap and not knobs.get("no_wire_tap"):
        try:
            target = Path(wire_tap) / alias / "0.wire"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("# flowtilla wire tap v1\n< READY 4096 stop\n", encoding="utf-8")
        except Exception:
            pass
    sessions = {}
    perf_seen = {"n": 0}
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
            return 70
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
                if knobs.get("hang_health"):
                    time.sleep(3600)
                self.send_json(200, {"status": "ok", "images": bool(knobs.get("vision"))})
            elif self.path.startswith("/v1/models"):
                self.send_json(200, {"object": "list", "data": [{"id": alias, "object": "model"}]})
            elif self.path == "/metrics":
                self.send_json(200, {"models": [{"id": alias, "object": "model",
                                                 "status": {"value": "loaded"}, "asleep": False}]})
            elif self.path.startswith("/props"):
                if knobs.get("props_missing"):
                    self.send_json(404, {"error": "not found"})
                elif knobs.get("no_modalities"):
                    self.send_json(200, {"model_alias": alias, "is_sleeping": False})
                else:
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
            perf = int(body.get("max_tokens") or 0) >= 256 and not body.get("tools")
            if perf:
                with lock:
                    perf_seen["n"] += 1
                    first_perf = perf_seen["n"] == 1
                if knobs.get("perf_fail_first") and first_perf:
                    self.send_json(500, {"error": "first perf run failed"})
                    return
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
            # A thinking model spends `tool_thinks` reasoning tokens before its call: a budget below
            # that ends at `length` with reasoning only (no call).
            thinks_out = bool(tname) and int(body.get("max_tokens") or 0) < int(knobs.get("tool_thinks") or 0)
            if thinks_out:
                tname = None
            if body.get("stream"):
                self.handle_stream(body, pt, ct, cached, tname, thinks_out)
            else:
                msg: dict = {"role": "assistant", "content": "" if tname or thinks_out else "Hello there."}
                if thinks_out:
                    msg["reasoning_content"] = "Let me think about which tool to call."
                if tname:
                    msg["tool_calls"] = [{"id": "call_1", "type": "function",
                                          "function": {"name": tname,
                                                       "arguments": json.dumps({"city": "Paris"})}}]
                self.send_json(200, {"id": "chatcmpl-fake", "object": "chat.completion",
                                     "model": alias, "choices": [{"index": 0, "message": msg,
                                        "finish_reason": "tool_calls" if tname else ("length" if thinks_out or knobs.get("finish") == "length" else "stop")}],
                                     "usage": usage(pt, ct, cached)})
        def sse(self, obj):
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            self.wfile.flush()
        def handle_stream(self, body, pt, ct, cached, tname, thinks_out=False):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": alias}
            def chunk(delta, finish=None):
                c = dict(base)
                c["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
                return c
            self.sse(chunk({"role": "assistant", "content": ""}))
            # Full ttft only matters for perf runs (max_tokens >= 256); short
            # prompts cap at 10 ms so their ttft is not compared anyway.
            ttft_s = knobs.get("ttft_ms", 200) / 1000.0
            perf = int(body.get("max_tokens") or 0) >= 256 and not body.get("tools")
            if not perf:
                ttft_s = min(ttft_s, 0.01)
            if thinks_out:
                time.sleep(ttft_s)
                self.sse(chunk({"reasoning_content": "Let me think about which tool to call."}))
                self.sse(chunk({}, finish="length"))
            elif tname:
                time.sleep(ttft_s)
                args_json = json.dumps({"city": "Paris"})
                # Real-server fragmentation: name delta with "" arguments,
                # then 2+ argument fragments, same index, no name.
                self.sse(chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                 "function": {"name": tname, "arguments": ""}}]}))
                frags = [args_json[:3], args_json[3:8], args_json[8:]]
                for frag in frags:
                    self.sse(chunk({"tool_calls": [{"index": 0, "function": {"arguments": frag}}]}))
                self.sse(chunk({}, finish="tool_calls"))
            else:
                time.sleep(ttft_s)
                interval = float(knobs.get("decode_scale") or 1.0) / max(1.0, float(knobs.get("decode_tok_s") or 200))
                words = ["Hello", "world", "from", "the", "fake", "engine", "here."]
                decode_start = time.monotonic()
                for i in range(ct):
                    wait = decode_start + i * interval - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    self.sse(chunk({"content": words[i % len(words)] + " "}))
                self.sse(chunk({}, finish=None if knobs.get("no_finish") else ("length" if knobs.get("finish") == "length" else "stop")))
            if body.get("stream_options", {}).get("include_usage") and knobs.get("usage_chunk", True) \
                    and not (knobs.get("perf_no_usage") and perf):
                u = dict(base)
                u["choices"] = []
                u["usage"] = usage(pt, ct, cached)
                self.sse(u)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()

if __name__ == "__main__":
    main()
