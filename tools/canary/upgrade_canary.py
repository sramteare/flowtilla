#!/usr/bin/env python3
"""Engine-upgrade canary: one model, one card, current vs candidate engine.

Standard library only. See tools/canary/UPGRADE.md.
"""
import argparse, base64, json, math, os, signal, socket, statistics, struct, subprocess, sys, time, urllib.error, urllib.request, zlib
from pathlib import Path

COMPARE_PROMPTS = ["What is 2+2?", "Name a primary colour.",
                   "Write a haiku about rain.", "What is the capital of France?"]
TOOLS = [{"type": "function", "function": {"name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}}]

class SetupError(Exception):
    pass

class SignalInterrupt(Exception):
    def __init__(self, code):
        self.code = code

_interrupted: dict = {"code": None}
def _on_signal(signum, _frame):
    _interrupted["code"] = 143 if signum == signal.SIGTERM else 130
    raise SignalInterrupt(_interrupted["code"])

def http_req(method, url, body=None, timeout=8, headers=None):
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw) if raw else None
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw) if raw else None
        except Exception:
            return e.code, raw
    except Exception:
        return None, None

def http_stream(url, body, headers=None):
    """Yield (monotonic_time, parsed_obj_or_'DONE') for each SSE data line."""
    data = json.dumps(body).encode()
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=30)
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return None, None
    events = []
    for line in resp:
        t = time.monotonic()
        text = line.decode(errors="replace").strip()
        if not text.startswith("data:"):
            continue
        payload = text[5:].strip()
        if payload == "[DONE]":
            events.append((t, "DONE"))
            break
        try:
            events.append((t, json.loads(payload)))
        except Exception:
            pass
    return 200, events

def make_png_b64():
    # 8x8 solid red PNG, built in code.
    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 8 for _ in range(8))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()

def event_shape(events):
    kinds = []
    for _t, obj in events:
        if obj == "DONE":
            kinds.append("done")
            continue
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("usage"), dict):
            kinds.append("usage")
        for ch in obj.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("role"):
                kinds.append("role")
            if delta.get("content"):
                kinds.append("content")
            if delta.get("reasoning") or delta.get("reasoning_content"):
                kinds.append("reasoning")
            if delta.get("tool_calls"):
                kinds.append("tool_call")
            if ch.get("finish_reason"):
                kinds.append("finish")
    out = []
    for k in kinds:
        if not out or out[-1] != k:
            out.append(k)
    return out

def stream_summary(events):
    pt = ct = None
    finish = None
    for _t, obj in events:
        if isinstance(obj, dict):
            if isinstance(obj.get("usage"), dict):
                pt = obj["usage"].get("prompt_tokens")
                ct = obj["usage"].get("completion_tokens")
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    return pt, ct, finish

def chat_url(port):
    return f"http://127.0.0.1:{port}/v1/chat/completions"

def base_body(alias, prompt, max_tokens, stream=False, **extra):
    b = {"model": alias, "messages": [{"role": "user", "content": prompt}],
         "temperature": 0, "seed": 1, "max_tokens": max_tokens, "stream": stream}
    b.update(extra)
    return b

def check_tool_answer(payload, stream_events):
    """Return (ok, why, found) from a non-streaming payload or SSE events."""
    calls = []
    if stream_events is not None:
        for _t, obj in stream_events:
            if isinstance(obj, dict):
                for ch in obj.get("choices") or []:
                    for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                        calls.append(tc)
    elif isinstance(payload, dict):
        for ch in payload.get("choices") or []:
            calls.extend((ch.get("message") or {}).get("tool_calls") or [])
    for tc in calls:
        fn = tc.get("function") or {}
        if fn.get("name") != "get_weather":
            continue
        try:
            args = json.loads(fn.get("arguments") or "")
        except Exception:
            return False, "tool arguments are not JSON", None
        if isinstance(args, dict) and isinstance(args.get("city"), str) and args["city"]:
            return True, "", args
        return False, "tool arguments have no string city", None
    return False, "no get_weather tool call", None

class Canary:
    def __init__(self, args):
        self.a = args
        self.checks = []
        self.engines = {}
        self.reserved = False
        self.proc = None
        self.proc_name = None
        self.setup_error = None

    def emit(self, result, check, note=""):
        print(f"{result} {check}" + (f": {note}" if note else ""), flush=True)
        return result

    def record(self, check, current, candidate, result, note=""):
        self.checks.append({"check": check, "current": current, "candidate": candidate,
                            "result": result, "note": note})
        self.emit(result, check, note)

    def release(self):
        if not self.reserved:
            return
        deadline = time.monotonic() + 20
        ok = False
        while time.monotonic() <= deadline:
            code, _ = http_req("POST", f"{self.a.router.rstrip('/')}/v1/cards",
                               {"release": [self.a.card], "holder": self.a.holder}, timeout=5)
            if code and 200 <= code < 300:
                ok = True
                break
            time.sleep(1)
        self.reserved = False
        if ok:
            print("PASS release", flush=True)
        else:
            print("FAIL release: router did not confirm release", flush=True)

    def reserve(self):
        deadline = time.monotonic() + max(1.0, self.a.ready_timeout)
        while True:
            code, _ = http_req("POST", f"{self.a.router.rstrip('/')}/v1/cards",
                               {"reserve": [self.a.card], "holder": self.a.holder,
                                "pid": os.getpid()}, timeout=8)
            if code and 200 <= code < 300:
                self.reserved = True
                break
            if code is not None and 400 <= code < 500:
                raise SetupError(f"router refused reservation: HTTP {code}")
            if time.monotonic() >= deadline:
                raise SetupError("router did not answer reservation")
            time.sleep(0.5)
        # Clear-wait: poll until residents hold nothing but holder / hold: entries.
        deadline = time.monotonic() + max(1.0, self.a.ready_timeout)
        while True:
            code, data = http_req("GET", f"{self.a.router.rstrip('/')}/v1/cards", timeout=8)
            clear = False
            if code == 200 and isinstance(data, dict) and isinstance(data.get("cards"), list):
                for c in data["cards"]:
                    if isinstance(c, dict) and c.get("card") == self.a.card:
                        residents = c.get("residents") or []
                        if isinstance(residents, list):
                            clear = all(r == self.a.holder or (isinstance(r, str) and r.startswith("hold:"))
                                        for r in residents)
                        break
            if clear:
                self.record("reserve", "-", "-", "PASS", f"card {self.a.card} reserved and clear")
                return
            if time.monotonic() >= deadline:
                self.record("reserve", "-", "-", "FAIL", "card not clear")
                raise SetupError("card not clear")
            time.sleep(0.5)

    def run_smoke(self):
        if self.a.dry_run or self.a.skip_smoke:
            self.record("smoke", "-", "-", "SKIP", "dry-run or --skip-smoke")
            return
        script = Path(__file__).resolve().parent.parent / "smoke" / "basalt_smoke.sh"
        if not script.is_file():
            self.record("smoke", "-", "-", "FAIL", f"smoke script not found: {script}")
            return
        out_log = Path(self.a.out) / "smoke.log"
        try:
            with open(out_log, "w", encoding="utf-8") as log:
                proc = subprocess.run(
                    [str(script), "--gpu", str(self.a.card), "--flowtilla", str(self.a.flowtilla),
                     "--basalt", str(self.a.candidate_engine), "--model", str(self.a.pack),
                     "--alias", str(self.a.alias), "--avoid-port", str(self.a.port)],
                    stdout=log, stderr=subprocess.STDOUT, timeout=600)
            rc = proc.returncode
        except Exception as e:
            self.record("smoke", "-", "-", "FAIL", str(e))
            return
        self.record("smoke", "-", "-", "PASS" if rc == 0 else "FAIL",
                    f"exit {rc}, output in {out_log.name}" if rc else f"output in {out_log.name}")

    def stop_proc(self):
        if not self.proc:
            return
        proc, self.proc = self.proc, None
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            pass
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def write_config(self, name, engine):
        out = Path(self.a.out)
        cache = out / f"cache-{name}"
        cache.mkdir(parents=True, exist_ok=True)
        cfg = {"version": 2, "models": [{"alias": self.a.alias, "model": str(self.a.pack),
                "gpu": self.a.card, "engine-bin": str(engine), "max-running": 2,
                "conversation-cache-dir": str(cache)}]}
        path = out / f"config-{name}.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return path

    def wait_ready(self, name):
        deadline = time.monotonic() + max(1.0, self.a.ready_timeout)
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                return False
            code, _ = http_req("GET", f"http://127.0.0.1:{self.a.port}/health", timeout=3)
            if code == 200:
                code2, data = http_req("GET", f"http://127.0.0.1:{self.a.port}/v1/models", timeout=3)
                if code2 == 200 and isinstance(data, dict) and isinstance(data.get("data"), list) and \
                        any(isinstance(m, dict) and m.get("id") == self.a.alias for m in data["data"]):
                    return True
            time.sleep(0.2)
        return False

    def run_engine(self, name, engine):
        result = {"ready": False, "probes": {}}
        self.engines[name] = result
        cfg_path = self.write_config(name, engine)
        log_path = Path(self.a.out) / f"{name}.log"
        log_f = open(log_path, "w", encoding="utf-8")
        try:
            self.proc_name = name
            argv = [str(self.a.flowtilla), "--config", str(cfg_path), "--port", str(self.a.port)]
            if str(self.a.flowtilla).endswith(".py"):
                argv = [sys.executable] + argv
            self.proc = subprocess.Popen(
                argv, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception as e:
            self.record(f"start:{name}", "-", "-", "FAIL", str(e))
            log_f.close()
            self.mark_not_reached(name)
            return result
        ready = self.wait_ready(name)
        result["ready"] = ready
        result["log"] = str(log_path)
        if not ready:
            self.record(f"start:{name}", "-", "-", "FAIL", "not ready within timeout")
            self.stop_proc()
            log_f.close()
            self.mark_not_reached(name)
            return result
        self.record(f"start:{name}", "-", "-", "PASS")
        try:
            self.probe_engine(name, result)
        finally:
            self.stop_proc()
            log_f.close()
        return result

    def mark_not_reached(self, name):
        for key in ("conversation", "tool", "image", "compare", "perf"):
            self.engines[name]["probes"][key] = {"status": "not reached"}
        # Per-engine probe lines are "not reached" via SKIP, start already FAILed.
        for key in ("conversation", "tool", "image"):
            self.emit("SKIP", f"{key}:{name}", "not reached")

    def fetch_props(self, name, result):
        code, data = http_req("GET", f"http://127.0.0.1:{self.a.port}/props?model={self.a.alias}", timeout=5)
        code_h, health = http_req("GET", f"http://127.0.0.1:{self.a.port}/health", timeout=5)
        props = data if isinstance(data, dict) else {}
        modalities = props.get("modalities") if isinstance(props.get("modalities"), dict) else None
        result["props"] = {"status": code, "body": props, "modalities": modalities,
                           "health_status": code_h,
                           "health_images": health.get("images") if isinstance(health, dict) else None}
        return modalities

    def vision_on(self, name, result, modalities):
        if self.a.vision == "on":
            return True
        if self.a.vision == "off":
            return False
        return bool(modalities and modalities.get("vision") is True)

    def probe_engine(self, name, result):
        modalities = self.fetch_props(name, result)
        result["vision_on"] = self.vision_on(name, result, modalities)
        self.probe_conversation(name, result)
        self.probe_tool(name, result)
        self.probe_image(name, result)
        self.probe_compare(name, result)
        self.probe_perf(name, result)

    def probe_conversation(self, name, result):
        session = f"upgrade-canary-{os.getpid()}"
        messages, turns = [], []
        ok = True
        for i in range(3):
            messages.append({"role": "user", "content": f"Turn {i + 1}: remember the number 42."})
            code, data = http_req("POST", chat_url(self.a.port),
                                  base_body(self.a.alias, "", 16, messages=messages),
                                  headers={"x-session-id": session})
            turns.append({"turn": i + 1, "status": code, "body": data if isinstance(data, dict) else None})
            if code != 200 or not isinstance(data, dict):
                ok = False
                break
            choice = (data.get("choices") or [{}])[0]
            reply = (choice.get("message") or {}).get("content") or ""
            messages.append({"role": "assistant", "content": reply})
        for t in turns:
            if t["turn"] >= 2:
                u = (t["body"] or {}).get("usage") or {}
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                if not isinstance(cached, int) or cached <= 0:
                    ok = False
        result["probes"]["conversation"] = {"status": "PASS" if ok else "FAIL", "turns": turns}
        self.emit(result["probes"]["conversation"]["status"], f"conversation:{name}",
                  "" if ok else "cached_tokens not > 0 on turn 2/3 or request failed")

    def probe_tool(self, name, result):
        ok, why = True, ""
        detail = {}
        for stream in (False, True):
            body = base_body(self.a.alias, "What is the weather in Paris?", 32, stream=stream,
                             tools=TOOLS, tool_choice="required")
            if stream:
                code, events = http_stream(chat_url(self.a.port), body)
                good, why_s, found = check_tool_answer(None, events if code == 200 else None)
                detail["streaming"] = {"status": code, "ok": good, "found": found}
            else:
                code, data = http_req("POST", chat_url(self.a.port), body)
                good, why_s, found = check_tool_answer(data if code == 200 else None, None)
                detail["non_streaming"] = {"status": code, "ok": good, "found": found}
            if not good:
                ok, why = False, why_s
        result["probes"]["tool"] = {"status": "PASS" if ok else "FAIL", "detail": detail}
        self.emit("PASS" if ok else "FAIL", f"tool:{name}", why)

    def probe_image(self, name, result):
        if not result.get("vision_on"):
            result["probes"]["image"] = {"status": "SKIP", "why": "vision off"}
            self.emit("SKIP", f"image:{name}", "vision off")
            return
        body = {"model": self.a.alias, "temperature": 0, "seed": 1, "max_tokens": 32, "stream": False,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What do you see?"},
                    {"type": "image_url", "image_url": {"url": make_png_b64()}}]}]}
        code, data = http_req("POST", chat_url(self.a.port), body)
        content = ""
        if isinstance(data, dict):
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ok = code == 200 and bool(content.strip())
        result["probes"]["image"] = {"status": "PASS" if ok else "FAIL", "status_code": code,
                                     "content": content}
        self.emit("PASS" if ok else "FAIL", f"image:{name}", "" if ok else f"HTTP {code} or empty content")

    def probe_compare(self, name, result):
        rows = []
        for prompt in COMPARE_PROMPTS:
            code, events = http_stream(chat_url(self.a.port),
                                       base_body(self.a.alias, prompt, 48, stream=True,
                                                 stream_options={"include_usage": True}))
            if code != 200:
                rows.append({"prompt": prompt, "status": code})
                continue
            pt, ct, finish = stream_summary(events)
            rows.append({"prompt": prompt, "prompt_tokens": pt, "completion_tokens": ct,
                         "finish_reason": finish, "event_shape": event_shape(events)})
        ok = all("prompt_tokens" in r for r in rows)
        result["probes"]["compare"] = {"status": "PASS" if ok else "FAIL", "prompts": rows}
        self.emit("PASS" if ok else "FAIL", f"compare:{name}")

    def probe_perf(self, name, result):
        sentence = "The quick brown fox jumps over the lazy dog. "
        prompt = sentence * 200  # ~9000 chars -> ~2250 estimated tokens
        runs = []
        for _ in range(max(1, self.a.runs)):
            start = time.monotonic()
            code, events = http_stream(chat_url(self.a.port),
                                       base_body(self.a.alias, prompt, 256, stream=True,
                                                 stream_options={"include_usage": True}))
            if code != 200:
                runs.append({"status": code})
                continue
            first = last = None
            pt = ct = None
            for t, obj in events or []:
                if isinstance(obj, dict):
                    if isinstance(obj.get("usage"), dict):
                        pt = obj["usage"].get("prompt_tokens")
                        ct = obj["usage"].get("completion_tokens")
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                            if first is None:
                                first = t
                            last = t
                elif obj == "DONE":
                    last = last or t
            if first is None or not pt or not ct:
                runs.append({"status": "no timing/usage"})
                continue
            ttft = first - start
            decode_dur = max(0.001, (last or first) - first)
            runs.append({"ttft_s": ttft, "decode_tok_s": ct / decode_dur,
                         "prefill_tok_s": pt / max(0.001, ttft),
                         "prompt_tokens": pt, "completion_tokens": ct})
        good = [r for r in runs if "decode_tok_s" in r]
        if good:
            med = {"ttft_s": statistics.median(r["ttft_s"] for r in good),
                   "decode_tok_s": statistics.median(r["decode_tok_s"] for r in good),
                   "prefill_tok_s": statistics.median(r["prefill_tok_s"] for r in good)}
            result["probes"]["perf"] = {"status": "PASS", "runs": runs, "median": med}
        else:
            result["probes"]["perf"] = {"status": "FAIL", "runs": runs}
            med = {}
        self.emit("PASS" if good else "FAIL", f"perf:{name}")

    def compare_probe(self, key, check_name):
        cur = self.engines.get("current", {}).get("probes", {}).get(key, {})
        cand = self.engines.get("candidate", {}).get("probes", {}).get(key, {})
        cs, ns = cur.get("status"), cand.get("status")
        if cs in (None, "not reached", "SKIP") or ns in (None, "not reached", "SKIP"):
            self.record(check_name, str(cs), str(ns), "SKIP", "not reached" if "not reached" in (cs, ns) or cs is None or ns is None else "skipped on an engine")
            return
        if cs == "PASS" and ns == "PASS":
            self.record(check_name, cs, ns, "PASS")
        elif cs == "PASS" and ns != "PASS":
            self.record(check_name, cs, ns, "FAIL", "candidate fails where current passes")
        elif cs != "PASS" and ns != "PASS":
            self.record(check_name, cs, ns, "FAIL", "fails on the current engine too")
        else:
            self.record(check_name, cs, ns, "PASS", "current failed, candidate passes")

    def do_compare(self):
        self.compare_probe("conversation", "conversation")
        self.compare_probe("tool", "tool")
        self.compare_probe("image", "image")
        if self.a.vision == "off":
            self.record("vision", "-", "-", "SKIP", "vision off")
        else:
            cm = self.engines.get("current", {}).get("props", {}).get("modalities")
            nm = self.engines.get("candidate", {}).get("props", {}).get("modalities")
            if cm is None or nm is None:
                self.record("vision", str(cm), str(nm), "SKIP", "no /props modalities")
            elif cm == nm:
                self.record("vision", json.dumps(cm, sort_keys=True),
                            json.dumps(nm, sort_keys=True), "PASS")
            else:
                self.record("vision", json.dumps(cm, sort_keys=True),
                            json.dumps(nm, sort_keys=True), "FAIL", "vision status fields differ")
        self.compare_prompts()
        self.compare_perf()

    def compare_prompts(self):
        cur = self.engines.get("current", {}).get("probes", {}).get("compare", {})
        cand = self.engines.get("candidate", {}).get("probes", {}).get("compare", {})
        if cur.get("status") in (None, "not reached") or cand.get("status") in (None, "not reached") \
                or "prompts" not in cur or "prompts" not in cand:
            for i in range(len(COMPARE_PROMPTS)):
                self.record(f"compare:{i + 1}", "-", "-", "SKIP", "not reached")
            return
        for i, (c, n) in enumerate(zip(cur["prompts"], cand["prompts"])):
            if c.get("event_shape") != n.get("event_shape"):
                self.record(f"compare:{i + 1}", str(c.get("event_shape")), str(n.get("event_shape")),
                            "FAIL", "event shape differ")
            elif c.get("prompt_tokens") != n.get("prompt_tokens"):
                self.record(f"compare:{i + 1}", str(c.get("prompt_tokens")), str(n.get("prompt_tokens")),
                            "FAIL", "prompt_tokens differ")
            elif c.get("finish_reason") != n.get("finish_reason"):
                self.record(f"compare:{i + 1}", str(c.get("finish_reason")), str(n.get("finish_reason")),
                            "FAIL", "finish_reason differ")
            elif c.get("finish_reason") == "length" and n.get("finish_reason") == "length" \
                    and c.get("completion_tokens") != n.get("completion_tokens"):
                self.record(f"compare:{i + 1}", str(c.get("completion_tokens")), str(n.get("completion_tokens")),
                            "FAIL", "completion_tokens differ (both length)")
            elif not (isinstance(c.get("completion_tokens"), int) and c["completion_tokens"] <= 48
                      and isinstance(n.get("completion_tokens"), int) and n["completion_tokens"] <= 48):
                self.record(f"compare:{i + 1}", str(c.get("completion_tokens")), str(n.get("completion_tokens")),
                            "FAIL", "completion_tokens outside max_tokens")
            else:
                self.record(f"compare:{i + 1}", str(c.get("completion_tokens")), str(n.get("completion_tokens")),
                            "PASS")

    def compare_perf(self):
        cur = self.engines.get("current", {}).get("probes", {}).get("perf", {})
        cand = self.engines.get("candidate", {}).get("probes", {}).get("perf", {})
        if "median" not in cur or "median" not in cand:
            for m in ("decode", "prefill", "ttft"):
                self.record(f"perf:{m}", "-", "-", "SKIP", "not reached")
            return
        th = self.a.threshold
        for key, label, higher_bad in (("decode_tok_s", "decode", False),
                                       ("prefill_tok_s", "prefill", False), ("ttft_s", "ttft", True)):
            c, n = cur["median"][key], cand["median"][key]
            if c == 0:
                self.record(f"perf:{label}", str(c), str(n), "FAIL", "current value is zero")
                continue
            change = (n - c) / c * 100.0
            bad = (change > th) if higher_bad else (change < -th)
            note = f"current {c:.4g} candidate {n:.4g} change {change:+.2f}% (threshold {th}%)"
            self.record(f"perf:{label}", f"{c:.4g}", f"{n:.4g}", "FAIL" if bad else "PASS", note)

    def write_report(self, overall):
        out = Path(self.a.out)
        out.mkdir(parents=True, exist_ok=True)
        report = {"overall": overall, "args": {"card": self.a.card, "router": self.a.router,
                    "holder": self.a.holder, "flowtilla": str(self.a.flowtilla),
                    "current_engine": str(self.a.current_engine),
                    "candidate_engine": str(self.a.candidate_engine), "pack": str(self.a.pack),
                    "alias": self.a.alias, "port": self.a.port, "threshold": self.a.threshold,
                    "runs": self.a.runs, "vision": self.a.vision, "dry_run": self.a.dry_run,
                    "skip_smoke": self.a.skip_smoke},
                  "checks": self.checks, "engines": self.engines}
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        lines = ["# Upgrade canary report", "",
                 "| check | current | candidate | result | note |",
                 "|---|---|---|---|---|"]
        for ch in self.checks:
            lines.append(f"| {ch['check']} | {ch['current']} | {ch['candidate']} | {ch['result']} | {ch['note']} |")
        lines += ["", f"Overall: {overall}", ""]
        (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    def run(self):
        try:
            Path(self.a.out).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            raise SetupError(f"cannot create --out: {e}")
        try:
            self.reserve()
            self.run_smoke()
            self.run_engine("current", self.a.current_engine)
            self.run_engine("candidate", self.a.candidate_engine)
            self.do_compare()
        finally:
            self.stop_proc()
            self.release()
        overall = "FAIL" if any(c["result"] == "FAIL" for c in self.checks) else "PASS"
        self.write_report(overall)
        print(f"Overall: {overall}", flush=True)
        return 0 if overall == "PASS" else 1

def parse_args(argv):
    ap = argparse.ArgumentParser(description="Engine-upgrade canary: current vs candidate engine.")
    ap.add_argument("--card", type=int, default=None)
    ap.add_argument("--router", default="http://127.0.0.1:8000")
    ap.add_argument("--holder", default="flowtilla-upgrade-canary")
    ap.add_argument("--flowtilla", default=None)
    ap.add_argument("--current-engine", dest="current_engine", default=None)
    ap.add_argument("--candidate-engine", dest="candidate_engine", default=None)
    ap.add_argument("--pack", default=None)
    ap.add_argument("--alias", default="upgrade-canary")
    ap.add_argument("--port", type=int, default=8021)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=10.0)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--vision", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    args = ap.parse_args(argv)
    if args.card is None or args.card < 0:
        ap.error("--card is required and must be >= 0")
    if args.current_engine is None or args.candidate_engine is None or args.pack is None:
        ap.error("--current-engine, --candidate-engine and --pack are required")
    if not (1 <= args.port <= 65535):
        ap.error("--port must be 1-65535")
    if args.threshold < 0 or args.runs < 1 or args.ready_timeout <= 0:
        ap.error("bad --threshold/--runs/--ready-timeout")
    if args.dry_run and args.flowtilla is None:
        args.flowtilla = str(Path(__file__).resolve().parent / "fake_flowtilla.py")
    if args.flowtilla is None:
        ap.error("--flowtilla is required (or use --dry-run)")
    if args.dry_run and Path(args.flowtilla).name != "fake_flowtilla.py":
        ap.error("--dry-run requires --flowtilla to be fake_flowtilla.py")
    for label, p in (("flowtilla", args.flowtilla), ("current-engine", args.current_engine),
                     ("candidate-engine", args.candidate_engine), ("pack", args.pack)):
        if not Path(p).is_file():
            ap.error(f"{label} file not found: {p}")
    return args

def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    canary = Canary(args)
    try:
        return canary.run()
    except SignalInterrupt as e:
        try:
            canary.stop_proc()
        except Exception:
            pass
        try:
            canary.release()
        except Exception:
            pass
        try:
            canary.write_report("FAIL")
        except Exception:
            pass
        return e.code
    except SetupError as e:
        try:
            canary.stop_proc()
        except Exception:
            pass
        try:
            canary.release()
        except Exception:
            pass
        print(f"setup error: {e}", file=sys.stderr, flush=True)
        return 2

if __name__ == "__main__":
    sys.exit(main())
