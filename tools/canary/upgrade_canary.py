#!/usr/bin/env python3
"""Engine-upgrade canary: one model, one card, current vs candidate engine.

Standard library only. See tools/canary/UPGRADE.md.
"""
import argparse, base64, json, math, os, secrets, signal, socket, statistics, struct, subprocess, sys, time, traceback, urllib.error, urllib.request, zlib
from pathlib import Path

COMPARE_PROMPTS = ["What is 2+2?", "Name a primary colour.",
                   "Write a haiku about rain.", "What is the capital of France?"]
TOOLS = [{"type": "function", "function": {"name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}}]
# The tool probe's own budget: a thinking model reasons before it calls the tool (DeepSeek: about 57
# tokens for get_weather), so the short compare budget would end it at `length` with no call.
TOOL_MAX_TOKENS = 512
# Fixed generated text: >6000 chars (~1500 tokens at 4 chars/token) so the
# first conversation turn is long enough for the prefix cache to apply.
CONV_LONG_TEXT = ("The canary checks that repeated conversation prefixes are "
                  "cached by the model server, and that the second and third "
                  "turns report cached prompt tokens. ") * 130

# Schema (crates/flowtilla-config) accepts "off", "dynamic", "cpu" or a GPU
# number for a model's "vision"; boolean true/false are refused. CLI "on" is
# therefore written as "dynamic", the only on-ish accepted value.
MODEL_VISION_CONFIG = {"off": "off", "on": "dynamic", "dynamic": "dynamic"}

class SetupError(Exception):
    pass

class SignalInterrupt(BaseException):
    def __init__(self, code):
        self.code = code

def _on_signal(signum, _frame):
    raise SignalInterrupt(143 if signum == signal.SIGTERM else 130)

def http_req(method, url, body=None, timeout=300, headers=None):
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

def http_stream(url, body, headers=None, timeout=300):
    """Return (status, events). Events are (monotonic_time, parsed_obj_or_'DONE')
    or a {'__error__': reason} sentinel on a mid-stream error."""
    data = json.dumps(body).encode()
    hdrs = {"Content-Type": "application/json"}
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e.code, None
    except Exception:
        return None, None
    events = []
    try:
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
                events.append((t, {"__error__": f"non-JSON SSE payload: {payload[:80]}"}))
                break
    except Exception as e:
        events.append((time.monotonic(), {"__error__": f"stream error: {e}"}))
    finally:
        try:
            resp.close()
        except Exception:
            pass
    return 200, events

def stream_error(events):
    for _t, obj in events or []:
        if isinstance(obj, dict) and "__error__" in obj:
            return str(obj["__error__"])
    return None

def make_png_b64():
    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * 8 for _ in range(8))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()

def event_shape(events):
    kinds = []
    for _t, obj in events or []:
        if obj == "DONE":
            kinds.append("done")
            continue
        if not isinstance(obj, dict) or "__error__" in obj:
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
    for _t, obj in events or []:
        if isinstance(obj, dict) and "__error__" not in obj:
            if isinstance(obj.get("usage"), dict):
                pt = obj["usage"].get("prompt_tokens")
                ct = obj["usage"].get("completion_tokens")
            for ch in obj.get("choices") or []:
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    return pt, ct, finish

def metrics_loaded(data, alias):
    if not isinstance(data, dict):
        return False
    rows = data.get("models")
    if not isinstance(rows, list):
        return False
    for r in rows:
        if isinstance(r, dict) and r.get("id") == alias:
            status = r.get("status")
            return isinstance(status, dict) and status.get("value") == "loaded"
    return False

def chat_url(port):
    return f"http://127.0.0.1:{port}/v1/chat/completions"

def base_body(alias, prompt, max_tokens, stream=False, **extra):
    b = {"model": alias, "messages": [{"role": "user", "content": prompt}],
         "temperature": 0, "seed": 1, "max_tokens": max_tokens, "stream": stream}
    b.update(extra)
    return b

def check_tool_answer(payload, stream_events):
    """Return (ok, why, found) from a non-streaming payload or SSE events.
    Streaming tool calls arrive in fragments per `index`: accumulate the
    name from the first delta that has one and concatenate argument
    fragments, then parse JSON once."""
    calls = []
    if stream_events is not None:
        if stream_error(stream_events):
            return False, stream_error(stream_events), None
        by_index = {}
        order = []
        for _t, obj in stream_events:
            if not isinstance(obj, dict):
                continue
            for ch in obj.get("choices") or []:
                for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = tc.get("index", 0)
                    if idx not in by_index:
                        by_index[idx] = {"index": idx, "function": {"name": None, "arguments": ""}}
                        order.append(idx)
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        by_index[idx]["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        by_index[idx]["function"]["arguments"] += fn["arguments"]
        calls = [by_index[i] for i in order]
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

def tool_fail_reason(why, finish):
    """A tool-probe failure with the reply's finish reason: a `length` stop says the reply used the
    whole budget (a thinking model that reasoned past it), not that the engine cannot call tools."""
    if finish == "length":
        return f"{why} (finish_reason length: the reply used all {TOOL_MAX_TOKENS} max_tokens before any tool call)"
    return f"{why} (finish_reason {finish})"


class Canary:
    def __init__(self, args):
        self.a = args
        self.checks = []
        self.engines = {}
        self.reserved = False
        self.proc = None
        self.proc_name = None
        self.smoke_proc = None
        self.step = "reserve"
        self.setup_error = None
        self.error_traceback = None
        self.wire_transcripts = []

    def model_vision(self):
        given = getattr(self.a, "model_vision", None)
        if given is not None:
            return given
        if getattr(self.a, "vision", "auto") == "off":
            return "off"
        return "dynamic"

    def emit(self, result, check, note=""):
        print(f"{result} {check}" + (f": {note}" if note else ""), flush=True)
        return result

    def record(self, check, current, candidate, result, note=""):
        self.checks.append({"check": check, "current": current, "candidate": candidate,
                            "result": result, "note": note})
        self.emit(result, check, note)

    def release(self):
        if not self.reserved:
            return False
        deadline = time.monotonic() + max(0.0, getattr(self.a, "release_retry", 20.0))
        ok = False
        while True:
            code, _ = http_req("POST", f"{self.a.router.rstrip('/')}/v1/cards",
                               {"release": [self.a.card], "holder": self.a.holder}, timeout=5)
            if code and 200 <= code < 300:
                ok = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(1)
        self.reserved = False
        self.record("release", "-", "-", "PASS" if ok else "FAIL",
                    "" if ok else "router did not confirm release")
        return ok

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
        deadline = time.monotonic() + max(1.0, getattr(self.a, "clear_timeout", 300.0))
        while True:
            code, data = http_req("GET", f"{self.a.router.rstrip('/')}/v1/cards", timeout=8)
            clear = False
            if code == 200 and isinstance(data, dict) and isinstance(data.get("cards"), list):
                for c in data["cards"]:
                    if isinstance(c, dict) and c.get("card") == self.a.card:
                        residents = c.get("residents") or []
                        free = c.get("free_mib")
                        clear = (c.get("reserved_by") == self.a.holder
                                 and isinstance(residents, list)
                                 and all(r == self.a.holder or (isinstance(r, str) and r.startswith("hold:"))
                                         for r in residents)
                                 and isinstance(free, (int, float)) and not isinstance(free, bool)
                                 and free >= getattr(self.a, "min_free_mib", 80000))
                        break
            if clear:
                self.record("reserve", "-", "-", "PASS", f"card {self.a.card} reserved and clear")
                return
            if time.monotonic() >= deadline:
                self.record("reserve", "-", "-", "FAIL", "card not clear")
                raise SetupError("card not clear")
            time.sleep(0.5)

    def ensure_reserved(self):
        """Re-reserve if the reservation is gone (e.g. router restart)."""
        code, data = http_req("GET", f"{self.a.router.rstrip('/')}/v1/cards", timeout=8)
        if code != 200 or not isinstance(data, dict) or not isinstance(data.get("cards"), list):
            return
        for c in data["cards"]:
            if isinstance(c, dict) and c.get("card") == self.a.card:
                if c.get("reserved_by") != self.a.holder:
                    code2, _ = http_req("POST", f"{self.a.router.rstrip('/')}/v1/cards",
                                        {"reserve": [self.a.card], "holder": self.a.holder,
                                         "pid": os.getpid()}, timeout=8)
                    if code2 and 200 <= code2 < 300:
                        self.reserved = True
                        print("re-reserved after a router restart", flush=True)
                    else:
                        print(f"re-reserve failed (HTTP {code2})", flush=True)
                return

    def _kill_group(self, proc, sig):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    def run_smoke(self):
        self.step = "smoke"
        if self.a.dry_run or self.a.skip_smoke:
            self.record("smoke", "-", "-", "SKIP", "dry-run or --skip-smoke")
            return
        script = Path(__file__).resolve().parent.parent / "smoke" / "basalt_smoke.sh"
        if not script.is_file():
            self.record("smoke", "-", "-", "FAIL", f"smoke script not found: {script}")
            return
        out_log = Path(self.a.out) / "smoke.log"
        try:
            log_f = open(out_log, "w", encoding="utf-8")
        except Exception as e:
            self.record("smoke", "-", "-", "FAIL", str(e))
            return
        proc = None
        try:
            proc = subprocess.Popen(
                [str(script), "--gpu", str(self.a.card), "--flowtilla", str(self.a.flowtilla),
                 "--basalt", str(self.a.candidate_engine), "--model", str(self.a.pack),
                 "--alias", str(self.a.alias), "--avoid-port", str(self.a.port)],
                stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
            self.smoke_proc = proc
            rc = proc.wait(timeout=getattr(self.a, "smoke_timeout", 1200.0))
        except subprocess.TimeoutExpired:
            if proc is not None:
                self._kill_group(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    self._kill_group(proc, signal.SIGKILL)
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            self.record("smoke", "-", "-", "FAIL", f"timeout after {getattr(self.a, 'smoke_timeout', 1200.0)}s")
            return
        except SignalInterrupt:
            if proc is not None:
                self._kill_group(proc, signal.SIGTERM)
                self._kill_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            raise
        except Exception as e:
            if proc is not None:
                self._kill_group(proc, signal.SIGTERM)
                self._kill_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            self.record("smoke", "-", "-", "FAIL", str(e))
            return
        finally:
            # Keep the handle until wait() above has finished, then drop it.
            if self.smoke_proc is proc:
                self.smoke_proc = None
            try:
                log_f.close()
            except Exception:
                pass
        self.record("smoke", "-", "-", "PASS" if rc == 0 else "FAIL",
                    f"exit {rc}, output in {out_log.name}" if rc else f"output in {out_log.name}")

    def stop_proc(self):
        if not self.proc:
            return
        proc = self.proc
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        # Always SIGKILL the whole group, even if the leader already exited:
        # a child that ignores SIGTERM must not survive.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        if self.proc is proc:
            self.proc = None

    def wire_dir(self, name):
        return Path(self.a.out).resolve() / "wire" / name

    def clear_wire_dir(self, name):
        folder = self.wire_dir(name)
        if folder.is_file() or folder.is_symlink():
            folder.unlink()
        if folder.is_dir():
            for root, dirs, files in os.walk(folder, topdown=False):
                for fn in files:
                    if fn.endswith(".wire"):
                        try:
                            Path(root, fn).unlink()
                        except OSError:
                            pass
                for d in dirs:
                    try:
                        Path(root, d).rmdir()
                    except OSError:
                        pass
        folder.mkdir(parents=True, exist_ok=True)

    def write_config(self, name, engine):
        if getattr(self.a, "wire_tap", False):
            self.clear_wire_dir(name)
        out = Path(self.a.out)
        cache = out / f"cache-{name}"
        cache.mkdir(parents=True, exist_ok=True)
        model = {"alias": self.a.alias, "model": str(self.a.pack),
                "gpu": self.a.card, "engine-bin": str(engine), "max-running": 2,
                "vision": MODEL_VISION_CONFIG.get(self.model_vision(), "dynamic"),
                "conversation-cache-dir": str(cache), "conversation-cache-min-tokens": 1024}
        if getattr(self.a, "wire_tap", False):
            model["wire-tap"] = str(self.wire_dir(name))
        cfg = {"version": 2, "server": {"model-cache-mib": 0}, "models": [model]}
        path = out / f"config-{name}.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return path

    def check_wire(self, name):
        if not getattr(self.a, "wire_tap", False):
            return
        try:
            folder = self.wire_dir(name)
            out_resolved = Path(self.a.out).resolve()
            found = []
            saw_file = False
            if folder.is_dir():
                for path in sorted(folder.rglob("*.wire")):
                    if not path.is_file():
                        continue
                    saw_file = True
                    with open(path, encoding="utf-8", errors="replace") as f:
                        first = f.readline().rstrip("\r\n")
                    if first == "# flowtilla wire tap v1" or first.startswith("# flowtilla wire tap v1 "):
                        found.append(path.relative_to(out_resolved).as_posix())
            if found:
                for rel in found:
                    if rel not in self.wire_transcripts:
                        self.wire_transcripts.append(rel)
                if name in self.engines:
                    self.engines[name]["wire"] = {"status": "PASS", "files": found}
                self.record(f"wire:{name}", "-", "-", "PASS", found[0])
            else:
                if name in self.engines:
                    self.engines[name]["wire"] = {"status": "FAIL", "files": []}
                note = "transcript header not recognised" if saw_file else "no transcript written"
                self.record(f"wire:{name}", "-", "-", "FAIL", note)
        except OSError as e:
            if name in self.engines:
                self.engines[name]["wire"] = {"status": "FAIL", "files": []}
            self.record(f"wire:{name}", "-", "-", "FAIL", str(e))
        except Exception as e:
            if name in self.engines:
                self.engines[name]["wire"] = {"status": "FAIL", "files": []}
            self.record(f"wire:{name}", "-", "-", "FAIL", str(e))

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
                    code3, mdata = http_req("GET", f"http://127.0.0.1:{self.a.port}/metrics", timeout=3)
                    if code3 == 200 and metrics_loaded(mdata, self.a.alias):
                        return True
            time.sleep(0.2)
        return False

    def run_engine(self, name, engine):
        self.step = f"start:{name}"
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
            self.check_wire(name)
            return result
        try:
            ready = self.wait_ready(name)
            result["ready"] = ready
            result["log"] = str(log_path)
            if not ready:
                self.record(f"start:{name}", "-", "-", "FAIL", "not ready within timeout")
                self.mark_not_reached(name)
                return result
            self.record(f"start:{name}", "-", "-", "PASS")
            self.probe_engine(name, result)
        finally:
            self.stop_proc()
            log_f.close()
            self.check_wire(name)
        return result

    def mark_not_reached(self, name):
        for key in ("conversation", "tool", "image", "compare", "perf"):
            self.engines[name]["probes"][key] = {"status": "not reached"}
        for key in ("conversation", "tool", "image"):
            self.emit("FAIL", f"{key}:{name}", "not reached")

    def fetch_props(self, name, result):
        code, data = http_req("GET", f"http://127.0.0.1:{self.a.port}/props?model={self.a.alias}",
                              timeout=self.a.request_timeout)
        code_h, health = http_req("GET", f"http://127.0.0.1:{self.a.port}/health",
                                  timeout=self.a.request_timeout)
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
        self.step = f"conversation:{name}"
        self.ensure_reserved()
        session = f"upgrade-canary-{os.getpid()}"
        messages, turns = [], []
        ok = True
        for i in range(3):
            if i == 0:
                content = CONV_LONG_TEXT + "\nTurn 1: remember the number 42."
            else:
                content = f"Turn {i + 1}: remember the number 42."
            messages.append({"role": "user", "content": content})
            code, data = http_req("POST", chat_url(self.a.port),
                                  base_body(self.a.alias, "", 16, messages=messages),
                                  timeout=self.a.request_timeout,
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
        self.step = f"tool:{name}"
        self.ensure_reserved()
        ok, why = True, ""
        detail = {}
        for stream in (False, True):
            body = base_body(self.a.alias, "What is the weather in Paris?", TOOL_MAX_TOKENS, stream=stream,
                             tools=TOOLS, tool_choice="required")
            if stream:
                code, events = http_stream(chat_url(self.a.port), body, timeout=self.a.request_timeout)
                if code != 200:
                    good, why_s, found = False, f"HTTP {code}", None
                elif events is None:
                    good, why_s, found = False, "stream returned no events", None
                else:
                    good, why_s, found = check_tool_answer(None, events)
                finish = stream_summary(events)[2] if events is not None else None
                if not good and code == 200:
                    why_s = tool_fail_reason(why_s, finish)
                detail["streaming"] = {"status": code, "ok": good, "found": found, "finish_reason": finish}
            else:
                code, data = http_req("POST", chat_url(self.a.port), body, timeout=self.a.request_timeout)
                if code != 200:
                    good, why_s, found = False, f"HTTP {code}", None
                elif not isinstance(data, dict):
                    good, why_s, found = False, "non-JSON response", None
                else:
                    good, why_s, found = check_tool_answer(data, None)
                finish = None
                if isinstance(data, dict):
                    choices = data.get("choices") or [{}]
                    finish = choices[0].get("finish_reason") if isinstance(choices[0], dict) else None
                if not good and code == 200:
                    why_s = tool_fail_reason(why_s, finish)
                detail["non_streaming"] = {"status": code, "ok": good, "found": found, "finish_reason": finish}
            if not good:
                ok, why = False, why_s
        result["probes"]["tool"] = {"status": "PASS" if ok else "FAIL", "detail": detail}
        self.emit("PASS" if ok else "FAIL", f"tool:{name}", why)

    def probe_image(self, name, result):
        self.step = f"image:{name}"
        self.ensure_reserved()
        if self.model_vision() == "off":
            note = "vision off (--model-vision off)"
            result["probes"]["image"] = {"status": "SKIP", "why": note}
            self.emit("SKIP", f"image:{name}", note)
            return
        if not result.get("vision_on"):
            if self.a.vision == "auto" and not isinstance(result.get("props", {}).get("modalities"), dict):
                note = "cannot tell whether the model reads images"
            else:
                note = "vision off"
            result["probes"]["image"] = {"status": "SKIP", "why": note}
            self.emit("SKIP", f"image:{name}", note)
            return
        body = {"model": self.a.alias, "temperature": 0, "seed": 1, "max_tokens": 32, "stream": False,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What do you see?"},
                    {"type": "image_url", "image_url": {"url": make_png_b64()}}]}]}
        code, data = http_req("POST", chat_url(self.a.port), body, timeout=self.a.request_timeout)
        content = ""
        if isinstance(data, dict):
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ok = code == 200 and bool(content.strip())
        result["probes"]["image"] = {"status": "PASS" if ok else "FAIL", "status_code": code,
                                     "content": content}
        self.emit("PASS" if ok else "FAIL", f"image:{name}", "" if ok else f"HTTP {code} or empty content")

    def probe_compare(self, name, result):
        self.step = f"compare:{name}"
        self.ensure_reserved()
        rows = []
        ok = True
        for prompt in COMPARE_PROMPTS:
            code, events = http_stream(chat_url(self.a.port),
                                       base_body(self.a.alias, prompt, 48, stream=True,
                                                 stream_options={"include_usage": True}),
                                       timeout=self.a.request_timeout)
            if code != 200:
                rows.append({"prompt": prompt, "status": code, "error": f"HTTP {code}"})
                ok = False
                continue
            if events is None:
                rows.append({"prompt": prompt, "error": "stream returned no events"})
                ok = False
                continue
            err = stream_error(events)
            if err:
                rows.append({"prompt": prompt, "error": err})
                ok = False
                continue
            pt, ct, finish = stream_summary(events)
            rows.append({"prompt": prompt, "prompt_tokens": pt, "completion_tokens": ct,
                         "finish_reason": finish, "event_shape": event_shape(events)})
            if not isinstance(pt, int) or isinstance(pt, bool) or pt <= 0 or not isinstance(finish, str) or not finish:
                ok = False
        result["probes"]["compare"] = {"status": "PASS" if ok else "FAIL", "prompts": rows}
        self.emit("PASS" if ok else "FAIL", f"compare:{name}",
                  "" if ok else "missing finish_reason or prompt_tokens <= 0 or stream error")

    def probe_perf(self, name, result):
        self.step = f"perf:{name}"
        self.ensure_reserved()
        sentence = "The quick brown fox jumps over the lazy dog. "
        requested = max(1, self.a.runs)
        runs = []
        for idx in range(requested):
            nonce = secrets.token_hex(8)
            prompt = f"Unique nonce: {nonce}\n" + sentence * 200
            start = time.monotonic()
            code, events = http_stream(chat_url(self.a.port),
                                       base_body(self.a.alias, prompt, 256, stream=True,
                                                 stream_options={"include_usage": True}),
                                       timeout=self.a.request_timeout)
            if code != 200:
                runs.append({"status": f"HTTP {code}"})
                continue
            if events is None:
                runs.append({"status": "stream returned no events"})
                continue
            err = stream_error(events)
            if err:
                runs.append({"status": err})
                continue
            first = last = None
            pt = ct = None
            for t, obj in events or []:
                if isinstance(obj, dict) and "__error__" not in obj:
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
            if first is None or last is None or not isinstance(pt, int) or isinstance(pt, bool) \
                    or not isinstance(ct, int) or isinstance(ct, bool):
                runs.append({"status": "no timing/usage"})
                continue
            ttft = first - start
            decode_dur = last - first
            if ttft <= 0 or decode_dur <= 0 or ct < 2 or pt <= 0:
                runs.append({"status": "invalid timing"})
                continue
            runs.append({"ttft_s": ttft, "decode_tok_s": (ct - 1) / decode_dur,
                         "prefill_tok_s": pt / ttft,
                         "prompt_tokens": pt, "completion_tokens": ct})
        good = [r for r in runs if "decode_tok_s" in r]
        if good:
            med = {"ttft_s": statistics.median(r["ttft_s"] for r in good),
                   "decode_tok_s": statistics.median(r["decode_tok_s"] for r in good),
                   "prefill_tok_s": statistics.median(r["prefill_tok_s"] for r in good)}
        else:
            med = None
        if len(good) == requested and med is not None:
            result["probes"]["perf"] = {"status": "PASS", "runs": runs, "median": med}
            self.emit("PASS", f"perf:{name}")
        else:
            probe = {"status": "FAIL", "runs": runs}
            if med is not None:
                probe["median"] = med
            result["probes"]["perf"] = probe
            self.emit("FAIL", f"perf:{name}", f"{len(good)}/{requested} timed runs")

    def compare_probe(self, key, check_name):
        cur = self.engines.get("current", {}).get("probes", {}).get(key, {})
        cand = self.engines.get("candidate", {}).get("probes", {}).get(key, {})
        cs, ns = cur.get("status"), cand.get("status")
        if cs == "SKIP" or ns == "SKIP":
            self.record(check_name, str(cs), str(ns), "SKIP", "skipped on an engine")
            return
        if cs in (None, "not reached") or ns in (None, "not reached"):
            engine = "current" if cs in (None, "not reached") else "candidate"
            self.record(check_name, str(cs), str(ns), "FAIL", f"not reached on {engine}")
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
        if self.model_vision() == "off":
            self.record("vision", "-", "-", "SKIP", "vision off")
        else:
            asked = self.model_vision()
            written = MODEL_VISION_CONFIG.get(asked, "dynamic")
            mods = {}
            bad = []
            for eng in ("current", "candidate"):
                props = self.engines.get(eng, {}).get("props")
                if not isinstance(props, dict):
                    bad.append((eng, "missing"))
                    continue
                mods[eng] = props.get("modalities")
                status = props.get("status")
                if not (isinstance(status, int) and not isinstance(status, bool) and 200 <= status < 300) \
                        or not isinstance(mods[eng], dict):
                    bad.append((eng, "missing"))
                elif mods[eng].get("vision") is not True:
                    bad.append((eng, "no-vision"))
            if bad:
                for eng, kind in bad:
                    if kind == "missing":
                        self.record(f"vision:{eng}", "-", "-", "FAIL",
                                    "cannot tell whether the model reads images (/props missing)")
                    else:
                        self.record(f"vision:{eng}", "-", "-", "FAIL",
                                    f"vision was asked (--model-vision {asked}, written as {written}) but the model reports no vision")
            elif mods["current"] == mods["candidate"]:
                self.record("vision", json.dumps(mods["current"], sort_keys=True),
                            json.dumps(mods["candidate"], sort_keys=True), "PASS")
            else:
                self.record("vision", json.dumps(mods["current"], sort_keys=True),
                            json.dumps(mods["candidate"], sort_keys=True), "FAIL", "vision status fields differ")
        self.compare_prompts()
        self.compare_perf()

    def compare_prompts(self):
        cur = self.engines.get("current", {}).get("probes", {}).get("compare", {})
        cand = self.engines.get("candidate", {}).get("probes", {}).get("compare", {})
        if cur.get("status") in (None, "not reached") or cand.get("status") in (None, "not reached") \
                or "prompts" not in cur or "prompts" not in cand:
            engine = "current" if cur.get("status") in (None, "not reached") or "prompts" not in cur else "candidate"
            for i in range(len(COMPARE_PROMPTS)):
                self.record(f"compare:{i + 1}", "-", "-", "FAIL", f"not reached on {engine}")
            return
        if len(cur["prompts"]) != len(cand["prompts"]):
            for i in range(max(len(cur["prompts"]), len(cand["prompts"]))):
                self.record(f"compare:{i + 1}", str(len(cur["prompts"])), str(len(cand["prompts"])),
                            "FAIL", "compare row count differs")
            return
        for i, (c, n) in enumerate(zip(cur["prompts"], cand["prompts"])):
            if c.get("error") or n.get("error") or "status" in c or "status" in n:
                self.record(f"compare:{i + 1}", str(c.get("error") or c.get("status")),
                            str(n.get("error") or n.get("status")), "FAIL", "compare request failed")
            elif c.get("event_shape") != n.get("event_shape"):
                self.record(f"compare:{i + 1}", str(c.get("event_shape")), str(n.get("event_shape")),
                            "FAIL", "event shape differ")
            elif not isinstance(c.get("prompt_tokens"), int) or isinstance(c.get("prompt_tokens"), bool) \
                    or not isinstance(n.get("prompt_tokens"), int) or isinstance(n.get("prompt_tokens"), bool) \
                    or c.get("prompt_tokens", 0) <= 0 or n.get("prompt_tokens", 0) <= 0 \
                    or not isinstance(c.get("finish_reason"), str) or not c.get("finish_reason") \
                    or not isinstance(n.get("finish_reason"), str) or not n.get("finish_reason"):
                self.record(f"compare:{i + 1}", str(c.get("prompt_tokens")), str(n.get("prompt_tokens")),
                            "FAIL", "missing finish_reason or prompt_tokens <= 0")
            elif c.get("event_shape") != n.get("event_shape"):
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
        if "median" not in cur or "median" not in cand or cur.get("status") != "PASS" or cand.get("status") != "PASS":
            engine = "current" if "median" not in cur or cur.get("status") != "PASS" else "candidate"
            for m in ("decode", "prefill", "ttft"):
                self.record(f"perf:{m}", "-", "-", "FAIL", f"not reached on {engine}")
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
                    "runs": self.a.runs, "vision": self.a.vision, "model_vision": self.model_vision(), "dry_run": self.a.dry_run,
                    "skip_smoke": self.a.skip_smoke,
                    "request_timeout": getattr(self.a, "request_timeout", 300.0),
                    "clear_timeout": getattr(self.a, "clear_timeout", 300.0),
                    "min_free_mib": getattr(self.a, "min_free_mib", 80000),
                    "smoke_timeout": getattr(self.a, "smoke_timeout", 1200.0),
                    "release_retry": getattr(self.a, "release_retry", 20.0)},
                  "checks": self.checks, "engines": self.engines}
        if getattr(self.a, "wire_tap", False):
            report["args"]["wire_tap"] = True
            report["wire_transcripts"] = list(self.wire_transcripts)
        if self.error_traceback:
            report["traceback"] = self.error_traceback
        (out / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        lines = ["# Upgrade canary report", "",
                 "| check | current | candidate | result | note |",
                 "|---|---|---|---|---|"]
        for ch in self.checks:
            lines.append(f"| {ch['check']} | {ch['current']} | {ch['candidate']} | {ch['result']} | {ch['note']} |")
        lines += ["", f"Overall: {overall}", ""]
        if getattr(self.a, "wire_tap", False):
            lines += ["Wire transcripts:"] + [f"- {rel}" for rel in self.wire_transcripts] + [""]
        (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    def record_unrun_wire(self):
        if not getattr(self.a, "wire_tap", False):
            return
        checked = {c["check"][5:] for c in self.checks
                   if isinstance(c.get("check"), str) and c["check"].startswith("wire:")}
        for name in ("current", "candidate"):
            if name not in checked:
                self.record(f"wire:{name}", "-", "-", "FAIL", "engine did not run")

    def run(self):
        try:
            Path(self.a.out).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self.record_unrun_wire()
            raise SetupError(f"cannot create --out: {e}")
        try:
            self.step = "reserve"
            self.reserve()
            self.run_smoke()
            self.run_engine("current", self.a.current_engine)
            self.run_engine("candidate", self.a.candidate_engine)
            self.do_compare()
        except SignalInterrupt:
            self.record("interrupted", "-", "-", "FAIL", f"interrupted during {self.step}")
            raise
        finally:
            self.record_unrun_wire()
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
    ap.add_argument("--holder", default=f"flowtilla-upgrade-canary-{os.getpid()}")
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
    ap.add_argument("--model-vision", dest="model_vision", choices=["off", "on", "dynamic"], default=None)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wire-tap", action="store_true")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--clear-timeout", type=float, default=300.0)
    ap.add_argument("--min-free-mib", type=float, default=80000.0)
    ap.add_argument("--request-timeout", type=float, default=300.0)
    ap.add_argument("--smoke-timeout", type=float, default=1200.0)
    ap.add_argument("--release-retry", type=float, default=20.0)
    args = ap.parse_args(argv)
    if args.card is None or args.card < 0:
        ap.error("--card is required and must be >= 0")
    if args.current_engine is None or args.candidate_engine is None or args.pack is None:
        ap.error("--current-engine, --candidate-engine and --pack are required")
    if not (1 <= args.port <= 65535):
        ap.error("--port must be 1-65535")
    if args.threshold < 0 or args.runs < 1 or args.ready_timeout <= 0 or args.clear_timeout <= 0 \
            or args.request_timeout <= 0 or args.smoke_timeout <= 0 or args.release_retry < 0 \
            or args.min_free_mib < 0:
        ap.error("bad --threshold/--runs/--timeouts/--min-free-mib")
    if args.vision == "on" and args.model_vision == "off":
        ap.error("--vision on conflicts with --model-vision off: --vision asks for vision but --model-vision starts the model with vision off")
    if args.vision == "off" and args.model_vision in ("on", "dynamic"):
        ap.error(f"--vision off conflicts with --model-vision {args.model_vision}: --vision off starts the model with vision off but --model-vision asks for vision")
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

def _cleanup_and_report(canary, overall="FAIL"):
    try:
        canary.stop_proc()
    except Exception:
        pass
    try:
        canary.release()
    except Exception:
        pass
    try:
        canary.write_report(overall)
    except Exception:
        pass

def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    canary = Canary(args)
    try:
        return canary.run()
    except SignalInterrupt as e:
        _cleanup_and_report(canary)
        return e.code
    except SetupError as e:
        _cleanup_and_report(canary)
        print(f"setup error: {e}", file=sys.stderr, flush=True)
        return 2
    except Exception:
        canary.error_traceback = traceback.format_exc()
        _cleanup_and_report(canary)
        return 2

if __name__ == "__main__":
    sys.exit(main())
