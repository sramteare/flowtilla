#!/usr/bin/env python3
"""The SH1 shadow's G1 helpers (pass bar §1.3): the coverage table, recorded
kind tags and synthetic request fill.

The coverage table is built from the prepared live config's models and the
pass bar's API surfaces. Recorded requests count first; a cell that is short
of its count (or of a listed kind) is filled with synthetic requests from a
conformance/live-shape template, at most half a cell synthetic except the
error cells. Every synthetic request is marked synthetic in the report.

Python 3 standard library only. No GPU, no live engine, no network beyond
loopback; scratch lives under the driver's ignored logs tree.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import time
from typing import Any

import driver

# --------------------------------------------------------------------------
# Coverage specification (pass bar §1.3)
# --------------------------------------------------------------------------

#: (API surface, minimum matched requests per model, required kinds).
MODEL_SURFACES = {
    "openai-chat": (
        200,
        (
            "streamed",
            "unstreamed",
            "tool-call-one",
            "tool-call-two",
            "tool-call-grammar",
            "reasoning",
            "max-tokens",
            "stop-string",
            "client-cancel",
        ),
    ),
    "openai-completions": (20, ("streamed", "unstreamed")),
    "anthropic-messages": (
        100,
        (
            "streamed",
            "unstreamed",
            "tool-use",
            "tool-result",
            "thinking",
            "stop-sequence",
            "max-tokens",
            "client-cancel",
            "scenario-059-error",
        ),
    ),
    "anthropic-count-tokens": (20, ("with-tools", "without-tools")),
    "responses": (
        100,
        (
            "streamed",
            "unstreamed",
            "function-tool-round-trip",
            "custom-tool",
            "reasoning",
            "previous-response-id",
            "incomplete-stream",
            "post-response-404",
        ),
    ),
}

ERROR_KINDS = (
    "unknown-model",
    "bad-json",
    "missing-messages",
    "get-on-post-only",
    "unknown-v1",
)

SECURITY_KINDS = tuple(
    ["missing-key-" + api for api in MODEL_SURFACES]
    + ["wrong-key-" + api for api in MODEL_SURFACES]
    + [
        "host-not-allowed",
        "cors-allowed",
        "cors-refused",
        "body-over-cap",
        "chunked-body",
    ]
)

ROUTER_ADMIN_ROUTES = (
    "/v1/models",
    "/health",
    "/v1/status",
    "/slots",
    "/v1/cards",
    "/props",
    "/metrics",
    "/tokenize",
    "/detokenize",
    "/apply-template",
    "/v1/load",
    "/v1/unload",
    "/sleep",
    "/wake",
)


def config_models(cfg: dict) -> list[dict]:
    """The configured models in config order: their API alias or default name
    and their model file path. Used for the coverage cells and synthetic fill."""
    out = []
    seen = set()
    for entry in cfg.get("models") or []:
        if not isinstance(entry, dict):
            continue
        model = entry.get("model")
        if not isinstance(model, str) or not model.strip():
            continue
        alias = entry.get("alias")
        if not isinstance(alias, str) or not alias.strip():
            alias = driver.pack_default_name(model)
        if not alias:
            alias = pathlib.Path(model).stem or pathlib.Path(model).name
        alias = str(alias).strip()
        if not alias or alias in seen:
            continue
        seen.add(alias)
        out.append({"alias": alias, "path": model})
    return out


def coverage_spec(models: list[dict]) -> dict:
    """The report's coverage table: cell -> {"min", "kinds",
    "allow_all_synthetic"} for the pass bar's surfaces. Model surfaces get one
    cell per model; the error, security and router/admin cells are not per
    model (their model part is "-")."""
    spec = {}
    for model in models:
        alias = model["alias"]
        for api, (minimum, kinds) in MODEL_SURFACES.items():
            spec[(api, alias)] = {
                "min": minimum,
                "kinds": list(kinds),
                "allow_all_synthetic": False,
            }
    spec[("errors", "-")] = {
        "min": 5 * len(ERROR_KINDS),
        "kinds": list(ERROR_KINDS),
        "allow_all_synthetic": True,
    }
    spec[("security", "-")] = {
        "min": 5 * len(SECURITY_KINDS),
        "kinds": list(SECURITY_KINDS),
        "allow_all_synthetic": False,
    }
    for route in ROUTER_ADMIN_ROUTES:
        spec[(route, "-")] = {
            "min": 20,
            "kinds": ["admin"],
            "allow_all_synthetic": False,
        }
    return spec


# --------------------------------------------------------------------------
# Recorded request kind tags
# --------------------------------------------------------------------------


def _response_text(rec: dict) -> str:
    chunks = rec.get("chunks")
    if not isinstance(chunks, list):
        return ""
    parts = []
    for chunk in chunks:
        if isinstance(chunk, dict):
            raw = chunk.get("text", "")
        elif isinstance(chunk, (list, tuple)) and len(chunk) >= 2:
            raw = chunk[1]
        else:
            raw = chunk
        if not isinstance(raw, str):
            continue
        if rec.get("chunks_b64"):
            try:
                import base64

                raw = base64.b64decode(raw).decode("utf-8", "replace")
            except Exception:
                continue
        parts.append(raw)
    return "".join(parts)


def _response_json_objects(text: str) -> list:
    """JSON values in a plain JSON answer or an SSE stream's data lines."""
    if not text:
        return []
    try:
        value = json.loads(text)
        return [value]
    except ValueError:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            out.append(json.loads(data))
        except ValueError:
            continue
    return out


def _request_json(record) -> dict | None:
    try:
        value = (
            json.loads(record.body.decode("utf-8", "replace")) if record.body else None
        )
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def record_kinds(record) -> set:
    """The pass-bar coverage kinds a recorded (or synthetic) request exhibits.
    Request shape gives the tool/token kinds; the recorded answer text gives
    the finish reasons and response shapes. Never returns or logs a body."""
    kinds = set()
    req = _request_json(record) or {}
    api = record.api
    resp_objs = _response_json_objects(_response_text(record.rec))
    streamed = bool(req.get("stream"))
    if api in ("openai-chat", "openai-completions", "anthropic-messages", "responses"):
        if streamed:
            kinds.add("streamed")
        else:
            kinds.add("unstreamed")
    if api == "anthropic-count-tokens":
        kinds.add(
            "with-tools"
            if isinstance(req.get("tools"), list) and req["tools"]
            else "without-tools"
        )
    if record.rec.get("error") == "client disconnected":
        kinds.add("client-cancel")
    if api == "openai-chat":
        tool_calls = set()
        finish = set()
        reasoning = False
        grammar = bool(req.get("grammar") or req.get("response_format"))
        for obj in resp_objs:
            if not isinstance(obj, dict):
                continue
            for choice in obj.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                msg = choice.get("message") or choice.get("delta") or {}
                if isinstance(msg, dict):
                    if msg.get("reasoning_content") or msg.get("reasoning"):
                        reasoning = True
                    for call in msg.get("tool_calls") or []:
                        if isinstance(call, dict):
                            tool_calls.add(call.get("index", call.get("id", id(call))))
                if choice.get("finish_reason") is not None:
                    finish.add(choice.get("finish_reason"))
        if len(tool_calls) == 1:
            kinds.add("tool-call-one")
        elif len(tool_calls) >= 2:
            kinds.add("tool-call-two")
        if tool_calls and grammar:
            kinds.add("tool-call-grammar")
        if reasoning or req.get("reasoning_effort") or req.get("reasoning"):
            kinds.add("reasoning")
        if "length" in finish:
            kinds.add("max-tokens")
        if "stop" in finish and (req.get("stop") or req.get("stop_sequences")):
            kinds.add("stop-string")
    elif api == "anthropic-messages":
        tools = req.get("tools")
        if isinstance(tools, list) and tools:
            kinds.add("tool-use")
        msgs = req.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list) and any(
                    isinstance(part, dict) and part.get("type") == "tool_result"
                    for part in content
                ):
                    kinds.add("tool-result")
        if req.get("stop_sequences"):
            kinds.add("stop-sequence")
        if req.get("thinking") and req["thinking"].get("type") == "enabled":
            kinds.add("thinking")
        if req.get("max_tokens") is not None:
            kinds.add("max-tokens")
        for obj in resp_objs:
            if not isinstance(obj, dict):
                continue
            typ = obj.get("type")
            if typ in (
                "message_start",
                "message_stop",
                "content_block_start",
                "content_block_delta",
                "message",
            ):
                for key in ("content",):
                    content = obj.get(key)
                    if isinstance(content, list):
                        for block in content:
                            if isinstance(block, dict) and block.get("type") in (
                                "tool_use",
                                "thinking",
                                "redacted_thinking",
                            ):
                                kinds.add(
                                    "tool-use"
                                    if block.get("type") == "tool_use"
                                    else "thinking"
                                )
            if obj.get("stop_reason") == "stop_sequence":
                kinds.add("stop-sequence")
            if (
                obj.get("stop_reason") == "max_tokens"
                or obj.get("stop_reason") == "length"
            ):
                kinds.add("max-tokens")
            if isinstance(obj.get("delta"), dict):
                dtype = obj["delta"].get("type")
                if dtype == "thinking_delta":
                    kinds.add("thinking")
        if record.rec.get("status", 200) >= 400 and record.path_url.startswith(
            "/v1/messages"
        ):
            if record.rec.get("error") != "client disconnected":
                kinds.add("scenario-059-error")
    elif api == "responses":
        tools = req.get("tools")
        if isinstance(tools, list):
            for tool in tools:
                if isinstance(tool, dict):
                    if tool.get("type") == "custom":
                        kinds.add("custom-tool")
                    if tool.get("type") == "function":
                        kinds.add("function-tool-round-trip")
        if req.get("previous_response_id"):
            kinds.add("previous-response-id")
        if req.get("reasoning"):
            kinds.add("reasoning")
        for obj in resp_objs:
            if not isinstance(obj, dict):
                continue
            if (
                obj.get("status") == "incomplete"
                or obj.get("type") == "response.incomplete"
            ):
                kinds.add("incomplete-stream")
            if obj.get("type") == "reasoning":
                kinds.add("reasoning")
        if record.rec.get("status") == 404 and record.path_url.startswith(
            "/v1/responses/"
        ):
            kinds.add("post-response-404")
    return kinds


# --------------------------------------------------------------------------
# Synthetic requests
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SyntheticAsk:
    method: str
    path: str
    body: bytes
    headers: tuple
    include_key: bool = True
    model: str | None = None
    chunked: bool = False


def _json_body(value) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode("utf-8")


def _json_headers() -> tuple:
    return (("Content-Type", "application/json"),)


def _openai_tool(name: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": "shadow tool",
        "parameters": {"type": "object", "properties": {}}}}


def _openai_tools(count: int) -> list:
    return [_openai_tool("shadow_tool_%d" % i) for i in range(1, count + 1)]


def synthetic_ask(
    cell, kind: str, model: str | None, index: int
) -> SyntheticAsk | None:
    """Build one synthetic request for `cell` and `kind` from a conformance /
    live-request shape. Returns None when this driver cannot synthesize that
    kind (the report then fails the missing kind honestly, never marks a
    same-shaped request as the missing kind)."""
    prompt = "shadow synthetic %s %d" % (kind, index)
    alias = model or "basalt"
    if cell[0] == "errors":
        if kind == "unknown-model":
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                _json_body(
                    {
                        "model": "shadow-no-such-model",
                        "messages": [{"role": "user", "content": prompt}],
                    }
                ),
                _json_headers(),
            )
        if kind == "bad-json":
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                b"{not json " + str(index).encode() + b"}",
                _json_headers(),
            )
        if kind == "missing-messages":
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                _json_body({"model": alias}),
                _json_headers(),
            )
        if kind == "get-on-post-only":
            return SyntheticAsk("GET", "/v1/chat/completions", b"", ())
        if kind == "unknown-v1":
            return SyntheticAsk("GET", "/v1/shadow-unknown-%d" % index, b"", ())
        return None
    if cell[0] == "security":
        path_for_api = {
            "openai-chat": "/v1/chat/completions",
            "openai-completions": "/v1/completions",
            "anthropic-messages": "/v1/messages",
            "anthropic-count-tokens": "/v1/messages/count_tokens",
            "responses": "/v1/responses",
        }
        if kind.startswith("missing-key-") or kind.startswith("wrong-key-"):
            api = kind.split("-key-", 1)[1]
            path = path_for_api.get(api)
            if path is None:
                return None
            body = {"model": alias, "messages": [{"role": "user", "content": prompt}]}
            if api == "anthropic-count-tokens":
                body = {
                    "model": alias,
                    "messages": [{"role": "user", "content": prompt}],
                }
            elif api == "responses":
                body = {"model": alias, "input": prompt}
            elif api == "openai-completions":
                body = {"model": alias, "prompt": prompt}
            headers = _json_headers()
            if kind.startswith("wrong-key-"):
                headers = headers + (("Authorization", "Bearer shadow-wrong-key-0000"),)
            return SyntheticAsk(
                "POST",
                path,
                _json_body(body),
                headers,
                include_key=not kind.startswith(("wrong-key-", "missing-key-")),
                model=alias,
            )
        if kind == "host-not-allowed":
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                _json_body(
                    {"model": alias, "messages": [{"role": "user", "content": prompt}]}
                ),
                _json_headers() + (("Host", "shadow.invalid"),),
                model=alias,
            )
        if kind in ("cors-allowed", "cors-refused"):
            origin = (
                "http://localhost"
                if kind == "cors-allowed"
                else "http://shadow.invalid"
            )
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                _json_body(
                    {"model": alias, "messages": [{"role": "user", "content": prompt}]}
                ),
                _json_headers() + (("Origin", origin),),
                model=alias,
            )
        if kind == "body-over-cap":
            # A body past the configured payload cap: a repeated JSON filler
            # small enough to stay bounded in memory (the cap is below this).
            filler = b"x" * (33 << 20)
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                b'{"model":"'
                + alias.encode()
                + b'","messages":[],"x":"'
                + filler
                + b'"}',
                _json_headers(),
                model=alias,
            )
        if kind == "chunked-body":
            body = {"model": alias,
                    "messages": [{"role": "user", "content": prompt}]}
            return SyntheticAsk("POST", "/v1/chat/completions",
                                _json_body(body), _json_headers(),
                                model=alias, chunked=True)
        return None
    if cell[0] in ROUTER_ADMIN_ROUTES:
        route = cell[0]
        headers = _json_headers()
        marker = (("X-Shadow-Request", str(index)),)
        if route in ("/v1/load", "/v1/unload"):
            return SyntheticAsk(
                "POST",
                route,
                _json_body({"model": alias}),
                headers + marker,
                model=alias,
            )
        if route in ("/sleep", "/wake"):
            return SyntheticAsk("POST", route, b"{}", headers + marker, model=alias)
        if route in ("/tokenize", "/detokenize", "/apply-template"):
            body = {
                "model": alias,
                "text": prompt,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
            }
            return SyntheticAsk(
                "POST", route, _json_body(body), headers + marker, model=alias
            )
        if route == "/v1/cards":
            return SyntheticAsk("GET", route, b"", marker, model=alias)
        return SyntheticAsk("GET", route, b"", marker, model=alias)
    api = cell[0]
    if api == "openai-chat":
        body = {"model": alias, "messages": [{"role": "user", "content": prompt}]}
        path = "/v1/chat/completions"
        if kind == "streamed":
            body["stream"] = True
        elif kind == "unstreamed":
            body["stream"] = False
        elif kind == "tool-call-one":
            body["tools"] = _openai_tools(1)
            body["messages"] = [{"role": "user", "content": "call one tool"}]
        elif kind == "tool-call-two":
            body["tools"] = _openai_tools(2)
            body["messages"] = [{"role": "user", "content": "call two tools"}]
        elif kind == "tool-call-grammar":
            body["tools"] = _openai_tools(1)
            body["tool_choice"] = "required"
            body["response_format"] = {"type": "text"}
        elif kind == "reasoning":
            body["reasoning_effort"] = "high"
        elif kind == "max-tokens":
            body["max_tokens"] = 1
        elif kind == "stop-string":
            body["stop"] = ["\n"]
        else:
            return None
        return SyntheticAsk(
            "POST", path, _json_body(body), _json_headers(), model=alias
        )
    if api == "openai-completions":
        body = {"model": alias, "prompt": prompt}
        if kind == "streamed":
            body["stream"] = True
        elif kind == "unstreamed":
            body["stream"] = False
        else:
            return None
        return SyntheticAsk(
            "POST", "/v1/completions", _json_body(body), _json_headers(), model=alias
        )
    if api == "anthropic-messages":
        body = {
            "model": alias,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": prompt}],
        }
        if kind == "streamed":
            body["stream"] = True
        elif kind == "unstreamed":
            body["stream"] = False
        elif kind == "tool-use":
            body["tools"] = [
                {
                    "name": "shadow_tool",
                    "description": "tool",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ]
            body["messages"] = [{"role": "user", "content": "use the tool"}]
        elif kind == "tool-result":
            body["messages"] = [
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_shadow",
                            "name": "shadow_tool",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_shadow",
                            "content": "ok",
                        }
                    ],
                },
            ]
        elif kind == "thinking":
            body["max_tokens"] = 2048
            body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        elif kind == "stop-sequence":
            body["stop_sequences"] = ["mock"]
        elif kind == "max-tokens":
            body["max_tokens"] = 16
        elif kind == "scenario-059-error":
            body = {"model": alias}
        else:
            return None
        return SyntheticAsk(
            "POST", "/v1/messages", _json_body(body), _json_headers(), model=alias
        )
    if api == "anthropic-count-tokens":
        body = {"model": alias, "messages": [{"role": "user", "content": prompt}]}
        if kind == "with-tools":
            body["tools"] = [
                {
                    "name": "shadow_tool",
                    "description": "tool",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ]
        elif kind == "without-tools":
            pass
        else:
            return None
        return SyntheticAsk(
            "POST",
            "/v1/messages/count_tokens",
            _json_body(body),
            _json_headers(),
            model=alias,
        )
    if api == "responses":
        body = {"model": alias, "input": prompt}
        path = "/v1/responses"
        if kind == "streamed":
            body["stream"] = True
        elif kind == "unstreamed":
            body["stream"] = False
        elif kind == "function-tool-round-trip":
            body["input"] = [
                {"role": "user", "content": prompt},
                {
                    "type": "function_call_output",
                    "call_id": "call_shadow",
                    "output": "ok",
                },
            ]
            body["tools"] = [
                {
                    "type": "function",
                    "name": "shadow_tool",
                    "description": "tool",
                    "parameters": {"type": "object", "properties": {}},
                }
            ]
        elif kind == "custom-tool":
            body["tools"] = [
                {
                    "type": "custom",
                    "name": "shadow_custom",
                    "description": "custom tool",
                }
            ]
        elif kind == "reasoning":
            body["reasoning"] = {"effort": "high"}
        elif kind == "previous-response-id":
            body["previous_response_id"] = "resp_shadow"
        elif kind == "incomplete-stream":
            body["stream"] = True
            body["max_output_tokens"] = 1
        elif kind == "post-response-404":
            return SyntheticAsk(
                "POST", "/v1/responses/resp_shadow", b"{}", _json_headers(), model=None
            )
        else:
            return None
        return SyntheticAsk(
            "POST", path, _json_body(body), _json_headers(), model=alias
        )
    return None


_lineno_counter = 1000000


def synthetic_record(
    cell, kind: str, model: str | None, index: int, api_key: str | None
):
    """One synthetic Record for `session.replay_one`: unique id, the cell
    override and the synthetic flag; never a vision or admin-lookalike."""
    global _lineno_counter
    ask = synthetic_ask(cell, kind, model, index)
    if ask is None:
        return None, None
    _lineno_counter += 1
    lineno = _lineno_counter
    headers = list(ask.headers)
    if ask.include_key and api_key:
        headers.append(("Authorization", "Bearer " + api_key))
    # no recorded auth headers are resent; the builder's headers are literal
    body = ask.body
    rec = {
        "v": 1,
        "id": "syn-%d" % lineno,
        "method": ask.method,
        "path": ask.path,
        "req_headers": headers,
        "req_body": body.decode("utf-8", "replace"),
        "req_body_b64": False,
    }
    record = driver.Record(
        path="synthetic",
        lineno=lineno,
        rec=rec,
        start=None,
        offset=None,
        method=ask.method,
        path_url=ask.path,
        headers=headers,
        body=body,
        is_vision=False,
        model=ask.model,
        api=driver.api_for_path(ask.path),
        kind=kind,
        admin=driver.is_admin(ask.method, ask.path),
        synthetic=True,
        cell_override=cell,
        chunked=ask.chunked,
    )
    return record, kind


def fill_coverage(session, spec: dict, report, models: list[dict]) -> int:
    """Fill each coverage cell's shortfall and missing kinds with synthetic
    requests replayed through the session; returns the number attempted. The
    pass bar's half-synthetic rule is enforced before each attempt (except
    the error cells, which may be all synthetic, and cells whose recorded
    half leaves room)."""
    default_model = models[0]["alias"] if models else None
    attempted = 0
    for cell, entry in spec.items():
        kinds = list(entry.get("kinds") or [])
        max_attempts = 0
        if entry.get("allow_all_synthetic"):
            counts = report.report.cell_counts(cell)
            hint = max(
                entry["min"] - counts["matched"],
                len([k for k in kinds if k not in counts["kinds"]]),
            )
            max_attempts = max(0, hint) + len(kinds) + 4
        else:
            counts = report.report.cell_counts(cell)
            # S_total <= recorded_matched (the half-synthetic rule).
            recorded = counts["matched"] - counts["synthetic"]
            allowance = max(0, recorded - counts["synthetic"])
            needed = max(0, entry["min"] - counts["matched"])
            missing = len([k for k in kinds if k not in counts["kinds"]])
            max_attempts = min(allowance, needed + missing + 2)
        for attempt in range(max_attempts):
            counts = report.report.cell_counts(cell)
            if not entry.get("allow_all_synthetic"):
                recorded = counts["matched"] - counts["synthetic"]
                if counts["synthetic"] >= recorded:
                    break
            missing = [k for k in kinds if k not in counts["kinds"]]
            if missing:
                kind = missing[0]
            elif counts["matched"] < entry["min"]:
                kind = kinds[attempt % len(kinds)] if kinds else "admin"
            else:
                break
            model = cell[1] if cell[1] != "-" else default_model
            record, _ = synthetic_record(cell, kind, model, attempt, session.api_key)
            if record is None:
                # This driver cannot synthesize the missing kind; do not fake a
                # different shape under its label (the verdict stays honest).
                break
            attempted += 1
            session.replay_one(record)
    return attempted


# --------------------------------------------------------------------------
# Scripted rows (pass bar §1.3): router behaviour the recording rarely shows
# --------------------------------------------------------------------------

SCRIPTED_ROWS = (
    "load-makes-room",
    "ram-guard-refusal",
    "card-hold-wait",
    "wake-from-sleep",
    "idle-unload",
    "engine-death-mid-stream",
    "conversation-cache-sleep-wake",
    "conversation-cache-restart",
)


def _load_wrapper_state():
    """Load wrapper/state.py under a unique module name (its locked atomic
    writer is what the driver and the wrappers share)."""
    import importlib.util
    import sys
    path = driver.HERE / "wrapper" / "state.py"
    name = "shadow_g1_state"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ScriptedRunner:
    """Drive the pass-bar scripted rows against the two already-running
    routers and their fake hardware, counting each run in the report's
    scripted-row table. Every operation is compared on both sides: answers,
    snapshots and the engine-stream windows since the operation began. The
    hardware helpers mutate each router's own state document (preserving its
    engine list) and rewrite the namespace-mounted /proc/meminfo in place."""

    def __init__(self, session, *, models: list[dict], hw_states: dict,
                 meminfo, base_state: dict, idle_unload: float | None = None,
                 runs: int = 5, quiet: float | None = None):
        self.session = session
        self.report = session.report
        self.models = list(models)
        self.hw_states = dict(hw_states)
        self.meminfo = pathlib.Path(meminfo)
        self.base_state = json.loads(json.dumps(base_state))
        self.idle_unload = idle_unload
        self.runs = max(1, int(runs))
        self.quiet = session.quiet if quiet is None else quiet
        self._state = _load_wrapper_state()
        self._seq = 0

    # -- hardware -----------------------------------------------------------
    def _mutate_states(self, mutate) -> None:
        for path in self.hw_states.values():
            with self._state.state_lock(str(path)):
                doc = self._state.read_state(str(path))
                mutate(doc)
                self._state.write_atomic(str(path), doc)

    def _restore_hardware(self) -> None:
        base = self.base_state
        cards = base.get("cards", [])
        outside = base.get("outside", [])
        ram = base.get("ram", {})

        def mutate(doc):
            for current, original in zip(doc.get("cards", []), cards):
                if "total_mib" in original:
                    current["total_mib"] = original["total_mib"]
            doc["outside"] = json.loads(json.dumps(outside))
            doc["ram"] = json.loads(json.dumps(ram))

        self._mutate_states(mutate)
        try:
            driver.runtime.rewrite_meminfo(self.meminfo, ram)
        except (OSError, ValueError):
            pass

    def _set_card_totals(self, totals: list) -> None:
        def mutate(doc):
            for index, card in enumerate(doc.get("cards", [])):
                total = totals[index] if index < len(totals) else 0
                card["total_mib"] = int(total)

        self._mutate_states(mutate)

    def _set_ram(self, available_kib: int) -> None:
        ram = json.loads(json.dumps(self.base_state.get("ram", {})))
        for field in ("MemAvailable", "MemFree"):
            ram[field] = max(0, int(available_kib))
        self._mutate_states(lambda doc: doc.__setitem__("ram", dict(ram)))
        driver.runtime.rewrite_meminfo(self.meminfo, ram)

    def _wait_quiet(self) -> None:
        driver.wait_quiet_streams(self.session._stream_handles(), self.quiet)

    # -- requests -----------------------------------------------------------
    def _record(self, method: str, path: str, body=None, model: str | None = None):
        self._seq += 1
        if body is None:
            raw = b""
        elif isinstance(body, bytes):
            raw = body
        else:
            raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers = []
        if raw or method == "POST":
            headers.append(("Content-Type", "application/json"))
        headers = driver.build_request_headers(headers, self.session.api_key)
        rec = {"v": 1, "id": "script-%d" % self._seq, "method": method,
               "path": path, "req_headers": headers,
               "req_body": raw.decode("utf-8", "replace"), "req_body_b64": False}
        return driver.Record(
            path="scripted", lineno=self._seq, rec=rec, start=None, offset=None,
            method=method, path_url=path, headers=headers, body=raw,
            is_vision=False, model=model, api=driver.api_for_path(path),
            kind="scripted", admin=driver.is_admin(method, path),
            cell_override=("scripted", "row"))

    def _finish_active(self, active, event: str, ref_before: dict,
                       flow_before: dict, arrival: bool = True) -> list:
        """Finish one launched request: optionally compare its arrival
        snapshot/stream window, release its own token(s), join its answers,
        then compare the post-completion snapshot, answers and stream window."""
        session = self.session
        mismatches = []
        cell = active["cell"]
        active["event"] = event
        if arrival and any(active["held"].values()):
            driver.wait_quiet_streams(session._stream_handles(active["handles"].values()),
                                      session.quiet)
            mismatches.extend(session._event_snapshot(cell, event))
            mismatches.extend(session._compare_event_streams(
                ref_before, flow_before, cell, event))
            ref_before = session._engine_marks(session.reference)
            flow_before = session._engine_marks(session.flowtilla)

        for side, server in (("reference", session.reference),
                             ("flowtilla", session.flowtilla)):
            handle = active["handles"][side]
            token = active["holds"][side]
            if handle is None or token is None:
                continue
            error, _ = server.release_token(handle, token)
            if error:
                mismatches.append(compare_mismatch(
                    "control", cell, event, side, "release failed: %s" % error))

        for thread in active["threads"]:
            thread.join(timeout=session.timeout)
        ref_answer = active["boxes"]["reference"].get(
            "answer", driver.Response(status=0, error="no answer"))
        flow_answer = active["boxes"]["flowtilla"].get(
            "answer", driver.Response(status=0, error="no answer"))
        driver.wait_quiet_streams(session._stream_handles(active["handles"].values()),
                                  session.quiet)
        mismatches.extend(session._event_snapshot(cell, "%s:done" % event))
        mismatches.extend(session._answer_only(active, ref_answer, flow_answer))
        mismatches.extend(session._compare_event_streams(
            ref_before, flow_before, cell, "%s:done" % event))
        return mismatches

    def _exchange(self, method: str, path: str, body=None, model: str | None = None,
                  event: str = "script", expected_status=None,
                  expect_refusal: bool = False):
        session = self.session
        record = self._record(method, path, body, model)
        ref_before = session._engine_marks(session.reference)
        flow_before = session._engine_marks(session.flowtilla)
        active = session._launch_concurrent(record)
        active["cell"] = ("scripted", "row")
        active["event"] = event
        mismatches = self._finish_active(active, event, ref_before, flow_before)
        ref_answer = active["boxes"]["reference"].get(
            "answer", driver.Response(status=0, error="no answer"))
        flow_answer = active["boxes"]["flowtilla"].get(
            "answer", driver.Response(status=0, error="no answer"))
        if expected_status is not None:
            for side, answer in (("reference", ref_answer), ("flowtilla", flow_answer)):
                if answer.status not in expected_status:
                    mismatches.append(compare_mismatch(
                        "scripted-expect", ("scripted", "row"), event, side,
                        "answered %s; expected %s" % (answer.status,
                                                       sorted(expected_status))))
        if expect_refusal:
            for side, answer in (("reference", ref_answer), ("flowtilla", flow_answer)):
                if answer.status == 200:
                    mismatches.append(compare_mismatch(
                        "scripted-expect", ("scripted", "row"), event, side,
                        "answered 200 where the RAM guard should refuse"))
        return mismatches

    # -- helpers ------------------------------------------------------------
    def _models(self):
        return [m["alias"] for m in self.models]

    def _unload_all(self) -> None:
        for alias in self._models():
            self._exchange("POST", "/v1/unload", {"model": alias}, model=alias,
                           event="script:cleanup-unload")
        self._wait_quiet()

    def _load(self, alias: str, event: str) -> list:
        return self._exchange("POST", "/v1/load", {"model": alias}, model=alias,
                              event=event, expected_status=(200,))

    def _chat(self, alias: str, text: str, *, stream: bool, session_id=None):
        body = {"model": alias, "stream": stream,
                "messages": [{"role": "user", "content": text}]}
        if session_id is not None:
            body["session_id"] = session_id
        return body

    def _start_reset(self) -> list:
        mismatches = []
        self._restore_hardware()
        try:
            self._unload_all()
        except Exception as exc:  # cleanup is best-effort; rows report their own checks
            mismatches.append(compare_mismatch(
                "scripted-setup", ("scripted", "row"), "script:reset", "both",
                "reset failed: %s" % driver.scrub(str(exc), self.session.api_key)))
        return mismatches

    def _need_models(self, count: int, row: str):
        if len(self.models) < count:
            return compare_mismatch(
                "scripted-setup", ("scripted", row), "script:" + row, "both",
                "the config names %d model(s); this row needs %d"
                % (len(self.models), count))
        return None

    # -- the rows -----------------------------------------------------------
    def _row_load_makes_room(self) -> list:
        missing = self._need_models(2, "load-makes-room")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        first, second = self.models[0]["alias"], self.models[1]["alias"]
        claim = int(self.base_state.get("engine_claim_mib", 4096) or 4096)
        # One card has room for one engine claim; the other has none. Asking
        # for the second model must park or unload the first to make room.
        self._set_card_totals([claim + max(1, claim // 4), 0])
        mismatches += self._load(first, "script:load-first")
        mismatches += self._load(second, "script:load-second")
        self._wait_quiet()
        mismatches += self.session._event_snapshot(
            ("scripted", "load-makes-room"), "script:load-makes-room:settled")
        return mismatches

    def _row_ram_guard_refusal(self) -> list:
        missing = self._need_models(1, "ram-guard-refusal")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        self._set_ram(512)
        mismatches += self._exchange("POST", "/v1/load", {"model": alias},
                                     model=alias, event="script:ram-load",
                                     expect_refusal=True)
        # A refusal means neither router answered 200; both sides are compared
        # by _exchange and this checks the row actually exercised the guard.
        # (The status is read from the same stored answers _finish_active saw.)
        self._restore_hardware()
        return mismatches

    def _row_card_hold_wait(self) -> list:
        missing = self._need_models(1, "card-hold-wait")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        mismatches += self._load(alias, "script:card-load")
        session = self.session
        # Hold a generation at its first token, then ask for the card while
        # the model is busy; the hold request runs concurrently with it.
        ref_before = session._engine_marks(session.reference)
        flow_before = session._engine_marks(session.flowtilla)
        chat = self._record("POST", "/v1/chat/completions",
                            self._chat(alias, "busy card", stream=True), model=alias)
        active = session._launch_concurrent(chat)
        active["cell"] = ("scripted", "card-hold-wait")
        active["event"] = "script:card-hold-busy"
        card_word = (self.base_state.get("cards") or [{}])[0].get("smi", 0)
        cards_rec = self._record("POST", "/v1/cards",
                                 {"reserve": [card_word], "holder": "shadow-hold"}, model=None)
        card_active = session._launch_concurrent(cards_rec)
        card_active["cell"] = ("scripted", "card-hold-wait")
        card_active["event"] = "script:card-reserve"
        time.sleep(min(0.2, session.quiet))
        mismatches += self._finish_active(active, "script:card-hold-busy",
                                          ref_before, flow_before)
        # The reserve request may have completed while the chat was held or
        # after its release; join it and compare its answer/snapshot window.
        for thread in card_active["threads"]:
            thread.join(timeout=session.timeout)
        card_ref = card_active["boxes"]["reference"].get(
            "answer", driver.Response(status=0, error="no answer"))
        card_flow = card_active["boxes"]["flowtilla"].get(
            "answer", driver.Response(status=0, error="no answer"))
        driver.wait_quiet_streams(session._stream_handles(), session.quiet)
        mismatches += session._event_snapshot(card_active["cell"],
                                              "script:card-reserve:done")
        mismatches += session._answer_only(card_active, card_ref, card_flow)
        for side, answer in (("reference", card_ref), ("flowtilla", card_flow)):
            if answer.status != 200:
                mismatches.append(compare_mismatch(
                    "scripted-expect", ("scripted", "card-hold-wait"),
                    "script:card-reserve", side,
                    "card reserve answered %s; expected a granted hold" % answer.status))
        # Release the card hold for the next row; a 200 or already-free answer
        # is only a comparison, never a hidden match.
        mismatches += self._exchange(
            "POST", "/v1/cards", {"release": [card_word], "holder": "shadow-hold"},
            model=None, event="script:card-release")
        return mismatches

    def _row_wake_from_sleep(self) -> list:
        missing = self._need_models(1, "wake-from-sleep")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        mismatches += self._load(alias, "script:wake-load")
        mismatches += self._exchange("POST", "/sleep", {}, model=alias,
                                     event="script:sleep", expected_status=(200,))
        mismatches += self._exchange("POST", "/wake", {}, model=alias,
                                     event="script:wake", expected_status=(200,))
        return mismatches

    def _row_idle_unload(self) -> list:
        missing = self._need_models(1, "idle-unload")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        mismatches += self._load(alias, "script:idle-load")
        timer = self.idle_unload if self.idle_unload is not None else 2.0
        time.sleep(max(0.1, timer + max(0.5, self.quiet * 2)))
        self._wait_quiet()
        # The row is only counted when the model's engine is gone on both
        # sides after the shortened idle timer; a still-running engine means
        # the row did not exercise an idle unload.
        model_path = self.session.model_map.path_for(alias) if self.session.model_map else None
        ref_left = self.session.reference.engines_for_path(model_path)
        flow_left = self.session.flowtilla.engines_for_path(model_path)
        if ref_left:
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "idle-unload"), "script:idle-unload",
                "reference", "the engine was still registered after the idle timer"))
        if flow_left:
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "idle-unload"), "script:idle-unload",
                "flowtilla", "the engine was still registered after the idle timer"))
        mismatches += self.session._event_snapshot(
            ("scripted", "idle-unload"), "script:idle-unload:settled")
        return mismatches

    def _row_engine_death_midstream(self) -> list:
        missing = self._need_models(1, "engine-death-midstream")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        session = self.session
        ref_before = session._engine_marks(session.reference)
        flow_before = session._engine_marks(session.flowtilla)
        chat = self._record("POST", "/v1/chat/completions",
                            self._chat(alias, "die mid stream", stream=True), model=alias)
        active = session._launch_concurrent(chat)
        active["cell"] = ("scripted", "engine-death-midstream")
        active["event"] = "script:engine-death"
        if active["handles"]["reference"] is None or active["handles"]["flowtilla"] is None:
            mismatches.append(compare_mismatch(
                "scripted-setup", active["cell"], active["event"], "both",
                "no engine was running at the held first token"))
        for side, server in (("reference", session.reference),
                             ("flowtilla", session.flowtilla)):
            handle = active["handles"][side]
            if handle is None:
                continue
            try:
                driver.control_call(handle.control_sock, "KILL")
            except driver.DriverError as exc:
                mismatches.append(compare_mismatch(
                    "control", active["cell"], active["event"], side,
                    "could not kill the fake engine: %s"
                    % driver.scrub(str(exc), session.api_key)))
        # The engine is dead: no release token can be used. Comparing the
        # answers, snapshots and engine-stream window still proves both
        # routers saw the same death at the same event.
        for thread in active["threads"]:
            thread.join(timeout=session.timeout)
        ref_answer = active["boxes"]["reference"].get(
            "answer", driver.Response(status=0, error="no answer"))
        flow_answer = active["boxes"]["flowtilla"].get(
            "answer", driver.Response(status=0, error="no answer"))
        driver.wait_quiet_streams(session._stream_handles(), session.quiet)
        mismatches += session._event_snapshot(active["cell"], "script:engine-death:done")
        mismatches += session._answer_only(active, ref_answer, flow_answer)
        mismatches += session._compare_event_streams(
            ref_before, flow_before, active["cell"], "script:engine-death:done")
        return mismatches

    def _row_conversation_cache(self, row: str, *, sleep_wake: bool) -> list:
        missing = self._need_models(1, row)
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        mismatches += self._load(alias, "script:%s-load" % row)
        session_id = "shadow-%s" % row
        mismatches += self._exchange(
            "POST", "/v1/chat/completions",
            self._chat(alias, "first turn", stream=False, session_id=session_id),
            model=alias, event="script:%s-first" % row, expected_status=(200,))
        if sleep_wake:
            mismatches += self._exchange("POST", "/sleep", {}, model=alias,
                                         event="script:%s-sleep" % row,
                                         expected_status=(200,))
            mismatches += self._exchange("POST", "/wake", {}, model=alias,
                                         event="script:%s-wake" % row,
                                         expected_status=(200,))
        else:
            mismatches += self._exchange("POST", "/v1/unload", {"model": alias},
                                         model=alias, event="script:%s-unload" % row)
            mismatches += self._load(alias, "script:%s-reload" % row)
        mismatches += self._exchange(
            "POST", "/v1/chat/completions",
            self._chat(alias, "continued turn", stream=False, session_id=session_id),
            model=alias, event="script:%s-continued" % row, expected_status=(200,))
        return mismatches

    def _row_conversation_cache_sleep_wake(self) -> list:
        return self._row_conversation_cache("conversation-cache-sleep-wake",
                                            sleep_wake=True)

    def _row_conversation_cache_restart(self) -> list:
        return self._row_conversation_cache("conversation-cache-restart",
                                            sleep_wake=False)

    # -- the run ------------------------------------------------------------
    def run(self, rows=None) -> dict:
        """Run each scripted row `runs` times; add its matched/run counts and
        mismatches (scoped to the scripted row) to the report."""
        wanted = tuple(SCRIPTED_ROWS if rows is None else rows)
        counts = {}
        for row in wanted:
            handler = getattr(self, "_row_" + row.replace("-", "_"))
            matched = 0
            for _ in range(self.runs):
                try:
                    mismatches = handler()
                except Exception as exc:
                    mismatches = [compare_mismatch(
                        "scripted-error", ("scripted", row), "script:" + row,
                        "both", driver.scrub("%s: %s" % (type(exc).__name__, exc),
                                             self.session.api_key))]
                ok = not mismatches
                matched += 1 if ok else 0
                self.report.add_scripted_row(row, matched=1 if ok else 0, runs=1)
                for mismatch in mismatches:
                    self.report.add_mismatch(mismatch, scripted_row=row)
            counts[row] = {"matched": matched, "runs": self.runs}
        return counts


def compare_mismatch(kind, cell, event, side, detail):
    """A structured mismatch for the scripted runner (same class the replay
    comparison uses; the detail never includes a body or key)."""
    import compare
    return compare.Mismatch(kind, cell, event, side, detail)
