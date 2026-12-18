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
        "kind_min": 5,
        "allow_all_synthetic": True,
    }
    spec[("security", "-")] = {
        "min": 5 * len(SECURITY_KINDS),
        "kinds": list(SECURITY_KINDS),
        "kind_min": 5,
        "allow_all_synthetic": False,
    }
    for route in ROUTER_ADMIN_ROUTES:
        spec[(route, "-")] = {
            "min": 20,
            "kinds": ["admin"],
            "allow_all_synthetic": False,
        }
    return spec


def server_context(cfg: dict) -> dict:
    """Values the synthetic security/admin requests must use to exercise the
    real configured limits (parser-compatible names in the config's ``server``
    section: cors-origin, allowed-host, max-payload-mib)."""
    server = cfg.get("server") if isinstance(cfg, dict) else None
    if not isinstance(server, dict):
        server = {}

    def one(key, default):
        value = server.get(key)
        if value is None:
            return default
        if isinstance(value, list):
            return value[0] if value else default
        return value

    cors = server.get("cors-origin")
    if isinstance(cors, str):
        cors = [cors]
    if not isinstance(cors, list):
        cors = []
    hosts = server.get("allowed-host")
    if isinstance(hosts, str):
        hosts = [hosts]
    if not isinstance(hosts, list):
        hosts = []
    payload = one("max-payload-mib", 256)
    try:
        payload = max(1, int(payload))
    except (TypeError, ValueError):
        payload = 256
    return {"cors_origins": [str(x) for x in cors],
            "allowed_hosts": [str(x) for x in hosts],
            "max_payload_mib": payload}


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


def _walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk_dicts(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk_dicts(item)


def _contains_type(value, names) -> bool:
    return any(isinstance(item, dict) and item.get("type") in names
               for item in _walk_dicts(value))


def _header_pairs(record, response=None, response_side=True):
    if response is not None and response_side:
        try:
            return list(response.headers or ())
        except Exception:
            return []
    raw = record.rec.get("resp_headers") if response_side else record.rec.get("req_headers")
    return list(raw or ())


def _request_headers(record):
    raw = record.rec.get("req_headers")
    if isinstance(raw, list):
        return raw
    return list(record.headers or ())


def _header_value(pairs, name):
    lname = name.lower()
    for item in pairs or ():
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        if str(item[0]).lower() == lname:
            return item[1]
    return None


def _request_parse(record):
    """(object or {}, parse_ok, raw text). Empty bodies are a valid empty
    object; a non-empty body that is not JSON is parse_ok False."""
    raw = record.body or b""
    if not raw:
        return {}, True, ""
    text = raw.decode("utf-8", "replace")
    try:
        value = json.loads(text)
    except ValueError:
        return {}, False, text
    return (value if isinstance(value, dict) else {}), True, text


def _response_view(record, response=None):
    if response is not None:
        text = response.body or ""
        try:
            text = text.decode("utf-8", "replace") if isinstance(text, bytes) else str(text)
        except Exception:
            text = ""
        headers = list(response.headers or ())
        return response.status, headers, text, response.error
    rec = record.rec
    text = _response_text(rec)
    headers = list(rec.get("resp_headers") or ())
    return rec.get("status", 200), headers, text, rec.get("error")


def _has_grammar(req: dict) -> bool:
    if req.get("grammar") or req.get("grammar_schema"):
        return True
    fmt = req.get("response_format")
    if isinstance(fmt, dict):
        if fmt.get("type") in ("json_schema", "json_object"):
            return True
        schema = fmt.get("json_schema")
        if isinstance(schema, dict) and schema.get("strict") is True:
            return True
    tools = req.get("tools")
    if isinstance(tools, list):
        for tool in tools:
            if isinstance(tool, dict):
                if tool.get("strict") is True:
                    return True
                fn = tool.get("function")
                if isinstance(fn, dict) and fn.get("strict") is True:
                    return True
    return False


def _openai_tool_calls(resp_objs) -> int:
    calls = set()
    fallback = 0
    for obj in resp_objs:
        if not isinstance(obj, dict):
            continue
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message") or choice.get("delta") or {}
            if not isinstance(msg, dict):
                continue
            for call in msg.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                key = call.get("index")
                if not isinstance(key, int):
                    key = call.get("id")
                if key is None:
                    fallback += 1
                    key = ("anon", fallback)
                calls.add(key)
    return len(calls)


def _finish_reasons(resp_objs) -> set:
    out = set()
    for obj in resp_objs:
        if not isinstance(obj, dict):
            continue
        for choice in obj.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                out.add(choice["finish_reason"])
    return out


def _anthropic_stop_reasons(resp_objs) -> set:
    out = set()
    for obj in resp_objs:
        if isinstance(obj, dict):
            value = obj.get("stop_reason")
            if isinstance(value, str):
                out.add(value)
            delta = obj.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("stop_reason"), str):
                out.add(delta["stop_reason"])
    return out


def _openai_reasoning(resp_objs) -> bool:
    for obj in resp_objs:
        if not isinstance(obj, dict):
            continue
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message") or choice.get("delta") or {}
            if isinstance(msg, dict) and (msg.get("reasoning_content") or msg.get("reasoning")):
                return True
    return False


def _anthropic_observed(resp_objs):
    tool_use = False
    thinking = False
    for obj in resp_objs:
        if _contains_type(obj, ("tool_use", "input_json_delta", "content_block_start")) and _contains_type(obj, ("tool_use",)):
            tool_use = True
        if _contains_type(obj, ("thinking", "thinking_delta", "redacted_thinking")):
            thinking = True
    return tool_use, thinking


def _responses_observed(resp_objs):
    reasoning = False
    custom = False
    incomplete = False
    for obj in resp_objs:
        for item in _walk_dicts(obj):
            typ = item.get("type")
            if typ in ("reasoning", "response.reasoning_summary_text.delta"):
                reasoning = True
            if typ in ("custom_tool_call", "response.custom_tool_call_input.delta"):
                custom = True
            if item.get("status") == "incomplete" or typ == "response.incomplete":
                incomplete = True
    return reasoning, custom, incomplete


def _model_unknown(model, known_models) -> bool:
    if not isinstance(model, str):
        return False
    if known_models is not None:
        return model not in known_models
    return model in ("no-such-model", "shadow-no-such-model")


def _scenario_059_shape(record, req, parse_ok, known_models) -> bool:
    if record.path_url.split("?", 1)[0] != "/v1/messages":
        return False
    if record.method.upper() != "POST":
        return False
    if not parse_ok and record.body:
        return True
    if not isinstance(req, dict):
        return False
    if req.get("model") == "":
        return True
    if _model_unknown(req.get("model"), known_models):
        return True
    msgs = req.get("messages")
    if not isinstance(msgs, list):
        return True
    for msg in msgs:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "audio":
                    return True
    return False


def observed_kinds(record, response=None, known_models=None) -> set:
    """The pass-bar kinds a request actually exhibited, from its request
    shape plus the response it got (the recorded chunks when `response` is
    None). Response-dependent kinds (tool calls, thinking, stop reasons,
    max_tokens, reasoning, incomplete streams, scenario-059 errors) are only
    credited when the answer carries the observed shape; an unmatched request
    is never credited (the caller passes matched=False)."""
    kinds = set()
    req, parse_ok, _raw = _request_parse(record)
    status, headers, text, error = _response_view(record, response)
    resp_objs = _response_json_objects(text)
    api = record.api
    if api in ("openai-chat", "openai-completions", "anthropic-messages", "responses"):
        if req.get("stream") is True:
            kinds.add("streamed")
        else:
            kinds.add("unstreamed")
    if (getattr(record, "cancel_after", None) is not None
            and req.get("stream") is True
            and api in ("openai-chat", "anthropic-messages")):
        kinds.add("client-cancel")
    if api == "anthropic-count-tokens":
        kinds.add(
            "with-tools"
            if isinstance(req.get("tools"), list) and req["tools"]
            else "without-tools"
        )
    if api == "openai-chat":
        calls = _openai_tool_calls(resp_objs)
        if calls == 1:
            kinds.add("tool-call-one")
        elif calls >= 2:
            kinds.add("tool-call-two")
        if calls and _has_grammar(req):
            kinds.add("tool-call-grammar")
        if _openai_reasoning(resp_objs):
            kinds.add("reasoning")
        finish = _finish_reasons(resp_objs)
        if "length" in finish:
            kinds.add("max-tokens")
        if "stop" in finish and (req.get("stop") or req.get("stop_sequences")):
            kinds.add("stop-string")
    elif api == "anthropic-messages":
        msgs = req.get("messages")
        if isinstance(msgs, list):
            for msg in msgs:
                content = msg.get("content") if isinstance(msg, dict) else None
                if isinstance(content, list) and any(
                    isinstance(part, dict) and part.get("type") == "tool_result"
                    for part in content
                ):
                    kinds.add("tool-result")
        tool_use, thinking = _anthropic_observed(resp_objs)
        if tool_use:
            kinds.add("tool-use")
        if thinking:
            kinds.add("thinking")
        stops = _anthropic_stop_reasons(resp_objs)
        if "stop_sequence" in stops:
            kinds.add("stop-sequence")
        if "max_tokens" in stops or "length" in stops:
            kinds.add("max-tokens")
        if (error != "client disconnected" and isinstance(status, int)
                and status >= 400 and _scenario_059_shape(
                    record, req, parse_ok, known_models)):
            kinds.add("scenario-059-error")
    elif api == "responses":
        reasoning, custom, incomplete = _responses_observed(resp_objs)
        if reasoning:
            kinds.add("reasoning")
        if custom:
            kinds.add("custom-tool")
        tools = req.get("tools")
        has_function = isinstance(tools, list) and any(
            isinstance(tool, dict) and tool.get("type") == "function"
            for tool in tools)
        items = req.get("input")
        has_output = isinstance(items, list) and any(
            isinstance(item, dict) and item.get("type") == "function_call_output"
            for item in items)
        if (has_function and has_output and isinstance(status, int)
                and 200 <= status < 300):
            kinds.add("function-tool-round-trip")
        if req.get("previous_response_id") and isinstance(status, int):
            if 200 <= status < 300:
                kinds.add("previous-response-id")
            elif status == 400 and (
                    "previous_response_id" in (text or "")
                    or "unsupported_parameter" in (text or "")):
                # The routers are stateless and refuse previous_response_id
                # with 400 unsupported_parameter; that observed refusal is
                # Python's own behaviour and is the pass-bar kind.
                kinds.add("previous-response-id")
        if incomplete:
            kinds.add("incomplete-stream")
        if (isinstance(status, int) and status == 404
                and record.method.upper() == "POST"
                and record.path_url.startswith("/v1/responses/")):
            kinds.add("post-response-404")
    if api in ROUTER_ADMIN_ROUTES or record.admin:
        kinds = {"admin"}
    return kinds


def record_kinds(record, known_models=None) -> set:
    """Backward-compatible name: the observed kinds of a recorded record
    (its recorded answer chunks stand in for a live Response)."""
    return observed_kinds(record, None, known_models=known_models)


def _known_route(base: str) -> bool:
    paths = {
        "/v1/chat/completions", "/v1/completions", "/v1/messages",
        "/v1/messages/count_tokens", "/v1/responses",
    }
    if base in paths or base in ROUTER_ADMIN_ROUTES:
        return True
    if base.startswith("/v1/responses/"):
        return True
    if base.startswith("/v1/models/"):
        return True
    return False


def error_kind(record, response=None, known_models=None):
    """The pass-bar errors cell kind of a refused request, or None when the
    response is not an error or does not match one of the five shapes."""
    status, _headers, _text, _error = _response_view(record, response)
    if not isinstance(status, int) or status < 400:
        return None
    method = record.method.upper()
    base = record.path_url.split("?", 1)[0]
    req, parse_ok, _raw = _request_parse(record)
    if method == "GET" and base in (
            "/v1/chat/completions", "/v1/completions", "/v1/messages",
            "/v1/responses"):
        return "get-on-post-only"
    if method == "POST" and base in (
            "/v1/chat/completions", "/v1/completions", "/v1/messages",
            "/v1/responses") and not parse_ok and record.body:
        return "bad-json"
    if method == "POST" and base in (
            "/v1/chat/completions", "/v1/messages") \
            and isinstance(req, dict) and not isinstance(req.get("messages"), list):
        return "missing-messages"
    if base.startswith("/v1/") and not _known_route(base):
        return "unknown-v1"
    if method == "POST" and base in (
            "/v1/chat/completions", "/v1/completions", "/v1/messages",
            "/v1/responses"):
        if _model_unknown(req.get("model") if isinstance(req, dict) else None,
                          known_models):
            return "unknown-model"
    return None


def security_kind(record, response=None):
    """The pass-bar security cell kind of a request, or None when neither the
    request nor the answer shows the security-relevant behaviour."""
    status, headers, text, error = _response_view(record, response)
    if error:
        return None
    raw_headers = _request_headers(record)
    method = record.method.upper()
    base = record.path_url.split("?", 1)[0]
    origin = _header_value(raw_headers, "origin")
    api = record.api
    if method == "OPTIONS" and isinstance(origin, str) and origin:
        allow = _header_value(headers, "access-control-allow-origin")
        if isinstance(status, int) and 200 <= status < 400 and allow:
            return "cors-allowed"
        return "cors-refused"
    transfer = _header_value(raw_headers, "transfer-encoding")
    if record.chunked or (isinstance(transfer, str) and "chunked" in transfer.lower()):
        return "chunked-body"
    body_lower = (text or "").lower()
    if status == 413 or ("too large" in body_lower and "body" in body_lower):
        return "body-over-cap"
    host = _header_value(raw_headers, "host")
    if (isinstance(status, int) and status >= 400 and isinstance(host, str)
            and ("host" in body_lower or "hostname" in body_lower)):
        return "host-not-allowed"
    if api in MODEL_SURFACES:
        auth = _header_value(raw_headers, "authorization")
        api_key_header = _header_value(raw_headers, "x-api-key")
        has_auth = (auth is not None and auth != "") or (
            api_key_header is not None and api_key_header != "")
        if isinstance(status, int) and status in (401, 403):
            return ("wrong-key-" if has_auth else "missing-key-") + api
    return None


def _admin_kinds(route, response):
    """The admin coverage kind is earned only by an answered admin request:
    a 2xx, or the 404 route variants the pass bar names for /slots and
    /metrics. A failing 400/500 matched on both sides is not route coverage."""
    if response is None:
        status = 200
    else:
        status = getattr(response, "status", 200)
    if isinstance(status, int) and 200 <= status < 300:
        return {"admin"}
    if route in ("/slots", "/metrics") and status == 404:
        return {"admin"}
    return set()


def coverage_tags(record, response=None, known_models=None) -> dict:
    """How one replayed request counts in the report: its primary cell and
    kinds plus any error/security cell counts it earns by observed behaviour.
    Synthetic records carry their target cell; recorded admin routes land in
    (route, "-") regardless of any model in their body."""
    if record.cell_override is not None:
        cell = record.cell_override
        if cell[0] == "errors":
            kind = error_kind(record, response, known_models)
            return {"cell": cell, "kinds": {kind} if kind else set(), "extras": []}
        if cell[0] == "security":
            kind = security_kind(record, response)
            return {"cell": cell, "kinds": {kind} if kind else set(), "extras": []}
        if cell[0] in ROUTER_ADMIN_ROUTES:
            return {"cell": cell, "kinds": _admin_kinds(cell[0], response),
                    "extras": []}
        return {"cell": cell,
                "kinds": observed_kinds(record, response, known_models),
                "extras": []}
    if record.admin:
        return {"cell": (record.api, "-"),
                "kinds": _admin_kinds(record.api, response), "extras": []}
    kinds = observed_kinds(record, response, known_models)
    extras = []
    ek = error_kind(record, response, known_models)
    if ek:
        extras.append((("errors", "-"), ek))
    sk = security_kind(record, response)
    if sk:
        extras.append((("security", "-"), sk))
    return {"cell": record.report_cell(), "kinds": kinds, "extras": extras}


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
    cell, kind: str, model: str | None, index: int, context: dict | None = None
) -> SyntheticAsk | None:
    """Build one synthetic request for `cell` and `kind` from a conformance /
    live-request shape. Returns None when this driver cannot synthesize that
    kind (the report then fails the missing kind honestly, never marks a
    same-shaped request as the missing kind). `context` carries the live
    server's CORS origins, allowed hosts and payload cap."""
    prompt = "shadow synthetic %s %d" % (kind, index)
    alias = model or "basalt"
    context = context or {}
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
                _json_body({"model": alias, "stream": bool(index % 2),
                            "temperature": round(0.1 + index, 3)}),
                _json_headers(),
            )
        if kind == "get-on-post-only":
            return SyntheticAsk(
                "GET", "/v1/chat/completions?shadow=%d" % index, b"", ())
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
            allowed = list(context.get("cors_origins") or [])
            if kind == "cors-allowed":
                origin = allowed[0] if allowed else "http://localhost"
                if origin == "*":
                    origin = "http://shadow.example"
            else:
                origin = "http://shadow.invalid"
            headers = (
                ("Origin", origin),
                ("Access-Control-Request-Method", "POST"),
                ("Access-Control-Request-Headers", "content-type,authorization"),
            )
            return SyntheticAsk(
                "OPTIONS",
                "/v1/chat/completions",
                b"",
                headers,
                include_key=False,
                model=None,
            )
        if kind == "body-over-cap":
            # A body past the configured payload cap (the live config's
            # max-payload-mib, default 256 MiB). The JSON is valid up to the
            # cap and the server answers 413; a 200 does not credit the kind.
            cap_mib = int(context.get("max_payload_mib", 256) or 256)
            filler = b"x" * ((cap_mib << 20) + 1024)
            body = (b'{"model":"' + alias.encode()
                    + b'","messages":[{"role":"user","content":"' + filler
                    + b'"}]}')
            return SyntheticAsk(
                "POST",
                "/v1/chat/completions",
                body,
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
        # Real request shapes, not an artificial marker: vary the query/body
        # per attempt so distinct requests are genuinely distinct.
        if route == "/v1/cards":
            card = 0
            cards = context.get("cards")
            if isinstance(cards, list) and cards:
                first = cards[0]
                if isinstance(first, dict):
                    card = first.get("smi", first.get("token", 0))
                else:
                    card = first
            holder = "shadow-hold-%d" % index
            if index % 3 == 0:
                return SyntheticAsk("GET", "/v1/cards?probe=%d" % index, b"",
                                    (), model=None)
            if index % 3 == 1:
                return SyntheticAsk(
                    "POST", "/v1/cards",
                    _json_body({"reserve": [card], "holder": holder}),
                    headers, model=None)
            return SyntheticAsk(
                "POST", "/v1/cards",
                _json_body({"release": [card], "holder": holder}),
                headers, model=None)
        if route in ("/v1/load", "/v1/unload"):
            return SyntheticAsk("POST", route + "?probe=%d" % index,
                                _json_body({"model": alias}), headers, model=alias)
        if route in ("/sleep", "/wake"):
            return SyntheticAsk("POST", route + "?probe=%d" % index, b"{}",
                                headers, model=alias)
        if route == "/tokenize":
            body = {"model": alias, "content": prompt}
            return SyntheticAsk("POST", route, _json_body(body), headers,
                                model=alias)
        if route == "/detokenize":
            body = {"model": alias, "tokens": [0] * (index + 1)}
            return SyntheticAsk("POST", route, _json_body(body), headers,
                                model=alias)
        if route == "/apply-template":
            body = {"model": alias,
                    "messages": [{"role": "user", "content": prompt}]}
            return SyntheticAsk("POST", route, _json_body(body), headers,
                                model=alias)
        if route == "/slots":
            if index % 3 == 0:
                path = "/slots?probe=%d" % index
            elif index % 3 == 1:
                path = "/slots?model=" + alias
            else:
                path = "/slots?model=shadow-no-such-model-%d" % index
            return SyntheticAsk("GET", path, b"", (), model=None)
        if route == "/metrics":
            path = ("/metrics?model=" + alias if index % 2 else
                    "/metrics?probe=%d" % index)
            return SyntheticAsk("GET", path, b"", (), model=None)
        return SyntheticAsk("GET", route + "?probe=%d" % index, b"", (),
                            model=None)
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
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "shadow_call",
                    "strict": True,
                    "schema": {"type": "object", "properties": {}},
                },
            }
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
    cell, kind: str, model: str | None, index: int, api_key: str | None,
    context: dict | None = None,
):
    """One synthetic Record for `session.replay_one`: a content-derived id
    (identical synthetic requests dedupe), the cell override and the synthetic
    flag; never a vision or admin-lookalike."""
    global _lineno_counter
    ask = synthetic_ask(cell, kind, model, index, context=context)
    if ask is None:
        return None, None
    _lineno_counter += 1
    lineno = _lineno_counter
    headers = list(ask.headers)
    if ask.include_key and api_key:
        headers.append(("Authorization", "Bearer " + api_key))
    # no recorded auth headers are resent; the builder's headers are literal
    body = ask.body
    import hashlib
    signature_parts = [ask.method.encode(), b"\0", ask.path.encode(), b"\0", body]
    for name, value in headers:
        if str(name).lower() in ("authorization", "x-api-key"):
            continue
        signature_parts.extend([b"\0", str(name).lower().encode(), b":",
                                str(value).encode()])
    signature = hashlib.sha256(b"".join(signature_parts)).hexdigest()[:20]
    request_id = "syn-" + signature
    rec = {
        "v": 1,
        "id": request_id,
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


def _coverage_deficits(entry, counts):
    kinds = list(entry.get("kinds") or [])
    kind_min = entry.get("kind_min")
    kind_counts = counts.get("kind_counts") or {}
    if kind_min is None:
        present = counts.get("kinds") or set()
        return [kind for kind in kinds if kind not in present]
    return [kind for kind in kinds
            if kind_counts.get(kind, 0) < kind_min]


def fill_coverage(session, spec: dict, report, models: list[dict],
                  context: dict | None = None) -> int:
    """Fill each coverage cell's shortfall, missing kinds and per-kind
    minimums with synthetic requests replayed through the session; returns the
    number attempted. The pass bar's half-synthetic rule is enforced before
    each attempt (except error cells, which may be all synthetic, and cells
    whose recorded half leaves room)."""
    default_model = models[0]["alias"] if models else None
    context = dict(context or {})
    profile_skip = set(context.get("skip_kinds") or ())
    reserve_map = context.get("reserve_synthetic") or {}
    attempted = 0
    for cell, entry in spec.items():
        kinds = list(entry.get("kinds") or [])
        kind_min = entry.get("kind_min")
        counts = report.report.cell_counts(cell)
        total_needed = max(0, entry["min"] - counts["matched"])
        kind_needed = 0
        if kind_min is not None:
            for kind in kinds:
                have = (counts.get("kind_counts") or {}).get(kind, 0)
                kind_needed += max(0, kind_min - have)
        else:
            present = counts.get("kinds") or set()
            kind_needed = len([kind for kind in kinds if kind not in present])
        if entry.get("allow_all_synthetic"):
            max_attempts = total_needed + kind_needed + len(kinds) + 8
        else:
            recorded = counts["matched"] - counts["synthetic"]
            reserve = int(reserve_map.get(cell[0], 0) or 0)
            allowance = max(0, recorded - counts["synthetic"] - reserve)
            max_attempts = min(allowance, total_needed + kind_needed + len(kinds) + 8)
        skipped = set(profile_skip)
        for attempt in range(max_attempts):
            counts = report.report.cell_counts(cell)
            if not entry.get("allow_all_synthetic"):
                recorded = counts["matched"] - counts["synthetic"]
                if counts["synthetic"] >= recorded:
                    break
            deficits = [kind for kind in _coverage_deficits(entry, counts)
                        if kind not in skipped]
            if deficits:
                kind = deficits[attempt % len(deficits)]
            elif counts["matched"] < entry["min"]:
                usable = [kind for kind in kinds if kind not in skipped]
                if cell[0] == "errors":
                    kind = "unknown-model" if "unknown-model" not in skipped \
                        else (usable[0] if usable else None)
                elif cell[0] in ROUTER_ADMIN_ROUTES:
                    kind = "admin" if "admin" not in skipped else None
                else:
                    kind = usable[attempt % len(usable)] if usable else None
                if kind is None:
                    break
            else:
                break
            model = cell[1] if cell[1] != "-" else default_model
            record, _ = synthetic_record(cell, kind, model, attempt,
                                         session.api_key, context=context)
            if record is None:
                # This driver cannot synthesize this shape; skip that kind
                # (the verdict stays honest) and keep filling other kinds/the
                # cell's total rather than abandoning the cell.
                skipped.add(kind)
                continue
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

    #: The longest router decision timer either router acts on after a
    #: hardware change (shadow.md §2: the Python's cached free VRAM and the
    #: RAM-floor beat are 2 s) plus a margin. Tests pass 0 to stay fast.
    HARDWARE_SETTLE = 2.2

    def __init__(self, session, *, models: list[dict], hw_states: dict,
                 meminfo, base_state: dict, idle_unload: float | None = None,
                 runs: int = 5, quiet: float | None = None,
                 settle: float | None = None):
        self.session = session
        self.report = session.report
        self.models = list(models)
        self.hw_states = dict(hw_states)
        self.meminfo = pathlib.Path(meminfo)
        self.base_state = json.loads(json.dumps(base_state))
        self.idle_unload = idle_unload
        self.runs = max(1, int(runs))
        self.quiet = session.quiet if quiet is None else quiet
        self.settle = self.HARDWARE_SETTLE if settle is None else max(0.0, float(settle))
        self._state = _load_wrapper_state()
        self._seq = 0
        self._hardware_changed = False
        self._hardware_dirty = False
        self.last_answers = {}

    # -- hardware -----------------------------------------------------------
    def _mutate_states(self, mutate) -> None:
        for path in self.hw_states.values():
            with self._state.state_lock(str(path)):
                doc = self._state.read_state(str(path))
                mutate(doc)
                self._state.write_atomic(str(path), doc)

    def _settle_hardware(self) -> None:
        """Wait out the routers' decision timers after a hardware change; the
        next snapshot/operation must not see a stale cached hardware figure."""
        if self._hardware_dirty and self.settle > 0:
            time.sleep(self.settle)
        self._hardware_dirty = False

    def _restore_hardware(self) -> None:
        if not self._hardware_changed:
            return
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
        driver.runtime.rewrite_meminfo(self.meminfo, ram)
        self._hardware_changed = False
        self._hardware_dirty = True
        self._settle_hardware()

    def _set_card_totals(self, totals: list) -> None:
        def mutate(doc):
            for index, card in enumerate(doc.get("cards", [])):
                total = totals[index] if index < len(totals) else 0
                card["total_mib"] = int(total)

        self._mutate_states(mutate)
        self._hardware_changed = True
        self._hardware_dirty = True

    def _set_ram(self, available_kib: int) -> None:
        ram = json.loads(json.dumps(self.base_state.get("ram", {})))
        for field in ("MemAvailable", "MemFree"):
            ram[field] = max(0, int(available_kib))
        self._mutate_states(lambda doc: doc.__setitem__("ram", dict(ram)))
        driver.runtime.rewrite_meminfo(self.meminfo, ram)
        self._hardware_changed = True
        self._hardware_dirty = True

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
        mismatches = list(active.get("mismatches") or [])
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
        self.last_answers = {"reference": ref_answer, "flowtilla": flow_answer}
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

    def _engine_entries(self, side: str, alias: str) -> list:
        """The fake-hardware state's engine entries for `alias`: the wrapper
        registers one per live engine (argv carries the model path)."""
        path = self.hw_states.get(side)
        model_path = (self.session.model_map.path_for(alias)
                      if self.session.model_map else None)
        if path is None or model_path is None:
            return []
        try:
            doc = self._state.read_state(str(path))
        except (OSError, ValueError):
            return []
        out = []
        for entry in doc.get("engines") or []:
            if isinstance(entry, dict) and driver._model_path_matches(
                    driver.engine_model_arg(entry.get("argv")), model_path):
                out.append(entry)
        return out

    def _engine_mibs(self, alias: str) -> dict:
        return {side: [int(e.get("mib", 0) or 0)
                       for e in self._engine_entries(side, alias)]
                for side in ("python", "flowtilla")}

    def _loaded_cards(self, alias: str) -> dict:
        return {side: [card for e in self._engine_entries(side, alias)
                       for card in (e.get("cards") or [])]
                for side in ("python", "flowtilla")}

    def _engine_identity(self, alias: str) -> dict:
        return {side: [(e.get("pid"), e.get("started"))
                       for e in self._engine_entries(side, alias)]
                for side in ("python", "flowtilla")}

    def _wait_state(self, predicate, timeout: float = 1.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return bool(predicate())

    # -- the rows -----------------------------------------------------------
    def _row_load_makes_room(self) -> list:
        missing = self._need_models(2, "load-makes-room")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        cards = self.base_state.get("cards") or []
        if len(cards) < 2:
            return [compare_mismatch(
                "scripted-setup", ("scripted", "load-makes-room"),
                "script:load-makes-room", "both",
                "the fake hardware has %d card(s); this row needs 2"
                % len(cards))]
        first, second = self.models[0]["alias"], self.models[1]["alias"]
        claim = int(self.base_state.get("engine_claim_mib", 4096) or 4096)
        # One card has room for one engine claim; the other has none. Asking
        # for the second model must park or unload the first to make room.
        self._set_card_totals([claim + max(1, claim // 4), 0])
        self._settle_hardware()
        mismatches += self._load(first, "script:load-first")
        loaded_first = self._wait_state(
            lambda: all(self.session.reference.engines_for_path(
                            self.session.model_map.path_for(first))
                        and self.session.flowtilla.engines_for_path(
                            self.session.model_map.path_for(first))
                        for _ in (0,)))
        if not loaded_first:
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "load-makes-room"),
                "script:load-first", "both",
                "the first model's engine was not running after its load"))
        mismatches += self._load(second, "script:load-second")
        self._wait_quiet()
        first_path = self.session.model_map.path_for(first)
        first_mibs = self._engine_mibs(first)
        still_claiming = any(any(m > 0 for m in mibs)
                             for mibs in first_mibs.values())
        if still_claiming:
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "load-makes-room"),
                "script:load-makes-room:settled", "both",
                "the first model's engine still claimed VRAM (not parked or "
                "unloaded to make room): %s" % first_mibs))
        mismatches += self.session._event_snapshot(
            ("scripted", "load-makes-room"), "script:load-makes-room:settled")
        return mismatches

    def _row_ram_guard_refusal(self) -> list:
        missing = self._need_models(1, "ram-guard-refusal")
        if missing:
            return [missing]
        mismatches = self._start_reset()
        alias = self.models[0]["alias"]
        # The RAM floor is read from the fake /proc/meminfo by a cached beat
        # (2 s in the Python); settle before asking the router to load.
        self._set_ram(512)
        self._settle_hardware()
        mismatches += self._exchange("POST", "/v1/load", {"model": alias},
                                     model=alias, event="script:ram-load",
                                     expected_status=(503,))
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
        # Reserve the card the loaded model actually occupies (the engine
        # entry's cards), not blindly card index 0.
        loaded_cards = self._loaded_cards(alias)
        cards_used = (loaded_cards.get("python") or
                      loaded_cards.get("flowtilla") or [])
        if loaded_cards.get("python") != loaded_cards.get("flowtilla"):
            mismatches.append(compare_mismatch(
                "scripted-setup", ("scripted", "card-hold-wait"),
                "script:card-busy", "both",
                "the two routers placed the model on different cards: %s"
                % loaded_cards))
        if cards_used:
            card_word = cards_used[0]
        else:
            card_word = (self.base_state.get("cards") or [{}])[0].get("smi", 0)
        cards_rec = self._record("POST", "/v1/cards",
                                 {"reserve": [card_word], "holder": "shadow-hold"}, model=None)
        card_active = session._launch_concurrent(cards_rec)
        card_active["cell"] = ("scripted", "card-hold-wait")
        card_active["event"] = "script:card-reserve"
        mismatches += list(card_active.get("mismatches") or [])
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
            # A reserve behind a running turn answers 202 pending by design
            # (Python and Flowtilla; cards_http.rs). A 200 here would mean the
            # row did not wait on a busy card.
            if answer.status != 202:
                mismatches.append(compare_mismatch(
                    "scripted-expect", ("scripted", "card-hold-wait"),
                    "script:card-reserve", side,
                    "card reserve answered %s; expected 202 pending"
                    % answer.status))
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
        before = self._engine_mibs(alias)
        if any(not any(m > 0 for m in mibs) for mibs in before.values()):
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "wake-from-sleep"),
                "script:wake-load", "both",
                "the loaded engine did not claim VRAM: %s" % before))
        mismatches += self._exchange("POST", "/sleep", {}, model=alias,
                                     event="script:sleep", expected_status=(200,))
        self._wait_state(lambda: all(
            all(m == 0 for m in mibs)
            for mibs in self._engine_mibs(alias).values()))
        after_sleep = self._engine_mibs(alias)
        if any(not mibs or any(m != 0 for m in mibs)
               for mibs in after_sleep.values()):
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "wake-from-sleep"),
                "script:sleep", "both",
                "the engine did not drop its VRAM claim on sleep: %s"
                % after_sleep))
        mismatches += self._exchange("POST", "/wake", {}, model=alias,
                                     event="script:wake", expected_status=(200,))
        self._wait_state(lambda: all(
            any(m > 0 for m in mibs)
            for mibs in self._engine_mibs(alias).values()))
        after_wake = self._engine_mibs(alias)
        if any(not any(m > 0 for m in mibs) for mibs in after_wake.values()):
            mismatches.append(compare_mismatch(
                "scripted-expect", ("scripted", "wake-from-sleep"),
                "script:wake", "both",
                "the engine did not restore its VRAM claim on wake: %s"
                % after_wake))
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

    def _row_engine_death_mid_stream(self) -> list:
        missing = self._need_models(1, "engine-death-mid-stream")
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
        active["cell"] = ("scripted", "engine-death-mid-stream")
        active["event"] = "script:engine-death"
        mismatches += list(active.get("mismatches") or [])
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
        # The wrapper removes an engine entry when its fake dies: after KILL
        # the model must no longer be registered on either side (the engine
        # really died, not merely released a hold).
        if not self._wait_state(lambda: not self._engine_entries("python", alias)
                                and not self._engine_entries("flowtilla", alias)):
            mismatches.append(compare_mismatch(
                "scripted-expect", active["cell"], "script:engine-death:done",
                "both", "the engine was still registered after KILL"))
        mismatches += session._event_snapshot(active["cell"], "script:engine-death:done")
        mismatches += session._answer_only(active, ref_answer, flow_answer)
        mismatches += session._compare_event_streams(
            ref_before, flow_before, active["cell"], "script:engine-death:done")
        return mismatches

    @staticmethod
    def _answer_json(answer):
        try:
            value = json.loads(answer.body or "")
        except (ValueError, TypeError):
            return None
        return value if isinstance(value, dict) else None

    @classmethod
    def _answer_content(cls, answer) -> str:
        value = cls._answer_json(answer)
        if not isinstance(value, dict):
            return ""
        try:
            content = value["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return ""
        return content if isinstance(content, str) else ""

    @classmethod
    def _answer_cached_tokens(cls, answer) -> int:
        value = cls._answer_json(answer)
        if not isinstance(value, dict):
            return 0
        usage = value.get("usage") or {}
        if not isinstance(usage, dict):
            return 0
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            return details["cached_tokens"]
        cached = usage.get("cached_tokens")
        return cached if isinstance(cached, int) else 0

    def _row_conversation_cache(self, row: str, *, sleep_wake: bool) -> list:
        missing = self._need_models(1, row)
        if missing:
            return [missing]
        mismatches = self._start_reset()
        session = self.session
        alias = self.models[0]["alias"]
        cell = ("scripted", row)
        session_id = "shadow-%s" % row
        mismatches += self._load(alias, "script:%s-load" % row)
        first_body = {"model": alias, "stream": False, "session_id": session_id,
                      "messages": [{"role": "user", "content": "first turn"}]}
        mismatches += self._exchange(
            "POST", "/v1/chat/completions", first_body, model=alias,
            event="script:%s-first" % row, expected_status=(200,))
        first_ref = self.last_answers.get("reference")
        reply = self._answer_content(first_ref) if first_ref is not None else ""
        if not reply:
            mismatches.append(compare_mismatch(
                "scripted-expect", cell, "script:%s-first" % row, "reference",
                "the first turn did not answer assistant content for the continuation"))
        if sleep_wake:
            mismatches += self._exchange("POST", "/sleep", {}, model=alias,
                                         event="script:%s-sleep" % row,
                                         expected_status=(200,))
            mismatches += self._exchange("POST", "/wake", {}, model=alias,
                                         event="script:%s-wake" % row,
                                         expected_status=(200,))
        else:
            old_ids = self._engine_identity(alias)
            mismatches += self._exchange("POST", "/v1/unload", {"model": alias},
                                         model=alias, event="script:%s-unload" % row,
                                         expected_status=(200,))
            mismatches += self._load(alias, "script:%s-reload" % row)
            new_ids = self._engine_identity(alias)
            # An engine restart means a NEW wrapper process (a fresh pid /
            # started stamp): the same entry would make this row the sleep
            # path's twin, not a restart.
            for side in ("python", "flowtilla"):
                if not new_ids[side] or set(new_ids[side]) == set(old_ids[side]):
                    mismatches.append(compare_mismatch(
                        "scripted-expect", cell, "script:%s-reload" % row, side,
                        "the engine did not restart (old %s, new %s)"
                        % (old_ids[side], new_ids[side])))
        messages = [
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "continued turn"},
        ]
        second_body = {"model": alias, "stream": False,
                       "session_id": session_id, "messages": messages}
        ref_before = session._engine_marks(session.reference)
        flow_before = session._engine_marks(session.flowtilla)
        mismatches += self._exchange(
            "POST", "/v1/chat/completions", second_body, model=alias,
            event="script:%s-continued" % row, expected_status=(200,))
        ref_windows = b"".join(session._event_streams(
            ref_before, session.reference).values())
        flow_windows = b"".join(session._event_streams(
            flow_before, session.flowtilla).values())
        for side, window in (("reference", ref_windows), ("flowtilla", flow_windows)):
            if b"PMATCH " not in window:
                mismatches.append(compare_mismatch(
                    "scripted-expect", cell, "script:%s-continued" % row, side,
                    "no PMATCH restore command reached the engine"))
        for side, answer in self.last_answers.items():
            if self._answer_cached_tokens(answer) <= 0:
                mismatches.append(compare_mismatch(
                    "scripted-expect", cell, "script:%s-continued" % row, side,
                    "the continued turn did not reuse the restored conversation"))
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
        try:
            for row in wanted:
                matched = 0
                for _ in range(self.runs):
                    try:
                        handler = getattr(self, "_row_" + row.replace("-", "_"))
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
        finally:
            self._restore_hardware()
        return counts


def compare_mismatch(kind, cell, event, side, detail):
    """A structured mismatch for the scripted runner (same class the replay
    comparison uses; the detail never includes a body or key)."""
    import compare
    return compare.Mismatch(kind, cell, event, side, detail)
