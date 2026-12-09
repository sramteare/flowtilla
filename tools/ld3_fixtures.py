#!/usr/bin/env python3
"""Golden fixtures for the Responses API request translation (lane D, LD3).

The Python reference tree is taken from the environment and only from it: `$BASALT_REF` must be set, the generator
exits with a message when it is not, and no home-directory default stands in for it.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/ld3_fixtures.py

Writes crates/flowtilla-api/tests/data/responses/request/translate.json:

    {"cases": [{"name": <str>, "request": {...}, "first_error": <err|null>,
                "messages": <[msg]|null>, "tools": <[tool]|null>, "names": {...}|null,
                "skipped": [...]|null, "text_format": <...|null>, "logprobs": <...|null>,
                "kwargs": {...}|null}, ...]}

Each case runs the request half of basalt @ 0db0a4faa serve/api/responses.py against a request dict and records what
the Python produces - `check_request`, `input_messages`, `request_tools`, `text_format`, `requested_logprobs` and
`template_kwargs` - or the `ResponsesError`'s (message, param, code, status, kind). `first_error` is the first
`ResponsesError` the check order of serve/handler.py 1243-1306 raises for that request, so the Rust translation of
`responses_request` can be compared against it error for error.

`input_messages` is recorded with each tool message's private `_call_id` kept (the Python's `_order_tool_results`
drops it at the end); the Rust `ChatMessage.tool_call_id` carries that id, so the fixture must too. `stable_tool_order`
is reset before every `request_tools` call: the Rust translation is a pure function and keeps the tool order the client
sent, which is what `stable_tool_order` answers for a first-seen tool set.
"""

import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path

# The reference tree is named by the environment and by nothing else: no home-directory default, no path baked into
# the file, so a golden can only ever come from the tree the caller points at.
try:
    ROOT = Path(os.environ["BASALT_REF"])
except KeyError:
    sys.exit(
        "BASALT_REF is not set: it must name the Python reference tree, e.g.\n"
        "  BASALT_REF=/path/to/basalt-live-main $BASALT_REF/.venv/bin/python -I tools/ld3_fixtures.py"
    )
if not ROOT.is_dir():
    sys.exit(f"BASALT_REF={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))

from serve import frontend
from serve.api import responses as ra
from serve.api.structured import check_format as _check_format
from serve.config import checked_sampling
from serve.frontend import forced_call
from serve.service import Service
from serve.util.text import stop_strings


class _ServiceStub:
    """The few Service fields the request-half checks read, at the server's defaults: grammar on, no budget default."""

    grammar = True
    grammar_engine = True
    reasoning_budget_tokens = None
    more_samplers = False

OUT = Path(__file__).resolve().parents[1] / "crates/flowtilla-api/tests/data/responses/request/translate.json"

# The Codex-shaped history the task asks for: instructions, a developer message, a user message, a reasoning item
# with our encrypted_content, a function_call and its output.
CODEX_ENCRYPTED = ra.ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": "plan the edit"}).encode()).decode()
CODEX_INPUT = [
    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
    {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "look first"}]},
    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
    {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"cat a\"}"},
    {"type": "function_call_output", "call_id": "c1", "output": "before"},
]

TOOLS = [{"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": False,
          "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}]


def corpus():
    """The request dicts: every rule and every error of the request half, Codex shapes included."""
    cases = []

    def add(name, req):
        cases.append((name, req))

    # ---- input_messages: the shapes of `input` and `instructions` ----
    add("string-input-is-one-user-message", {"model": "basalt", "input": "hi", "instructions": "Be brief."})
    add("instructions-only", {"instructions": "sys", "input": "q"})
    add("empty-instructions-dropped", {"instructions": "", "input": "q"})
    add("null-instructions-dropped", {"instructions": None, "input": "q"})
    add("missing-input-is-refused", {"model": "basalt"})
    add("input-not-string-or-list", {"input": 5})
    add("input-item-not-object", {"input": ["hi"]})
    add("message-without-type-or-role", {"input": [{"content": "x"}]})
    add("unknown-message-role", {"input": [{"role": "robot", "content": "x"}]})
    add("developer-content-parts-join", {"instructions": "I", "input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "D1"},
                                                             {"type": "input_text", "text": "D2"}]},
        {"role": "user", "content": "u"},
        {"type": "message", "role": "developer", "content": "late"}]})
    add("late-system-becomes-user", {"input": [
        {"role": "system", "content": "first"},
        {"role": "user", "content": "u"},
        {"role": "system", "content": "later"}]})
    add("leading-system-merge-skips-non-string", {"input": [
        {"role": "system", "content": "a"},
        {"role": "system", "content": [{"type": "input_text", "text": "b"}]},
        {"role": "system", "content": "c"}]})
    add("single-leading-system-untouched", {"input": [{"role": "system", "content": "only"}]})

    # ---- reasoning items ----
    add("reasoning-text-joined", {"input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "a"},
                                          {"type": "reasoning_text", "text": "b"}]},
        {"role": "assistant", "content": "a"}]})
    add("reasoning-encrypted-content-basalt-r1", {"input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "summary": [], "encrypted_content": CODEX_ENCRYPTED},
        {"role": "assistant", "content": "a"}]})
    add("reasoning-foreign-encrypted-ignored", {"input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "encrypted_content": "gAAAAAB-someone-elses", "summary": []},
        {"role": "assistant", "content": "a"}]})
    add("reasoning-encrypted-content-damaged", {"input": [
        {"type": "reasoning", "encrypted_content": ra.ENCRYPTED_PREFIX + "!!"}]})
    add("reasoning-encrypted-content-wrong-shape", {"input": [
        {"type": "reasoning", "encrypted_content":
            ra.ENCRYPTED_PREFIX + base64.b64encode(json.dumps({"text": 123}).encode()).decode()}]})
    add("reasoning-content-not-array", {"input": [{"type": "reasoning", "content": 5}]})
    add("reasoning-text-not-string", {"input": [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": 42}]}]})
    add("reasoning-starts-new-turn-after-content", {"input": [
        {"role": "assistant", "content": "first"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "think"}]},
        {"role": "assistant", "content": "second"}]})

    # ---- function_call / function_call_output ----
    add("function-call-joins-open-turn", {"input": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": ""},
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{\"a\":1}"}]})
    add("function-call-after-reasoning-new-turn", {"input": [
        {"role": "assistant", "content": "x", "tool_calls": []},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "t"}]},
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}]})
    add("function-call-namespaced", {"input": [
        {"type": "function_call", "call_id": "c1", "name": "spawn", "namespace": "multi_agent_v1", "arguments": "{}"}]})
    add("function-call-namespace-not-string", {"input": [
        {"type": "function_call", "name": "f", "namespace": 7}]})
    add("function-call-call-id-not-string", {"input": [
        {"type": "function_call", "name": "f", "call_id": ["bad"]}]})
    add("function-call-no-name", {"input": [{"type": "function_call", "call_id": "c"}]})
    add("function-call-cut-off-arguments", {"input": [
        {"role": "user", "content": "q"},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
        {"type": "function_call_output", "call_id": "c", "output": "x"}]})
    add("function-call-object-arguments", {"input": [
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": {"a": 1}}]})
    add("function-call-arguments-not-string", {"input": [
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": 5}]})
    add("custom-tool-call", {"input": [
        {"type": "custom_tool_call", "call_id": "c", "name": "exec", "input": "raw"}]})
    add("custom-tool-call-no-input", {"input": [
        {"type": "custom_tool_call", "call_id": "c", "name": "exec"}]})
    add("function-call-output-reordered", {"input": [
        {"role": "assistant", "content": "", "tool_calls": []},
        {"type": "function_call", "call_id": "c1", "name": "a", "arguments": "{}"},
        {"type": "function_call", "call_id": "c2", "name": "b", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": "second"},
        {"type": "function_call_output", "call_id": "c1", "output": "first"}]})
    add("function-call-output-call-id-not-string", {"input": [
        {"type": "function_call_output", "call_id": {"x": 1}, "output": "ok"}]})
    add("function-call-output-object", {"input": [
        {"type": "function_call_output", "call_id": "c", "output": {"result": "ok"}}]})
    add("function-call-output-content-parts", {"input": [
        {"type": "function_call_output", "call_id": "c", "output": [{"type": "input_text", "text": "before"}]}]})
    # `_tool_output` (serve/api/responses.py 149-157) wraps a media object in a one-element list before `_content`
    # sees it, so a bare image object is a tool message holding that image; an object that is not media is the
    # result written as Python's json.dumps writes it. Both halves are parity: the Rust translation must agree.
    add("function-call-output-image-object", {"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}}]})
    add("function-call-output-image-url-object", {"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": {"type": "image_url", "image_url": "data:image/png;base64,AAAA"}}]})
    add("function-call-output-input-text-object", {"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": {"type": "input_text", "text": "hi"}}]})

    # ---- unsupported / skipped input items ----
    add("item-reference-refused", {"input": [{"type": "item_reference", "id": "msg_1"}]})
    add("unknown-input-type-named", {"input": [{"type": "web_search_call"}]})
    add("additional-tools-skipped", {"input": [
        {"role": "user", "content": "q"},
        {"type": "additional_tools", "id": "at_1", "role": "developer", "tools": []},
        {"role": "assistant", "content": "a"}]})

    # ---- content validation ----
    add("content-text-not-string", {"input": [
        {"role": "user", "content": [{"type": "input_text", "text": 123}]}]})
    add("content-refusal-not-string", {"input": [
        {"role": "assistant", "content": [{"type": "refusal", "refusal": ["no"]}]}]})
    add("content-refusal-string", {"input": [
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}]})
    add("content-image-no-url", {"input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": 123}]}]})
    add("content-image-url", {"input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}]})
    add("content-part-not-object", {"input": [{"role": "user", "content": [5]}]})
    add("content-unknown-part-type", {"input": [
        {"role": "user", "content": [{"type": "audio", "audio": "x"}]}]})
    add("content-input-file-no-data", {"input": [
        {"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]})
    add("content-string-part", {"input": [{"role": "user", "content": [{"type": "text", "text": "x"}, "plain"]}]})
    add("content-not-string-or-array", {"instructions": 5, "input": "q"})

    # ---- request_tools ----
    add("tools-function", {"input": "q", "tools": TOOLS})
    add("tools-custom-with-grammar", {"input": "q", "tools": [
        {"type": "custom", "name": "apply_patch", "description": "Patch.",
         "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}}]})
    add("tools-custom-no-format", {"input": "q", "tools": [{"type": "custom", "name": "c"}]})
    add("tools-namespace", {"input": "q", "tools": [
        {"type": "namespace", "name": "mcp_fs", "description": "Files.",
         "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]}]})
    add("tools-namespace-custom-member", {"input": "q", "tools": [
        {"type": "namespace", "name": "ns", "tools": [{"type": "custom", "name": "c"}]}]})
    add("tools-hosted-web-search-skipped", {"input": "q", "tools": [{"type": "web_search"}]})
    add("tools-hosted-and-function", {"input": "q", "tools": [
        *TOOLS, {"type": "web_search"}, {"type": "file_search"}]})
    add("tools-none-choice-offers-no-tools", {"input": "q", "tools": TOOLS, "tool_choice": "none"})
    add("tools-parameters-not-object", {"input": "q", "tools": [
        {"type": "function", "name": "f", "parameters": "x"}]})
    add("tools-parameters-null", {"input": "q", "tools": [{"type": "function", "name": "f", "parameters": None}]})
    add("tools-no-name", {"input": "q", "tools": [{"type": "function"}]})
    add("tools-description-not-string", {"input": "q", "tools": [
        {"type": "function", "name": "f", "description": 123}]})
    add("tools-not-array", {"input": "q", "tools": "x"})
    add("tools-item-not-object", {"input": "q", "tools": ["x"]})
    add("tools-no-type", {"input": "q", "tools": [{"name": "f"}]})
    add("tools-namespace-no-name", {"input": "q", "tools": [{"type": "namespace", "tools": []}]})
    add("tools-namespace-description-not-string", {"input": "q", "tools": [
        {"type": "namespace", "name": "ns", "description": 9, "tools": []}]})
    add("tools-namespace-tools-not-array", {"input": "q", "tools": [
        {"type": "namespace", "name": "ns", "tools": "bad"}]})
    add("tools-namespace-member-not-function", {"input": "q", "tools": [
        {"type": "namespace", "name": "ns", "tools": [{"type": "web_search"}]}]})
    add("tools-custom-grammar-definition-not-string", {"input": "q", "tools": [
        {"type": "custom", "name": "c", "format": {"type": "grammar", "definition": 5}}]})

    # ---- tool_choice / forced_call ----
    add("tool-choice-required-no-tools", {"input": "q", "tool_choice": "required"})
    add("tool-choice-named-missing", {"input": "q", "tools": TOOLS,
                                      "tool_choice": {"type": "function", "function": {"name": "ghost"}}})
    add("tool-choice-named-namespace", {"input": "q", "tools": [
        {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "f"}]},
        {"type": "function", "name": "g"}],
        "tool_choice": {"type": "function", "name": "f", "namespace": "ns"}})
    add("tool-choice-unsupported", {"input": "q", "tool_choice": "maybe"})
    add("tool-choice-required-with-tools", {"input": "q", "tools": TOOLS, "tool_choice": "required"})

    # ---- text.format ----
    add("text-format-text", {"input": "q", "text": {"format": {"type": "text"}}})
    add("text-format-json-object", {"input": "q", "text": {"format": {"type": "json_object"}}})
    add("text-format-json-schema", {"input": "q", "text": {"format": {
        "type": "json_schema", "name": "n", "schema": {"type": "object"}}}})
    add("text-format-no-format", {"input": "q", "text": {}})
    add("text-format-not-object", {"input": "q", "text": "x"})
    add("text-format-format-not-object", {"input": "q", "text": {"format": "x"}})
    add("text-format-bad-type", {"input": "q", "text": {"format": {"type": "yaml"}}})

    # ---- logprobs ----
    add("logprobs-with-include", {"input": "q", "top_logprobs": 5,
                                  "include": ["message.output_text.logprobs"]})
    add("logprobs-include-but-no-top", {"input": "q", "include": ["message.output_text.logprobs"]})
    add("logprobs-top-without-include", {"input": "q", "top_logprobs": 5})
    add("logprobs-top-out-of-range", {"input": "q", "top_logprobs": 25})
    add("logprobs-top-not-whole", {"input": "q", "top_logprobs": 1.5})
    add("logprobs-include-not-list", {"input": "q", "include": "x"})

    # ---- template_kwargs / reasoning.effort ----
    add("effort-minimal", {"input": "q", "reasoning": {"effort": "minimal"}})
    add("effort-none", {"input": "q", "reasoning": {"effort": "none"}})
    add("effort-high", {"input": "q", "reasoning": {"effort": "high"}})
    add("effort-max", {"input": "q", "reasoning": {"effort": "max"}})
    add("effort-number", {"input": "q", "reasoning": {"effort": 40}})
    add("effort-summary-only", {"input": "q", "reasoning": {"summary": "auto"}})
    add("effort-unknown", {"input": "q", "reasoning": {"effort": "huge"}})
    add("reasoning-not-object", {"input": "q", "reasoning": "high"})

    # ---- check_request refusals ----
    add("previous-response-id-refused", {"input": "q", "previous_response_id": "resp_1"})
    add("conversation-refused", {"input": "q", "conversation": "conv_1"})
    add("background-refused", {"input": "q", "background": True})
    add("prompt-refused", {"input": "q", "prompt": {"id": "p"}})
    add("max-output-tokens-zero", {"input": "q", "max_output_tokens": 0})
    add("max-output-tokens-negative", {"input": "q", "max_output_tokens": -1})
    add("max-output-tokens-not-whole", {"input": "q", "max_output_tokens": 1.5})
    add("max-output-tokens-bool", {"input": "q", "max_output_tokens": True})
    add("max-output-tokens-valid", {"input": "q", "max_output_tokens": 100})
    add("store-true-not-refused", {"input": "q", "store": True})

    # ---- reasoning budget / sampling / stop (the checks the route runs after the six) ----
    add("reasoning-budget-bad", {"input": "q", "reasoning_budget_tokens": "x"})
    add("reasoning-budget-good", {"input": "q", "reasoning_budget_tokens": 500})
    add("sampling-bad", {"input": "q", "temperature": -1})
    add("stop-bad", {"input": "q", "stop": 5})
    add("stop-good", {"input": "q", "stop": ["a", "b"]})

    # ---- Codex-shaped and combined ----
    add("codex-shaped", {"model": "basalt", "instructions": "You are Codex.", "input": CODEX_INPUT,
                         "tools": TOOLS, "stream": False, "store": False})
    add("codex-shaped-with-namespace-and-custom", {"input": CODEX_INPUT, "tools": [
        *TOOLS,
        {"type": "namespace", "name": "mcp_fs", "description": "Files.",
         "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]},
        {"type": "custom", "name": "apply_patch", "format": {"type": "grammar", "syntax": "lark",
                                                             "definition": "start: \"x\""}},
        {"type": "web_search"}]})
    add("everything-at-once", {"model": "basalt", "instructions": "sys", "input": CODEX_INPUT,
                               "tools": TOOLS, "tool_choice": "auto", "text": {"format": {"type": "text"}},
                               "top_logprobs": 3, "include": ["message.output_text.logprobs"],
                               "reasoning": {"effort": "high"}, "reasoning_budget_tokens": 200,
                               "temperature": 0.7, "stop": ["END"], "max_output_tokens": 512})
    return cases


# `_order_tool_results` reorders a run of tool results and then drops the private `_call_id`; the Rust
# `ChatMessage.tool_call_id` keeps that id, so the fixture records it. Patching the reorder to skip the drop keeps the
# id; the real function still runs for everything the Rust does not carry.
_ORIG_ORDER = ra._order_tool_results


def _order_keep_ids(messages):
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        order = [c.get("_call_id") for c in prev.get("tool_calls") or []]
        rank = {cid: k for k, cid in enumerate(order) if isinstance(cid, str) and cid}
        messages[i:j] = sorted(
            messages[i:j],
            key=lambda m: rank.get(m.get("_call_id"), len(order)) if isinstance(m.get("_call_id"), str) else len(order),
        )
        i = j
        # no drop: the `_call_id` stays for the fixture


def input_messages_keep_ids(req):
    ra._order_tool_results = _order_keep_ids
    try:
        return ra.input_messages(req)
    finally:
        ra._order_tool_results = _ORIG_ORDER


def error_of(exc):
    """A ResponsesError as (message, param, code, status, kind)."""
    return {"message": str(exc), "param": exc.param, "code": exc.code, "status": exc.status, "kind": exc.kind}


def call(fn, *args):
    """(ok, value) or (False, error) for a function that raises. A ResponsesError keeps its param, code and status;
    any other exception (the `template_kwargs` AttributeError when `check_request` has not validated `reasoning`, for
    one) is recorded as a generic refusal so the corpus never crashes the generator. stdout is silenced: `_content`
    prints a warning before it raises an image refusal."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return True, fn(*args)
    except ra.ResponsesError as exc:
        return False, error_of(exc)
    except Exception as exc:  # noqa: BLE001 - a fixture generator records, it does not re-raise
        return False, {"message": f"{type(exc).__name__}: {exc}", "param": None, "code": None, "status": 400,
                       "kind": "invalid_request_error"}


def run_case(name, req):
    # `stable_tool_order` is stateful across requests; the Rust translation is pure and keeps the order sent, which is
    # what a first-seen tool set answers. Reset the remembered orders so every case sees the same pure behaviour.
    frontend._TOOL_ORDERS.clear()

    case = {"name": name, "request": req}

    ok, checked = call(ra.check_request, req)
    case["check_request"] = {"ok": True} if ok else {"error": checked}

    ok, messages = call(input_messages_keep_ids, req)
    case["messages"] = messages if ok else None
    case["messages_error"] = None if ok else messages

    frontend._TOOL_ORDERS.clear()
    ok, tools_result = call(ra.request_tools, req)
    if ok:
        tools, names, skipped = tools_result
        case["tools"] = tools
        case["names"] = names
        case["skipped"] = skipped
        case["tools_error"] = None
    else:
        case["tools"] = None
        case["names"] = None
        case["skipped"] = None
        case["tools_error"] = tools_result

    ok, kwargs = call(ra.template_kwargs, req)
    case["kwargs"] = kwargs if ok else None
    case["kwargs_error"] = None if ok else kwargs

    ok, text_fmt = call(ra.text_format, req)
    case["text_format"] = text_fmt if ok else None
    case["text_format_error"] = None if ok else text_fmt

    ok, logprobs = call(ra.requested_logprobs, req)
    case["logprobs"] = logprobs if ok else None
    case["logprobs_error"] = None if ok else logprobs

    # The first error of the route's check order (serve/handler.py 1243-1306), as far as the pure functions go:
    # check_request, input_messages, request_tools, forced_call, template_kwargs, check_format(text.format),
    # requested_logprobs, checked_sampling, stop_strings. `require_grammar`, the grammar and the reasoning budget need
    # the Service, and the corpus keeps them off the first-error path.
    case["first_error"] = first_error(req)
    return case


def first_error(req):
    """The first ResponsesError the route's check order (serve/handler.py 1243-1306) raises, with the param and code
    the route gives it, or None. `require_grammar`, the grammar and the reasoning budget need the Service and the
    corpus keeps them off the first-error path; the rest is the route's own wrapping."""
    with contextlib.redirect_stdout(io.StringIO()):
        return _first_error(req)


def _first_error(req):
    try:
        ra.check_request(req)
    except ValueError as exc:
        return error_of(exc)
    try:
        input_messages_keep_ids(req)
    except ValueError as exc:
        return error_of(exc)
    frontend._TOOL_ORDERS.clear()
    try:
        tools = ra.request_tools(req)[0]
    except ValueError as exc:
        return error_of(exc)
    try:
        forced_call(req.get("tool_choice"), tools, None)
    except ValueError as exc:
        return _wrapped(exc, "tool_choice")
    try:
        ra.template_kwargs(req)
    except ValueError as exc:
        return error_of(exc)
    try:
        _check_format(ra.text_format(req))
    except ValueError as exc:
        return _text_format_wrapped(exc)
    try:
        Service.require_grammar(_ServiceStub(), ra.text_format(req))
    except ValueError as exc:
        return _text_format_wrapped(exc)
    # The grammar itself (`_explicit_grammar`) is a handler method and needs the
    # request's own `grammar` field, which the corpus never sends, so it cannot
    # be the first error here; the Rust's `grammar_of` agrees for a request
    # without one.
    try:
        Service.reasoning_budget(_ServiceStub(), req)
    except ValueError as exc:
        return _wrapped(exc, "reasoning_budget_tokens")
    try:
        checked_sampling(req)
    except ValueError as exc:
        return _wrapped(exc, str(exc).split(":")[0])
    try:
        ra.requested_logprobs(req)
    except ValueError as exc:
        return error_of(exc)
    try:
        stop_strings(req)
    except ValueError as exc:
        return _wrapped(exc, "stop")
    return None


def _wrapped(exc, param):
    """A bare ValueError the route re-raises as a ResponsesError naming `param` (handler.py 1249-1250, 1281-1283)."""
    return {"message": str(exc), "param": param, "code": None, "status": 400, "kind": "invalid_request_error"}


def _text_format_wrapped(exc):
    """The text.format refusal (handler.py 1251-1254): the message's `response_format` becomes `text.format` and the
    param is `text.format`, whatever param the raiser gave."""
    return {"message": str(exc).replace("response_format", "text.format"), "param": "text.format", "code": None,
            "status": 400, "kind": "invalid_request_error"}


def main() -> int:
    cases = corpus()
    assert len(cases) >= 50, f"only {len(cases)} cases"
    entries = [run_case(name, req) for name, req in cases]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cases": entries}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    errors = sum(1 for e in entries if e["first_error"] is not None)
    print(f"{OUT}: {len(entries)} cases ({errors} with a first error)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())