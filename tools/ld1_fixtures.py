#!/usr/bin/env python3
"""Golden fixtures for the Anthropic messages request translation (lane D, LD1).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/ld1_fixtures.py

Writes crates/flowtilla-api/tests/data/anthropic/request/translate.json:

    {"cases": [{...}, ...]}

One case per request dict. Each records what the Python returns for the whole of
basalt @ 0db0a4faa `serve/handler.py` 1591-1610 `_anthropic` up to `_open_live`, in the order it
runs the checks, so `crates/flowtilla-api/tests/anthropic_ld1_request.rs` can compare its own
translation against the exact text of the first failing check and against the request the checks
let through:

    on / off    `anthropic_to_messages(req, True)` / `(req, False)`: the messages, the tools, the kwargs,
                and `thinking`: Python's `Service.thinking_on` (`serve/service.py` 1383-1389) applied
                to the kwargs - `kwargs.get("enable_thinking", True) is not False`; the dialect's
                `none_effort` exception is out of scope, the corpora assume a template without its
                own none level; `minimal_off` (1391-1395: `minimal` is thinking off for a template
                without that level) is template-dependent too, and out of scope
    choice      `tool_choice_of(req["tool_choice"])`: the kind and the name
    forced      `forced_call(req["tool_choice"], tools, None)`: the tools offered and the forced opening
    max_tokens  `_checked_max_tokens(req, "max_tokens")`
    format      `anthropic_format(req)` then `require_grammar`'s refusal, rewritten as the handler rewrites it
    grammar     `grammar_spec(grammar, tools, tool_choice, req["tools"], format)`
                (`grammar_on` is the case's `--grammar`, i.e. `ChatDefaults.grammar`)
    budget      `Service.reasoning_budget(req, use_default=False)`: the request's own budget
    sampling    `checked_sampling(req)`
    logprobs    `checked_logprobs(req)`
    stop        `stop_strings(req)`

Every step is `{"error": <ValueError text>}` or `{"value": ...}` (or the fields above). The
messages are normalized to what P0a's `ChatMessage` carries: the role, the content parts (a text or
an image, and a video item exactly as `_parts_of` builds it - see `rust_differs` below), the tool
calls (name, arguments as a mapping, id), the tool turn's `tool_call_id` and the `reasoning_content`
the template message carries (TR1: a thinking block's joined thinking, recorded exactly as
`anthropic_to_messages` sets it - present even when the join is empty). `grammar` is the case's
`--grammar` (`ChatDefaults.grammar`).

A case may carry `"rust_differs": "<the followup that names it>"`: the Python answers something
Flowtilla answers differently on purpose, the corpus test skips that case and prints its name, and
`the_corpus_marks_the_divergences_it_keeps` pins the marked list. Today that list is EMPTY - every
case is compared: the `file`/`input_file` blocks are dropped as Python drops them (`serve/frontend.py`
801 names only `document`), a late `developer` role keeps its own word as the translation now carries
[`Role::Developer`], and a video part is no more than an item the engine carries as a
`ContentPart::Video` (basalt @ 0db0a4faa `serve/frontend.py` 216-241 `_video_item`; IR-13), so the
video cases are compared like any other - their source and the `fps`/`max_frames` the part asks for,
exactly as `_video_item` built them. The tool result order is NOT marked:
`_order_chat_tool_results` (640-661, called at 836) is ported, so the corpus compares it.

The request's own `grammar`/`grammar_schema` fields are not in the corpus: `_explicit_grammar`
(basalt @ 0db0a4faa `serve/handler.py` 1331-1339) is `openai/request.rs`'s `grammar_of`, already
tested there. The `grammar` record is compared by the Rust test: `grammar_spec` puts the request's
raw `tool_choice` in the spec while `openai/request.rs`'s `grammar_of` puts its normalized
`ToolChoice`, so the two differ for Anthropic's `{"type": "any"}` and `{"type": "tool", "name": N}`;
the test reads the recorded spec's `tool_choice` as the normalized choice `tool_choice_of` answered
and compares the rest of the spec exactly.

Document blocks are not in the corpus either: Python expands one through basalt @ 0db0a4faa
`serve/api/documents.py` 52-70 `expand_documents` (URL and path sources read under the request's
image policy, a PDF into its text layer and its page images), which needs the encoder, and
Flowtilla refuses one with `document content blocks are not supported yet` instead. The three
`a_document_block_is_refused_*` tests in the Rust suite pin that.

Regenerate, never edit by hand:  $BASALT_REF/.venv/bin/python -I tools/ld1_fixtures.py
"""

import json
import os
import sys
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/ld1_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/ld1_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

import serve.frontend as frontend
from serve.api.grammar import grammar_spec
from serve.api.logprobs import checked as checked_logprobs
from serve.api.structured import anthropic_format
from serve.config import checked_sampling
from serve.frontend import anthropic_to_messages, forced_call, tool_choice_of
from serve.handler import _checked_max_tokens
from serve.service import Service
from serve.util.text import stop_strings

OUT = (
    Path(__file__).resolve().parents[1]
    / "crates/flowtilla-api/tests/data/anthropic/request/translate.json"
)

# ---------------------------------------------------------------- the `_call_id` spy
#
# `_order_chat_tool_results` (`serve/frontend.py` 640-661) pops every `_call_id` before
# `anthropic_to_messages` returns, so the tool turn's call id is read here, one call before the pop.

_ORDER = frontend._order_chat_tool_results
CURRENT: dict[int, dict] = {}


def _spy_order(messages):
    for message in messages:
        CURRENT[id(message)] = {
            "call_id": message.get("_call_id"),
            "calls": [call.get("_call_id") for call in message.get("tool_calls") or []],
        }
    return _ORDER(messages)


frontend._order_chat_tool_results = _spy_order


# ---------------------------------------------------------------- normalization


def norm_content(content):
    """A message's or a tool result's content as the parts the corpus records.

    `_parts_of` (basalt @ 0db0a4faa `serve/frontend.py` 217-241) answers a string with the string
    and a list with its items. A text item becomes the frozen text part and an image item the
    frozen image part; a video item is recorded exactly as `_video_item` (216-241) builds it - its
    source and the `fps`/`max_frames` the part asks for - because that is what the engine's
    `ContentPart::Video` carries (IR-13), so the case compares rather than being marked.

    A media-free content whose text came from more than one text block is a `TextParts`
    (78-83): a `str` that still carries the parts in `.parts`, which `serve/models/qwen4.py`
    40-42 reads one by one. It is recorded one text item per part, in order, so the corpus sees
    the parts and not their join; a plain string - one part, or none - stays the one item it is,
    the empty string included."""
    if content is None:
        return []
    if isinstance(content, str):
        parts = getattr(content, "parts", ())
        if parts:
            return [{"type": "text", "text": part} for part in parts]
        return [{"type": "text", "text": content}]
    parts = []
    for item in content:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            parts.append({"type": "text", "text": item.get("text") or ""})
        elif kind == "image":
            parts.append({"type": "image", "url": item.get("source") or ""})
        elif kind == "video":
            parts.append(dict(item))
    return parts


def norm_messages(messages):
    """The template messages as the corpus records them.

    The role is the word the Python answers - `_late_system_to_user` (serve/frontend.py 557-560)
    has already turned a late `system` into `user`, and a `developer` role is left as it was sent
    - so a translation that reads the role differently shows here and the case is marked."""
    out = []
    for index, message in enumerate(messages):
        seen = CURRENT.get(id(message), {"call_id": None, "calls": []})
        calls = []
        for position, call in enumerate(message.get("tool_calls") or []):
            ids = seen["calls"]
            calls.append(
                {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                    "id": (ids[position] if position < len(ids) else None) or "",
                }
            )
        entry = {
            "role": message["role"],
            "content": norm_content(message.get("content")),
            "tool_calls": calls,
            "tool_call_id": seen["call_id"],
        }
        # TR1: `anthropic_to_messages` sets `reasoning_content` on the message when
        # it carries thinking blocks (frontend.py 816-817: `if reasoning:
        # out["reasoning_content"] = "".join(reasoning)`), the key present even when
        # the join is empty; the corpus records it exactly as the Python set it.
        if "reasoning_content" in message:
            entry["reasoning_content"] = message["reasoning_content"]
        out.append(entry)
    return out


def norm_tools(tools):
    """The tools as `ToolSpec` carries them; `None` is the `tool_choice: "none"` no-tools answer."""
    if tools is None:
        return None
    return [
        {
            "name": tool["name"],
            "description": tool.get("description") or "",
            "parameters": tool.get("parameters") or {},
        }
        for tool in tools
    ]


def norm_kwargs(kwargs):
    """The template kwargs as they are: `enable_thinking` and/or `reasoning_effort`."""
    return dict(kwargs)


# ---------------------------------------------------------------- the steps


def step(function):
    """One check as the fixture records it: its value, or the text of its `ValueError`."""
    try:
        return {"value": function()}
    except ValueError as exc:
        return {"error": str(exc)}


class _GrammarOnly:
    """The one field `Service.require_grammar` reads (`serve/service.py` 709-712)."""


def require_grammar(grammar: bool, response_format):
    service = _GrammarOnly()
    service.grammar = grammar
    Service.require_grammar(service, response_format)


def format_step(req, grammar: bool):
    """`anthropic_format` (serve/api/structured.py 42-60) then the handler's rewrite of `require_grammar`'s refusal
    (serve/handler.py 1596-1599)."""
    try:
        response_format = anthropic_format(req)
    except ValueError as exc:
        return {"error": str(exc)}
    try:
        require_grammar(grammar, response_format)
    except ValueError as exc:
        text = str(exc).replace(
            "response_format json_schema and json_object",
            "output_config.format json_schema",
        )
        return {"error": text}
    return {"value": response_format}


def budget_step(req):
    """`Service.reasoning_budget` (serve/service.py 345-373) with `use_default=False`: the request's own budget,
    `None` for 0 or less and no field."""
    value = req.get("reasoning_budget_tokens")
    if value is None:
        value = req.get("thinking_budget_tokens")
    if value is None:
        value = req.get("reasoning_budget")
    if value is None:
        thinking = req.get("thinking")
        value = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
    if value is None:
        return {"value": None}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return {
            "error": f"reasoning_budget_tokens: expected a whole number (0 = none), not {value!r}"
        }
    return {"value": value if value > 0 else None}


def translate(req, think_unasked: bool):
    """`anthropic_to_messages` as the fixture records it, with the `_call_id`s read before the pop.

    `thinking` is Python's `Service.thinking_on` (basalt @ 0db0a4faa `serve/service.py` 1383-1389)
    applied to the kwargs `anthropic_to_messages` built: `kwargs.get("enable_thinking", True) is
    not False`. The `dialect.none_effort` exception at 1389 is out of scope: the corpora assume a
    template without its own none level, so an off ask is off, full stop; `minimal_off` (1391-1395:
    `minimal` is thinking off for a template without that level) is template-dependent too, and out
    of scope."""
    CURRENT.clear()
    try:
        messages, tools, kwargs = anthropic_to_messages(req, think_unasked)
    except ValueError as exc:
        return {"error": str(exc)}
    return {
        "messages": norm_messages(messages),
        "tools": norm_tools(tools),
        "kwargs": norm_kwargs(kwargs),
        "thinking": kwargs.get("enable_thinking", True) is not False,
    }


def record(
    name: str,
    req: dict,
    grammar: bool = True,
    default_effort: str | None = None,
    rust_differs: str | None = None,
):
    """One corpus case: every step of `_anthropic` in the order the handler runs it.

    `default_effort` is the server's own `--reasoning-effort` under the request
    (`ChatDefaults.reasoning_effort`), which fills only a request that is on and names
    no level of its own. `rust_differs` marks a case the Python and Flowtilla answer
    differently on purpose; the key is left out when there is nothing to mark."""
    case = {
        "name": name,
        "req": req,
        "grammar_on": grammar,
        "default_effort": default_effort,
    }
    if rust_differs is not None:
        case["rust_differs"] = rust_differs
    case["on"] = translate(req, True)
    case["off"] = translate(req, False)
    tools = case["on"].get("tools")
    case["choice"] = step(
        lambda: {
            "kind": tool_choice_of(req.get("tool_choice"))[0],
            "name": tool_choice_of(req.get("tool_choice"))[1],
        }
    )

    def forced():
        offered, opening = forced_call(req.get("tool_choice"), tools, None)
        return {"tools": norm_tools(offered), "force": opening}

    case["forced"] = step(forced)
    case["max_tokens"] = step(lambda: _checked_max_tokens(req, "max_tokens"))
    case["format"] = format_step(req, grammar)
    response_format = case["format"].get("value")
    # `grammar_for` is handed the tools `forced_call` offered (`serve/handler.py` 1600-1601), so
    # "none" asks for no tools grammar. `step` stores its answer under "value".
    offered = (
        (case["forced"].get("value") or {}).get("tools")
        if "value" in case["forced"]
        else None
    )
    case["grammar"] = step(
        lambda: grammar_spec(
            grammar, offered, req.get("tool_choice"), req.get("tools"), response_format
        )
    )
    case["budget"] = budget_step(req)
    case["sampling"] = step(lambda: checked_sampling(req))
    case["logprobs"] = step(lambda: checked_logprobs(req))
    case["stop"] = step(lambda: stop_strings(req))
    return case


# ---------------------------------------------------------------- the corpus

BILLING = "x-anthropic-billing-header: cc_version=2.1.170.{v}; cc_entrypoint=sdk-cli; cch={c};"


def blocks(v="bf4", c="b145e"):
    """Claude Code's own shape: the header is the first text block (test_billing_stamp.py 24-27)."""
    return [
        {"type": "text", "text": BILLING.format(v=v, c=c)},
        {
            "type": "text",
            "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK.",
        },
    ]


TOOL = {
    "name": "get_weather",
    "description": "the weather",
    "input_schema": {"type": "object", "properties": {}},
}
ONE_MESSAGE = [{"role": "user", "content": "u"}]


def corpus():
    cases = []

    def add(name, req, **extra):
        cases.append(record(name, req, **extra))

    # ---- system: string, blocks, the billing stamp -------------------------------------------------------------
    add("no_system", {"messages": ONE_MESSAGE})
    add("system_string", {"system": "You are terse.", "messages": ONE_MESSAGE})
    add(
        "system_blocks",
        {
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_several_text_blocks",
        {
            "system": [
                {"type": "text", "text": "Be brief."},
                {"type": "text", "text": " Then answer."},
            ],
            "messages": ONE_MESSAGE,
        },
    )
    add("system_empty_string", {"system": "", "messages": ONE_MESSAGE})
    add("system_null", {"system": None, "messages": ONE_MESSAGE})
    add("system_blocks_empty_list", {"system": [], "messages": ONE_MESSAGE})
    add("system_cch_is_pinned", {"system": blocks(c="b145e"), "messages": ONE_MESSAGE})
    add(
        "system_cch_is_pinned_other",
        {"system": blocks(c="db3bf"), "messages": ONE_MESSAGE},
    )
    add(
        "system_cc_version_tail_is_pinned",
        {"system": blocks(v="bf4"), "messages": ONE_MESSAGE},
    )
    add(
        "system_cc_version_tail_is_pinned_other",
        {"system": blocks(v="473"), "messages": ONE_MESSAGE},
    )
    add(
        "system_a_plain_version_is_kept",
        {
            "system": "x-anthropic-billing-header: cc_version=2.1.220; cc_entrypoint=cli;You are",
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_string_is_pinned",
        {
            "system": BILLING.format(v="bf4", c="e4157") + "You are a Claude agent.",
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_only_at_the_start",
        {
            "system": "Hello.\n" + BILLING.format(v="bf4", c="e4157"),
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_header_only_in_a_user_message",
        {"messages": [{"role": "user", "content": BILLING.format(v="bf4", c="e4157")}]},
    )
    add(
        "system_cch_beyond_the_window",
        {
            "system": "x-anthropic-billing-header: cch=" + "a" * 17 + ";You are",
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_cch_far_from_the_start",
        {
            "system": "x-anthropic-billing-header: " + "x" * 160 + " cch=abcde;You are",
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_unterminated_header",
        {
            "system": "x-anthropic-billing-header: cc_version=2.1.170.bf4 cch=abcde",
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_plain_stamp_text",
        {
            "system": "You are a helpful assistant. cch=abc; cc_version=1.2.3.4;",
            "messages": ONE_MESSAGE,
        },
    )
    add(
        "system_image_block_is_not_pinned",
        {
            "system": [
                {"type": "text", "text": BILLING.format(v="bf4", c="b145e")},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AA==",
                    },
                },
            ],
            "messages": ONE_MESSAGE,
        },
    )
    # test_anthropic_mid_conversation_system: the first system stays first, the late one stays in place.
    add(
        "mid_conversation_system",
        {
            "system": [{"type": "text", "text": "You are terse."}],
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "1+1? digits only"}],
                },
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>digits</system-reminder>",
                        }
                    ],
                },
            ],
        },
    )

    # ---- message content shapes ---------------------------------------------------------------------------------
    add("content_string", {"messages": [{"role": "user", "content": "1+1?"}]})
    add(
        "content_null",
        {
            "messages": [
                {"role": "user", "content": None},
                {"role": "user", "content": "after"},
            ]
        },
    )
    add(
        "content_missing",
        {"messages": [{"role": "user"}, {"role": "user", "content": "after"}]},
    )
    add(
        "content_empty_list",
        {
            "messages": [
                {"role": "user", "content": []},
                {"role": "user", "content": "after"},
            ]
        },
    )
    add(
        "content_one_block",
        {"messages": [{"role": "user", "content": {"type": "text", "text": "one"}}]},
    )
    add("content_number", {"messages": [{"role": "user", "content": 5}]})
    add("content_bool", {"messages": [{"role": "user", "content": True}]})
    add(
        "content_block_not_an_object",
        {"messages": [{"role": "user", "content": ["hi"]}]},
    )
    add(
        "content_text_block",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "text", "text": "b"},
                    ],
                }
            ]
        },
    )
    add(
        "content_input_text_block",
        {
            "messages": [
                {"role": "user", "content": [{"type": "input_text", "text": "a"}]}
            ]
        },
    )
    add(
        "content_block_without_a_type",
        {"messages": [{"role": "user", "content": [{"text": "no type"}]}]},
    )
    add(
        "content_block_with_an_unknown_type",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "server_tool_use", "id": "s1"},
                        {"type": "text", "text": "kept"},
                    ],
                }
            ]
        },
    )
    # `file` and `input_file` are the Chat Completions and Responses spellings of a document
    # block. basalt @ 0db0a4faa `serve/frontend.py` 801 collects only `document`, so these two
    # fall through the chain of `if`s and are dropped in silence, and the translation drops them
    # too (the message keeps its text part; a message with nothing left is not appended).
    add(
        "content_file_block_python_drops",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "file", "file": {}},
                    ],
                }
            ]
        },
    )
    add(
        "content_input_file_block_python_drops",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "input_file", "input_file": {}},
                    ],
                }
            ]
        },
    )
    add(
        "content_text_that_is_not_a_string",
        {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
    )
    add(
        "content_image_base64",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what is this?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": "AA==",
                            },
                        },
                    ],
                }
            ]
        },
    )
    add(
        "content_image_without_a_media_type",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "data": "AA=="}}
                    ],
                }
            ]
        },
    )
    add(
        "content_image_url_source",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "url", "url": "http://x/a.png"},
                        }
                    ],
                }
            ]
        },
    )
    add(
        "content_image_path_source",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "url", "path": "/tmp/a.png"},
                        }
                    ],
                }
            ]
        },
    )
    # A video part: Python keeps the item (serve/frontend.py 236-237) and Flowtilla carries it as a
    # `ContentPart::Video` (IR-13), so these are compared, not marked. The source and the
    # `fps`/`max_frames` the part asks for are recorded exactly as `_video_item` built them.
    add(
        "content_video_part_python_keeps",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "a"},
                        {"type": "video", "source": "http://x/a.mp4"},
                    ],
                }
            ]
        },
    )
    add(
        "content_video_only_python_keeps",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "video", "source": "http://x/a.mp4"}],
                }
            ]
        },
    )
    # A video part in a tool result's content and in a list `system`: carried at the same two check
    # positions (serve/frontend.py 812 and 776).
    add(
        "tool_result_video_python_keeps",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "video", "source": "v"}],
                        }
                    ],
                }
            ]
        },
    )
    add(
        "system_video_python_keeps",
        {
            "system": [{"type": "text", "text": "s"}, {"type": "video", "source": "v"}],
            "messages": ONE_MESSAGE,
        },
    )

    # ---- roles and the messages list ----------------------------------------------------------------------------
    add("role_missing", {"messages": [{"content": "hi"}]})
    add("role_empty", {"messages": [{"role": "", "content": "hi"}]})
    add("role_a_number", {"messages": [{"role": 5, "content": "hi"}]})
    # `_late_system_to_user` (serve/frontend.py 557-560) maps only `system`; a `developer` role
    # later in the conversation keeps its own word. The translation carries that word as
    # `Role::Developer`, which the Qwen4 encoder renders as a system turn at any position
    # (serve/models/qwen4_encoding.py 156-158), so the case compares.
    add(
        "developer_message_after_the_first",
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "developer", "content": "b"},
            ]
        },
    )
    add("messages_a_number", {"messages": 5})
    add("messages_item_not_an_object", {"messages": ["hi"]})
    add(
        "messages_a_json_string",
        {"messages": json.dumps([{"role": "user", "content": "1+1?"}])},
    )
    add(
        "messages_a_json_string_that_is_not_a_list",
        {"messages": json.dumps({"role": "user"})},
    )
    add("messages_a_string_that_is_not_json", {"messages": "not json"})

    # ---- thinking blocks ----------------------------------------------------------------------------------------
    add(
        "thinking_block_kept_as_text",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "let me think"},
                        {"type": "text", "text": "4"},
                    ],
                }
            ]
        },
    )
    add(
        "thinking_block_without_a_thinking_field",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "thinking"}, {"type": "text", "text": "4"}],
                }
            ]
        },
    )
    add(
        "thinking_block_with_an_empty_thinking",
        {
            "messages": [
                {"role": "assistant", "content": [{"type": "thinking", "thinking": ""}]}
            ]
        },
    )
    add(
        "thinking_block_not_a_string",
        {
            "messages": [
                {"role": "assistant", "content": [{"type": "thinking", "thinking": 5}]}
            ]
        },
    )
    add(
        "thinking_block_only",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "hmm"}],
                }
            ]
        },
    )

    # ---- tool_use and tool_result -------------------------------------------------------------------------------
    add(
        "assistant_tool_use",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {"command": "ls"},
                        }
                    ],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_without_input",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "name": "Bash"}],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_with_an_empty_input",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_with_a_list_input",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": [1, 2],
                        }
                    ],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_with_a_zero_input",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": 0}
                    ],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_without_a_name",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "t1", "input": {}}],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_with_an_empty_name",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "", "input": {}}
                    ],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "assistant_tool_use_without_an_id",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "name": "Bash", "input": {}}],
                }
            ],
            "tools": [TOOL],
        },
    )
    add(
        "two_tool_uses_in_order",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                }
            ],
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
        },
    )
    add(
        "tool_result_with_a_string_content",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "a.py"}
                    ],
                },
            ],
            "tools": [TOOL],
        },
    )
    add(
        "tool_result_with_a_list_content",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "text", "text": "a.py"}],
                        }
                    ],
                },
            ],
            "tools": [TOOL],
        },
    )
    add(
        "tool_result_without_a_content",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1"}],
                },
            ],
            "tools": [TOOL],
        },
    )
    add(
        "tool_result_with_a_null_content",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": None}
                    ],
                },
            ],
            "tools": [TOOL],
        },
    )
    add(
        "tool_result_with_a_bad_content",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": 5}
                    ],
                },
            ],
            "tools": [TOOL],
        },
    )
    add(
        "tool_result_with_two_results",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "a"},
                        {"type": "tool_result", "tool_use_id": "t2", "content": "b"},
                    ],
                },
            ],
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
        },
    )
    add(
        "tool_result_as_a_whole_user_message",
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "a"}
                    ],
                }
            ]
        },
    )

    # ---- tools --------------------------------------------------------------------------------------------------
    add("tools_with_an_input_schema", {"messages": ONE_MESSAGE, "tools": [TOOL]})
    add(
        "tools_without_an_input_schema",
        {"messages": ONE_MESSAGE, "tools": [{"name": "Bash"}]},
    )
    add(
        "tools_with_a_null_input_schema",
        {"messages": ONE_MESSAGE, "tools": [{"name": "Bash", "input_schema": None}]},
    )
    add(
        "tools_with_an_empty_input_schema",
        {"messages": ONE_MESSAGE, "tools": [{"name": "Bash", "input_schema": {}}]},
    )
    add(
        "tools_without_a_description",
        {"messages": ONE_MESSAGE, "tools": [{"name": "Bash", "input_schema": {}}]},
    )
    add("tools_null", {"messages": ONE_MESSAGE, "tools": None})
    add("tools_empty_list", {"messages": ONE_MESSAGE, "tools": []})
    add("tools_a_string", {"messages": ONE_MESSAGE, "tools": "auto"})
    add("tools_a_list_of_strings", {"messages": ONE_MESSAGE, "tools": ["get_weather"]})
    add(
        "tools_a_tool_without_a_name",
        {"messages": ONE_MESSAGE, "tools": [{"description": "no name"}]},
    )
    add(
        "tools_a_tool_with_an_empty_name",
        {"messages": ONE_MESSAGE, "tools": [{"name": ""}]},
    )
    add(
        "tools_a_schema_that_is_a_string",
        {"messages": ONE_MESSAGE, "tools": [{"name": "f", "input_schema": "x"}]},
    )
    add(
        "tools_a_schema_that_is_a_list",
        {"messages": ONE_MESSAGE, "tools": [{"name": "f", "input_schema": [1]}]},
    )
    add(
        "tools_a_schema_that_is_a_bool",
        {"messages": ONE_MESSAGE, "tools": [{"name": "f", "input_schema": True}]},
    )
    add(
        "tools_a_schema_that_is_a_number",
        {"messages": ONE_MESSAGE, "tools": [{"name": "f", "input_schema": 5}]},
    )

    # ---- tool_choice --------------------------------------------------------------------------------------------
    add(
        "tool_choice_auto",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": "auto"},
    )
    add("tool_choice_absent", {"messages": ONE_MESSAGE, "tools": [TOOL]})
    add(
        "tool_choice_none",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": "none"},
    )
    add(
        "tool_choice_none_object",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": {"type": "none"}},
    )
    add(
        "tool_choice_any",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": {"type": "any"}},
    )
    add(
        "tool_choice_required",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": "required"},
    )
    add(
        "tool_choice_named_tool",
        {
            "messages": ONE_MESSAGE,
            "tools": [TOOL],
            "tool_choice": {"type": "tool", "name": "get_weather"},
        },
    )
    add(
        "tool_choice_named_function",
        {
            "messages": ONE_MESSAGE,
            "tools": [TOOL],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        },
    )
    add(
        "tool_choice_named_tool_that_is_absent",
        {
            "messages": ONE_MESSAGE,
            "tools": [TOOL],
            "tool_choice": {"type": "tool", "name": "ghost"},
        },
    )
    add(
        "tool_choice_required_without_tools",
        {"messages": ONE_MESSAGE, "tool_choice": "required"},
    )
    add(
        "tool_choice_required_with_two_tools",
        {
            "messages": ONE_MESSAGE,
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
            "tool_choice": "required",
        },
    )
    add(
        "tool_choice_a_value_it_does_not_know",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": "maybe"},
    )
    # An object `tool_choice` the Python does not know is not here: its refusal names
    # the value with `json.dumps`, whose `": "` separator LC1's `truncate_json`
    # (`openai/request.rs` 988-992) does not write, and the two texts differ. A scalar
    # value is the same text on both sides, so that one is in the corpus.
    add(
        "tool_choice_a_number",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": 42},
    )
    add(
        "tool_choice_a_bool",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": True},
    )
    add(
        "tool_choice_a_named_choice_without_a_name",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": {"type": "tool"}},
    )
    add(
        "tool_choice_null",
        {"messages": ONE_MESSAGE, "tools": [TOOL], "tool_choice": None},
    )

    # ---- max_tokens --------------------------------------------------------------------------------------------
    add("max_tokens_absent", {"messages": ONE_MESSAGE})
    add("max_tokens_a_number", {"messages": ONE_MESSAGE, "max_tokens": 64})
    add("max_tokens_zero", {"messages": ONE_MESSAGE, "max_tokens": 0})
    add("max_tokens_minus_one", {"messages": ONE_MESSAGE, "max_tokens": -1})
    add("max_tokens_a_bool", {"messages": ONE_MESSAGE, "max_tokens": True})
    add("max_tokens_a_string", {"messages": ONE_MESSAGE, "max_tokens": "64"})
    add("max_tokens_minus_two", {"messages": ONE_MESSAGE, "max_tokens": -2})
    add("max_tokens_null", {"messages": ONE_MESSAGE, "max_tokens": None})
    add("max_tokens_a_float", {"messages": ONE_MESSAGE, "max_tokens": 64.0})
    add(
        "max_completion_tokens_is_not_an_thropic_field",
        {"messages": ONE_MESSAGE, "max_completion_tokens": 64},
    )

    # ---- thinking and effort ------------------------------------------------------------------------------------
    add(
        "thinking_disabled", {"messages": ONE_MESSAGE, "thinking": {"type": "disabled"}}
    )
    add(
        "thinking_enabled_without_a_budget",
        {"messages": ONE_MESSAGE, "thinking": {"type": "enabled"}},
    )
    add(
        "thinking_budget_30",
        {"messages": ONE_MESSAGE, "thinking": {"type": "enabled", "budget_tokens": 30}},
    )
    add(
        "thinking_budget_2048_is_low",
        {"messages": ONE_MESSAGE, "thinking": {"budget_tokens": 2048}},
    )
    add(
        "thinking_budget_2049_is_medium",
        {"messages": ONE_MESSAGE, "thinking": {"budget_tokens": 2049}},
    )
    add(
        "thinking_budget_8192_is_medium",
        {"messages": ONE_MESSAGE, "thinking": {"budget_tokens": 8192}},
    )
    add(
        "thinking_budget_8193_is_high",
        {"messages": ONE_MESSAGE, "thinking": {"budget_tokens": 8193}},
    )
    add(
        "thinking_budget_zero",
        {"messages": ONE_MESSAGE, "thinking": {"budget_tokens": 0}},
    )
    add("thinking_a_string", {"messages": ONE_MESSAGE, "thinking": "enabled"})
    add("thinking_null", {"messages": ONE_MESSAGE, "thinking": None})
    add(
        "thinking_a_disabled_type_with_a_budget",
        {
            "messages": ONE_MESSAGE,
            "thinking": {"type": "disabled", "budget_tokens": 30},
        },
    )
    add(
        "output_config_effort_high",
        {"messages": ONE_MESSAGE, "output_config": {"effort": "high"}},
    )
    add(
        "output_config_effort_none",
        {"messages": ONE_MESSAGE, "output_config": {"effort": "none"}},
    )
    add(
        "output_config_effort_xhigh",
        {"messages": ONE_MESSAGE, "output_config": {"effort": "xhigh"}},
    )
    add(
        "output_config_effort_a_number",
        {"messages": ONE_MESSAGE, "output_config": {"effort": 7}},
    )
    add(
        "output_config_effort_a_bool",
        {"messages": ONE_MESSAGE, "output_config": {"effort": False}},
    )
    add(
        "output_config_effort_an_empty_string",
        {"messages": ONE_MESSAGE, "output_config": {"effort": ""}},
    )
    add(
        "output_config_effort_unknown",
        {"messages": ONE_MESSAGE, "output_config": {"effort": "lots"}},
    )
    add(
        "output_config_effort_wins_over_a_budget",
        {
            "messages": ONE_MESSAGE,
            "thinking": {"budget_tokens": 30},
            "output_config": {"effort": "high"},
        },
    )
    add(
        "output_config_is_not_an_object",
        {"messages": ONE_MESSAGE, "output_config": "high"},
    )
    add(
        "reasoning_budget_tokens_asks_for_thinking",
        {"messages": ONE_MESSAGE, "reasoning_budget_tokens": 30},
    )
    add(
        "thinking_budget_tokens_asks_for_thinking",
        {"messages": ONE_MESSAGE, "thinking_budget_tokens": 30},
    )
    add(
        "a_budget_the_request_spells_itself_wins",
        {
            "messages": ONE_MESSAGE,
            "reasoning_budget_tokens": 10,
            "thinking": {"type": "enabled", "budget_tokens": 30},
        },
    )
    add(
        "a_bad_budget_is_a_400",
        {"messages": ONE_MESSAGE, "reasoning_budget_tokens": "x"},
    )

    # ---- output_config.format ------------------------------------------------------------------------------------
    add(
        "format_json_schema",
        {
            "messages": ONE_MESSAGE,
            "max_tokens": 8,
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {}},
                }
            },
        },
    )
    add(
        "format_a_type_that_is_not_json_schema",
        {"messages": ONE_MESSAGE, "output_config": {"format": {"type": "json_object"}}},
    )
    add(
        "format_a_schema_that_is_not_an_object_root",
        {
            "messages": ONE_MESSAGE,
            "output_config": {
                "format": {"type": "json_schema", "schema": {"type": "string"}}
            },
        },
    )
    add(
        "format_a_schema_that_is_missing",
        {"messages": ONE_MESSAGE, "output_config": {"format": {"type": "json_schema"}}},
    )
    add(
        "format_a_ref_that_is_not_local",
        {
            "messages": ONE_MESSAGE,
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "$ref": "http://x/s"},
                }
            },
        },
    )
    add(
        "format_not_an_object",
        {"messages": ONE_MESSAGE, "output_config": {"format": "json_schema"}},
    )
    add(
        "format_the_older_top_level_field",
        {
            "messages": ONE_MESSAGE,
            "output_format": {"type": "json_schema", "schema": {"type": "object"}},
        },
    )
    add(
        "format_with_grammar_off",
        {
            "messages": ONE_MESSAGE,
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {}},
                }
            },
        },
        grammar=False,
    )
    add(
        "format_with_tools",
        {
            "messages": ONE_MESSAGE,
            "tools": [TOOL],
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {"type": "object", "properties": {}},
                }
            },
        },
    )

    # ---- stop and stop_sequences --------------------------------------------------------------------------------
    add("stop_absent", {"messages": ONE_MESSAGE})
    add("stop_a_string", {"messages": ONE_MESSAGE, "stop": "END"})
    add("stop_a_list", {"messages": ONE_MESSAGE, "stop": ["END", "gamma"]})
    add("stop_an_empty_list", {"messages": ONE_MESSAGE, "stop": []})
    add("stop_a_number", {"messages": ONE_MESSAGE, "stop": 5})
    add("stop_a_list_with_a_number", {"messages": ONE_MESSAGE, "stop": ["a", 1]})
    add("stop_too_many", {"messages": ONE_MESSAGE, "stop": ["a", "b", "c", "d", "e"]})
    add(
        "stop_an_empty_string_is_dropped",
        {"messages": ONE_MESSAGE, "stop": ["", "END"]},
    )
    add("stop_null", {"messages": ONE_MESSAGE, "stop": None})
    add(
        "stop_sequences_a_list",
        {"messages": ONE_MESSAGE, "stop_sequences": ["END", "gamma"]},
    )
    add("stop_sequences_an_empty_list", {"messages": ONE_MESSAGE, "stop_sequences": []})
    add("stop_sequences_a_string", {"messages": ONE_MESSAGE, "stop_sequences": "END"})
    add(
        "stop_sequences_a_list_with_a_number",
        {"messages": ONE_MESSAGE, "stop_sequences": [1]},
    )
    add(
        "stop_sequences_an_empty_string_is_dropped",
        {"messages": ONE_MESSAGE, "stop_sequences": ["", "END"]},
    )
    add(
        "stop_wins_over_stop_sequences",
        {"messages": ONE_MESSAGE, "stop": ["A"], "stop_sequences": ["B"]},
    )
    add(
        "stop_null_falls_back_to_stop_sequences",
        {"messages": ONE_MESSAGE, "stop": None, "stop_sequences": ["B"]},
    )
    add("stop_sequences_null", {"messages": ONE_MESSAGE, "stop_sequences": None})

    # ---- sampling and logprobs -----------------------------------------------------------------------------------
    add("temperature_out_of_range", {"messages": ONE_MESSAGE, "temperature": -1})
    add("top_p_out_of_range", {"messages": ONE_MESSAGE, "top_p": 2})
    add("mirostat_is_refused", {"messages": ONE_MESSAGE, "mirostat": 2})
    add("logprobs_true", {"messages": ONE_MESSAGE, "logprobs": True})
    add(
        "logprobs_with_top_logprobs",
        {"messages": ONE_MESSAGE, "logprobs": True, "top_logprobs": 3},
    )
    add("logprobs_a_string", {"messages": ONE_MESSAGE, "logprobs": "yes"})
    add("top_logprobs_without_logprobs", {"messages": ONE_MESSAGE, "top_logprobs": 3})
    add(
        "top_logprobs_out_of_range",
        {"messages": ONE_MESSAGE, "logprobs": True, "top_logprobs": 21},
    )

    # ---- the order of the checks: the first failure is the error ------------------------------------------------
    add(
        "a_bad_tool_choice_before_a_bad_max_tokens",
        {
            "messages": ONE_MESSAGE,
            "tools": [TOOL],
            "tool_choice": "maybe",
            "max_tokens": -2,
        },
    )
    add(
        "a_bad_max_tokens_before_a_bad_format",
        {
            "messages": ONE_MESSAGE,
            "max_tokens": -2,
            "output_config": {"format": {"type": "json_object"}},
        },
    )
    add(
        "a_bad_format_before_a_bad_stop",
        {
            "messages": ONE_MESSAGE,
            "output_config": {"format": {"type": "json_object"}},
            "stop_sequences": "END",
        },
    )
    add(
        "a_bad_stop_after_a_good_everything",
        {"messages": ONE_MESSAGE, "stop_sequences": [1]},
    )

    # ---- the server's default effort under a request that asks nothing -------------
    add(
        "a_default_effort_under_an_unasked_request",
        {"messages": ONE_MESSAGE},
        default_effort="high",
    )
    add(
        "a_default_effort_under_a_disabled_thinking",
        {"messages": ONE_MESSAGE, "thinking": {"type": "disabled"}},
        default_effort="high",
    )
    add(
        "a_default_effort_under_an_effort",
        {"messages": ONE_MESSAGE, "output_config": {"effort": "low"}},
        default_effort="high",
    )
    add(
        "a_default_effort_under_a_budget",
        {"messages": ONE_MESSAGE, "thinking": {"budget_tokens": 30}},
        default_effort="high",
    )
    add(
        "a_bad_messages_before_a_bad_tool_choice",
        {"messages": [{"role": 5, "content": "hi"}], "tool_choice": "maybe"},
    )
    add(
        "a_bad_tool_before_a_bad_max_tokens",
        {"messages": ONE_MESSAGE, "tools": [{"name": ""}], "max_tokens": -2},
    )

    # ---- the order of the checks inside ONE message (serve/frontend.py 808-819) ------------------
    # The loop only collects the `tool_use` blocks; `_parts_of(parts)` (816) and then
    # `_checked_tool_call` (819) run after it, so a later block's refusal is the message's
    # and a nameless tool use is never the error beside one.
    add(
        "a_nameless_tool_use_beside_a_bad_tool_result",
        {
            "tools": [TOOL],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": 5},
                    ],
                }
            ],
        },
    )
    add(
        "a_bad_text_beside_a_nameless_tool_use",
        {
            "tools": [TOOL],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": 5},
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                    ],
                }
            ],
        },
    )
    add(
        "a_nameless_tool_use_beside_a_block_that_is_not_an_object",
        {
            "tools": [TOOL],
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1"}, 7]}
            ],
        },
    )

    # ---- the block types and fields the translation does not read --------------------------------
    # A `redacted_thinking` is neither of the chain's kinds and is dropped, as an unknown
    # type is; `is_error` and `disable_parallel_tool_use` are not read by
    # `anthropic_to_messages` at all.
    add(
        "a_redacted_thinking_block_is_dropped",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "Ax"},
                        {"type": "text", "text": "4"},
                    ],
                }
            ]
        },
    )
    add(
        "a_tool_result_with_is_error",
        {
            "tools": [TOOL],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "no",
                            "is_error": True,
                        }
                    ],
                },
            ],
        },
    )
    add(
        "disable_parallel_tool_use_is_not_read",
        {"messages": ONE_MESSAGE, "disable_parallel_tool_use": True},
    )

    # `_order_chat_tool_results` (serve/frontend.py 640-661, called at 836) restores a complete,
    # unambiguous run of tool results to its assistant's call order, and the translation ports it:
    # the run is reordered only when the lengths match, every id is a non-empty string, neither
    # side repeats an id and the two sets are equal. Each condition that leaves the run alone is a
    # case of its own.
    def results(ids):
        return {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": i, "content": i} for i in ids
            ],
        }

    def conversation(ids):
        return {
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
                results(ids),
            ],
        }

    add("tool_results_out_of_call_order", conversation(["t2", "t1"]))
    add("tool_results_in_call_order", conversation(["t1", "t2"]))
    add("tool_results_one_for_two_calls", conversation(["t1"]))
    add("tool_results_a_repeated_id", conversation(["t1", "t1"]))
    add("tool_results_the_sets_differ", conversation(["t1", "t3"]))
    add("tool_results_with_no_assistant_before", {"messages": [results(["t2", "t1"])]})
    add(
        "tool_results_with_an_empty_id",
        {
            "tools": [TOOL],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "", "name": "Bash", "input": {}}
                    ],
                },
                results([""]),
            ],
        },
    )
    # A repeated id on the CALL side: the sets still match and the lengths still match, so
    # only `len(set(calls)) == len(calls)` (651) leaves this run alone. Reordering it would
    # be observable - the run would come back a, b, c instead of b, a, c.
    add(
        "tool_results_a_repeated_call_id",
        {
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t2", "content": "b"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "a"},
                        {"type": "tool_result", "tool_use_id": "t2", "content": "c"},
                    ],
                },
            ],
        },
    )

    # A SECOND run: `order_tool_results` walks the whole list (640-661), so every run of tool
    # results is restored, not only the first. Two runs, both out of order, and one where only
    # the second is.
    def two_runs(first, second):
        return {
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
                results(first),
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t3", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t4", "name": "Read", "input": {}},
                    ],
                },
                results(second),
            ],
        }

    add("tool_results_two_runs_both_out_of_order", two_runs(["t2", "t1"], ["t4", "t3"]))
    add(
        "tool_results_second_run_only_out_of_order",
        two_runs(["t1", "t2"], ["t4", "t3"]),
    )
    # A run followed by a text block in the same user message: the Python's loop appends the tool
    # results where it meets them (812-814) and the carrier message after them (815-819), so the
    # run is followed by a user message and the reorder must not swallow it.
    add(
        "tool_results_run_after_a_text_turn",
        {
            "tools": [TOOL, {"name": "Read", "input_schema": {}}],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t2", "content": "b"},
                        {"type": "tool_result", "tool_use_id": "t1", "content": "a"},
                        {"type": "text", "text": "and now"},
                    ],
                },
            ],
        },
    )

    return cases


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    cases = corpus()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"cases": cases}, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT} with {len(cases)} cases")


if __name__ == "__main__":
    main()
