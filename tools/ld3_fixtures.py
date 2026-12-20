#!/usr/bin/env python3
"""Golden fixtures for the Responses API request translation (lane D, LD3).

The Python reference tree is taken from the environment and only from it: `$BASALT_REF` must be set, the generator
exits with a message when it is not, and no home-directory default stands in for it.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/ld3_fixtures.py

Writes crates/flowtilla-api/tests/data/responses/request/translate.json:

    {"cases": [{"name": <str>, "request": {...}, "first_error": <err|null>, "rust_differs": <str|null>,
                "messages": <[msg]|null>, "tools": <[tool]|null>, "names": {...}|null,
                "skipped": [...]|null, "text_format": <...|null>, "logprobs": <...|null>,
                "kwargs": {...}|null, "thinking": <bool|null>,
                "forced": {"tools":..., "opening":..., "name":..., "chosen":...}|null,
                "check_request": ..., "messages_error": ..., "tools_error": ..., "kwargs_error": ...,
                "text_format_error": ..., "logprobs_error": ...}, ...]}

`thinking` is Python's `Service.thinking_on` (basalt @ 0db0a4faa `serve/service.py` 1383-1389) applied to
the kwargs `template_kwargs` built - `kwargs.get("enable_thinking", True) is not False` - and `null` when the
step refused (no kwargs, no thinking to record; the route refuses such a request too). The dialect's
`none_effort` exception at 1389 is out of scope: the corpora assume a template without its own none level;
`minimal_off` (1391-1395: `minimal` is thinking off for a template without that level) is
template-dependent too, and out of scope.

Every field is the Python's output recorded as produced: nothing is filtered, mapped or invented, and a difference the
Rust cannot match is marked `rust_differs` rather than edited away. Most of those marks are a design choice - this
crate refuses a part the engine cannot carry - but the two `more-samplers gate` marks are not: they are a known gap,
the server's `--more-samplers` config this translation does not read yet (LC5). The IR-3 mark ("reasoning_content not
carried") is gone: TR1 gave `ChatMessage` the field and the translation carries it, so the reasoning cases compare
normally and carry no mark. One test in `tests/responses_ld3_request.rs` pins the full list of marked cases and their
reasons.

Each case runs the request half of basalt @ 0db0a4faa serve/api/responses.py against a request dict and records what
the Python produces - `check_request`, `input_messages`, `request_tools`, `forced_call`, `text_format`,
`requested_logprobs` and `template_kwargs` - or the `ResponsesError`'s (message, param, code, status, kind). The
per-step `*_error` fields are each step's own error, unwrapped; `first_error` is the first `ResponsesError` the check
order of serve/handler.py 1243-1306 raises for that request, in the route's own wrapping, so the Rust translation of
`responses_request` can be compared against it error for error.

`input_messages` is recorded with each tool message's private `_call_id` kept: `_order_tool_results` drops it at the
end, so a spy reads the ids off the message objects before the real function runs and puts them back on those same
objects after - the real function does the sorting and the dropping, unchanged. The Rust `ChatMessage.tool_call_id` and
`ToolCall.id` carry that id, so the fixture must too. `stable_tool_order` is reset before every `request_tools` call:
the Rust translation is a pure function and keeps the tool order the client sent, which is what `stable_tool_order`
answers for a first-seen tool set.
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
    sys.exit(
        f"BASALT_REF={ROOT} is not a directory: it must name the Python reference tree"
    )
sys.path.insert(0, str(ROOT))

from serve import frontend
from serve.api import documents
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


OUT = (
    Path(__file__).resolve().parents[1]
    / "crates/flowtilla-api/tests/data/responses/request/translate.json"
)

# The Codex-shaped history the task asks for: instructions, a developer message, a user message, a reasoning item
# with our encrypted_content, a function_call and its output.
CODEX_ENCRYPTED = (
    ra.ENCRYPTED_PREFIX
    + base64.b64encode(json.dumps({"text": "plan the edit"}).encode()).decode()
)
CODEX_INPUT = [
    {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "edit it"}],
    },
    {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "content": [{"type": "reasoning_text", "text": "look first"}],
    },
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Looking."}],
    },
    {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "c1",
        "name": "exec_command",
        "arguments": '{"cmd":"cat a"}',
    },
    {"type": "function_call_output", "call_id": "c1", "output": "before"},
]

TOOLS = [
    {
        "type": "function",
        "name": "exec_command",
        "description": "Runs a command.",
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
        },
    }
]

# A video part's source and a text document's bytes, as data: URLs. The Python keeps a video as a video item and
# expands a document to its text (`serve/frontend.py` 231-233, `serve/api/documents.py` 52-70); the engine's
# ContentPart is text and images only, so the Rust refuses both and the case is marked.
VIDEO_DATA = "data:video/mp4;base64,AAAA"
TEXT_DATA = "data:text/plain;base64," + base64.b64encode(b"hello document").decode()


def corpus():
    """The request dicts: every rule and every error of the request half, Codex shapes included."""
    cases = []

    def add(name, req):
        cases.append((name, req))

    # ---- input_messages: the shapes of `input` and `instructions` ----
    add(
        "string-input-is-one-user-message",
        {"model": "basalt", "input": "hi", "instructions": "Be brief."},
    )
    add("instructions-only", {"instructions": "sys", "input": "q"})
    add("empty-instructions-dropped", {"instructions": "", "input": "q"})
    add("null-instructions-dropped", {"instructions": None, "input": "q"})
    add("missing-input-is-refused", {"model": "basalt"})
    add("input-not-string-or-list", {"input": 5})
    add("input-item-not-object", {"input": ["hi"]})
    add("message-without-type-or-role", {"input": [{"content": "x"}]})
    add("unknown-message-role", {"input": [{"role": "robot", "content": "x"}]})
    add(
        "developer-content-parts-join",
        {
            "instructions": "I",
            "input": [
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {"type": "input_text", "text": "D1"},
                        {"type": "input_text", "text": "D2"},
                    ],
                },
                {"role": "user", "content": "u"},
                {"type": "message", "role": "developer", "content": "late"},
            ],
        },
    )
    add(
        "late-system-becomes-user",
        {
            "input": [
                {"role": "system", "content": "first"},
                {"role": "user", "content": "u"},
                {"role": "system", "content": "later"},
            ]
        },
    )
    add(
        "leading-system-merge-skips-non-string",
        {
            "input": [
                {"role": "system", "content": "a"},
                {"role": "system", "content": [{"type": "input_text", "text": "b"}]},
                {"role": "system", "content": "c"},
            ]
        },
    )
    add(
        "single-leading-system-untouched",
        {"input": [{"role": "system", "content": "only"}]},
    )

    # ---- reasoning items ----
    add(
        "reasoning-text-joined",
        {
            "input": [
                {"role": "user", "content": "q"},
                {
                    "type": "reasoning",
                    "content": [
                        {"type": "reasoning_text", "text": "a"},
                        {"type": "reasoning_text", "text": "b"},
                    ],
                },
                {"role": "assistant", "content": "a"},
            ]
        },
    )
    add(
        "reasoning-encrypted-content-basalt-r1",
        {
            "input": [
                {"role": "user", "content": "q"},
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": CODEX_ENCRYPTED,
                },
                {"role": "assistant", "content": "a"},
            ]
        },
    )
    add(
        "reasoning-foreign-encrypted-ignored",
        {
            "input": [
                {"role": "user", "content": "q"},
                {
                    "type": "reasoning",
                    "encrypted_content": "gAAAAAB-someone-elses",
                    "summary": [],
                },
                {"role": "assistant", "content": "a"},
            ]
        },
    )
    add(
        "reasoning-encrypted-content-damaged",
        {
            "input": [
                {"type": "reasoning", "encrypted_content": ra.ENCRYPTED_PREFIX + "!!"}
            ]
        },
    )
    add(
        "reasoning-encrypted-content-wrong-shape",
        {
            "input": [
                {
                    "type": "reasoning",
                    "encrypted_content": ra.ENCRYPTED_PREFIX
                    + base64.b64encode(json.dumps({"text": 123}).encode()).decode(),
                }
            ]
        },
    )
    add("reasoning-content-not-array", {"input": [{"type": "reasoning", "content": 5}]})
    add(
        "reasoning-text-not-string",
        {
            "input": [
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": 42}],
                }
            ]
        },
    )
    add(
        "reasoning-starts-new-turn-after-content",
        {
            "input": [
                {"role": "assistant", "content": "first"},
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "think"}],
                },
                {"role": "assistant", "content": "second"},
            ]
        },
    )

    # ---- function_call / function_call_output ----
    add(
        "function-call-joins-open-turn",
        {
            "input": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": ""},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "f",
                    "arguments": '{"a":1}',
                },
            ]
        },
    )
    add(
        "function-call-after-reasoning-new-turn",
        {
            "input": [
                {"role": "assistant", "content": "x", "tool_calls": []},
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "t"}],
                },
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "f",
                    "arguments": "{}",
                },
            ]
        },
    )
    add(
        "function-call-namespaced",
        {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "spawn",
                    "namespace": "multi_agent_v1",
                    "arguments": "{}",
                }
            ]
        },
    )
    add(
        "function-call-namespace-not-string",
        {"input": [{"type": "function_call", "name": "f", "namespace": 7}]},
    )
    add(
        "function-call-call-id-not-string",
        {"input": [{"type": "function_call", "name": "f", "call_id": ["bad"]}]},
    )
    add("function-call-no-name", {"input": [{"type": "function_call", "call_id": "c"}]})
    add(
        "function-call-cut-off-arguments",
        {
            "input": [
                {"role": "user", "content": "q"},
                {
                    "type": "function_call",
                    "call_id": "c",
                    "name": "f",
                    "arguments": '{"a',
                },
                {"type": "function_call_output", "call_id": "c", "output": "x"},
            ]
        },
    )
    add(
        "function-call-object-arguments",
        {
            "input": [
                {
                    "type": "function_call",
                    "call_id": "c",
                    "name": "f",
                    "arguments": {"a": 1},
                }
            ]
        },
    )
    add(
        "function-call-arguments-not-string",
        {
            "input": [
                {"type": "function_call", "call_id": "c", "name": "f", "arguments": 5}
            ]
        },
    )
    add(
        "custom-tool-call",
        {
            "input": [
                {
                    "type": "custom_tool_call",
                    "call_id": "c",
                    "name": "exec",
                    "input": "raw",
                }
            ]
        },
    )
    add(
        "custom-tool-call-no-input",
        {"input": [{"type": "custom_tool_call", "call_id": "c", "name": "exec"}]},
    )
    add(
        "function-call-output-reordered",
        {
            "input": [
                {"role": "assistant", "content": "", "tool_calls": []},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "a",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "c2",
                    "name": "b",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "c2", "output": "second"},
                {"type": "function_call_output", "call_id": "c1", "output": "first"},
            ]
        },
    )
    add(
        "function-call-output-call-id-not-string",
        {
            "input": [
                {"type": "function_call_output", "call_id": {"x": 1}, "output": "ok"}
            ]
        },
    )
    add(
        "function-call-output-object",
        {
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": {"result": "ok"},
                }
            ]
        },
    )
    add(
        "function-call-output-content-parts",
        {
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": [{"type": "input_text", "text": "before"}],
                }
            ]
        },
    )
    # `_tool_output` (serve/api/responses.py 149-157) wraps a media object in a one-element list before `_content`
    # sees it, so a bare image object is a tool message holding that image; an object that is not media is the
    # result written as Python's json.dumps writes it. Both halves are parity: the Rust translation must agree.
    add(
        "function-call-output-image-object",
        {
            "input": [
                {"type": "function_call", "name": "f", "call_id": "c"},
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,AAAA",
                    },
                },
            ]
        },
    )
    add(
        "function-call-output-image-url-object",
        {
            "input": [
                {"type": "function_call", "name": "f", "call_id": "c"},
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": {
                        "type": "image_url",
                        "image_url": "data:image/png;base64,AAAA",
                    },
                },
            ]
        },
    )
    add(
        "function-call-output-input-text-object",
        {
            "input": [
                {"type": "function_call", "name": "f", "call_id": "c"},
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": {"type": "input_text", "text": "hi"},
                },
            ]
        },
    )

    # ---- unsupported / skipped input items ----
    add(
        "item-reference-refused", {"input": [{"type": "item_reference", "id": "msg_1"}]}
    )
    add("unknown-input-type-named", {"input": [{"type": "web_search_call"}]})
    add(
        "additional-tools-skipped",
        {
            "input": [
                {"role": "user", "content": "q"},
                {
                    "type": "additional_tools",
                    "id": "at_1",
                    "role": "developer",
                    "tools": [],
                },
                {"role": "assistant", "content": "a"},
            ]
        },
    )

    # ---- content validation ----
    add(
        "content-text-not-string",
        {"input": [{"role": "user", "content": [{"type": "input_text", "text": 123}]}]},
    )
    add(
        "content-refusal-not-string",
        {
            "input": [
                {
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": ["no"]}],
                }
            ]
        },
    )
    add(
        "content-refusal-string",
        {
            "input": [
                {"role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}
            ]
        },
    )
    add(
        "content-image-no-url",
        {
            "input": [
                {"role": "user", "content": [{"type": "input_image", "image_url": 123}]}
            ]
        },
    )
    add(
        "content-image-url",
        {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,AA==",
                        }
                    ],
                }
            ]
        },
    )
    add("content-part-not-object", {"input": [{"role": "user", "content": [5]}]})
    add(
        "content-unknown-part-type",
        {"input": [{"role": "user", "content": [{"type": "audio", "audio": "x"}]}]},
    )
    add(
        "content-input-file-no-data",
        {
            "input": [
                {"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}
            ]
        },
    )
    # ---- the parts the engine's ContentPart cannot carry ----
    # The Python keeps a video as a video item and expands a document to its text; both are recorded as produced and
    # the case is marked "rust_differs", because the Rust refuses them instead.
    add(
        "content-video-part",
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_video", "video_url": VIDEO_DATA}],
                }
            ]
        },
    )
    add(
        "content-video-url-spelling",
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "video", "video_url": VIDEO_DATA}],
                }
            ]
        },
    )
    add(
        "content-video-in-tool-output",
        {
            "input": [
                {"type": "function_call", "name": "f", "call_id": "c"},
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": [{"type": "input_video", "video_url": VIDEO_DATA}],
                },
            ]
        },
    )
    add(
        "content-input-file-with-data",
        {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "file_data": TEXT_DATA,
                            "filename": "a.txt",
                        }
                    ],
                }
            ]
        },
    )
    add(
        "content-input-file-with-data-in-tool-output",
        {
            "input": [
                {"type": "function_call", "name": "f", "call_id": "c"},
                {
                    "type": "function_call_output",
                    "call_id": "c",
                    "output": {
                        "type": "input_file",
                        "file_data": TEXT_DATA,
                        "filename": "a.txt",
                    },
                },
            ]
        },
    )
    # A video part beside a tools list the Python refuses. `input_messages` runs before `request_tools`
    # (basalt @ 0db0a4faa serve/handler.py 1245-1246) and ACCEPTS the video, so the Python's first error is the
    # tools one and the Rust must give that too: the PART mark stands in for a first error the Python did not
    # record, or one about the part itself - never for a refusal of something else.
    add(
        "video-part-with-bad-tools",
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_video", "video_url": VIDEO_DATA}],
                }
            ],
            "tools": [
                {"type": "namespace", "name": "ns", "tools": [{"type": "web_search"}]}
            ],
        },
    )
    # A well-formed video part beside a content part the Python refuses. `input_messages` ACCEPTS the video
    # (basalt @ 0db0a4faa serve/api/responses.py 98-103) and refuses the other one, so its first error is that
    # refusal and is never "about the part": the Rust must match it exactly, and the PART mark stands in for
    # nothing here.
    add(
        "video-part-with-bad-content-part",
        {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_video", "video_url": VIDEO_DATA},
                        {"type": "bogus"},
                    ],
                }
            ]
        },
    )
    add(
        "content-string-part",
        {
            "input": [
                {"role": "user", "content": [{"type": "text", "text": "x"}, "plain"]}
            ]
        },
    )
    add("content-not-string-or-array", {"instructions": 5, "input": "q"})

    # ---- request_tools ----
    add("tools-function", {"input": "q", "tools": TOOLS})
    add(
        "tools-custom-with-grammar",
        {
            "input": "q",
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Patch.",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": 'start: "x"',
                    },
                }
            ],
        },
    )
    add(
        "tools-custom-no-format",
        {"input": "q", "tools": [{"type": "custom", "name": "c"}]},
    )
    add(
        "tools-namespace",
        {
            "input": "q",
            "tools": [
                {
                    "type": "namespace",
                    "name": "mcp_fs",
                    "description": "Files.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "read",
                            "parameters": {"type": "object"},
                        }
                    ],
                }
            ],
        },
    )
    add(
        "tools-namespace-custom-member",
        {
            "input": "q",
            "tools": [
                {
                    "type": "namespace",
                    "name": "ns",
                    "tools": [{"type": "custom", "name": "c"}],
                }
            ],
        },
    )
    add(
        "tools-hosted-web-search-skipped",
        {"input": "q", "tools": [{"type": "web_search"}]},
    )
    add(
        "tools-hosted-and-function",
        {
            "input": "q",
            "tools": [*TOOLS, {"type": "web_search"}, {"type": "file_search"}],
        },
    )
    add(
        "tools-none-choice-offers-no-tools",
        {"input": "q", "tools": TOOLS, "tool_choice": "none"},
    )
    add(
        "tools-parameters-not-object",
        {"input": "q", "tools": [{"type": "function", "name": "f", "parameters": "x"}]},
    )
    add(
        "tools-parameters-null",
        {
            "input": "q",
            "tools": [{"type": "function", "name": "f", "parameters": None}],
        },
    )
    # `params = params or {"type": "object", "properties": {}}` (serve/api/responses.py 301): an empty schema is the
    # falsy one, so it takes the default and does not stay `{}`.
    add(
        "tools-parameters-empty-object",
        {"input": "q", "tools": [{"type": "function", "name": "f", "parameters": {}}]},
    )
    add(
        "tools-parameters-empty-object-in-namespace",
        {
            "input": "q",
            "tools": [
                {
                    "type": "namespace",
                    "name": "ns",
                    "tools": [{"type": "function", "name": "f", "parameters": {}}],
                }
            ],
        },
    )
    # A video *type inside a tool's JSON schema* is not a content part: it says what the tool takes, not what a
    # message carries, and no part of it is ever sent. The PART mark must not reach it.
    add(
        "tools-video-typed-schema-is-not-a-part",
        {
            "input": "q",
            "tools": [
                {
                    "type": "function",
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "video"}},
                    },
                }
            ],
        },
    )
    add("tools-no-name", {"input": "q", "tools": [{"type": "function"}]})
    add(
        "tools-description-not-string",
        {
            "input": "q",
            "tools": [{"type": "function", "name": "f", "description": 123}],
        },
    )
    add("tools-not-array", {"input": "q", "tools": "x"})
    add("tools-item-not-object", {"input": "q", "tools": ["x"]})
    add("tools-no-type", {"input": "q", "tools": [{"name": "f"}]})
    add(
        "tools-namespace-no-name",
        {"input": "q", "tools": [{"type": "namespace", "tools": []}]},
    )
    add(
        "tools-namespace-description-not-string",
        {
            "input": "q",
            "tools": [
                {"type": "namespace", "name": "ns", "description": 9, "tools": []}
            ],
        },
    )
    add(
        "tools-namespace-tools-not-array",
        {"input": "q", "tools": [{"type": "namespace", "name": "ns", "tools": "bad"}]},
    )
    add(
        "tools-namespace-member-not-function",
        {
            "input": "q",
            "tools": [
                {"type": "namespace", "name": "ns", "tools": [{"type": "web_search"}]}
            ],
        },
    )
    # `member.get("type", "function")` (serve/api/responses.py 333-334): the default stands only when the key is
    # absent, so an explicit null or a non-string is refused, and a member with neither type nor name is refused by
    # `add` for its name.
    add(
        "tools-namespace-member-type-null",
        {
            "input": "q",
            "tools": [
                {
                    "type": "namespace",
                    "name": "ns",
                    "tools": [{"type": None, "name": "f"}],
                }
            ],
        },
    )
    add(
        "tools-namespace-member-type-number",
        {
            "input": "q",
            "tools": [
                {"type": "namespace", "name": "ns", "tools": [{"type": 5, "name": "f"}]}
            ],
        },
    )
    add(
        "tools-namespace-member-no-type-no-name",
        {"input": "q", "tools": [{"type": "namespace", "name": "ns", "tools": [{}]}]},
    )
    add(
        "tools-namespace-member-custom",
        {
            "input": "q",
            "tools": [
                {
                    "type": "namespace",
                    "name": "ns",
                    "tools": [{"type": "custom", "name": "c"}],
                }
            ],
        },
    )
    add(
        "tools-custom-grammar-definition-not-string",
        {
            "input": "q",
            "tools": [
                {
                    "type": "custom",
                    "name": "c",
                    "format": {"type": "grammar", "definition": 5},
                }
            ],
        },
    )

    # ---- tool_choice / forced_call ----
    add("tool-choice-required-no-tools", {"input": "q", "tool_choice": "required"})
    add(
        "tool-choice-named-missing",
        {
            "input": "q",
            "tools": TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "ghost"}},
        },
    )
    add(
        "tool-choice-named-namespace",
        {
            "input": "q",
            "tools": [
                {
                    "type": "namespace",
                    "name": "ns",
                    "tools": [{"type": "function", "name": "f"}],
                },
                {"type": "function", "name": "g"},
            ],
            "tool_choice": {"type": "function", "name": "f", "namespace": "ns"},
        },
    )
    add("tool-choice-unsupported", {"input": "q", "tool_choice": "maybe"})
    add(
        "tool-choice-required-with-tools",
        {"input": "q", "tools": TOOLS, "tool_choice": "required"},
    )
    # `forced_call` names the only tool when `required` has one, and names none when it has two
    # (serve/frontend.py 1025-1034); the generator records the opening and the name it wrote.
    add(
        "tool-choice-required-two-tools",
        {
            "input": "q",
            "tools": [
                *TOOLS,
                {"type": "function", "name": "other", "parameters": {"type": "object"}},
            ],
            "tool_choice": "required",
        },
    )

    # ---- text.format ----
    add("text-format-text", {"input": "q", "text": {"format": {"type": "text"}}})
    add(
        "text-format-json-object",
        {"input": "q", "text": {"format": {"type": "json_object"}}},
    )
    add(
        "text-format-json-schema",
        {
            "input": "q",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "n",
                    "schema": {"type": "object"},
                }
            },
        },
    )
    add("text-format-no-format", {"input": "q", "text": {}})
    add("text-format-not-object", {"input": "q", "text": "x"})
    add("text-format-format-not-object", {"input": "q", "text": {"format": "x"}})
    add("text-format-bad-type", {"input": "q", "text": {"format": {"type": "yaml"}}})

    # ---- logprobs ----
    add(
        "logprobs-with-include",
        {"input": "q", "top_logprobs": 5, "include": ["message.output_text.logprobs"]},
    )
    add(
        "logprobs-include-but-no-top",
        {"input": "q", "include": ["message.output_text.logprobs"]},
    )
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
    add(
        "previous-response-id-refused", {"input": "q", "previous_response_id": "resp_1"}
    )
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

    # ---- the --more-samplers gate (serve/handler.py 1283-1287, serve/service.py 703-707) ----
    # A sampler the server was not started for is refused rather than served without it. The Rust translation has no
    # such gate (a known gap, LC5 config), so the case is marked.
    add("more-samplers-xtc-probability", {"input": "q", "xtc_probability": 0.5})
    add("more-samplers-tfs", {"input": "q", "tfs": 0.5})
    add("more-samplers-off-is-not-refused", {"input": "q", "xtc_probability": 0})

    # ---- Codex-shaped and combined ----
    add(
        "codex-shaped",
        {
            "model": "basalt",
            "instructions": "You are Codex.",
            "input": CODEX_INPUT,
            "tools": TOOLS,
            "stream": False,
            "store": False,
        },
    )
    add(
        "codex-shaped-with-namespace-and-custom",
        {
            "input": CODEX_INPUT,
            "tools": [
                *TOOLS,
                {
                    "type": "namespace",
                    "name": "mcp_fs",
                    "description": "Files.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "read",
                            "parameters": {"type": "object"},
                        }
                    ],
                },
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": 'start: "x"',
                    },
                },
                {"type": "web_search"},
            ],
        },
    )
    add(
        "everything-at-once",
        {
            "model": "basalt",
            "instructions": "sys",
            "input": CODEX_INPUT,
            "tools": TOOLS,
            "tool_choice": "auto",
            "text": {"format": {"type": "text"}},
            "top_logprobs": 3,
            "include": ["message.output_text.logprobs"],
            "reasoning": {"effort": "high"},
            "reasoning_budget_tokens": 200,
            "temperature": 0.7,
            "stop": ["END"],
            "max_output_tokens": 512,
        },
    )
    return cases


# `_order_tool_results` reorders a run of tool results and then drops the private `_call_id`; the Rust
# `ChatMessage.tool_call_id` and `ToolCall.id` keep that id, so the fixture records it. The real function runs unchanged
# behind a spy: the ids are read off the message objects before it runs and put back on those same objects afterwards,
# by identity, because the reorder moves the very dicts it sorts. Nothing of the function's own behaviour is replaced
# or re-implemented here - the sort, the ranks and the drop are all the Python's.
_ORIG_ORDER = ra._order_tool_results


def _order_spy(messages):
    """The real `_order_tool_results`, with the `_call_id`s it drops read back onto the messages it reordered."""
    kept_messages = {
        id(m): m["_call_id"] for m in messages if isinstance(m.get("_call_id"), str)
    }
    kept_calls = {
        id(call): call["_call_id"]
        for m in messages
        for call in (m.get("tool_calls") or [])
        if isinstance(call.get("_call_id"), str)
    }
    _ORIG_ORDER(messages)
    for m in messages:
        if id(m) in kept_messages:
            m["_call_id"] = kept_messages[id(m)]
        for call in m.get("tool_calls") or []:
            if id(call) in kept_calls:
                call["_call_id"] = kept_calls[id(call)]


def input_messages_keep_ids(req):
    ra._order_tool_results = _order_spy
    try:
        return ra.input_messages(req)
    finally:
        ra._order_tool_results = _ORIG_ORDER


def error_of(exc):
    """A ResponsesError as (message, param, code, status, kind)."""
    return {
        "message": str(exc),
        "param": exc.param,
        "code": exc.code,
        "status": exc.status,
        "kind": exc.kind,
    }


# The reasons a case carries `rust_differs`: each is a difference the Rust cannot match - by design, except the
# more-samplers gate, a known gap (LC5) - recorded as it is and marked rather than edited away. One test in
# tests/responses_ld3_request.rs pins the full list of marked cases.
# The IR-6 mark ("thinking off") is gone: LD-IR6 records `thinking` per case and the Responses mapper
# sets `ReasoningSpec.thinking` from it, so an effort that means off now compares normally.
# The IR-3 mark ("reasoning_content not carried") is gone too: TR1 gave `ChatMessage` the field and
# the translation carries it, so the reasoning cases compare normally and carry no mark.
DIFFERS_PART = "deliberate refusal: the engine has no file part"
DIFFERS_SAMPLERS = "more-samplers gate (known gap, LC5 config)"

MORE_SAMPLERS_TAIL = ": start the server with --more-samplers on"


def _forced_name(opening):
    """The tool name `forced_call` wrote into the opening it returns, or None when it wrote no name.

    `forced_call` answers `(tools, opening)` and nothing else, so the name it forced is read back out of the opening it
    built (`CALL_START + "\\n<function={name}>\\n"`, serve/frontend.py 858 and 1034)."""
    if opening is None:
        return None
    _, marker, rest = opening.partition("<function=")
    if not marker or not rest:
        return None
    return rest.partition(">")[0]


def _forced_chosen(req, tools):
    """The name `forced_call` must have chosen, worked out from the REQUEST and not from the opening it wrote.

    `forced_call` takes its name from `tool_choice_of` (basalt @ 0db0a4faa serve/frontend.py 987-1009): a named
    choice reads `function.name` when that is a dict holding a name, else the flat `name`, and prefixes `namespace`
    when it is a non-empty string. "required" over exactly one tool takes that one tool's flat name from the tools
    the request offers (serve/frontend.py 1022-1026). Anything else - auto, none, or a required over several tools -
    forces no name, so there is nothing chosen.

    This is what makes the recorded opening checkable. `_forced_name` reads a name back out of the opening, and the
    opening is built from that very name, so comparing the two only proves the parse round-trips. `chosen` comes
    from the request instead, so the test can ask whether the opening really names it."""
    kind, name = frontend.tool_choice_of(req.get("tool_choice"))
    if kind == "named":
        return name
    if kind == "required":
        names = [t.get("name") for t in tools or []]
        return names[0] if len(names) == 1 else None
    return None


def _content_parts_of(value):
    """The content parts of a field `_content` reads: the dicts of a list, and nothing else.

    `_content` takes a string or an array and refuses anything else - "expected a string or an array of content
    parts" (basalt @ 0db0a4faa serve/api/responses.py 58-64) - so a bare object passed as `instructions` or as a
    message's `content` is a refusal, not a part, and carries nothing to mark. The one place a bare object IS a
    part is a tool output whose type is an image type or `input_file`, which `_tool_output` wraps in a one-element
    list before `_content` sees it (serve/api/responses.py 150-156); `_wrapped_output_part` does that wrapping."""
    if isinstance(value, list):
        return [part for part in value if isinstance(part, dict)]
    return []


def _wrapped_output_part(output):
    """The one part a bare `output` object can be: `_tool_output` wraps it only when its type is an image type or
    `input_file` (basalt @ 0db0a4faa serve/api/responses.py 150-156). Any other object is `json.dumps`'d text and
    carries no part."""
    if not isinstance(output, dict):
        return None
    kind = output.get("type")
    return output if kind in frontend.IMAGE_PARTS or kind == "input_file" else None


def _item_kind(item):
    """The kind `input_messages` reads an item as (basalt @ 0db0a4faa serve/api/responses.py 186-188): its `type`,
    or "message" when it has no type and carries a `role`. An item of any other kind - a `reasoning`, say - is not
    read for content at all, however much content it carries."""
    return item.get("type") or ("message" if "role" in item else None)


def _rust_reads_text_document(part):
    """True when the Rust's TR2 text-document read expands this `input_file` part - the mirror of
    `flowtilla-api`'s `responses/request.rs` `text_document`, worked out with the reference tree's own
    `documents.py`: a `file_data` string, no `pages` (`_read` 232-233, PDF documents only), and
    `_read`'s text branch (240-245) - a media type read as text, not a PDF (214-217) and not an
    Office type (234-239), and bytes that decode UTF-8 (`utf-8-sig`, 242).

    The Office zip detection (`_office_kind` 234) is not mirrored: an Office file's bytes are not
    UTF-8 text, so the decode below refuses them, exactly as the Rust's does."""
    data = part.get("file_data")
    if not isinstance(data, str) or not data:
        return False
    if part.get("pages") is not None:
        return False
    try:
        media, raw = documents._data_url(data, "input_file")
    except ValueError:
        return False
    media = media.split(";")[0].strip().lower()
    pdf = raw[:1024].lstrip().startswith(b"%PDF-")
    if media == "application/pdf" or (pdf and media in ("", "application/octet-stream")):
        return False
    if media in documents._OFFICE_TYPES:
        return False
    if not (
        media.startswith("text/")
        or media in documents._TEXT_TYPES
        or (media in ("", "application/octet-stream") and not pdf)
    ):
        return False
    try:
        raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return False
    return True


def _is_unfreezable(part):
    """True for a part the Rust refuses instead of carrying: an `input_file` it cannot read as a text
    document - named by URL, or its bytes a PDF, an Office file or no text it decodes.

    TR2 ported the text half of `expand_documents`: an `input_file` whose `file_data` is a text
    document goes down as a `ContentPart::Document` and compares, so it is no longer unfreezable.
    A video part is not unfreezable either: the engine carries a `ContentPart::Video` (IR-13)."""
    if part.get("type") == "input_file":
        if _rust_reads_text_document(part):
            return False
        return bool(part.get("file_data") or part.get("file_url"))
    return False


def _carries_unfreezable_part(req):
    """True when the request names a content part the engine's [`ContentPart`] cannot carry: an `input_file`
    with its bytes or a URL.

    The Python expands a document to its text and page images (serve/api/documents.py 52-70) and the Rust
    refuses it, so the case is marked. A video is no longer marked: the engine carries it as a
    `ContentPart::Video`, so the case compares rather than being a deliberate divergence.

    Only the content `input_messages` actually reads is scanned, and only where it reads parts: the `instructions`
    when it is a list, a message item's `content` when it is a list, and a tool result's `output` when it is a list
    or a bare object `_tool_output` would wrap. Everything else is left alone - a tool's JSON schema (a
    `{"properties": {"x": {"type": "video"}}}` parameter says what the tool takes, and no part of it is ever sent),
    a `reasoning` item's content, and a bare object that becomes `json.dumps`'d text."""
    if any(
        _is_unfreezable(part) for part in _content_parts_of(req.get("instructions"))
    ):
        return True
    items = req.get("input")
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = _item_kind(item)
        if kind == "message":
            if any(
                _is_unfreezable(part) for part in _content_parts_of(item.get("content"))
            ):
                return True
        elif kind in ("function_call_output", "custom_tool_call_output"):
            output = item.get("output")
            candidates = _content_parts_of(output)
            wrapped = _wrapped_output_part(output)
            if wrapped is not None:
                candidates.append(wrapped)
            if any(_is_unfreezable(part) for part in candidates):
                return True
    return False


def marks_for(name, req, case):
    """The one reason `case` is marked `rust_differs`, or None.

    A case carries at most one: the mark is a single string, so a request that would need two is a corpus bug and
    stops the generator here rather than picking one silently."""
    reasons = []
    first = case["first_error"]
    if first is not None and str(first["message"]).endswith(MORE_SAMPLERS_TAIL):
        reasons.append(DIFFERS_SAMPLERS)
    if _carries_unfreezable_part(req):
        reasons.append(DIFFERS_PART)
    if len(reasons) > 1:
        raise AssertionError(
            f"{name}: needs more than one rust_differs mark {reasons}; the field is one string"
        )
    return reasons[0] if reasons else None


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
        return False, {
            "message": f"{type(exc).__name__}: {exc}",
            "param": None,
            "code": None,
            "status": 400,
            "kind": "invalid_request_error",
        }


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
    template_tools = None
    if ok:
        tools, names, skipped = tools_result
        template_tools = tools
        case["tools"] = tools
        case["names"] = names
        case["skipped"] = skipped
        case["tools_error"] = None
    else:
        case["tools"] = None
        case["names"] = None
        case["skipped"] = None
        case["tools_error"] = tools_result

    # `forced_call` (serve/frontend.py 1014-1034) on the tools the request offers: the tools to offer, the text that
    # opens the call the reply must make, the name it wrote into that opening, and - worked out from the request
    # rather than from that opening - the name it must have chosen.
    ok, forced = call(forced_call, req.get("tool_choice"), template_tools, None)
    case["forced"] = (
        None
        if not ok
        else {
            "tools": forced[0],
            "opening": forced[1],
            "name": _forced_name(forced[1]),
            "chosen": _forced_chosen(req, template_tools),
        }
    )
    case["forced_error"] = None if ok else forced

    ok, kwargs = call(ra.template_kwargs, req)
    case["kwargs"] = kwargs if ok else None
    case["kwargs_error"] = None if ok else kwargs
    # `thinking`: Python's `Service.thinking_on` (basalt @ 0db0a4faa `serve/service.py` 1383-1389)
    # applied to the kwargs `template_kwargs` built - `kwargs.get("enable_thinking", True) is not
    # False`. The `dialect.none_effort` exception at 1389 is out of scope: the corpora assume a
    # template without its own none level; `minimal_off` (1391-1395: `minimal` is thinking off for a
    # template without that level) is template-dependent too, and out of scope. A request the step
    # refused has no kwargs, so no thinking to record; the route refuses it too, before any
    # reasoning is compared.
    case["thinking"] = (
        None if not ok else kwargs.get("enable_thinking", True) is not False
    )

    ok, text_fmt = call(ra.text_format, req)
    case["text_format"] = text_fmt if ok else None
    case["text_format_error"] = None if ok else text_fmt

    ok, logprobs = call(ra.requested_logprobs, req)
    case["logprobs"] = logprobs if ok else None
    case["logprobs_error"] = None if ok else logprobs

    # The first error of the route's check order (serve/handler.py 1243-1306), as far as the pure functions and the
    # Service stub go: check_request, input_messages, request_tools, forced_call, template_kwargs,
    # check_format(text.format), require_grammar, the reasoning budget, checked_sampling with require_more_samplers in
    # the same try, requested_logprobs and stop_strings. The grammar itself (`_explicit_grammar`) is a handler method
    # and needs the request's own `grammar` field, which the corpus never sends.
    case["first_error"] = first_error(req)
    case["rust_differs"] = marks_for(name, req, case)
    return case


def first_error(req):
    """The first ResponsesError the route's check order (serve/handler.py 1243-1306) raises, with the param and code
    the route gives it, or None. The Service-backed checks - `require_grammar`, `reasoning_budget` and
    `require_more_samplers` - run against `_ServiceStub`, the server's own defaults with the grammar on and
    `--more-samplers` off; the grammar itself is a handler method the corpus never reaches. Everything else is the
    route's own wrapping of the raiser's error."""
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
        # handler.py 1283-1287 puts both in one try, and names the text before the first `:` of the raiser's own
        # message - which for the more-samplers gate is the sampler's name.
        checked_sampling(req)
        Service.require_more_samplers(_ServiceStub(), req)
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
    return {
        "message": str(exc),
        "param": param,
        "code": None,
        "status": 400,
        "kind": "invalid_request_error",
    }


def _text_format_wrapped(exc):
    """The text.format refusal (handler.py 1251-1254): the message's `response_format` becomes `text.format` and the
    param is `text.format`, whatever param the raiser gave."""
    return {
        "message": str(exc).replace("response_format", "text.format"),
        "param": "text.format",
        "code": None,
        "status": 400,
        "kind": "invalid_request_error",
    }


def main() -> int:
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    cases = corpus()
    assert len(cases) >= 50, f"only {len(cases)} cases"
    entries = [run_case(name, req) for name, req in cases]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"cases": entries}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    errors = sum(1 for e in entries if e["first_error"] is not None)
    print(f"{OUT}: {len(entries)} cases ({errors} with a first error)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
