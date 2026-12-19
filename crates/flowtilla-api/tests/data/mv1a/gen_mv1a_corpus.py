#!/usr/bin/env python3
"""Golden fixtures for the image parts of all three request APIs (lane D, MV1a).

The Python reference tree is taken from the argument and nowhere else: `--basalt` must name the
basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default path - the tool
refuses to guess one.

Usage:
    $BASALT/.venv/bin/python -I crates/flowtilla-api/tests/data/mv1a/gen_mv1a_corpus.py --basalt $BASALT

Writes crates/flowtilla-api/tests/data/mv1a/images_corpus.jsonl, one JSON object per line:

    {"name": <str>, "api": "openai" | "anthropic" | "responses", "req": {...},
     "out": {"messages": [...]} | {"refuse": {...}}, "declared_equivalence": <str>?}

One case per request dict. `out` is what the Python's own translator answers for the request:

    openai      `openai_to_messages(req)` (basalt @ 0db0a4faa `serve/frontend.py` 678-744)
    anthropic   `anthropic_to_messages(req, True)` (basalt @ 0db0a4faa `serve/frontend.py` 774-837)
    responses   `input_messages(req)` (basalt @ 0db0a4faa `serve/api/responses.py` 161-250)

The independent-checks rule: this generator records what Python produced and re-derives nothing.

`out.messages` holds each returned message dict EXACTLY as the translator returned it: every key
it has, and its content as returned - the string `_text_of` joined (basalt @ 0db0a4faa
`serve/frontend.py` 86-102) or the list of items `_parts_of` built (217-241), an image item
carrying the source `_image_source` (169-179) produced, a non-string value included, so the corpus
shows where the Python writes something the frozen `ContentPart::Image` url cannot carry. Nothing
is filtered, rewritten or renamed here. No spy reads anything the return does not carry:
`_order_chat_tool_results` (serve/frontend.py 640-661, the pop at 658-661) and `_order_tool_results`
(serve/api/responses.py 253-274, the pop at 271-274) pop every `_call_id` before the translation
returns, so the returned tool turn carries no call id, none is recorded, and none is compared -
LD1 and LD3 pin the call ids. Everything a translator returns is JSON-native (the grid's requests
are JSON, and `_text_of`'s `TextParts` is a `str` subclass), so nothing needs converting for the
`json.dumps`; if a future grid case ever returns a non-serialisable value it gets ONE named helper
the Rust test mirrors on its side, not a re-derivation.

A refusal is recorded as the exception Python itself raised and nothing else: a `ResponsesError`
with the attributes the object carries - its own `status`, `kind`, `param` and `code` (basalt @
0db0a4faa `serve/api/responses.py` 36-44) and `str(exc)` as the message; any other `ValueError` as
its own type name and `str(exc)`. The per-route HTTP envelope a chat or messages route wraps a
ValueError in (a 400 `invalid_request_error` - serve/handler.py 863-867) is the route's, not the
translator's output, and is pinned by the route goldens of LD1/LD5/LD6, not here.

Video parts are out of scope (they wait for IR-13): the grid sends none.

A case may carry `"declared_equivalence": "<why the two answers are equivalent at the engine>"`: the
Python keeps a value the frozen `ContentPart::Image` cannot carry (a non-string url or path source)
and Rust answers the empty string, which the pre-dispatch check refuses with the same USAGE the
Python's `load_image` does. The corpus test skips those cases, prints their names, and a test pins
the marked list so one can never be added silently - and pins Rust's current answer for each, so any
change to `image_source` fails naming the case.

The corpus is generated from the Python, never edited by hand.
"""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--basalt", required=True, help="the basalt @ 0db0a4faa checkout (the one with .venv/bin/python)")
ARGS = parser.parse_args()

ROOT = Path(ARGS.basalt)
if not ROOT.is_dir():
    sys.exit(f"--basalt={ROOT} is not a directory: it must name the basalt @ 0db0a4faa checkout")
sys.path.insert(0, str(ROOT))

from serve.api.responses import ResponsesError, input_messages
from serve.frontend import anthropic_to_messages, openai_to_messages

OUT = Path(__file__).resolve().parent / "images_corpus.jsonl"


# ---------------------------------------------------------------- the record


def run(api: str, req: dict) -> dict:
    """One request through the Python's own translator: its answer or its refusal, recorded as produced."""
    out = io.StringIO()
    try:
        # An image part without a usable source prints `[server] error: ...` to stdout
        # (serve/api/responses.py 94) before raising; the corpus keeps the refusal only.
        with contextlib.redirect_stdout(out):
            if api == "openai":
                messages, _tools, _kwargs = openai_to_messages(req)
            elif api == "anthropic":
                messages, _tools, _kwargs = anthropic_to_messages(req, True)
            elif api == "responses":
                messages = input_messages(req)
            else:
                raise AssertionError(f"unknown api {api!r}")
        return {"messages": messages}                     # the dicts as returned - main()'s dumps writes them as is
    except ResponsesError as exc:
        # This arm FIRST: a ResponsesError (basalt @ 0db0a4faa serve/api/responses.py 36-44) is a ValueError
        # subclass that carries its own status, kind, param and code - read off the exception, nothing by hand.
        return {"refuse": {"status": exc.status, "kind": exc.kind, "param": exc.param,
                           "code": exc.code, "message": str(exc)}}
    except ValueError as exc:
        # Only what Python itself produced: the exception's own type name and text. The per-route HTTP envelope
        # of a ValueError (the 400 invalid_request_error - serve/handler.py 863-867) is pinned by the route
        # goldens of LD1/LD5/LD6, not here.
        return {"refuse": {"exception": type(exc).__name__, "message": str(exc)}}


# The `declared_equivalence` mark of a case whose source is a non-string value the Python keeps as
# it is and Rust cannot carry: the frozen `ContentPart::Image` holds a String, so `image_source`
# answers the empty string - which the engine refuses with the same USAGE as the Python's
# `load_image` (MV1a step 3's pre-dispatch check). The two answers are equivalent at the engine, so
# the case is not a divergence to fix: the corpus marks it, the Rust test skips the comparison and
# pins Rust's current answer. `rust_differs` (a fixable difference in a file this lane does not own)
# has no case left: the base64 branch of `image_source` now formats the source fields as the
# f-string does.
DECLARED_EQUIVALENCE = ('a non-string source: Python keeps the raw value and load_image refuses it with USAGE '
                        '(basalt @ 0db0a4faa serve/engine/image_source.py 577); Rust answers "", which the '
                        'pre-dispatch check refuses with the same USAGE (MV1a step 3)')


def case(api: str, name: str, req: dict, declared_equivalence: str | None = None) -> dict:
    record = {"name": name, "api": api, "req": req, "out": run(api, req)}
    if declared_equivalence is not None:
        record["declared_equivalence"] = declared_equivalence
    return record


# ---------------------------------------------------------------- the grid
#
# Tiny synthetic sources: a few bytes of base64. The translators never decode them - `_image_source`
# only pastes the strings together (basalt @ 0db0a4faa serve/frontend.py 169-179) - and nothing here
# reads a file or opens a socket.

PNG = "AAECAw"                                        # b"\x00\x01\x02\x03"
JPG = "/9j/4AAQ"                                      # b"\xff\xd8\xff\xe1"
WEBP = "UklGRh4A"                                     # b"RIFF\x1e\x00\x00\x00"
MP4 = "AAAAGGZ0eHQ"                                   # a few bytes; never decoded


def data_url(media: str, blob: str) -> str:
    return f"data:{media};base64,{blob}"


def chat(req: dict):
    return {"model": "basalt", **req}


def anth(req: dict):
    return {"model": "basalt", "max_tokens": 16, **req}


def resp(req: dict):
    return {"model": "basalt", **req}


def image_part(media: str, blob: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": blob}}


def corpus() -> list[dict]:
    cases: list[dict] = []

    def add(api, name, req, **extra):
        cases.append(case(api, name, req, **extra))

    # ================================================================ OpenAI chat
    # `/v1/chat/completions`: `openai_to_messages` -> `_parts_of` -> `_image_source`
    # (basalt @ 0db0a4faa serve/frontend.py 678-744, 217-241, 169-186).

    # ---- the image_url spellings ----
    add("openai", "chat-image-url-string-data", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": data_url("image/png", PNG)}]}]}))
    add("openai", "chat-image-url-object-data-jpeg", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url("image/jpeg", JPG), "detail": "auto"}}]}]}))
    add("openai", "chat-image-url-object-data-webp", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url("image/webp", WEBP), "detail": "low"}}]}]}))
    add("openai", "chat-image-url-http", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": "http://x/a.png"}]}]}))
    add("openai", "chat-image-url-https-object", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/a.png"}}]}]}))
    add("openai", "chat-image-url-local-path", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": "/tmp/a.png"}]}]}))

    # ---- the input_image and image kinds in chat content ----
    add("openai", "chat-input-image-kind", chat({"messages": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "http://x/i.png"}]}]}))
    add("openai", "chat-input-image-object-url", chat({"messages": [
        {"role": "user", "content": [
            {"type": "input_image", "image_url": {"url": "data:image/png;base64," + PNG, "detail": "high"}}]}]}))
    add("openai", "chat-image-kind-anthropic-source", chat({"messages": [
        {"role": "user", "content": [image_part("image/jpeg", JPG)]}]}))
    add("openai", "chat-image-part-detail-on-the-part", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": "http://x/a.png", "detail": "high"}]}]}))
    add("openai", "chat-image-url-detail-unknown", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x/a.png", "detail": "lots"}}]}]}))

    # ---- several images and text, in prompt order ----
    add("openai", "chat-images-and-text-interleaved", chat({"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "one"},
            {"type": "image_url", "image_url": data_url("image/png", PNG)},
            {"type": "text", "text": "two"},
            {"type": "image_url", "image_url": {"url": data_url("image/jpeg", JPG)}},
            {"type": "text", "text": "three"},
            {"type": "image_url", "image_url": "https://x/c.webp"}]}]}))
    add("openai", "chat-images-across-two-messages", chat({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "first"},
                                     {"type": "image_url", "image_url": "http://x/1.png"}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": "http://x/2.png"},
                                     {"type": "input_text", "text": "second"}]}]}))

    # ---- the other roles ----
    add("openai", "chat-image-in-leading-system", chat({"messages": [
        {"role": "system", "content": [{"type": "text", "text": "look"},
                                       {"type": "image_url", "image_url": "http://x/s.png"}]},
        {"role": "user", "content": "u"}]}))
    # `developer` is a system message (`serve/frontend.py` 685-686: `if role == "developer":
    # role = "system"`).
    add("openai", "chat-image-in-leading-developer", chat({"messages": [
        {"role": "developer", "content": [{"type": "text", "text": "look"},
                                          {"type": "image_url", "image_url": "http://x/d.png"}]},
        {"role": "user", "content": "u"}]}))
    add("openai", "chat-image-in-late-system", chat({"messages": [
        {"role": "user", "content": "u"},
        {"role": "system", "content": [{"type": "image_url", "image_url": "http://x/s.png"}]}]}))
    add("openai", "chat-image-in-assistant", chat({"messages": [
        {"role": "assistant", "content": [{"type": "image_url", "image_url": "http://x/a.png"},
                                          {"type": "text", "text": "seen"}]}]}))
    # The tool-result shapes of serve/tests/test_tool_result_images.py 105-112: a tool turn whose
    # content is a list of text and image_url parts, answering an assistant call.
    add("openai", "chat-image-in-tool-result", chat({"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "t"},
            {"type": "image_url", "image_url": data_url("image/png", PNG)}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": "http://x/after.png"}]}]}))
    add("openai", "chat-two-images-in-one-tool-result", chat({"messages": [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "image_url", "image_url": "http://x/1.png"},
            {"type": "text", "text": "between"},
            {"type": "image_url", "image_url": "http://x/2.png"}]}]}))

    # ---- the content shapes around an image ----
    add("openai", "chat-image-as-whole-content", chat({"messages": [
        {"role": "user", "content": {"type": "image_url", "image_url": "http://x/a.png"}}]}))
    add("openai", "chat-image-joins-text-of-a-list", chat({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}))
    add("openai", "chat-text-only-list-content-stays-text", chat({"messages": [
        {"role": "user", "content": [{"text": "no type"}, {"type": "text", "text": "b"}]}]}))

    # ---- malformed parts: no url, null url, non-string url, unknown detail ----
    add("openai", "chat-image-no-url", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url"}]}]}))
    add("openai", "chat-image-url-null", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": None}]}]}))
    add("openai", "chat-image-url-object-null", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": None}}]}]}))
    add("openai", "chat-image-url-object-empty", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": ""}}]}]}))
    add("openai", "chat-image-url-object-no-url-key", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"detail": "high"}}]}]}))
    add("openai", "chat-image-url-number", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": 5}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("openai", "chat-image-url-true", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": True}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("openai", "chat-image-url-object-number", chat({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": 7}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("openai", "chat-image-part-with-a-source-and-no-image-url", chat({"messages": [
        {"role": "user", "content": [
            {"type": "input_image", "source": {"type": "base64", "data": PNG}}]}]}))

    # ---- the Anthropic-shaped source inside a chat part ----
    add("openai", "chat-source-base64-no-media-type", chat({"messages": [
        {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": PNG}}]}]}))
    add("openai", "chat-source-base64-null-media-type", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": None, "data": PNG}}]}]}))
    add("openai", "chat-source-base64-number-media-type", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": 5, "data": PNG}}]}]}))
    add("openai", "chat-source-base64-float-media-type", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": 2.5, "data": PNG}}]}]}))
    add("openai", "chat-source-base64-bool-media-type", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": True, "data": PNG}}]}]}))
    add("openai", "chat-source-base64-no-data", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png"}}]}]}))
    add("openai", "chat-source-base64-null-data", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": None}}]}]}))
    add("openai", "chat-source-base64-number-data", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 5}}]}]}))
    add("openai", "chat-source-base64-float-data", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 7.5}}]}]}))
    add("openai", "chat-source-base64-bool-data", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": True}}]}]}))
    add("openai", "chat-source-base64-empty-data", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}]}]}))
    add("openai", "chat-source-url", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "http://x/a.png"}}]}]}))
    add("openai", "chat-source-path-key", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "path", "path": "/tmp/a.png"}}]}]}))
    add("openai", "chat-source-empty-url-falls-to-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "", "path": "/tmp/a.png"}}]}]}))
    add("openai", "chat-source-url-wins-over-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "http://x/a.png", "path": "/tmp/a.png"}}]}]}))
    add("openai", "chat-source-url-number", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": 5}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    # `src.get("url") or src.get("path")` keeps a TRUTHY non-string url even when a path follows,
    # so Rust's "" is the declared equivalence; a falsy url (false, 0, "", an empty list, an empty
    # dict) falls to the path - Python's `or` treats an empty container as falsy, as Rust's `truthy`.
    add("openai", "chat-source-url-number-with-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": 5, "path": "/x.png"}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("openai", "chat-source-url-false-falls-to-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": False, "path": "/x.png"}}]}]}))
    add("openai", "chat-source-url-zero-falls-to-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": 0, "path": "/x.png"}}]}]}))
    add("openai", "chat-source-url-empty-list-falls-to-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": [], "path": "/x.png"}}]}]}))
    add("openai", "chat-source-url-empty-dict-falls-to-path", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": {}, "path": "/x.png"}}]}]}))
    add("openai", "chat-source-path-number", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "path": 5}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("openai", "chat-source-no-type-url-key", chat({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"url": "http://x/a.png"}}]}]}))
    add("openai", "chat-source-base64-no-type", chat({"messages": [
        {"role": "user", "content": [{"type": "image", "source": {"data": PNG}}]}]}))
    add("openai", "chat-source-missing", chat({"messages": [
        {"role": "user", "content": [{"type": "image"}]}]}))
    add("openai", "chat-source-not-a-dict", chat({"messages": [
        {"role": "user", "content": [{"type": "image", "source": "http://x/a.png"}]}]}))

    # ---- refusals around image parts ----
    add("openai", "chat-bad-text-beside-an-image", chat({"messages": [
        {"role": "user", "content": [{"type": "text", "text": 5},
                                     {"type": "image_url", "image_url": "http://x/a.png"}]}]}))
    add("openai", "chat-content-number-beside-images", chat({"messages": [
        {"role": "user", "content": 5}]}))

    # ================================================================ Anthropic
    # `/v1/messages`: `anthropic_to_messages` -> `_parts_of` -> `_image_source`
    # (basalt @ 0db0a4faa serve/frontend.py 774-837, 217-241, 169-186).

    # ---- the base64 source ----
    add("anthropic", "anth-image-base64-png", anth({"messages": [
        {"role": "user", "content": [image_part("image/png", PNG)]}]}))
    add("anthropic", "anth-image-base64-jpeg", anth({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "what is this??"},
                                     image_part("image/jpeg", JPG)]}]}))
    add("anthropic", "anth-image-base64-webp", anth({"messages": [
        {"role": "user", "content": [image_part("image/webp", WEBP)]}]}))
    add("anthropic", "anth-image-base64-no-media-type", anth({"messages": [
        {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": PNG}}]}]}))
    add("anthropic", "anth-image-base64-null-media-type", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": None, "data": PNG}}]}]}))
    add("anthropic", "anth-image-base64-number-media-type", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": 5, "data": PNG}}]}]}))
    add("anthropic", "anth-image-base64-float-media-type", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": 2.5, "data": PNG}}]}]}))
    add("anthropic", "anth-image-base64-bool-media-type", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": True, "data": PNG}}]}]}))
    add("anthropic", "anth-image-base64-empty-data", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}]}]}))
    add("anthropic", "anth-image-base64-no-data", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png"}}]}]}))
    add("anthropic", "anth-image-base64-null-data", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": None}}]}]}))
    add("anthropic", "anth-image-base64-number-data", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 5}}]}]}))
    add("anthropic", "anth-image-base64-float-data", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": 7.5}}]}]}))
    add("anthropic", "anth-image-base64-bool-data", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": True}}]}]}))

    # ---- url and path sources ----
    add("anthropic", "anth-image-url-source", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "http://x/a.png"}}]}]}))
    add("anthropic", "anth-image-path-source", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "path", "path": "/tmp/a.png"}}]}]}))
    add("anthropic", "anth-image-empty-url-falls-to-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "", "path": "/tmp/a.png"}}]}]}))
    add("anthropic", "anth-image-url-wins-over-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": "http://x/a.png", "path": "/tmp/a.png"}}]}]}))
    add("anthropic", "anth-image-url-source-number", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": 5}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("anthropic", "anth-image-url-source-number-with-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": 5, "path": "/x.png"}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)
    add("anthropic", "anth-image-url-false-falls-to-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": False, "path": "/x.png"}}]}]}))
    add("anthropic", "anth-image-url-zero-falls-to-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": 0, "path": "/x.png"}}]}]}))
    add("anthropic", "anth-image-url-empty-list-falls-to-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": [], "path": "/x.png"}}]}]}))
    add("anthropic", "anth-image-url-empty-dict-falls-to-path", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "url": {}, "path": "/x.png"}}]}]}))
    add("anthropic", "anth-image-path-source-number", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "url", "path": 5}}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)

    # ---- malformed sources ----
    add("anthropic", "anth-image-source-missing", anth({"messages": [
        {"role": "user", "content": [{"type": "image"}]}]}))
    add("anthropic", "anth-image-source-not-a-dict", anth({"messages": [
        {"role": "user", "content": [{"type": "image", "source": "http://x/a.png"}]}]}))
    add("anthropic", "anth-image-source-a-list", anth({"messages": [
        {"role": "user", "content": [{"type": "image", "source": ["http://x/a.png"]}]}]}))
    add("anthropic", "anth-image-source-no-type-url-key", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"url": "http://x/a.png"}}]}]}))
    # A `file` source carries a `file_id`, not a url or path: `_image_source` answers the empty
    # string for it, and the engine's loader refuses the image (serve/engine/image_source.py 577).
    add("anthropic", "anth-image-file-source", anth({"messages": [
        {"role": "user", "content": [
            {"type": "image", "source": {"type": "file", "file_id": "f1"}}]}]}))

    # ---- the media kinds and the content shapes ----
    add("anthropic", "anth-image-as-whole-content", anth({"messages": [
        {"role": "user", "content": image_part("image/png", PNG)}]}))
    add("anthropic", "anth-images-and-text-interleaved", anth({"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "one"},
            image_part("image/png", PNG),
            {"type": "text", "text": "two"},
            {"type": "image", "source": {"type": "url", "url": "https://x/b.png"}},
            {"type": "text", "text": "three"}]}]}))
    add("anthropic", "anth-text-only-list-content-stays-text", anth({"messages": [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}))
    add("anthropic", "anth-image-in-assistant", anth({"messages": [
        {"role": "assistant", "content": [image_part("image/png", PNG),
                                          {"type": "text", "text": "seen"}]}]}))
    add("anthropic", "anth-image-in-system", anth({
        "system": [{"type": "text", "text": "look"}, image_part("image/png", PNG)],
        "messages": [{"role": "user", "content": "u"}]}))
    # An extra key on the block (Anthropic prompt caching) changes nothing: `_image_source` reads
    # the `source` only (`serve/frontend.py` 169-179).
    add("anthropic", "anth-image-block-cache-control", anth({"messages": [
        {"role": "user", "content": [{**image_part("image/png", PNG),
                                      "cache_control": {"type": "ephemeral"}}]}]}))
    # The OpenAI and Responses spellings of an image part in an Anthropic body: `IMAGE_PARTS`
    # counts them all (basalt @ 0db0a4faa serve/frontend.py 105, 801).
    add("anthropic", "anth-image-url-kind", anth({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": "http://x/a.png"}]}]}))
    add("anthropic", "anth-input-image-kind", anth({"messages": [
        {"role": "user", "content": [{"type": "input_image", "image_url": {"url": "http://x/i.png"}}]}]}))
    add("anthropic", "anth-image-url-kind-number", anth({"messages": [
        {"role": "user", "content": [{"type": "image_url", "image_url": 5}]}]}),
        declared_equivalence=DECLARED_EQUIVALENCE)

    # ---- images inside tool_result content ----
    add("anthropic", "anth-tool-result-image", anth({
        "tools": [{"name": "read", "input_schema": {}}],
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "t"},
                image_part("image/jpeg", JPG)]}]}]}))
    add("anthropic", "anth-tool-result-image-as-whole-content", anth({
        "tools": [{"name": "read", "input_schema": {}}],
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                          "content": image_part("image/png", PNG)}]}]}))
    add("anthropic", "anth-tool-result-two-images-text-between", anth({
        "tools": [{"name": "read", "input_schema": {}}],
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "image_url", "image_url": "http://x/1.png"},
                {"type": "text", "text": "between"},
                {"type": "input_image", "image_url": "http://x/2.png"}]}]}]}))

    # ---- refusals around image parts ----
    add("anthropic", "anth-bad-text-beside-an-image", anth({"messages": [
        {"role": "user", "content": [{"type": "text", "text": 5}, image_part("image/png", PNG)]}]}))
    add("anthropic", "anth-content-number", anth({"messages": [{"role": "user", "content": 5}]}))
    add("anthropic", "anth-tool-result-content-number", anth({"messages": [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": 5}]}]}))

    # ================================================================ Responses
    # `/v1/responses`: `input_messages` -> `_content` -> `_parts_of` -> `_image_source`
    # (basalt @ 0db0a4faa serve/api/responses.py 161-250, 56-107; serve/frontend.py 217-241, 169-186).

    # ---- the input_image spellings ----
    add("responses", "resp-input-image-string", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": data_url("image/png", PNG)}]}]}))
    add("responses", "resp-input-image-object-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": {"url": "http://x/a.png", "detail": "auto"}}]}]}))
    add("responses", "resp-input-image-detail-unknown", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": "http://x/a.png", "detail": "lots"}]}]}))
    add("responses", "resp-image-url-kind", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "image_url", "image_url": "http://x/a.png"}]}]}))
    add("responses", "resp-image-kind-anthropic-source-refused", resp({"input": [
        {"type": "message", "role": "user", "content": [image_part("image/png", PNG)]}]}))
    # A message item may leave `type` out (`serve/api/responses.py` 191: `item.get("type") or
    # ("message" if "role" in item else None)`), and `developer` is a system message (202).
    add("responses", "resp-message-without-type", resp({"input": [
        {"role": "user", "content": [{"type": "input_image", "image_url": "http://x/a.png"}]}]}))
    add("responses", "resp-image-in-developer-message", resp({"input": [
        {"type": "message", "role": "developer", "content": [
            {"type": "input_text", "text": "look"},
            {"type": "input_image", "image_url": "http://x/d.png"}]},
        {"type": "message", "role": "user", "content": "q"}]}))

    # ---- text and images interleaved, across roles ----
    add("responses", "resp-images-and-text-interleaved", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "one"},
            {"type": "input_image", "image_url": data_url("image/png", PNG)},
            {"type": "output_text", "text": "two"},
            {"type": "input_image", "image_url": {"url": "https://x/b.png"}},
            "raw string part"]}]}))
    add("responses", "resp-image-in-assistant-message", resp({"input": [
        {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": "seen"},
            {"type": "input_image", "image_url": "http://x/a.png"}]}]}))
    add("responses", "resp-image-in-instructions", resp({
        "instructions": [{"type": "input_text", "text": "look"},
                         {"type": "input_image", "image_url": "http://x/s.png"}],
        "input": "q"}))

    # ---- images in function_call_output content ----
    add("responses", "resp-function-call-output-image-list", resp({"input": [
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_text", "text": "t"},
            {"type": "input_image", "image_url": data_url("image/png", PNG)}]}]}))
    add("responses", "resp-function-call-output-image-dict", resp({"input": [
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1",
         "output": {"type": "input_image", "image_url": "http://x/a.png"}}]}))
    add("responses", "resp-function-call-output-two-images-text-between", resp({"input": [
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_image", "image_url": "http://x/1.png"},
            {"type": "input_text", "text": "between"},
            {"type": "input_image", "image_url": "http://x/2.png"}]}]}))
    add("responses", "resp-custom-tool-call-output-image", resp({"input": [
        {"type": "custom_tool_call", "call_id": "c1", "name": "read", "input": "x"},
        {"type": "custom_tool_call_output", "call_id": "c1", "output": [
            {"type": "input_image", "image_url": "data:image/webp;base64," + WEBP}]}]}))

    # ---- malformed parts: the refusals `serve/api/responses.py` 89-97 raises ----
    add("responses", "resp-input-image-file-id", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "file_id": "f1"}]}]}))
    add("responses", "resp-input-image-no-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image"}]}]}))
    add("responses", "resp-input-image-empty-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": ""}]}]}))
    add("responses", "resp-input-image-null-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": None}]}]}))
    add("responses", "resp-input-image-number-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": 5}]}]}))
    add("responses", "resp-input-image-object-empty-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": {"url": ""}}]}]}))
    add("responses", "resp-input-image-object-null-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": {"url": None}}]}]}))
    add("responses", "resp-input-image-object-number-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": {"url": 7}}]}]}))
    add("responses", "resp-input-image-object-no-url-key", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": {"detail": "high"}}]}]}))
    add("responses", "resp-input-image-file-id-beside-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_image", "file_id": "f1", "image_url": "http://x/a.png"}]}]}))
    add("responses", "resp-unknown-part-type", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "watermark", "image_url": "http://x/a.png"}]}]}))
    add("responses", "resp-second-part-bad-names-its-index", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "a"},
            {"type": "input_image"}]}]}))
    add("responses", "resp-instructions-image-no-url", resp({
        "instructions": [{"type": "input_image", "image_url": ""}],
        "input": "q"}))
    add("responses", "resp-call-output-image-no-url", resp({"input": [
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_image"}]}]}))

    # ================================================================ video parts (MV1a step 4)
    # A video part becomes a `_video_item` (basalt @ 0db0a4faa `serve/frontend.py`
    # 216-241): its source (`_video_source`, 182-215) and the `fps`/`max_frames`
    # the part asks for (`VIDEO_OPTIONS`, 107) - the first holder that carries the
    # key with a NON-null value (`if h.get(key) is not None`, 239-241), copied raw,
    # so a JSON null comes out absent. The item is recorded exactly as the
    # translator returned it: `{"type": "video", "source": <str>, ...}`. Sources
    # here are strings (the base64 f-string and the `url or path or ""` answer a
    # string); the raw non-string source that the frozen url cannot carry is the
    # image grid's `declared_equivalence` shape, and the same `as_str` answer
    # stands for video, so no video case needs the mark.

    def video_block(source: dict | str) -> dict:
        return {"type": "video", "source": source}

    # ---- OpenAI chat: the video_url, input_video and video spellings ----
    # `openai_to_messages` -> `_parts_of` -> `_video_item` (basalt @ 0db0a4faa
    # `serve/frontend.py` 678-744, 217-241, 182-215).
    add("openai", "chat-video-url-string", chat({"messages": [
        {"role": "user", "content": [{"type": "video_url", "video_url": "http://x/v.mp4"}]}]}))
    add("openai", "chat-video-url-string-data", chat({"messages": [
        {"role": "user", "content": [{"type": "video_url", "video_url": data_url("video/mp4", MP4)}]}]}))
    add("openai", "chat-video-url-object", chat({"messages": [
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": "http://x/v.mp4"}}]}]}))
    add("openai", "chat-video-url-object-no-url-key", chat({"messages": [
        {"role": "user", "content": [{"type": "video_url", "video_url": {"detail": "high"}}]}]}))
    # fps / max_frames on the part, and inside video_url - the part wins (holders
    # = [part, video_url], basalt @ 0db0a4faa `serve/frontend.py` 238).
    add("openai", "chat-video-fps-max-on-part", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": 2, "max_frames": 8}]}]}))
    add("openai", "chat-video-fps-inside-url", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "http://x/v.mp4", "fps": 10}}]}]}))
    add("openai", "chat-video-fps-part-wins-over-url", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "http://x/v.mp4", "fps": 10}, "fps": 2}]}]}))
    add("openai", "chat-video-fps-null-part-falls-to-url", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "http://x/v.mp4", "fps": 10}, "fps": None}]}]}))
    # fps / max_frames value kinds, copied raw.
    add("openai", "chat-video-fps-string", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": "2"}]}]}))
    add("openai", "chat-video-fps-float", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": 2.0}]}]}))
    add("openai", "chat-video-fps-true", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": True}]}]}))
    add("openai", "chat-video-fps-null-absent", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": None, "max_frames": 4}]}]}))
    add("openai", "chat-video-max-frames-string", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "max_frames": "2"}]}]}))
    add("openai", "chat-video-max-frames-float", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "max_frames": 2.0}]}]}))
    add("openai", "chat-video-max-frames-true", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "max_frames": True}]}]}))
    add("openai", "chat-video-max-frames-null-absent", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": 2, "max_frames": None}]}]}))
    add("openai", "chat-video-fps-object-raw", chat({"messages": [
        {"role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": {"a": 1}}]}]}))
    # llama.cpp's input_video ({"url"}, or {"data", "format"}).
    add("openai", "chat-input-video-url", chat({"messages": [
        {"role": "user", "content": [{"type": "input_video", "input_video": {"url": "http://x/v.mp4"}}]}]}))
    add("openai", "chat-input-video-data-format", chat({"messages": [
        {"role": "user", "content": [{"type": "input_video", "input_video": {"data": MP4, "format": "mov"}}]}]}))
    add("openai", "chat-input-video-data-no-format", chat({"messages": [
        {"role": "user", "content": [{"type": "input_video", "input_video": {"data": MP4}}]}]}))
    add("openai", "chat-input-video-data-fps-inside", chat({"messages": [
        {"role": "user", "content": [{"type": "input_video", "input_video": {
            "data": MP4, "format": "mp4", "fps": 5, "max_frames": 12}}]}]}))
    add("openai", "chat-input-video-empty-data-falls-to-url", chat({"messages": [
        {"role": "user", "content": [{"type": "input_video",
                                      "input_video": {"data": "", "url": "http://x/v.mp4"}}]}]}))
    # The Anthropic-shaped video block inside a chat part.
    add("openai", "chat-video-block-base64", chat({"messages": [
        {"role": "user", "content": [video_block({"type": "base64", "media_type": "video/mp4", "data": MP4})]}]}))
    add("openai", "chat-video-block-base64-no-media-type", chat({"messages": [
        {"role": "user", "content": [video_block({"type": "base64", "data": MP4})]}]}))
    add("openai", "chat-video-block-base64-number-media-type", chat({"messages": [
        {"role": "user", "content": [video_block({"type": "base64", "media_type": 5, "data": MP4})]}]}))
    add("openai", "chat-video-block-base64-bool-data", chat({"messages": [
        {"role": "user", "content": [
            video_block({"type": "base64", "media_type": "video/mp4", "data": True})]}]}))
    add("openai", "chat-video-block-url", chat({"messages": [
        {"role": "user", "content": [video_block({"type": "url", "url": "http://x/v.mp4"})]}]}))
    add("openai", "chat-video-block-source-string", chat({"messages": [
        {"role": "user", "content": [video_block("http://x/v.mp4")]}]}))
    add("openai", "chat-video-block-fps-on-part", chat({"messages": [
        {"role": "user", "content": [
            {**video_block({"type": "url", "url": "http://x/v.mp4"}), "fps": 2, "max_frames": 4}]}]}))
    add("openai", "chat-video-no-source", chat({"messages": [
        {"role": "user", "content": [{"type": "video"}]}]}))
    # A video beside images and text, in prompt order.
    add("openai", "chat-video-and-images-and-text", chat({"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "one"},
            {"type": "video_url", "video_url": "http://x/v.mp4", "fps": 2},
            {"type": "text", "text": "two"},
            image_part("image/png", PNG),
            {"type": "text", "text": "three"}]}]}))
    # A video in another role: the role refusals are the service's, not the
    # translator's, so the grid records what the translator does with it.
    add("openai", "chat-video-in-leading-system", chat({"messages": [
        {"role": "system", "content": [{"type": "text", "text": "look"},
                                       {"type": "video_url", "video_url": "http://x/s.mp4"}]},
        {"role": "user", "content": "u"}]}))
    add("openai", "chat-video-in-assistant", chat({"messages": [
        {"role": "assistant", "content": [{"type": "video_url", "video_url": "http://x/a.mp4"},
                                          {"type": "text", "text": "seen"}]}]}))
    add("openai", "chat-video-in-tool-result", chat({"messages": [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [
            {"type": "text", "text": "t"},
            {"type": "video_url", "video_url": "http://x/t.mp4"}]}]}))

    # ---- Anthropic: the video block and the OpenAI/Responses spellings ----
    # `anthropic_to_messages` -> `_parts_of` -> `_video_item` (basalt @ 0db0a4faa
    # `serve/frontend.py` 774-837, 217-241, 182-215).
    add("anthropic", "anth-video-block-base64", anth({"messages": [
        {"role": "user", "content": [video_block({"type": "base64", "media_type": "video/mp4", "data": MP4})]}]}))
    add("anthropic", "anth-video-block-base64-no-media-type", anth({"messages": [
        {"role": "user", "content": [video_block({"type": "base64", "data": MP4})]}]}))
    add("anthropic", "anth-video-block-base64-null-media-type", anth({"messages": [
        {"role": "user", "content": [
            video_block({"type": "base64", "media_type": None, "data": MP4})]}]}))
    add("anthropic", "anth-video-block-base64-number-data", anth({"messages": [
        {"role": "user", "content": [
            video_block({"type": "base64", "media_type": "video/mp4", "data": 5})]}]}))
    add("anthropic", "anth-video-block-base64-empty-data", anth({"messages": [
        {"role": "user", "content": [
            video_block({"type": "base64", "media_type": "video/mp4", "data": ""})]}]}))
    add("anthropic", "anth-video-block-url", anth({"messages": [
        {"role": "user", "content": [video_block({"type": "url", "url": "http://x/v.mp4"})]}]}))
    add("anthropic", "anth-video-block-fps-max-on-block", anth({"messages": [
        {"role": "user", "content": [
            {**video_block({"type": "url", "url": "http://x/v.mp4"}), "fps": 2, "max_frames": 4}]}]}))
    add("anthropic", "anth-video-block-fps-null-absent", anth({"messages": [
        {"role": "user", "content": [
            {**video_block({"type": "url", "url": "http://x/v.mp4"}), "fps": None, "max_frames": 4}]}]}))
    add("anthropic", "anth-video-block-cache-control", anth({"messages": [
        {"role": "user", "content": [
            {**video_block({"type": "base64", "media_type": "video/mp4", "data": MP4}),
             "cache_control": {"type": "ephemeral"}}]}]}))
    add("anthropic", "anth-video-url-kind", anth({"messages": [
        {"role": "user", "content": [{"type": "video_url", "video_url": "http://x/v.mp4"}]}]}))
    add("anthropic", "anth-input-video-kind-data", anth({"messages": [
        {"role": "user", "content": [{"type": "input_video",
                                      "input_video": {"data": MP4, "format": "mp4"}}]}]}))
    add("anthropic", "anth-video-as-whole-content", anth({"messages": [
        {"role": "user", "content": video_block({"type": "base64", "media_type": "video/mp4", "data": MP4})}]}))
    add("anthropic", "anth-videos-and-text-interleaved", anth({"messages": [
        {"role": "user", "content": [
            {"type": "text", "text": "one"},
            video_block({"type": "base64", "media_type": "video/mp4", "data": MP4}),
            {"type": "text", "text": "two"},
            {"type": "video_url", "video_url": "https://x/b.mp4"},
            {"type": "text", "text": "three"}]}]}))
    add("anthropic", "anth-video-in-assistant", anth({"messages": [
        {"role": "assistant", "content": [video_block({"type": "base64", "media_type": "video/mp4", "data": MP4}),
                                          {"type": "text", "text": "seen"}]}]}))
    add("anthropic", "anth-video-in-system", anth({
        "system": [{"type": "text", "text": "look"},
                   {"type": "video_url", "video_url": "http://x/s.mp4"}],
        "messages": [{"role": "user", "content": "u"}]}))
    add("anthropic", "anth-tool-result-video", anth({
        "tools": [{"name": "read", "input_schema": {}}],
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "text", "text": "t"},
                {"type": "video_url", "video_url": "http://x/t.mp4"}]}]}]}))

    # ---- Responses: the input_video spellings `serve/api/responses.py` 98-103 ----
    # `input_messages` -> `_content` -> `_parts_of` -> `_video_item`.
    add("responses", "resp-input-video-string", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4"}]}]}))
    add("responses", "resp-video-url-kind", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "video_url", "video_url": "http://x/v.mp4"}]}]}))
    add("responses", "resp-video-kind", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "video", "video_url": "http://x/v.mp4"}]}]}))
    add("responses", "resp-input-video-with-fps", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": 2}]}]}))
    add("responses", "resp-input-video-with-max-frames", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "max_frames": 4}]}]}))
    add("responses", "resp-input-video-fps-string", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": "2"}]}]}))
    add("responses", "resp-input-video-fps-float", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": 2.0}]}]}))
    add("responses", "resp-input-video-fps-true", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": True}]}]}))
    add("responses", "resp-input-video-fps-null-absent", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": None, "max_frames": 4}]}]}))
    add("responses", "resp-input-video-max-frames-null-absent", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": 2, "max_frames": None}]}]}))
    # A video beside an image and text.
    add("responses", "resp-video-and-image-and-text", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "one"},
            {"type": "input_video", "video_url": "http://x/v.mp4", "fps": 2},
            {"type": "input_image", "image_url": "http://x/i.png"},
            "raw string part"]}]}))
    add("responses", "resp-video-in-instructions", resp({
        "instructions": [{"type": "input_video", "video_url": "http://x/s.mp4", "max_frames": 8}],
        "input": "q"}))
    add("responses", "resp-video-in-developer-message", resp({"input": [
        {"type": "message", "role": "developer", "content": [
            {"type": "input_video", "video_url": "http://x/d.mp4"}]},
        {"type": "message", "role": "user", "content": "q"}]}))
    add("responses", "resp-video-in-function-call-output", resp({"input": [
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_text", "text": "t"},
            {"type": "input_video", "video_url": "http://x/o.mp4", "fps": 3}]}]}))
    # The `_content` refusals of a video part (`serve/api/responses.py` 98-103): a
    # video_url that is not a non-empty string.
    add("responses", "resp-input-video-empty-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": ""}]}]}))
    add("responses", "resp-input-video-null-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": None}]}]}))
    add("responses", "resp-input-video-number-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": 5}]}]}))
    add("responses", "resp-input-video-object-url", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "video_url": {"url": "http://x/v.mp4"}}]}]}))
    add("responses", "resp-input-video-no-url-key", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_video", "fps": 2}]}]}))
    add("responses", "resp-video-second-part-bad-names-its-index", resp({"input": [
        {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "a"},
            {"type": "input_video"}]}]}))
    add("responses", "resp-instructions-video-no-url", resp({
        "instructions": [{"type": "input_video", "video_url": ""}],
        "input": "q"}))
    add("responses", "resp-call-output-video-empty-url", resp({"input": [
        {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_video", "video_url": ""}]}]}))

    return cases


def main():
    cases = corpus()
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in cases),
                   encoding="utf-8")
    per: dict[str, int] = {}
    marked = 0
    for case_ in cases:
        per[case_["api"]] = per.get(case_["api"], 0) + 1
        marked += "declared_equivalence" in case_
    print(f"wrote {OUT} with {len(cases)} cases ({', '.join(f'{k}: {v}' for k, v in sorted(per.items()))}, "
          f"{marked} marked declared_equivalence)")


if __name__ == "__main__":
    main()
