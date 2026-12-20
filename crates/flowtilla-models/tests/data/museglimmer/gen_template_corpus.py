#!/usr/bin/env python3
"""Generate the Muse Glimmer chat-template goldens from the Python reference.

The goldens come from Basalt's own `serve/frontend.py` ChatTemplate (the Jinja2 environment that
mirrors transformers' apply_chat_template), rendering the template stored in the model pack's
`tokenizer/chat_template.jinja` section. The Rust port (flowtilla_models::jinja) must reproduce
every byte of this corpus.

Run with the Basalt venv, from anywhere:

    $BASALT_REF/.venv/bin/python -I crates/flowtilla-models/tests/data/museglimmer/gen_template_corpus.py --pack PACK [--check]

`BASALT_REF` is read from the environment only (no default, no fallback); `PACK` comes with
`--pack`. Without `--check` the script writes `chat_template.jinja` (the section's bytes,
unchanged) and `template_corpus.json` next to itself; with `--check` it regenerates both in
memory and exits non-zero when either file on disk differs or is missing.

Object key order: the corpus is dumped with `sort_keys=True`, and the Rust side renders JSON
objects in file order (serde_json `preserve_order` + the `PyMap` wrapper in jinja.rs), so every
input dict is normalised to alphabetical key order before rendering (see `_sorted`). That keeps
`args.items()` and `| tojson` (insertion order on both sides) byte-identical between the two
implementations no matter how the literals below are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTION = "tokenizer/chat_template.jinja"
TEMPLATE_OUT = HERE / "chat_template.jinja"
CORPUS_OUT = HERE / "template_corpus.json"
GENERATED_BY = "crates/flowtilla-models/tests/data/museglimmer/gen_template_corpus.py"
USAGE = ("$BASALT_REF/.venv/bin/python -I crates/flowtilla-models/tests/data/museglimmer/"
         "gen_template_corpus.py --pack PACK")

BOS = "<|begin_of_text|>"
CURRENT_DATE = "2026-03-14"


def _sorted(obj):
    """Rebuild every dict with its keys in alphabetical order (lists keep their order)."""
    if isinstance(obj, dict):
        return {key: _sorted(obj[key]) for key in sorted(obj)}
    if isinstance(obj, list):
        return [_sorted(item) for item in obj]
    return obj


def build_cases() -> list[dict]:
    """Every case of the corpus: name, messages, tools, add_generation_prompt, kwargs.

    Every case passes `bos_token` and `current_date` unless it says otherwise (case `no_current_date`
    passes neither the date nor anything that defines `strftime_now`, so the template renders no
    date line). Tool-call arguments are objects, as the dialect's renderer hands them over.
    """
    cases: list[dict] = []

    def add(name: str, messages, *, tools=None, add_generation_prompt: bool = True, date: bool = True,
            **extra) -> None:
        kwargs = {"bos_token": BOS}
        if date:
            kwargs["current_date"] = CURRENT_DATE
        kwargs.update(extra)
        cases.append({
            "add_generation_prompt": add_generation_prompt,
            "kwargs": _sorted(kwargs),
            "messages": _sorted(messages),
            "name": name,
            "tools": _sorted(tools) if tools is not None else None,
        })

    # 11's tools, shared by the tool cases.
    weather = {"function": {"description": "Get the current weather for a city.",
                            "name": "get_weather",
                            "parameters": {"properties": {"city": {"description": "The city name",
                                                                   "type": "string"},
                                                          "units": {"enum": ["celsius", "fahrenheit"],
                                                                    "type": "string"}},
                                           "required": ["city"],
                                           "type": "object"}},
               "type": "function"}
    zeta = {"function": {"description": "The zeta tool.",
                         "name": "zeta",
                         "parameters": {"properties": {"query": {"type": "string"}},
                                        "required": ["query"],
                                        "type": "object"}},
            "type": "function"}
    alpha = {"function": {"description": "The alpha tool.",
                          "name": "alpha",
                          "parameters": {"properties": {"count": {"type": "integer"}},
                                         "type": "object"}},
             "type": "function"}
    ping = {"function": {"description": "Ping the server.", "name": "ping"},
            "type": "function"}
    store = {"function": {"description": "Store a key.",
                          "name": "store",
                          "parameters": {"additionalProperties": False,
                                         "properties": {"key": {"type": "string"}},
                                         "type": "object"}},
             "type": "function"}
    heavy = {"function": {"defer_loading": True,
                          "description": "A heavy search tool.",
                          "name": "heavy_search",
                          "parameters": {"properties": {"query": {"type": "string"}},
                                         "type": "object"}},
             "type": "function"}

    def namespace(defer_loading: bool):
        return {"defer_loading": defer_loading,
                "description": "A namespace of search tools.",
                "name": "search",
                "tools": [{"function": {"defer_loading": False,
                                        "description": "Search the web.",
                                        "name": "web",
                                        "parameters": {"properties": {"query": {"type": "string"}},
                                                       "type": "object"}},
                           "type": "function"},
                          {"function": {"defer_loading": True,
                                        "description": "Search the news.",
                                        "name": "news",
                                        "parameters": {"properties": {"query": {"type": "string"}},
                                                       "type": "object"}},
                           "type": "function"},
                          {"function": {"description": "Search images.",
                                        "name": "images",
                                        "parameters": {"properties": {"query": {"type": "string"}},
                                                       "type": "object"}},
                           "type": "function"}],
                "type": "namespace"}

    # 1-2: a user message, with and without the generation prompt.
    add("user_only_agp", [{"content": "Hello there.", "role": "user"}])
    add("user_only_no_agp", [{"content": "Hello there.", "role": "user"}], add_generation_prompt=False)

    # 3-4: a system / developer message in front of the user one.
    add("system_then_user", [{"content": "You are a terse assistant.", "role": "system"},
                             {"content": "Hi!", "role": "user"}])
    add("developer_then_user", [{"content": "Follow the style guide.", "role": "developer"},
                                {"content": "Hi!", "role": "user"}])

    # 5: the system text names the reasoning effort itself; the template renames it and skips its own line.
    add("system_reasoning_effort_text", [{"content": "Reasoning effort: high\nShow every step.", "role": "system"},
                                         {"content": "What is 17 * 23?", "role": "user"}])

    # 6: every reasoning_effort the template's map knows.
    for effort in ("low", "medium", "high", "xhigh"):
        add(f"effort_{effort}", [{"content": "Hello there.", "role": "user"}], reasoning_effort=effort)

    # 7-8: an unknown effort raises; the empty string counts as undefined and falls back to xhigh.
    add("effort_bogus", [{"content": "Hello there.", "role": "user"}], reasoning_effort="bogus")
    add("effort_empty_string", [{"content": "Hello there.", "role": "user"}], reasoning_effort="")

    # 9: no current_date and no strftime_now: the template renders no date line.
    add("no_current_date", [{"content": "Hello there.", "role": "user"}], date=False)

    # 10: a custom cutoff date.
    add("custom_cutoff_date", [{"content": "Hello there.", "role": "user"}], cutoff_date="2025-12-01")

    # 11: the tool surface.
    add("tools_single_function", [{"content": "What is the weather in Paris?", "role": "user"}],
        tools=[weather])
    # zeta first in the list, alpha first in sort order.
    add("tools_zeta_before_alpha", [{"content": "Use a tool.", "role": "user"}], tools=[zeta, alpha])
    add("tools_no_parameters", [{"content": "Ping it.", "role": "user"}], tools=[ping])
    add("tools_additional_properties", [{"content": "Store a key.", "role": "user"}], tools=[store])
    add("tools_defer_loading", [{"content": "Search heavily.", "role": "user"}], tools=[heavy])
    add("tools_defer_loading_name_only", [{"content": "Search heavily.", "role": "user"}],
        tools=[heavy], deferred_render_mode="tool_name_only")
    add("tools_namespace_mixed_deferred", [{"content": "Search.", "role": "user"}],
        tools=[namespace(True)])
    add("tools_namespace_eager", [{"content": "Search.", "role": "user"}], tools=[namespace(False)])

    # 12: an assistant turn with tool calls whose arguments hold a string, an int, a bool, null, a
    # list and a dict value; then a tool message with a name, then one without a name but with a
    # matching tool_call_id.
    booking_calls = [{"function": {"arguments": {"destination": "Paris",
                                                 "note": None,
                                                 "prefs": {"class": "business", "meal": "vegan"},
                                                 "seats": 2,
                                                 "tags": ["direct", "morning"],
                                                 "window": True},
                                   "name": "book_flight"},
                      "id": "call_abc123",
                      "type": "function"}]
    add("tool_calls_then_tool_messages", [
        {"content": "Book me a flight to Paris.", "role": "user"},
        {"content": "Booking now.", "role": "assistant", "tool_calls": booking_calls},
        {"content": "Flight booked.", "name": "book_flight", "role": "tool"},
        {"content": "Seat confirmed.", "role": "tool", "tool_call_id": "call_abc123"},
    ])

    # 13: a tool message with neither a name nor a matching tool_call_id raises.
    add("tool_message_no_name_no_id", [{"content": "Call the tool.", "role": "user"},
                                       {"content": "All done.", "role": "tool"}])

    # 14: the assistant's reasoning and content shapes.
    add("assistant_reasoning_and_content", [
        {"content": "Think first.", "role": "user"},
        {"content": "Here is my answer.", "reasoning_content": "I should think this through.",
         "role": "assistant"},
    ])
    add("assistant_reasoning_only", [
        {"content": "Think first.", "role": "user"},
        {"reasoning_content": "Only reasoning, no content.", "role": "assistant"},
    ])
    add("assistant_content_and_tool_calls", [
        {"content": "Run the command.", "role": "user"},
        {"content": "Sure, running it now.", "role": "assistant",
         "tool_calls": [{"function": {"arguments": {"command": "ls -la"}, "name": "run_shell"},
                         "id": "call_run1", "type": "function"}]},
    ])

    # 15: the recipient rules.
    add("assistant_recipient_commentary", [
        {"content": "Any update?", "role": "user"},
        {"content": "Still working on it.", "recipient": "commentary", "role": "assistant"},
    ])
    add("assistant_recipient_other_end_turn", [
        {"content": "Are we done?", "role": "user"},
        {"content": "Yes, all done.", "end_turn": True, "recipient": "other", "role": "assistant"},
    ])
    add("assistant_recipient_other_no_end_turn", [
        {"content": "Are we done?", "role": "user"},
        {"content": "Hmm, let me check.", "recipient": "other", "role": "assistant"},
    ])

    # 16: two messages of one role in a row (the end-token rule looks at the next message's role).
    add("two_users_in_a_row", [{"content": "First message.", "role": "user"},
                               {"content": "Second message.", "role": "user"}])
    add("two_assistants_in_a_row", [{"content": "Hi there.", "role": "user"},
                                    {"content": "First assistant message.", "role": "assistant"},
                                    {"content": "Second assistant message.", "role": "assistant"}])

    # 17: the user content as a part list: text, image_url, video_url, input_text.
    add("user_content_parts", [
        {"content": [{"text": "Look at this: ", "type": "text"},
                     {"image_url": {"url": "https://example.com/photo.png"}, "type": "image_url"},
                     {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
                     {"text": " and describe it.", "type": "input_text"}],
         "role": "user"},
    ])

    # 18: control sequences in caller text, and a tool name carrying \r\n.
    add("escape_sequences_in_text_and_tool_name", [
        {"content": "Text with <|start|>, <image> and <video> inside.", "role": "user"},
    ], tools=[{"function": {"description": "A tool whose name has a newline in it.",
                            "name": "weird\r\nname",
                            "parameters": {"properties": {"query": {"type": "string"}},
                                           "type": "object"}},
               "type": "function"}])

    # 19: a timestamped user message (the string form of the timestamp).
    add("render_timestamp_string", [
        {"content": "What time is it?", "render_timestamp": True, "role": "user", "timestamp": "Mon 09:00"},
    ])

    # 20: a response_format json_schema.
    add("response_format_json_schema", [
        {"content": "Reply with JSON.", "role": "user"},
    ], response_format={"json_schema": {"name": "answer",
                                        "schema": {"additionalProperties": False,
                                                   "properties": {"answer": {"type": "string"},
                                                                  "score": {"type": "integer"}},
                                                   "required": ["answer", "score"],
                                                   "type": "object"},
                                        "strict": True},
                        "type": "json_schema"})

    # 21: tool-call arguments given as a string raise (the sandbox has no JSON parser).
    add("tool_call_arguments_string", [
        {"content": "Run it.", "role": "user"},
        {"role": "assistant",
         "tool_calls": [{"function": {"arguments": "{\"command\": \"ls\"}", "name": "run_shell"},
                         "id": "call_str1", "type": "function"}]},
    ])

    return cases


def render_corpus(source: str, cases: list[dict], frontend) -> list[dict]:
    """Render every case through the reference ChatTemplate, recording exactly what Python returns."""
    template = frontend.ChatTemplate(source)
    rendered = []
    for case in cases:
        entry = {
            "add_generation_prompt": case["add_generation_prompt"],
            "kwargs": case["kwargs"],
            "messages": case["messages"],
            "name": case["name"],
            "tools": case["tools"],
        }
        try:
            entry["text"] = template.render(messages=case["messages"], tools=case["tools"],
                                            add_generation_prompt=case["add_generation_prompt"],
                                            **case["kwargs"])
        except Exception as exc:  # noqa: BLE001 - the corpus records the error as Python raises it
            entry["error"] = {"type": type(exc).__name__, "message": str(exc)}
        rendered.append(entry)
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Muse Glimmer chat-template goldens from the Basalt reference.")
    parser.add_argument("--pack", required=True,
                        help="the .basalt pack holding the tokenizer/chat_template.jinja section")
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory and compare with the files on disk; write nothing")
    args = parser.parse_args()

    ref = os.environ.get("BASALT_REF")
    if not ref:
        sys.exit("BASALT_REF is not set: export it to the Basalt checkout whose venv runs this script.")

    sys.path.insert(0, os.path.join(ref, "tools"))
    sys.path.insert(0, ref)

    from serve import frontend  # noqa: E402 - needs BASALT_REF on sys.path
    from tools.model_file import ModelFile  # noqa: E402

    data = ModelFile(args.pack).read(SECTION)
    source = data.decode("utf-8")

    try:
        commit = subprocess.run(["git", "-C", ref, "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"git -C {ref} rev-parse HEAD failed: {exc}")

    corpus = {
        "cases": render_corpus(source, build_cases(), frontend),
        "header": {"basalt_commit": commit,
                   "command": USAGE,
                   "generated_by": GENERATED_BY,
                   "template_sha256": hashlib.sha256(data).hexdigest()},
    }
    corpus_text = json.dumps(corpus, indent=1, sort_keys=True, ensure_ascii=False) + "\n"

    if args.check:
        problems = []
        for path, want in ((TEMPLATE_OUT, data), (CORPUS_OUT, corpus_text.encode("utf-8"))):
            if not path.is_file():
                problems.append(f"{path.name}: missing")
            elif path.read_bytes() != want:
                problems.append(f"{path.name}: differs")
        if problems:
            sys.exit("stale goldens (" + "; ".join(problems) + "); rerun without --check")
        print(f"OK: {len(corpus['cases'])} cases, goldens up to date")
        return

    TEMPLATE_OUT.write_bytes(data)
    CORPUS_OUT.write_bytes(corpus_text.encode("utf-8"))
    print(f"wrote {TEMPLATE_OUT.name} ({len(data)} bytes) and {CORPUS_OUT.name} "
          f"({len(corpus['cases'])} cases, {len(corpus_text)} bytes)")


if __name__ == "__main__":
    main()