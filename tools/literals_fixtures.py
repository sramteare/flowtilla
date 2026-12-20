#!/usr/bin/env python3
"""Golden fixtures: Python's think-literal marking (lane E, G3).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one. The two model packs are passed with `--qwen-pack` and
`--deepseek-pack` and never copied into the repo (the header stores their base names).

Usage:
    $BASALT_REF/.venv/bin/python -I tools/literals_fixtures.py \
        --qwen-pack QPACK --deepseek-pack DPACK [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Writes crates/flowtilla-models/tests/data/literals/literals_corpus.json:

    {"header": {generated_by, command, basalt_commit, qwen_pack, deepseek_pack},
     "tag_sets": {...}, "mark_cases": [...], "unmark_cases": [...]}

What is recorded, all imported from the reference tree, never copied (serve/frontend.py,
serve/util/text.py, serve/server.py, serve/models/qwen.py, serve/models/deepseek41.py):

    tag_sets    the three tag dicts `mark_think_literals` / `unmark_think_literals` take,
                each as a LIST of [tag, mark] pairs in the dict's own order (the order
                matters - the matcher reads them longest first):
                "default"       `serve.frontend.LITERAL_TAGS` (think, vision, tool literals)
                "qwen38"        `Qwen().literal_tags(control_literals(qtok))` over the Qwen
                                pack's tokenizer (`serve.server.tokenizer_of` over the pack's
                                tokenizer sections, as tools/qwen_render_fixtures.py does),
                                plus "qwen38_controls": the pack's `control_literals` list
                "deepseek41"    `DeepSeek41().literal_tags(control_literals(dtok))`, which is
                                the frontend set plus the pack's control tokens plus its DSML
                                token, sorted longest first, plus "deepseek41_controls"

    mark_cases  for EACH tag set and each case: {"name", "tag_set", "messages", "tools",
                "out_messages", "out_tools", "changed"} from
                `mark_think_literals(messages, tools, tags)` (the inputs deep-copied first,
                the outputs recorded as returned). The cases: no tags anywhere (unchanged);
                user text with `<think>` and `</think>`; user text with `<tool_call>` and
                `</tool_response>`; user content as a list of text parts with tags; a system
                message with a tag; an ASSISTANT message whose content opens with a whole
                `<think>a <tool_call> b</think>` block then an answer holding `<tool_call>`
                (the own-tags rule: an assistant keeps its own tool tags as written); an
                assistant message with `reasoning_content` holding `<tool_call>` and
                `<think>` (thinking keeps every tag as text); an assistant with tool_calls
                whose arguments (a dict) hold `</think>`; a tool-role message holding
                `<tool_response>`; a user message whose whole text is a tool-result wrap -
                the shape `_keep_tool_result_wrap` (serve/frontend.py 460-492) keeps: the
                outer `<tool_response>...</tool_response>` pair stays the markers and only
                the inside is marked; tools whose descriptions hold `<think>`; vision tags
                `<|vision_start|>` in user text; for qwen38 and deepseek41 the first two
                control tokens' text from their controls list in user text; for deepseek41
                its DSML token's text in user text.

    unmark_cases  for EACH tag set and each prompt built from that set's OWN marks:
                {"name", "tag_set", "prompt", "out", "spans", "spans_bytes"} from
                `unmark_think_literals(prompt, tags)`. Prompts: one with no marks (and
                non-ASCII text, so it goes through the full scan and finds nothing); an
                ASCII-only prompt - every mark of all three sets is a non-ASCII
                private-use character, so an ASCII-only prompt exercises the
                `all_non_ascii and prompt.isascii()` early return of
                serve/frontend.py 540; one holding each mark of the set once; one with
                two marks in a row; one with marks and multi-byte text (emoji, CJK)
                around them.
                "spans" are the (start, end) char offsets into `out` Python returns;
                "spans_bytes" are the same spans as UTF-8 BYTE offsets of `out`
                (start = len(out[:s].encode()), end = len(out[:e].encode())), since the
                Rust side works in bytes.
"""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/literals_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/literals_fixtures.py "
        "--qwen-pack QPACK --deepseek-pack DPACK"
    )
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.frontend import LITERAL_TAGS, literal_tags, mark_think_literals, unmark_think_literals
from serve.models.deepseek41 import DeepSeek41
from serve.models.qwen import Qwen
from serve.server import tokenizer_of
from serve.util.text import control_literals
from tools.model_file import ModelFile

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-models/tests/data/literals/literals_corpus.json"
REL_SCRIPT = "tools/literals_fixtures.py"

SECTIONS = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
            "tokenizer/tokenizer.json")   # what serve/server.py 354-366 `tokenizer_of` reads


def tokenizer_of_pack(pack):
    """The pack's tokenizer, the way serve/server.py builds it from the pack's sections."""
    mf = ModelFile(pack)
    return tokenizer_of({os.path.basename(s): mf.read(s) for s in SECTIONS})


def build_tag_sets(qtok, dtok):
    """The three tag dicts and the two controls lists, each set's marks in the dict's own order."""
    q_controls = control_literals(qtok)
    d_controls = control_literals(dtok)
    return {
        "default": dict(LITERAL_TAGS),
        "qwen38": Qwen().literal_tags(q_controls),
        "qwen38_controls": q_controls,
        "deepseek41": DeepSeek41().literal_tags(d_controls),
        "deepseek41_controls": d_controls,
    }


def dsml_token_of(d_tags, d_controls):
    """DeepSeek41's DSML token text: the one tag its `literal_tags` adds that is neither a
    frontend LITERAL_TAG nor one of the pack's control tokens (serve/models/deepseek41.py
    267-269 adds `enc.dsml_token` to the frontend set)."""
    known = set(LITERAL_TAGS) | set(d_controls)
    extra = [t for t in d_tags if t not in known]
    assert len(extra) == 1, f"expected exactly one DSML tag, found {extra!r}"
    return extra[0]


# ---------------------------------------------------------------- the mark cases

def plain_tools():
    return None


def tag_tools():
    return [{"type": "function",
             "function": {"name": "get_weather",
                          "description": "Get the weather. <think> before answering </think>",
                          "parameters": {"type": "object", "properties": {}}}}]


def common_cases():
    """The cases every tag set gets, in order: (name, messages, tools)."""
    return [
        ("no_tags", [{"role": "user", "content": "Just plain text, no tags at all."}],
         plain_tools()),
        ("user_think_tags", [{"role": "user", "content": "a <think>b</think> c"}],
         plain_tools()),
        ("user_tool_tags", [{"role": "user", "content": "x <tool_call>y</tool_response> z"}],
         plain_tools()),
        ("user_text_parts",
         [{"role": "user", "content": [{"type": "text", "text": "one <think>a</think>"},
                                       {"type": "text", "text": "two <tool_call>b</tool_call>"}]}],
         plain_tools()),
        ("system_tag", [{"role": "system", "content": "You are <think>helpful</think>."},
                        {"role": "user", "content": "hi"}],
         plain_tools()),
        ("assistant_own_tags",
         [{"role": "assistant",
           "content": "<think>a <tool_call> b</think>Then <tool_call>c</tool_call> the answer."}],
         plain_tools()),
        ("assistant_reasoning_content",
         [{"role": "assistant", "content": "done <tool_call>x</tool_call>",
           "reasoning_content": "I see <tool_call> and <think> here"}],
         plain_tools()),
        ("assistant_tool_call_args",
         [{"role": "assistant", "content": None,
           "tool_calls": [{"id": "call_1", "type": "function",
                           "function": {"name": "f", "arguments": {"q": "say </think> please"}}}]}],
         plain_tools()),
        ("tool_role_message",
         [{"role": "tool", "tool_call_id": "call_1", "content": "the result <tool_response> is 42"}],
         plain_tools()),
        ("user_tool_result_wrap",
         [{"role": "user",
           "content": "<tool_response>inner <think>x</think> text</tool_response>"}],
         plain_tools()),
        ("user_tool_result_wrap_one_part",
         [{"role": "user",
           "content": [{"type": "text",
                        "text": "<tool_response>17C <think> clear</tool_response>"}]}],
         plain_tools()),
        ("tools_with_tags", [{"role": "user", "content": "use the tool"}],
         tag_tools()),
        ("vision_tags", [{"role": "user", "content": "look <|vision_start|> and <|vision_end|> here"}],
         plain_tools()),
    ]


def mark_cases_for(tag_set, tags, controls, dsml=None):
    """The mark cases of one tag set: the common ones, plus the pack's own control tokens'
    first two in user text (qwen38, deepseek41) and the DSML token's text (deepseek41)."""
    cases = common_cases()
    if controls is not None:
        for i, ctl in enumerate(controls[:2]):
            cases.append((f"control_{i + 1}", [{"role": "user", "content": f"text {ctl} more"}],
                          plain_tools()))
    if dsml is not None:
        cases.append(("dsml_token", [{"role": "user", "content": f"text {dsml} more"}],
                      plain_tools()))
    out = []
    for name, messages, tools in cases:
        in_messages, in_tools = deepcopy(messages), deepcopy(tools)
        out_messages, out_tools, changed = mark_think_literals(deepcopy(in_messages),
                                                               deepcopy(in_tools), tags)
        out.append({"name": name, "tag_set": tag_set, "messages": in_messages, "tools": in_tools,
                    "out_messages": out_messages, "out_tools": out_tools, "changed": changed})
    return out


# ---------------------------------------------------------------- the unmark cases

def unmark_cases_for(tag_set, tags):
    """The unmark cases of one tag set, every prompt built from that set's own marks."""
    marks = [m for _t, m in tags.items()]
    prompts = [
        ("no_marks", "Plain text without marks, 没有标记 here."),
        ("ascii_only", "This prompt is ASCII only, so unmark returns it unchanged."),
        ("each_mark_once", " ".join(marks)),
        ("two_in_a_row", f"pre {marks[0]}{marks[1]} post"),
        ("multibyte_around", f"\U0001f30d prefix {marks[0]} \u4e2d\u6587 {marks[-1]} end \U0001f3af"),
    ]
    out = []
    for name, prompt in prompts:
        o, spans = unmark_think_literals(prompt, tags)
        out.append({"name": name, "tag_set": tag_set, "prompt": prompt, "out": o,
                    "spans": [list(s) for s in spans],
                    "spans_bytes": [[len(o[:s].encode("utf-8")), len(o[:e].encode("utf-8"))]
                                    for s, e in spans]})
    return out


# ---------------------------------------------------------------- the corpus

def corpus(qtok, dtok):
    sets = build_tag_sets(qtok, dtok)
    dsml = dsml_token_of(sets["deepseek41"], sets["deepseek41_controls"])
    mark, unmark = [], []
    for tag_set in ("default", "qwen38", "deepseek41"):
        tags = sets[tag_set]
        controls = sets.get(f"{tag_set}_controls")
        mark += mark_cases_for(tag_set, tags, controls, dsml if tag_set == "deepseek41" else None)
        unmark += unmark_cases_for(tag_set, tags)
    return {"tag_sets": {k: ([list(pair) for pair in v.items()] if isinstance(v, dict) else v)
                         for k, v in sets.items()},
            "mark_cases": mark, "unmark_cases": unmark}


def header(qwen_pack, deepseek_pack):
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return {"generated_by": REL_SCRIPT,
            "command": "$BASALT_REF/.venv/bin/python -I tools/literals_fixtures.py "
                       "--qwen-pack QPACK --deepseek-pack DPACK [--check]",
            "basalt_commit": commit,
            "qwen_pack": os.path.basename(str(qwen_pack).rstrip("/")),
            "deepseek_pack": os.path.basename(str(deepseek_pack).rstrip("/"))}


def render(qwen_pack, deepseek_pack):
    qtok = tokenizer_of_pack(qwen_pack)
    dtok = tokenizer_of_pack(deepseek_pack)
    doc = {"header": header(qwen_pack, deepseek_pack), **corpus(qtok, dtok)}
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen-pack", required=True)
    ap.add_argument("--deepseek-pack", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    text = render(args.qwen_pack, args.deepseek_pack)

    if args.check:
        if OUT.read_bytes() != text.encode("utf-8"):
            print("DIFFERS: " + str(OUT))
            sys.exit(1)
        print("check ok: " + str(OUT))
        return

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    doc = json.loads(text)
    print(f"wrote {OUT}: {len(doc['tag_sets'])} tag_sets entries, "
          f"{len(doc['mark_cases'])} mark_cases, {len(doc['unmark_cases'])} unmark_cases")


if __name__ == "__main__":
    main()