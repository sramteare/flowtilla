#!/usr/bin/env python3
"""Golden fixtures: the four text routes' answers, from the real Python (task B2).

The Python reference tree is taken from the environment and nowhere else: `$BASALT_REF` must
name the basalt @ 0db0a4faa checkout (the one with `.venv/bin/python`). There is no default
path - the tool refuses to guess one.

Usage:
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/text_routes_fixtures.py [--check]
    BASALT_REF=... $BASALT_REF/.venv/bin/python -I tools/text_routes_fixtures.py \
        --pack "$FLOWTILLA_QWEN4_PACK" --family qwen4 [--check]

`--check` regenerates in memory and compares byte for byte with the file (exit 1 on a
difference); regenerate, never edit by hand.

Two kinds of file are written under `crates/flowtilla-server/tests/data/text_routes_b2/`:

    fixture_pack.json   the FIXTURE pack: the tiny qwen4 tokenizer the repo commits at
                        `crates/flowtilla-server/tests/data/lc5b_tok/` (262 tokens: the 256
                        byte alphabet plus the six control tokens) under the Qwen4 dialect
                        (`Qwen4()` - the segment encoder, `serve/models/qwen4.py`). The
                        binary test of `tests/text_routes_b2.rs` writes a pack carrying
                        these very sections and replays every case against the real
                        `flowtilla` binary. Its service carries the server's default
                        reasoning effort `low` (`--reasoning-effort low`, the config the
                        test boots with), so the apply-template and count_tokens goldens
                        pin the ChatDefaults wiring: a request that names no effort renders
                        with the default (Qwen4's own implicit default is `high`, so the
                        prompt differs - `Reasoning effort is set to low.`).

    <family>.json       a REAL pack's answers, one file per family the trial gate exports:
                        `qwen4` (`FLOWTILLA_QWEN4_PACK`), `qwen38` (`FLOWTILLA_QWEN38_PACK`,
                        the Qwen/Jinja family), `deepseek41` (`FLOWTILLA_DEEPSEEK41_PACK`).
                        The pack is read through the reference's own `ModelFile` and the
                        service is built the way `serve/server.py` 494-499 builds it: the
                        arch and the chat protocol from the pack's `meta`, the pack's own
                        `tokenizer/chat_template.jinja`, `dialect_for(arch, template,
                        protocol)` asserted to be the family named. The service carries NO
                        default reasoning effort (the family tests boot without one).

Public-repo rule: no home path, no pack base name and no local model name is recorded -
the header carries the dialect, the default effort and the sha256 of every tokenizer
section and of the chat template, which is what the binary test checks the pack it writes
against. The deepseek41 family pins NO template hash: its render ignores the pack's own
template by design (serve/models/deepseek41.py 260-261), so a pack whose template differs
from the recorded one's still answers the same, and hashing the template would tie the
golden to the very pack it was recorded from (trial gate round 2). The prompts are the
simple ones (`hello`, `hello world`, `You are terse.`) and one control-token text per
family.

What runs (the REAL functions, imported from the reference tree, never copied):

  serve.server.tokenizer_of                     basalt @ 0db0a4faa serve/server.py 354-366:
                            the pack's `tokenizer/*` sections as the tokenizer.
  serve.models.dialect_for / Qwen4              basalt @ 0db0a4faa serve/models/__init__.py
                            82-107: the dialect the pack's arch, template and protocol name.
  the Service                                   basalt @ 0db0a4faa serve/service.py 196: the
                            service the four handlers read (`svc.tok`, `svc.render_text`,
                            `svc.encode_prompt`, `svc.thinking_kwargs`).

and the four handler bodies, verbatim in their reading order:

  _tokenize            serve/handler.py 1555-1562: `svc.tok.encode(content,
                       parse_special=parse)` -> `{"tokens": [...]}`.
  _detokenize          serve/handler.py 1564-1572: `svc.tok.decode(ids)` ->
                       `{"content": ...}`; the `IndexError`/`KeyError` is the 400
                       "tokens: an id outside the model's vocabulary" (1570-1572).
  _apply_template      serve/handler.py 1574-1581: `openai_to_messages(req)`
                       (serve/frontend.py 678), `forced_call(req.get("tool_choice"),
                       tools, dialect.forced_opening)` (1014) - the opening discarded -
                       then `svc.render_text(messages, tools,
                       svc.thinking_kwargs(kw))[0]` -> `{"prompt": ...}`.
  _count_tokens        serve/handler.py 1584-1589: `anthropic_to_messages(req,
                       svc.anthropic_think_unasked)` (serve/frontend.py 774),
                       `forced_call` the same way, then `len(svc.encode_prompt(
                       messages, tools, kw))` -> `{"input_tokens": N}`. (`stop_strings`
                       reads the request's `stop` and refuses a bad one; no case carries
                       one, so none is recorded.)

The 400 bodies are the handler's own `{"error": {"type": "invalid_request_error",
"message": ...}}` of serve/handler.py 863-867; the only 400 a case can raise is the
detokenize vocabulary one, whose text is the handler's own (1571).

Every file is written with `json.dump`'s parameters `indent=1, ensure_ascii=False,
allow_nan=False` and NO key sorting: a case's `request` keeps the key order it is written
with, and the answer bodies keep the handlers' own key order.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

REFERENCE = "BASALT_REF"
if not os.environ.get(REFERENCE):
    sys.exit(
        f"tools/text_routes_fixtures.py needs the Python reference tree and {REFERENCE} is not set.\n"
        "Point it at the basalt @ 0db0a4faa checkout (the one with .venv/bin/python) and run\n"
        f"    {REFERENCE}/.venv/bin/python -I tools/text_routes_fixtures.py"
    )
ROOT = Path(os.environ[REFERENCE])
if not ROOT.is_dir():
    sys.exit(f"{REFERENCE}={ROOT} is not a directory: it must name the Python reference tree")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.frontend import anthropic_to_messages, forced_call, openai_to_messages  # noqa: E402
from serve.models import chat_protocol, dialect_for  # noqa: E402
from serve.models.qwen4 import Qwen4  # noqa: E402
from serve.server import tokenizer_of  # noqa: E402
from serve.service import Service  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-server/tests/data/text_routes_b2"
REL_SCRIPT = "tools/text_routes_fixtures.py"

# The tiny tokenizer the repo commits (the fixture pack's sections) and the pack
# sections a real pack's service reads, in the order serve/server.py 354-366 reads them.
TINY_TOK = REPO / "crates/flowtilla-server/tests/data/lc5b_tok"
TINY_FILES = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")
PACK_TOKENIZER = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                  "tokenizer/tokenizer.json")
PACK_META = "meta"
PACK_TEMPLATE = "tokenizer/chat_template.jinja"   # serve/server.py 494-495: the pack's own template
MAX_CONTEXT = 262144                             # the stand-in engine's context (le4_fixtures.py's)

# The families the trial gate exports, and the env var each pack comes from. The
# family's name is what the binary test reads back; the pack path is NEVER recorded.
FAMILIES = {"qwen4": "FLOWTILLA_QWEN4_PACK", "qwen38": "FLOWTILLA_QWEN38_PACK",
            "deepseek41": "FLOWTILLA_DEEPSEEK41_PACK"}


class TextEngine:
    """The smallest engine that keeps the service off the engine: nothing runs on the
    four routes, and `max_context` is the only figure `Service` reads for them."""

    takes_text = True
    max_context = MAX_CONTEXT


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- the service

def service_for(files: dict, dialect, template, effort):
    """The service as serve/server.py 494-499 builds it over `files` (the tokenizer
    sections) and `template` (the pack's own `tokenizer/chat_template.jinja` text,
    "" for the Qwen4 dialect whose template ignores its source), with the server's
    default effort `effort` (`--reasoning-effort`; `None` is the template's own
    default)."""
    tok = tokenizer_of(files)
    svc = Service(TextEngine(), tok, dialect.template(template), dialect=dialect)
    svc.reasoning_effort = effort
    return svc


def fixture_service():
    """The fixture pack's service: the tiny qwen4 tokenizer under the Qwen4 dialect,
    the server's default effort `low` (the config the binary test boots with)."""
    files = {name: (TINY_TOK / name).read_bytes() for name in TINY_FILES}
    return service_for(files, Qwen4(), "", "low"), files


def pack_service(path: Path, family: str):
    """A real pack's service, built the way serve/server.py 494-499 builds it: the arch
    and the chat protocol from the pack's meta, the pack's own chat template, the
    dialect they name - asserted to be the family's."""
    from tools.model_file import ModelFile

    mf = ModelFile(str(path))
    sections = {s: mf.read(s) for s in (PACK_META,) + PACK_TOKENIZER}
    meta = json.loads(sections[PACK_META])
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    protocol = chat_protocol(kv)
    # The pack's own template (serve/server.py 494-495): the section when the pack
    # has it. The Qwen4 dialect ignores its source; the Jinja family renders with
    # it, so a Qwen-family pack without one is refused here - the binary test's
    # pack would get no render either (basalt_kit::render_of's rust_differs).
    template = mf.read(PACK_TEMPLATE).decode("utf-8") if PACK_TEMPLATE in mf.sections else None
    if family == "qwen38" and template is None:
        sys.exit(f"the pack has no {PACK_TEMPLATE} section: the Qwen family renders with the "
                 "pack's own template, and this port has no bundled fallback")
    dialect = dialect_for(arch, template, protocol)
    # The dialect's own name (serve/models/qwen4.py 112, qwen.py 11, deepseek41.py 238).
    want = {"qwen4": "qwen4", "qwen38": "qwen", "deepseek41": "deepseek41"}[family]
    if dialect.name != want:
        sys.exit(f"the pack names the {dialect.name!r} dialect, not the {want!r} one "
                 f"(--family {family}): arch {arch!r}, protocol {protocol!r}")
    files = {os.path.basename(s): sections[s] for s in PACK_TOKENIZER}
    return service_for(files, dialect, template or "", None), sections, dialect, template


# ---------------------------------------------------------------- the answers

def tokenize_answer(svc, req):
    """serve/handler.py 1555-1562 `_tokenize`: the model's token ids for `content`."""
    content, parse = req.get("content"), req.get("parse_special", True)
    try:
        return 200, {"tokens": svc.tok.encode(content, parse_special=parse)}
    except ValueError as exc:
        return 400, {"error": {"type": "invalid_request_error", "message": str(exc)}}


def detokenize_answer(svc, req):
    """serve/handler.py 1564-1572 `_detokenize`: the text of `tokens`; an id the
    vocabulary has no token for is the 400 of 1570-1572."""
    ids = req.get("tokens")
    try:
        return 200, {"content": svc.tok.decode(ids)}
    except (IndexError, KeyError):
        return 400, {"error": {"type": "invalid_request_error",
                               "message": "tokens: an id outside the model's vocabulary"}}


def apply_template_answer(svc, req):
    """serve/handler.py 1574-1581 `_apply_template`: the rendered prompt; the forced
    opening is discarded (1580), as the route discards it."""
    try:
        messages, tools, kw = openai_to_messages(req)
        tools, _ = forced_call(req.get("tool_choice"), tools, svc.dialect.forced_opening)
        prompt = svc.render_text(messages, tools, svc.thinking_kwargs(kw))[0]
        return 200, {"prompt": prompt}
    except ValueError as exc:
        return 400, {"error": {"type": "invalid_request_error", "message": str(exc)}}


def count_tokens_answer(svc, req):
    """serve/handler.py 1584-1589 `_count_tokens`: the rendered, tokenized prompt's
    length; the forced opening is discarded (1587), as the route discards it."""
    try:
        messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
        tools, _ = forced_call(req.get("tool_choice"), tools, svc.dialect.forced_opening)
        return 200, {"input_tokens": len(svc.encode_prompt(messages, tools, kw))}
    except ValueError as exc:
        return 400, {"error": {"type": "invalid_request_error", "message": str(exc)}}


# ---------------------------------------------------------------- the cases

MODEL = "m"          # the alias every request names; the binary test aliases its model so


def control_literal(svc):
    """The family's control-token text for the parse_special cases: `<|im_end|>` where
    the tokenizer holds it as a control token, else the first type-3/4 special by id."""
    if "<|im_end|>" in svc.tok.special_tokens:
        return "<|im_end|>"
    return next(iter(svc.tok.special_tokens))


def cases(svc):
    """Every case as (section, name, request); the answer is computed per section."""
    control = control_literal(svc)
    weather = {"type": "function", "function": {
        "name": "get_weather", "description": "the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}
    plain = {"role": "user", "content": "hello"}
    out = []

    # /tokenize: parse_special true and false on a control-token text, and the plain ones.
    out += [
        ("tokenize", "hello_default", {"content": "hello"}),
        ("tokenize", "hello_no_parse", {"content": "hello", "parse_special": False}),
        ("tokenize", "control_default", {"content": f"hello {control}"}),
        ("tokenize", "control_no_parse", {"content": f"hello {control}", "parse_special": False}),
        ("tokenize", "hello_world", {"content": "hello world"}),
    ]

    # /detokenize: the round-trips of the tokenize cases, the empty list, and an id the
    # vocabulary has no token for (the 400 of handler.py 1570-1572).
    ids = svc.tok.encode("hello world", parse_special=True)
    control_ids = svc.tok.encode(f"hello {control}", parse_special=True)
    out += [
        ("detokenize", "round_trip_hello_world", {"tokens": ids}),
        ("detokenize", "round_trip_control", {"tokens": control_ids}),
        ("detokenize", "empty", {"tokens": []}),
        ("detokenize", "outside_vocabulary", {"tokens": [len(svc.tok.tokens)]}),
    ]

    # /apply-template: a plain message (the server's default effort renders it - the
    # ChatDefaults wiring), a system+user history, thinking off, and the tools cases
    # (the forced opening is discarded, so auto/required render the tools as given).
    out += [
        ("apply_template", "plain", {"model": MODEL, "messages": [plain]}),
        ("apply_template", "hello_world", {"model": MODEL, "messages": [
            {"role": "user", "content": "hello world"}]}),
        ("apply_template", "system_user", {"model": MODEL, "messages": [
            {"role": "system", "content": "You are terse."}, plain]}),
        ("apply_template", "thinking_off", {"model": MODEL, "messages": [plain],
                                            "chat_template_kwargs": {"enable_thinking": False}}),
        ("apply_template", "tools_auto", {"model": MODEL, "messages": [plain], "tools": [weather],
                                          "tool_choice": "auto"}),
        ("apply_template", "tools_required", {"model": MODEL, "messages": [plain], "tools": [weather],
                                              "tool_choice": "required"}),
    ]

    # /v1/messages/count_tokens: the simple body, the control-token text that exercises
    # the plain spans and the segment cuts (encode_prompt, not a flat tokenize), and the
    # thinking-off ask.
    out += [
        ("count_tokens", "plain", {"model": MODEL, "messages": [plain]}),
        ("count_tokens", "hello_world", {"model": MODEL, "messages": [
            {"role": "user", "content": "hello world"}]}),
        ("count_tokens", "control_literal", {"model": MODEL, "messages": [
            {"role": "user", "content": f"hello {control} world"}]}),
        ("count_tokens", "thinking_disabled", {"model": MODEL, "messages": [plain],
                                               "thinking": {"type": "disabled"}}),
    ]
    return out


SECTIONS = ("tokenize", "detokenize", "apply_template", "count_tokens")
ANSWER = {"tokenize": tokenize_answer, "detokenize": detokenize_answer,
          "apply_template": apply_template_answer, "count_tokens": count_tokens_answer}


def corpus(svc, header):
    """The file's body: one entry per case, in the case order, each with its request and
    the answer the real handler gives it."""
    out = {"header": header}
    for section in SECTIONS:
        rows = []
        for name, request in ((n, r) for s, n, r in cases(svc) if s == section):
            status, body = ANSWER[section](svc, deepcopy(request))
            rows.append({"name": name, "request": request, "status": status, "body": body})
        out[section] = rows
    return out


def header_for(dialect_name: str, effort, sections: dict, template, command: str):
    """The file's header: the generator, the command, the reference's commit, the
    dialect, the default effort and the hashes - never a pack name or a path."""
    return {
        "generated_by": REL_SCRIPT,
        "command": command,
        "basalt_commit": git_commit(),
        "dialect": dialect_name,
        "default_effort": effort,
        "tokenizer_sha256": {name: sha256(data) for name, data in sorted(sections.items())},
        "template_sha256": sha256(template.encode("utf-8")) if template is not None else None,
    }


FIXTURE_COMMAND = f"$BASALT_REF/.venv/bin/python -I {REL_SCRIPT} [--check]"
PACK_COMMAND = (f"$BASALT_REF/.venv/bin/python -I {REL_SCRIPT} "
                f"--pack \"$<THE_FAMILY_PACK_ENV_VAR>\" --family <family> [--check]")


def fixture_corpus():
    svc, files = fixture_service()
    header = header_for("qwen4", "low", files, None, FIXTURE_COMMAND)
    return json.dumps(corpus(svc, header), indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def pack_corpus(path: Path, family: str):
    svc, sections, dialect, template = pack_service(path, family)
    # The header hashes the four tokenizer sections and the template only - the meta
    # is not a tokenizer section, and its sha would name nothing the test checks.
    # The DeepSeek41 dialect's render ignores the pack's own template by design (serve/
    # models/deepseek41.py 260-261; basalt_kit::render_of's DeepSeek41 arm renders with
    # deepseek41::render_model and never reads the template), so its golden pins no
    # template hash: a pack whose template differs from the recorded one's answers the
    # same, and hashing the template would tie the golden to the very pack it was
    # recorded from (trial gate round 2).
    hashed_template = None if family == "deepseek41" else template
    hashed = {os.path.basename(s): sections[s] for s in PACK_TOKENIZER}
    header = header_for(dialect.name, None, hashed, hashed_template, PACK_COMMAND)
    return json.dumps(corpus(svc, header), indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def main():
    import importlib.util as _pin_importlib
    _pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
    _pin_mod = _pin_importlib.module_from_spec(_pin_spec)
    _pin_spec.loader.exec_module(_pin_mod)
    _pin_mod.require_pin(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", help="the real pack to record (the family's env var names it)")
    ap.add_argument("--family", choices=sorted(FAMILIES), help="the family --pack is recorded as")
    ap.add_argument("--check", action="store_true", help="compare with the file on disk, write nothing")
    args = ap.parse_args()

    if args.pack or args.family:
        if not args.pack or not args.family:
            ap.error("--pack and --family go together (the pack path comes from the env var)")
        path = Path(args.pack)
        if not path.is_file():
            sys.exit(f"the pack {path} does not exist (set {FAMILIES[args.family]} to it)")
        out_path = OUT / f"{args.family}.json"
        text = pack_corpus(path, args.family)
    else:
        out_path = OUT / "fixture_pack.json"
        text = fixture_corpus()

    if args.check:
        on_disk = out_path.read_text() if out_path.is_file() else None
        if on_disk == text:
            print(f"PASS {out_path.relative_to(REPO)}")
            return 0
        print(f"FAIL {out_path.relative_to(REPO)}: differs from a fresh generation")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text)
    print(f"wrote {out_path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
