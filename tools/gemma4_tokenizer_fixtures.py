"""Golden fixtures for the Gemma 4 tokenizer on Google's real vocabulary, with rendered chat prompts."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
import importlib.util as _pin_importlib

sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
ROOT = Path(os.environ[REFERENCE])
TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from tools.model_file import ModelFile
from serve.models import dialect_for
from serve.server import tokenizer_of
from serve.util.text import control_literals
from serve.service_prompt import ServicePrompt
import serve.models.gemma4 as G4

sys.path.insert(0, str(TOOLS_DIR))
from mistral5_tokenizer_fixtures import dumps
from mistral5_tokenizer_fixtures import texts

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-families/tests/data/gemma4/tokenizer_corpus.json"
REL_SCRIPT = "tools/gemma4_tokenizer_fixtures.py"
COMMAND = "$BASALT_REF/.venv/bin/python -I tools/gemma4_tokenizer_fixtures.py --pack PACK"
SOURCE = ("gemma-4-12b-it-FP8.basalt: google/gemma-4-12B-it converted by Basalt v0.10.0 "
          "tools/convert/convert.py --checkpoint (docs/models/gemma4.md)")
SPECIAL_NAMES = ("BOS", "CHANNEL", "CLOSE", "CALL", "CALL_END", "QUOTE", "END_TURN", "EOS", "RESPONSE",
                 "IMAGE", "IMAGE_PAD", "IMAGE_END")
TEMPLATE_TAG = re.compile(r'<\|[a-z_\"]*\|?>|<[a-z_]+\|>')

EXTRA_TEXTS = [
    ("spaces_leading", " one"),
    ("spaces_leading_three", "   three"),
    ("spaces_trailing", "trailing   "),
    ("spaces_runs", "a  b   c    d     e"),
    ("spaces_only", "      "),
    ("spaces_long_run", " " * 100),
    ("whitespace_mix", "\t tab\n\n newline  \n\r\n end"),
    ("u2581_alone", "\u2581"),
    ("u2581_runs", "\u2581\u2581x \u2581y z\u2581"),
    ("u2581_inside", "a\u2581b\u2581\u2581c"),
    ("byte_fallback_linear_b", "\U00010000\U00010001 Linear B"),
    ("byte_fallback_cuneiform", "\U00012000\U00012001\U00012002 cuneiform"),
    ("byte_fallback_private_use", "\ue000\U000f0000\U0010fffd private use"),
    ("byte_fallback_unassigned", "\u0378\u0379 unassigned"),
    ("byte_fallback_music", "\U0001d11e\U0001d120 music"),
    ("byte_fallback_controls", "\u0000\u0001\u0002\u0003\u001b[0m\u007f"),
    ("combining_alone", "\u0301\u0302\u0303 x\u20dd"),
    ("replacement_char", "\ufffd\ufffd"),
    ("rare_scripts", "\u1820\u1821\u1822 \u1680\u1681\u1682 \u0f00 \u13a0\u13a1 \u2d30\u2d31 \ua4d0\ua4d1"),
    ("emoji", "\U0001f642 \U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f44d\U0001f3fd \U0001f1eb\U0001f1f7 \u2764\ufe0f \U0001fae8"),
    ("emoji_run_long", "\U0001f600\U0001f603\U0001f604\U0001f601\U0001f606" * 20),
    ("cjk", "\u6771\u4eac\u90fd\u306f\u65e5\u672c\u306e\u9996\u90fd\u3067\u3059\u3002 \u4f60\u597d\uff0c\u4e16\u754c\uff01 \ud55c\uad6d\uc5b4 \ud14c\uc2a4\ud2b8"),
    ("cjk_long", "\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341" * 12),
    ("other_scripts", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645 \u0928\u092e\u0938\u094d\u0924\u0947 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35 \u0417\u0434\u0440\u0430\u0432\u0441\u0442\u0432\u0443\u0439 \u0393\u03b5\u03b9\u03ac"),
    ("code_rust", "fn main() {\n    let x: Vec<u32> = (0..10).map(|i| i * 2).collect();\n    println!(\"{x:?}\");\n}\n"),
    ("code_python", "def f(a, b=None):\n\tif a <= b:\n\t\treturn {'k': [1, 2.5e-3]}\n    # mixed indent\n"),
    ("code_json", "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"n\": -1.5}}"),
    ("long_word_heap", "Pneumonoultramicroscopicsilicovolcanoconiosis" * 6),
    ("long_word_digits", "0123456789" * 20),
    ("long_url", "https://example.com/a/very/long/path/with-many-segments_and_underscores?query=1&other=two#frag" * 2),
    ("specials_in_text", "say <|turn> and <turn|> and <|tool_call>call:f{}<tool_call|> ok"),
    ("specials_adjacent", "<bos><bos><|turn><turn|><eos><pad>"),
    ("specials_quote", "x:<|\"|>quoted<|\"|>,y:<|\"|><|\"|>"),
    ("specials_media", "<|image><|image|><image|><|audio><|audio|><audio|><|video|>"),
    ("specials_unk_mask", "<unk> and <mask> and <|think|>"),
    ("specials_partial", "<|turn <turn| <|tool_call <|\"| <bos <channel"),
    ("thinking_block", "<|channel>thought\nreasoning here<channel|>The answer is 4."),
    ("tool_response", "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>"),
]

WEATHER = {"name": "get_weather", "description": "Get the weather of a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
PROMPT_CASES = [
    ("chat_plain", [{"role": "user", "content": "Hello, who are you?"}], None, {}),
    ("chat_thinking_off", [{"role": "system", "content": "Be brief."},
                           {"role": "user", "content": "Hello, who are you?"}], None, {"enable_thinking": False}),
    ("chat_multiturn", [{"role": "system", "content": "You answer in one line."},
                        {"role": "user", "content": "  two leading spaces and \u6771\u4eac \U0001f642"},
                        {"role": "assistant", "content": "Noted."},
                        {"role": "user", "content": "Again:\n\tcode()  \n"}], None, {}),
    ("chat_literal_controls", [{"role": "user", "content": "Literal <|turn> and <turn|> and <|tool_call> here."}], None, {}),
    ("chat_tool_round", [{"role": "system", "content": "Use tools."},
                         {"role": "user", "content": "Weather in Paris?"},
                         {"role": "assistant", "content": "",
                          "tool_calls": [{"id": "c1", "type": "function",
                                          "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], [WEATHER], {}),
    ("chat_tool_round_thinking_off", [{"role": "user", "content": "Weather in Paris?"},
                         {"role": "assistant", "content": "",
                          "tool_calls": [{"id": "c1", "type": "function",
                                          "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": "sunny"}], [WEATHER], {"enable_thinking": False}),
    ("chat_byte_fallback", [{"role": "user", "content": "\U00010000\U00012000 \u0378 \ue000 and \u2581x"}], None, {}),
    ("chat_continued_reply_thinking_off", [{"role": "user", "content": "Count to three."},
                                           {"role": "assistant", "content": "One, two,"}], None, {"enable_thinking": False}),
]


def build_reference(pack):
    mf = ModelFile(pack)
    raw = {}
    sections = {}
    for section in mf.sections:
        if not section.startswith("tokenizer/"):
            continue
        data = mf.read(section)
        raw[os.path.basename(section)] = data
        sections[section] = hashlib.sha256(data).hexdigest()
    tok = tokenizer_of(raw)
    controls = control_literals(tok)
    missing = [t for t in G4.OWN_TOKENS if t not in controls]
    assert not missing, f"OWN_TOKENS not among the pack's control literals: {missing!r}"
    template = raw["chat_template.jinja"].decode("utf-8")
    tags = sorted(set(TEMPLATE_TAG.findall(template)))
    stray = [t for t in tags if t not in controls]
    assert not stray, f"template tags that are not control literals: {stray!r}"
    pre = json.loads(raw["tokenizer.json"].decode("utf-8")).get("pre", "gemma4")
    return tok, pre, sections, controls, template, tags


def header(pack, pre, sections, template):
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    with pack.open("rb") as stream:
        source_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "generated_by": REL_SCRIPT,
        "command": COMMAND,
        "basalt_commit": commit,
        "source": SOURCE,
        "source_sha256": source_sha256,
        "sections": sections,
        "pre": pre,
        "template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
    }


def add_special(special_ids, tok, name, text):
    special_ids.append({
        "name": name,
        "text": text,
        "special": tok.encode(text, parse_special=True),
        "plain": tok.encode(text, parse_special=False),
    })


def build_corpus(tok, controls, template, tags):
    special_ids = []
    for name in SPECIAL_NAMES:
        add_special(special_ids, tok, name, getattr(G4, name))
    for index, text in enumerate(G4.OWN_TOKENS):
        add_special(special_ids, tok, f"own[{index}]", text)
    for index, text in enumerate(tags):
        add_special(special_ids, tok, f"template[{index}]", text)
    for index, text in enumerate(controls):
        add_special(special_ids, tok, f"control[{index}]", text)

    text_rows = []
    for index, text in enumerate(texts()):
        text_rows.append({
            "name": f"shared[{index}]",
            "text": text,
            "special": tok.encode(text, parse_special=True),
            "plain": tok.encode(text, parse_special=False),
        })
    for name, text in EXTRA_TEXTS:
        text_rows.append({
            "name": name,
            "text": text,
            "special": tok.encode(text, parse_special=True),
            "plain": tok.encode(text, parse_special=False),
        })

    dialect = dialect_for("gemma4")
    class SP(ServicePrompt):
        def __init__(self):
            self.dialect = dialect
            self.template = dialect.template(template)
            self.tok = tok
            self.literals = dialect.literal_tags(controls)
            self.reasoning_effort = None
            self.effort_end = False
            self._effort_probe = None
    sp = SP()
    prompts = []
    for name, messages, tools, kwargs in PROMPT_CASES:
        kwargs_after = sp.thinking_kwargs(kwargs)
        text, plain, cuts = sp.render_text(messages, tools, kwargs_after)
        ids = tok.encode(text, parse_special=True, plain=[tuple(p) for p in plain], cuts=list(cuts))
        prompts.append({
            "name": name,
            "text": text,
            "plain": [[a, b] for a, b in plain],
            "cuts": list(cuts),
            "ids": ids,
        })
    return {"controls": controls, "special_ids": special_ids, "texts": text_rows, "prompts": prompts}


def main():
    ap = argparse.ArgumentParser(
        description="Golden fixtures: the Gemma 4 tokenizer on the real vocabulary through the Python reference.")
    ap.add_argument("--pack", required=True, help="a Gemma 4 .basalt pack")
    ap.add_argument("--check", action="store_true",
                    help="regenerate in memory, compare byte for byte with the file on disk")
    args = ap.parse_args()

    pack = Path(args.pack)
    tok, pre, sections, controls, template, tags = build_reference(pack)
    text = dumps({"header": header(pack, pre, sections, template), **build_corpus(tok, controls, template, tags)})

    if args.check:
        try:
            on_disk = OUT.read_text(encoding="utf-8")
        except OSError:
            sys.exit(f"--check: missing file {OUT}")
        if on_disk != text:
            sys.exit(f"--check: {OUT} differs from the regenerated fixtures")
        print("--check: tokenizer_corpus.json matches")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
