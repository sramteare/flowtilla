#!/usr/bin/env python3
"""Golden fixtures: `serve.api.documents.expand_documents` (Basalt v0.10.0, P4.1 A1).

The Python reference tree comes from the environment and nowhere else: `$BASALT_REF` must
name the Basalt v0.10.0 @ a4cfc94f7 checkout (the one with `.venv/bin/python`). There is
no default path - the tool refuses to guess one.

Usage:
    $BASALT_REF/.venv/bin/python -I tools/p41_documents_fixtures.py [--check]

`--check` regenerates in memory and compares byte for byte with the file on disk
(exit 1 on a difference); regenerate, never edit by hand.

Writes crates/flowtilla-api/tests/data/documents/p41_documents.json:

    "parts"      `serve.api.documents.expand_documents(content)` called directly,
                 each case {"name", "content", "out"} where out is
                 {"items": [...]} or {"error": "<ValueError text>"}.
    "anthropic"  `serve.frontend.anthropic_to_messages(req, True)`.
    "openai"     `serve.frontend.openai_to_messages(req)`.
    "responses"  `serve.api.responses.input_messages(req)`, a ResponsesError
                 recorded as {"error", "param", "code"} and a plain ValueError
                 as {"error", "param": None, "code": None}.
    "nonprintable_ranges"  merged [lo, hi] code point ranges where
                 `not chr(c).isprintable()` and `unicodedata.category(chr(c))`
                 is not "Cn" (surrogates skipped), for `py_str_repr`.

API messages are recorded as {"role", "content": norm_content(...)} (see below).

A case whose Python result this Rust port cannot match - the PDF, Office and
URL/path refusals, where this port has no PDF, zip or fetch library - carries
"rust_differs": "<reason>" and "rust_error": "<the exact Rust refusal text>",
so the Rust test checks the refusal instead of the Python answer.
"""

import argparse
import base64
import io
import json
import os
import sys
import unicodedata
import zipfile
from pathlib import Path
import importlib.util as _pin_importlib
sys.dont_write_bytecode = True
_pin_spec = _pin_importlib.spec_from_file_location("goldens_pin", Path(__file__).resolve().parent / "goldens" / "pin.py")
_pin_mod = _pin_importlib.module_from_spec(_pin_spec)
_pin_spec.loader.exec_module(_pin_mod)
_pin_mod.require_pin(__file__)

REFERENCE = "BASALT_REF"
ROOT = Path(os.environ[REFERENCE])
sys.path.insert(0, str(ROOT))

from serve.api.documents import expand_documents  # noqa: E402
from serve.api.responses import ResponsesError, input_messages  # noqa: E402
from serve.frontend import anthropic_to_messages, openai_to_messages  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "crates/flowtilla-api/tests/data/documents/p41_documents.json"

# A tiny valid one-page PDF (one text run, "Hello"): the xref offsets are
# computed for exactly these bytes, so the literal must not be reflowed.
PDF_BYTES = (
    b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
    b"/Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    b"4 0 obj\n<< /Length 44 >>\nstream\nBT /F1 24 Tf 100 700 Td (Hello) Tj ET\nendstream\nendobj\n"
    b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n"
    b"0000000115 00000 n \n0000000241 00000 n \n0000000328 00000 n \n"
    b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n398\n%%EOF\n"
)

WORD_MEDIA = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
POWERPOINT_MEDIA = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
EXCEL_MEDIA = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def b64(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return base64.b64encode(data).decode("ascii")


def data_url(media: str, data, *, base64_flag: bool = True) -> str:
    if base64_flag:
        return f"data:{media};base64,{b64(data)}"
    return f"data:{media},{data}"


def zip_bytes(files) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, body in files.items():
            # A fixed date: zipfile would otherwise stamp the current time,
            # and the golden would differ from one run to the next.
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            z.writestr(info, body)
    return buf.getvalue()


DOCX_BYTES = zip_bytes({"word/document.xml": "<x/>", "[Content_Types].xml": "<x/>"})
PPTX_BYTES = zip_bytes({
    "ppt/presentation.xml": "<x/>",
    "ppt/_rels/presentation.xml.rels": "<x/>",
})
XLSX_BYTES = zip_bytes({
    "xl/workbook.xml": "<x/>",
    "xl/_rels/workbook.xml.rels": "<x/>",
})
OTHER_ZIP_BYTES = zip_bytes({"foo.txt": "hi"})

# The Rust-only refusals, in the exact texts the Rust port answers with.
PDF_REASON = "PDF documents are not read by this server yet (text documents are)"


def pdf_rust_error(name: str = "document") -> str:
    return f"document {name!r}: PDF documents are not read by this server yet (text documents are)"


def office_rust_error(name: str, label: str) -> str:
    return f"document {name!r}: {label} documents are not read by this server yet (text documents are)"


def url_rust_error(name: str) -> str:
    return (f"document {name!r}: documents named by URL or path are not read by this server yet; "
            "send the file's bytes")


def nonprintable_ranges() -> list:
    ranges = []
    start = prev = None
    for code in range(0x110000):
        if 0xD800 <= code <= 0xDFFF:
            continue
        if not chr(code).isprintable() and unicodedata.category(chr(code)) != "Cn":
            if start is None:
                start = prev = code
            elif code == prev + 1:
                prev = code
            else:
                ranges.append([start, prev])
                start = prev = code
    if start is not None:
        ranges.append([start, prev])
    return ranges


# ---------------------------------------------------------------- part shapes


def doc_base64(data, media_type, **extra) -> dict:
    part = {"type": "document", "source": {"type": "base64", "media_type": media_type, "data": data}}
    part.update(extra)
    return part


def doc_text(data, **extra) -> dict:
    part = {"type": "document", "source": {"type": "text", "data": data}}
    part.update(extra)
    return part


def doc_content(content, **extra) -> dict:
    part = {"type": "document", "source": {"type": "content", "content": content}}
    part.update(extra)
    return part


def file_part(spec) -> dict:
    return {"type": "file", "file": spec}


def input_file_part(**fields) -> dict:
    return {"type": "input_file", **fields}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def parts_case(name: str, content, rust_differs: str | None = None, rust_error: str | None = None) -> dict:
    try:
        out = {"items": expand_documents(content)}
    except ValueError as e:
        out = {"error": str(e)}
    case = {"name": name, "content": content, "out": out}
    if rust_differs is not None:
        assert rust_error is not None, f"{name}: rust_differs without rust_error"
        case["rust_differs"] = rust_differs
        case["rust_error"] = rust_error
    return case


def parts() -> list:
    cases = [
        # `file` without a `file` object, and with a non-object `file`.
        parts_case("file_without_file_object", [{"type": "file"}]),
        parts_case("file_with_non_object_file", [{"type": "file", "file": "notes.txt"}]),
        # `input_file` with none of file_data / file_id / file_url.
        parts_case("input_file_without_any_field", [input_file_part()]),
        parts_case("file_with_empty_file_object", [file_part({})]),
        # file_id only.
        parts_case("file_with_file_id", [file_part({"file_id": "file-123"})]),
        parts_case("input_file_with_file_id", [input_file_part(file_id="file-123")]),
        # file_data: base64 data: URL, percent-encoded data: URL, bare base64,
        # line-wrapped base64, invalid base64, a non-string file_data.
        parts_case("file_data_base64_data_url", [
            file_part({"file_data": data_url("text/plain", b"Hello"), "filename": "hello.txt"}),
        ]),
        parts_case("file_data_percent_encoded_data_url", [
            file_part({"file_data": "data:text/plain,Hello%20World%0ASecond%20line"}),
        ]),
        parts_case("file_data_percent_encoded_charset", [
            file_part({"file_data": "data:text/plain;charset=utf-8,Hello%20there"}),
        ]),
        parts_case("file_data_bare_base64", [file_part({"file_data": b64(b"Hello bare")})]),
        parts_case("file_data_line_wrapped_base64", [file_part({"file_data": "aGVs\nbG8=\r\n"})]),
        parts_case("file_data_line_wrapped_base64_spaces", [file_part({"file_data": "aGVs bG8="})]),
        parts_case("file_data_invalid_base64", [file_part({"file_data": "!!!not-base64!!!"})]),
        parts_case("file_data_unpadded_base64", [file_part({"file_data": "QQ"})]),
        # Non-canonical trailing bits are accepted by `base64.b64decode`;
        # missing or excess padding is refused.
        parts_case("file_data_trailing_bits_qr", [file_part({"file_data": "QR=="})]),
        parts_case("file_data_trailing_bits_quj", [file_part({"file_data": "QUJ="})]),
        parts_case("file_data_one_padding_char_qq", [file_part({"file_data": "QQ="})]),
        parts_case("file_data_double_data_qq_qq", [file_part({"file_data": "QQ==QQ=="})]),
        parts_case("file_data_single_char_q", [file_part({"file_data": "Q==="})]),
        parts_case("file_data_non_string", [file_part({"file_data": 123})]),
        parts_case("file_data_empty_then_file_id", [file_part({"file_data": "", "file_id": "file-9"})]),
        parts_case("file_data_empty_only", [file_part({"file_data": ""})]),
        parts_case("file_data_uppercase_data_url", [
            file_part({"file_data": "DATA:TEXT/PLAIN;BASE64," + b64(b"shout")}),
        ]),
        parts_case("file_data_base64_param_case", [
            file_part({"file_data": "data:text/plain;Base64," + b64(b"case")}),
        ]),
        parts_case("file_data_empty_media_base64", [
            file_part({"file_data": "data:;base64," + b64(b"empty media")}),
        ]),
        # Python `str.strip()` whitespace includes U+001F, so the parameter
        # is still `base64`.
        parts_case("file_data_base64_param_trailing_1f", [
            file_part({"file_data": "data:text/plain;base64\x1f,aGk="}),
        ]),
        # file_url: refused by this port (URL/path fetch), checked before the fetch.
        parts_case(
            "file_url_https", [file_part({"file_url": "https://example.com/report.txt"})],
            rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("report.txt"),
        ),
        parts_case(
            "file_url_with_filename", [file_part({"file_url": "https://example.com/x.bin", "filename": "named.txt"})],
            rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("named.txt"),
        ),
        parts_case(
            "file_url_local_path", [file_part({"file_url": "/tmp/docs/report.txt"})],
            rust_differs="path documents are not read by this port",
            rust_error=url_rust_error("report.txt"),
        ),
        parts_case("file_url_empty_string", [file_part({"file_url": ""})]),
        parts_case("input_file_file_url", [input_file_part(file_url="https://example.com/x.txt")],
                   rust_differs="URL documents are not fetched by this port",
                   rust_error=url_rust_error("x.txt")),
        # input_file shape (flat fields, not nested under "file").
        parts_case("input_file_data_url", [
            input_file_part(file_data=data_url("text/plain", b"input hello"), filename="notes.txt"),
        ]),
        parts_case("input_file_bare_base64", [input_file_part(file_data=b64(b"flat"))]),
        parts_case("input_file_non_string_file_data", [input_file_part(file_data=42)]),
        # Anthropic: no source / non-object source.
        parts_case("anthropic_no_source", [{"type": "document"}]),
        parts_case("anthropic_non_object_source", [{"type": "document", "source": "text"}]),
        # Anthropic base64: media types.
        parts_case("anthropic_base64_text_plain", [doc_base64(b64(b"hello world"), "text/plain")]),
        parts_case("anthropic_base64_text_charset", [
            doc_base64(b64(b"with charset"), "text/plain; charset=utf-8"),
        ]),
        parts_case("anthropic_base64_uppercase_markdown", [doc_base64(b64(b"# Title"), "TEXT/MARKDOWN")]),
        parts_case("anthropic_base64_json", [doc_base64(b64(b'{"a": 1}'), "application/json")]),
        parts_case("anthropic_base64_shell", [doc_base64(b64(b"#!/bin/sh\necho hi"), "application/x-sh")]),
        parts_case("anthropic_base64_empty_media", [doc_base64(b64(b"no media"), "")]),
        parts_case("anthropic_base64_missing_media", [
            {"type": "document", "source": {"type": "base64", "data": b64(b"no media field")}},
        ]),
        parts_case("anthropic_base64_null_media", [
            {"type": "document", "source": {"type": "base64", "media_type": None, "data": b64(b"null media")}},
        ]),
        parts_case("anthropic_base64_octet_stream", [
            doc_base64(b64(b"octet text"), "application/octet-stream"),
        ]),
        parts_case("anthropic_base64_image_png", [
            doc_base64(b64(b"\x89PNG\r\n\x1a\nfake"), "image/png"),
        ]),
        parts_case("anthropic_base64_zip_media", [doc_base64(b64(b"hello"), "application/zip")]),
        parts_case("anthropic_base64_non_string_media", [
            {"type": "document", "source": {"type": "base64", "media_type": 42, "data": b64(b"x")}},
        ]),
        parts_case("anthropic_base64_bom", [
            doc_base64(b64(b"\xef\xbb\xbfHello BOM"), "text/plain"),
        ]),
        parts_case("anthropic_base64_non_utf8", [
            doc_base64(b64(b"\xff\xfeHello"), "text/plain"),
        ]),
        parts_case("anthropic_base64_octet_non_utf8", [
            doc_base64(b64(b"\xff"), "application/octet-stream"),
        ]),
        parts_case("anthropic_base64_invalid_base64", [doc_base64("!!!", "text/plain")]),
        parts_case("anthropic_base64_non_string_data", [doc_base64(42, "text/plain")]),
        parts_case("anthropic_base64_missing_data", [
            {"type": "document", "source": {"type": "base64", "media_type": "text/plain"}},
        ]),
        # Anthropic text source.
        parts_case("anthropic_text_string", [doc_text("Hello text")]),
        parts_case("anthropic_text_non_string", [doc_text(123)]),
        parts_case("anthropic_text_with_pages_ignored", [doc_text("pages ignored", pages="1")]),
        # Anthropic content source: string, list, bad shapes.
        parts_case("anthropic_content_string", [
            doc_content("line1\r\nline2   \n\n\n\nline3"),
        ]),
        parts_case("anthropic_content_list_text_and_image", [
            doc_content([
                {"type": "text", "text": "cap"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(b"PNGDATA")}},
            ]),
        ]),
        parts_case("anthropic_content_text_missing_text", [
            doc_content([{"type": "text"}]),
        ]),
        parts_case("anthropic_content_text_non_string", [
            doc_content([{"type": "text", "text": 42}]),
        ]),
        parts_case("anthropic_content_bad_block", [
            doc_content([{"type": "video", "source": "x"}]),
        ]),
        parts_case("anthropic_content_non_object_block", [doc_content(["hello"])]),
        parts_case("anthropic_content_non_list", [doc_content(42)]),
        parts_case("anthropic_content_empty_list", [doc_content([])]),
        # Anthropic file / url / unknown sources.
        parts_case("anthropic_file_source", [
            {"type": "document", "source": {"type": "file", "file_id": "file-1"}},
        ]),
        parts_case("anthropic_url_with_url", [
            {"type": "document", "source": {"type": "url", "url": "https://example.com/report.pdf"}},
        ], rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("report.pdf")),
        parts_case("anthropic_url_with_title", [
            {"type": "document", "title": "titled.pdf",
             "source": {"type": "url", "url": "https://example.com/other.pdf"}},
        ], rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("titled.pdf")),
        parts_case("anthropic_url_without_url", [
            {"type": "document", "source": {"type": "url"}},
        ]),
        parts_case("anthropic_url_empty_url", [
            {"type": "document", "source": {"type": "url", "url": ""}},
        ]),
        parts_case("anthropic_url_non_string_url", [
            {"type": "document", "source": {"type": "url", "url": 42}},
        ]),
        parts_case("anthropic_unknown_source_type", [
            {"type": "document", "source": {"type": "bogus"}},
        ]),
        parts_case("anthropic_unknown_source_type_non_string", [
            {"type": "document", "source": {"type": 42}},
        ]),
        # title / context.
        parts_case("anthropic_title_given", [doc_text("titled", title="My Report")]),
        parts_case("anthropic_title_empty", [doc_text("untitled", title="")]),
        parts_case("anthropic_title_non_string", [doc_text("untitled", title=42)]),
        parts_case("anthropic_title_with_single_quote", [doc_text("quoted", title="it's")]),
        parts_case("anthropic_title_with_double_quote", [doc_text("quoted", title='say "hi"')]),
        parts_case("anthropic_title_with_both_quotes", [doc_text("quoted", title="both ' and \"x\"")]),
        parts_case("anthropic_title_with_control_chars", [doc_text("ctrl", title="a\x01\x02b\x7fc")]),
        # `_quoted` replaces only U+0000-U+001F and U+007F, so C1 controls stay.
        parts_case("anthropic_title_with_c1_controls", [doc_text("c1", title="t\x80\x9f")]),
        parts_case("anthropic_title_with_85", [doc_text("nel", title="a\x85b")]),
        # `repr()` of a name in an error: Zs and Cf characters are escaped.
        parts_case("anthropic_title_nbsp_in_error", [
            doc_base64(b64(b"x"), "image/png", title="a\xa0b"),
        ]),
        parts_case("anthropic_title_ideographic_space_in_error", [
            doc_base64(b64(b"x"), "image/png", title="a\u3000b"),
        ]),
        parts_case("anthropic_title_em_space_in_error", [
            doc_base64(b64(b"x"), "image/png", title="a\u2003b"),
        ]),
        parts_case("anthropic_title_arabic_format_in_error", [
            doc_base64(b64(b"x"), "image/png", title="a\u0890b"),
        ]),
        parts_case("anthropic_title_tag_in_error", [
            doc_base64(b64(b"x"), "image/png", title="a\U000e0001b"),
        ]),
        parts_case("anthropic_title_c1_in_error", [
            doc_base64(b64(b"x"), "image/png", title="t\x80\x9f"),
        ]),
        parts_case("anthropic_title_85_in_error", [
            doc_base64(b64(b"x"), "image/png", title="a\x85b"),
        ]),
        parts_case("anthropic_context_given", [doc_text("with context", context="See below")]),
        parts_case("anthropic_context_empty", [doc_text("no context", context="")]),
        parts_case("anthropic_context_non_string", [doc_text("no context", context=42)]),
        parts_case("anthropic_title_and_context", [
            doc_text("both", title="T", context="C"),
        ]),
        # pages on a non-PDF.
        parts_case("anthropic_base64_text_with_pages", [
            doc_base64(b64(b"not a pdf"), "text/plain", pages="1"),
        ]),
        parts_case("file_data_text_with_pages", [
            file_part({"file_data": data_url("text/plain", b"not a pdf"), "pages": "1"}),
        ]),
        # PDF.
        parts_case("pdf_application_pdf", [
            doc_base64(b64(PDF_BYTES), "application/pdf"),
        ], rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        parts_case("pdf_empty_media", [
            doc_base64(b64(PDF_BYTES), ""),
        ], rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        parts_case("pdf_octet_stream_media", [
            doc_base64(b64(PDF_BYTES), "application/octet-stream"),
        ], rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        parts_case("pdf_leading_whitespace_empty_media", [
            doc_base64(b64(b"  \n" + PDF_BYTES), ""),
        ], rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        # Python `bytes.lstrip()` also strips \x0b.
        parts_case("pdf_leading_0b_empty_media", [
            doc_base64(b64(b"\x0b%PDF-1.4 x"), ""),
        ], rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        parts_case("pdf_non_pdf_bytes_application_pdf", [
            doc_base64(b64(b"hello not a pdf"), "application/pdf"),
        ]),
        # Office.
        parts_case("docx_zip_word_media", [
            file_part({"file_data": data_url(WORD_MEDIA, DOCX_BYTES)}),
        ], rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "Word (.docx)")),
        parts_case("docx_zip_empty_media", [
            file_part({"file_data": data_url("", DOCX_BYTES)}),
        ], rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "Word (.docx)")),
        parts_case("pptx_zip_powerpoint_media", [
            file_part({"file_data": data_url(POWERPOINT_MEDIA, PPTX_BYTES)}),
        ], rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "PowerPoint (.pptx)")),
        parts_case("xlsx_zip_octet_media", [
            file_part({"file_data": data_url("application/octet-stream", XLSX_BYTES)}),
        ], rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "Excel (.xlsx)")),
        parts_case("non_zip_word_media", [
            file_part({"file_data": data_url(WORD_MEDIA, b"hello")}),
        ]),
        parts_case("zip_without_kind_word_media", [
            file_part({"file_data": data_url(WORD_MEDIA, OTHER_ZIP_BYTES)}),
        ]),
        parts_case("office_too_many_entries", [
            file_part({"file_data": data_url("application/octet-stream",
                                              b"PK\x03\x04" + b"PK\x01\x02" * 10001)}),
        ]),
        parts_case("pk_bytes_naming_word_part", [
            file_part({"file_data": data_url("application/octet-stream",
                                              b"PK\x03\x04 word/document.xml not a zip")}),
        ], rust_differs="Office kind is found by a byte check, not by opening the zip",
            rust_error=office_rust_error("document", "Word (.docx)")),
        # _clean: CRLF, lone CR, NUL, trailing spaces, 4 newlines, leading/trailing blanks.
        parts_case("clean_text_source", [
            doc_text("\n\n  hello   \r\n\r\n\r\n\r\nworld\t \n\n"),
        ]),
        parts_case("clean_base64_text", [
            doc_base64(b64(b"a\r\nb\rc\x00d   \n\n\n\nnext\n\n"), "text/plain"),
        ]),
        parts_case("clean_file_data_text", [
            file_part({"file_data": data_url("text/plain", b"  spaced  \r\n\r\n\r\nend  \n")}),
        ]),
        # Python whitespace U+001C-U+001F in `_read`'s media strip and `_clean`'s rstrip/strip.
        parts_case("anthropic_base64_media_leading_1f", [
            doc_base64(b64(b"leading 1f"), "\x1ftext/plain"),
        ]),
        parts_case("clean_python_whitespace_1c_1f", [
            doc_text("a\x1c\nb\x1f"),
        ]),
        # expand_documents padding.
        parts_case("padding_document_first", [
            doc_text("DOC"), text_part("after"),
        ]),
        parts_case("padding_document_middle", [
            text_part("before"), doc_text("DOC"), text_part("after"),
        ]),
        parts_case("padding_document_last", [
            text_part("before"), doc_text("DOC"),
        ]),
        parts_case("padding_document_alone", [doc_text("DOC")]),
        parts_case("padding_two_documents_side_by_side", [
            doc_text("ONE"), doc_text("TWO"),
        ]),
        parts_case("padding_content_document_middle", [
            text_part("before"),
            doc_content([{"type": "text", "text": "cap"}]),
            text_part("after"),
        ]),
        parts_case("empty_content", []),
        parts_case("only_text_parts", [text_part("a"), text_part("b")]),
    ]
    return cases


# ---------------------------------------------------------------- API cases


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


def norm_messages(messages) -> list:
    return [{"role": m.get("role"), "content": norm_content(m.get("content"))} for m in messages]


def anthropic_case(name: str, req, rust_differs: str | None = None, rust_error: str | None = None) -> dict:
    try:
        messages, _tools, _kwargs = anthropic_to_messages(req, True)
        out = {"messages": norm_messages(messages)}
    except ValueError as e:
        out = {"error": str(e)}
    case = {"name": name, "req": req, "out": out}
    if rust_differs is not None:
        assert rust_error is not None, f"{name}: rust_differs without rust_error"
        case["rust_differs"] = rust_differs
        case["rust_error"] = rust_error
    return case


def openai_case(name: str, req, rust_differs: str | None = None, rust_error: str | None = None) -> dict:
    try:
        messages, _tools, _kwargs = openai_to_messages(req)
        out = {"messages": norm_messages(messages)}
    except ValueError as e:
        out = {"error": str(e)}
    case = {"name": name, "req": req, "out": out}
    if rust_differs is not None:
        assert rust_error is not None, f"{name}: rust_differs without rust_error"
        case["rust_differs"] = rust_differs
        case["rust_error"] = rust_error
    return case


def responses_case(name: str, req, rust_differs: str | None = None, rust_error: str | None = None) -> dict:
    try:
        out = {"messages": norm_messages(input_messages(req))}
    except ResponsesError as e:
        out = {"error": str(e), "param": e.param, "code": e.code}
    except ValueError as e:
        out = {"error": str(e), "param": None, "code": None}
    case = {"name": name, "req": req, "out": out}
    if rust_differs is not None:
        assert rust_error is not None, f"{name}: rust_differs without rust_error"
        case["rust_differs"] = rust_differs
        case["rust_error"] = rust_error
    return case


def anthropic_cases() -> list:
    return [
        anthropic_case("text_document_alone", {"messages": [
            {"role": "user", "content": [doc_text("DOC ALONE")]},
        ]}),
        anthropic_case("text_document_beside_text", {"messages": [
            {"role": "user", "content": [
                text_part("before"), doc_text("DOC"), text_part("after"),
            ]},
        ]}),
        anthropic_case("text_document_in_tool_result", {"messages": [
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [
                    text_part("caption"), doc_text("DOC2"),
                ]},
            ]},
        ]}),
        anthropic_case("text_document_in_system", {
            "system": [text_part("sys"), doc_text("SDOC")],
            "messages": [{"role": "user", "content": "hi"}],
        }),
        anthropic_case("content_document_with_image", {"messages": [
            {"role": "user", "content": [doc_content([
                {"type": "text", "text": "cap"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(b"PNGDATA")}},
            ])]},
        ]}),
        anthropic_case("refusal_image_media", {"messages": [
            {"role": "user", "content": [doc_base64(b64(b"\x89PNG"), "image/png")]},
        ]}),
        anthropic_case("pdf_document", {"messages": [
            {"role": "user", "content": [doc_base64(b64(PDF_BYTES), "application/pdf")]},
        ]}, rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        anthropic_case("two_documents", {"messages": [
            {"role": "user", "content": [doc_text("ONE"), doc_text("TWO")]},
        ]}),
        anthropic_case("top_level_file_block_dropped", {"messages": [
            {"role": "user", "content": [
                file_part({"file_data": data_url("text/plain", b"hi"), "filename": "x.txt"}),
            ]},
        ]}),
        anthropic_case("top_level_input_file_block_dropped", {"messages": [
            {"role": "user", "content": [
                input_file_part(file_data=data_url("text/plain", b"hi")),
            ]},
        ]}),
        anthropic_case("docx_document", {"messages": [
            {"role": "user", "content": [doc_base64(b64(DOCX_BYTES), WORD_MEDIA)]},
        ]}, rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "Word (.docx)")),
        anthropic_case("url_document", {"messages": [
            {"role": "user", "content": [
                {"type": "document", "source": {"type": "url", "url": "https://example.com/report.pdf"}},
            ]},
        ]}, rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("report.pdf")),
        anthropic_case("refusal_no_source", {"messages": [
            {"role": "user", "content": [{"type": "document"}]},
        ]}),
        anthropic_case("refusal_file_source", {"messages": [
            {"role": "user", "content": [
                {"type": "document", "source": {"type": "file", "file_id": "file-1"}},
            ]},
        ]}),
        anthropic_case("refusal_url_without_url", {"messages": [
            {"role": "user", "content": [
                {"type": "document", "source": {"type": "url"}},
            ]},
        ]}),
        anthropic_case("refusal_unknown_source", {"messages": [
            {"role": "user", "content": [
                {"type": "document", "source": {"type": "bogus"}},
            ]},
        ]}),
        anthropic_case("refusal_pages_on_text", {"messages": [
            {"role": "user", "content": [
                doc_base64(b64(b"not a pdf"), "text/plain", pages="1"),
            ]},
        ]}),
        anthropic_case("refusal_non_utf8", {"messages": [
            {"role": "user", "content": [doc_base64(b64(b"\xff"), "text/plain")]},
        ]}),
        anthropic_case("refusal_invalid_base64", {"messages": [
            {"role": "user", "content": [doc_base64("!!!", "text/plain")]},
        ]}),
        anthropic_case("refusal_non_string_media", {"messages": [
            {"role": "user", "content": [
                {"type": "document", "source": {"type": "base64", "media_type": 42, "data": b64(b"x")}},
            ]},
        ]}),
        anthropic_case("refusal_text_non_string", {"messages": [
            {"role": "user", "content": [doc_text(123)]},
        ]}),
        anthropic_case("refusal_content_bad_block", {"messages": [
            {"role": "user", "content": [doc_content([{"type": "video", "source": "x"}])]},
        ]}),
    ]


def openai_cases() -> list:
    return [
        openai_case("file_document_alone", {"messages": [
            {"role": "user", "content": [
                file_part({"file_data": data_url("text/plain", b"FILE ALONE"), "filename": "a.txt"}),
            ]},
        ]}),
        openai_case("file_document_beside_text", {"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "before"},
                file_part({"file_data": data_url("text/plain", b"FILE")}),
                {"type": "text", "text": "after"},
            ]},
        ]}),
        openai_case("file_document_in_tool_message", {"messages": [
            {"role": "tool", "tool_call_id": "c1", "content": [
                file_part({"file_data": data_url("text/plain", b"TOOLDOC")}),
            ]},
        ]}),
        openai_case("file_document_percent_encoded", {"messages": [
            {"role": "user", "content": [
                file_part({"file_data": "data:text/plain,Hello%20from%20percent"}),
            ]},
        ]}),
        openai_case("refusal_file_id", {"messages": [
            {"role": "user", "content": [file_part({"file_id": "file-1"})]},
        ]}),
        openai_case("docx_document", {"messages": [
            {"role": "user", "content": [file_part({"file_data": data_url(WORD_MEDIA, DOCX_BYTES)})]},
        ]}, rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "Word (.docx)")),
        openai_case("file_url_document", {"messages": [
            {"role": "user", "content": [file_part({"file_url": "https://example.com/report.txt"})]},
        ]}, rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("report.txt")),
        openai_case("input_file_document_alone", {"messages": [
            {"role": "user", "content": [
                input_file_part(file_data=data_url("text/plain", b"INPUT FILE")),
            ]},
        ]}),
        openai_case("input_file_document_beside_text", {"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "before"},
                input_file_part(file_data=data_url("text/plain", b"IN")),
                {"type": "text", "text": "after"},
            ]},
        ]}),
        openai_case("document_part_in_chat", {"messages": [
            {"role": "user", "content": [doc_text("CHAT DOC")]},
        ]}),
        openai_case("file_document_line_wrapped_base64", {"messages": [
            {"role": "user", "content": [
                file_part({"file_data": "aGVs\nbG8="}),
            ]},
        ]}),
        openai_case("refusal_missing_file_object", {"messages": [
            {"role": "user", "content": [{"type": "file"}]},
        ]}),
        openai_case("refusal_file_no_data", {"messages": [
            {"role": "user", "content": [file_part({})]},
        ]}),
        openai_case("refusal_non_string_file_data", {"messages": [
            {"role": "user", "content": [file_part({"file_data": 123})]},
        ]}),
        openai_case("refusal_pages_on_text", {"messages": [
            {"role": "user", "content": [
                file_part({"file_data": data_url("text/plain", b"not a pdf"), "pages": "1"}),
            ]},
        ]}),
        openai_case("refusal_image_png_media", {"messages": [
            {"role": "user", "content": [
                file_part({"file_data": data_url("image/png", b"\x89PNG")}),
            ]},
        ]}),
        # Ordering (`serve/frontend.py::openai_to_messages` runs `_parts_of`
        # on one message before the next): a document refusal in the first
        # message wins over a later message's role refusal.
        openai_case("refusal_file_before_later_bad_role", {"messages": [
            {"role": "user", "content": [{"type": "file"}]},
            {"role": 5},
        ]}),
        # `_parts_of` expands documents before it reads any text part, so
        # the file refusal wins over an earlier part's bad text.
        openai_case("refusal_file_before_bad_text", {"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": 5},
                {"type": "file"},
            ]},
        ]}),
        # A document refusal in the first message wins over a later
        # message's content shape.
        openai_case("refusal_file_before_later_bad_content_shape", {"messages": [
            {"role": "user", "content": [{"type": "file"}]},
            {"role": "user", "content": 5},
        ]}),
        # A document refusal in the first message wins over a later
        # message's bad text.
        openai_case("refusal_file_before_later_bad_text", {"messages": [
            {"role": "user", "content": [{"type": "file"}]},
            {"role": "user", "content": [{"type": "text", "text": 5}]},
        ]}),
    ]


def responses_cases() -> list:
    return [
        responses_case("input_file_alone", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data=data_url("text/plain", b"RESP ALONE")),
            ]},
        ]}),
        responses_case("input_file_beside_text", {"input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "before"},
                input_file_part(file_data=data_url("text/plain", b"RESP")),
                {"type": "input_text", "text": "after"},
            ]},
        ]}),
        responses_case("input_file_in_tool_output", {"input": [
            {"type": "function_call_output", "call_id": "c1", "output": {
                "type": "input_file", "file_data": data_url("text/plain", b"OUTDOC"),
            }},
        ]}),
        responses_case("input_file_percent_encoded", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data="data:text/plain,Hello%20Responses"),
            ]},
        ]}),
        responses_case("refusal_file_id", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_id="file-1"),
            ]},
        ]}),
        responses_case("docx_input_file", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data=data_url(WORD_MEDIA, DOCX_BYTES)),
            ]},
        ]}, rust_differs="Office documents are not read by this port",
            rust_error=office_rust_error("document", "Word (.docx)")),
        responses_case("file_url_input_file", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_url="https://example.com/x.txt"),
            ]},
        ]}, rust_differs="URL documents are not fetched by this port",
            rust_error=url_rust_error("x.txt")),
        responses_case("input_file_in_tool_output_list", {"input": [
            {"type": "function_call_output", "call_id": "c1", "output": [
                {"type": "input_file", "file_data": data_url("text/plain", b"OUT LIST")},
            ]},
        ]}),
        responses_case("input_file_in_instructions", {
            "instructions": [input_file_part(file_data=data_url("text/plain", b"INSTR"))],
            "input": [],
        }),
        responses_case("refusal_no_data", {"input": [
            {"type": "message", "role": "user", "content": [input_file_part()]},
        ]}),
        responses_case("refusal_non_utf8", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data=data_url("text/plain", b"\xff")),
            ]},
        ]}),
        responses_case("refusal_media_not_read", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data=data_url("image/png", b"\x89PNG")),
            ]},
        ]}),
        responses_case("refusal_pages_on_text", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data=data_url("text/plain", b"not a pdf"), pages="1"),
            ]},
        ]}),
        responses_case("line_wrapped_base64_accepted", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data="aGVs\nbG8="),
            ]},
        ]}),
        responses_case("pdf_input_file", {"input": [
            {"type": "message", "role": "user", "content": [
                input_file_part(file_data=data_url("application/pdf", PDF_BYTES)),
            ]},
        ]}, rust_differs=PDF_REASON, rust_error=pdf_rust_error()),
        # Ordering (`serve/api/responses.py::input_messages` raises inside
        # `_content` at the input item that holds the document): a bad
        # base64 document wins over a later item's bad role.
        responses_case("refusal_invalid_base64_before_later_role", {"input": [
            {"role": "user", "content": [
                input_file_part(file_data="data:text/plain;base64,!!"),
            ]},
            {"role": "bogus", "content": "x"},
        ]}),
        # The same document wins over `tools`, which the route checks only
        # after `input_messages`.
        responses_case("refusal_invalid_base64_before_tools", {
            "input": [
                {"role": "user", "content": [
                    input_file_part(file_data="data:text/plain;base64,!!"),
                ]},
            ],
            "tools": 5,
        }),
        # The same document wins over `stop`, which the route checks only
        # after `input_messages`.
        responses_case("refusal_invalid_base64_before_stop", {
            "input": [
                {"role": "user", "content": [
                    input_file_part(file_data="data:text/plain;base64,!!"),
                ]},
            ],
            "stop": 5,
        }),
        # A Rust-only PDF refusal stays deferred: the Python reads the PDF
        # and then refuses the later item's bad role, and the Rust port
        # answers that later refusal too.
        responses_case("pdf_then_later_bad_role", {"input": [
            {"role": "user", "content": [
                input_file_part(file_data=data_url("application/pdf", PDF_BYTES)),
            ]},
            {"role": "bogus", "content": "x"},
        ]}),
    ]


def render() -> str:
    data = {
        "parts": parts(),
        "anthropic": anthropic_cases(),
        "openai": openai_cases(),
        "responses": responses_cases(),
        "nonprintable_ranges": nonprintable_ranges(),
    }
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render()
    if args.check:
        if not OUT.is_file() or OUT.read_bytes() != text.encode("utf-8"):
            print("DIFFERS: " + str(OUT))
            sys.exit(1)
        print("check ok: " + str(OUT))
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    data = json.loads(text)
    print(f"wrote {OUT} with {len(data['parts'])} parts cases, "
          f"{len(data['anthropic'])} anthropic cases, {len(data['openai'])} openai cases "
          f"and {len(data['responses'])} responses cases")


if __name__ == "__main__":
    main()
