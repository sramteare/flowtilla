#!/usr/bin/env python3
"""The shadow driver's comparison library (SH1, docs/cutover/shadow.md §3).

Pure Python 3 standard library: no network, no subprocess, deterministic. The
shadow driver imports this module and compares the two servers' answers,
engine command streams and snapshots per the pass bar (docs/cutover/pass-bar.md
§1.1-§1.4) with its allowed differences (§1.2).

What it mirrors, from the conformance harness:

- the normalizer of `conformance/normalize.json` as
  `crates/flowtilla-conformance/src/normalize.rs` does it: every string
  matching an `id_patterns` regex becomes `<id:N>`, N numbered by first
  appearance within one normalization; a key under `mask_keys` keeps its key
  and its value becomes `<masked:kind>` (kind: null, bool, number, string,
  array, object) at any depth.
- the SSE frame parse of `crates/flowtilla-conformance/src/sse.rs`: lines
  split on LF/CR/CRLF, comment lines (a line starting with `:`) are dropped,
  a frame ends at an empty line, `data:` lines join with LF, and the data is
  parsed as JSON when it parses.
- the tracked headers of `crates/flowtilla-conformance/src/runner.rs`
  (`TRACKED_HEADERS`), repeated values joined with ", " like its
  `join_header_values`.

Privacy (pass bar §1.4, shadow.md §3): the report carries counts, register
rows, commit ids and mismatch kinds with JSON paths or engine indexes - never
a request or response body, prompt or answer. `Mismatch.excerpt` exists for
the engine-stream mismatches only, carries masked command text with prompt
bodies and token id lists replaced, stays with the recordings outside git,
and no report renderer prints it.

Assumptions the driver may need to adjust (each documented where it is used):

- The Basalt session-number and conversation-cache-directory wire shapes in
  the engine stdin are not pinned by anything in this tree (the reference
  tree is external). `DEFAULT_ENGINE_MASKS` masks the `session=<value>` word,
  the `--conversation-cache-dir <path>` pair and any path token ending in
  `/conversations`; replace or extend the rules with the shapes the wrapper's
  recording shows.
- The snapshot residents/holds field names differ per route and per tree;
  `SnapshotSchema` lists the candidate key names tried, in order, plus the
  state derivation from boolean flags and the parent-entry identity keys
  (`parent_id_keys`). Adjust them once the first real snapshots are seen.
- SSE `id:` and `retry:` fields are not compared: the pass bar §1.1 item 1
  compares the `event:` names and the `data:` only.
- With `json_records` an engine record is one forwarded request body: it is
  masked, parsed and compared as a unit, so record boundaries survive; chunk
  a body across records and the record fails to parse (a structured
  mismatch). The stdin mode (`json_records=False`) concatenates and splits
  on newlines instead, where chunk boundaries do not matter.
- An engine-stream excerpt masks every line of a `GENT`/`PROMPT` body until
  the next command word; a body line that happens to start with a protocol
  command word ends the suppression early. The full detail stays with the
  recordings outside git; the excerpt is the driver's field only and no
  report renderer prints it.
"""

from __future__ import annotations

import base64
import collections
import collections.abc
import dataclasses
import json
import pathlib
import re
from typing import Any

__all__ = [
    "TRACKED_HEADERS",
    "CORS_PREFIX",
    "SNAPSHOT_ROUTES",
    "DEFAULT_RULES_PATH",
    "Mismatch",
    "Normalizer",
    "diff_json",
    "parse_sse",
    "Answer",
    "compare_answers",
    "MaskRule",
    "DEFAULT_ENGINE_MASKS",
    "EngineMasks",
    "compare_engine_streams",
    "SnapshotSchema",
    "extract_residents",
    "extract_holds",
    "compare_snapshots",
    "RegisterRow",
    "Report",
]

#: The six headers the conformance harness tracks
#: (`crates/flowtilla-conformance/src/runner.rs` `TRACKED_HEADERS`); the
#: pass bar §1.1 item 1 compares exactly these.
TRACKED_HEADERS = (
    "content-type",
    "retry-after",
    "allow",
    "cache-control",
    "x-accel-buffering",
    "location",
)

#: The CORS response-header prefix compared on requests that carry an
#: `Origin` (pass bar §1.1 item 1).
CORS_PREFIX = "access-control-"

#: The four snapshot routes of pass bar §1.1 item 3.
SNAPSHOT_ROUTES = ("/slots", "/v1/cards", "/v1/status", "/v1/models")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "conformance" / "normalize.json"


@dataclasses.dataclass(frozen=True)
class Mismatch:
    """One difference between the two servers.

    `kind` names what differs (`status`, `header`, `cors-header`, `json-body`,
    `sse-frame`, `engine-stream`, `snapshot`, `snapshot-resident`,
    `snapshot-hold`, `body`); `path` is the JSON path (dotted, `$` the root),
    the header name, the route or the `engine:<id>[<index>]` locator;
    `detail` is structural prose for the driver's records and never holds a
    body; `excerpt` is the masked command excerpt of an engine-stream
    mismatch only and never reaches a report.
    """

    kind: str
    cell: object = None
    event: object = None
    path: object = None
    detail: str = ""
    excerpt: str | None = None

    def to_dict(self) -> dict:
        """The report view: kind, cell, event and path only (pass bar §1.4)."""
        return {"kind": self.kind, "cell": self.cell, "event": self.event, "path": self.path}


def _kind_of(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise TypeError("not a JSON value: %r" % (type(value),))


def _masked_marker(value: Any) -> str:
    return "<masked:%s>" % _kind_of(value)


class _IdPattern:
    """One `id_patterns` rule, matched the way the Rust harness matches it
    (`Regex::is_match`: a search), with one correction: Python's `$` also
    matches before a trailing newline and the Rust harness's does not, so a
    `$`-anchored pattern rejects a match that ends right before a final
    newline. An id carrying a trailing newline stays an id, not a
    placeholder."""

    def __init__(self, pattern: str):
        self.pattern = pattern
        self._regex = re.compile(pattern)
        self._dollar_anchored = pattern.endswith("$")

    def is_match(self, text: str) -> bool:
        for match in self._regex.finditer(text):
            if self._dollar_anchored and match.end() == len(text) - 1 and text.endswith("\n"):
                continue
            return True
        return False


class _Walk:
    """One normalization pass: ids numbered by first appearance, in walk
    order (objects in document order, arrays in order - the same order
    serde_json's `preserve_order` map walks in)."""

    def __init__(self, patterns: tuple, mask_keys: frozenset):
        self._patterns = patterns
        self._mask_keys = mask_keys
        self._ids: dict = {}
        self._next_id = 0

    def value(self, value: Any) -> Any:
        if isinstance(value, str):
            number = self._id_of(value)
            return value if number is None else "<id:%d>" % number
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                if key in self._mask_keys:
                    out[key] = _masked_marker(item)
                else:
                    out[key] = self.value(item)
            return out
        return value

    def _id_of(self, text: str) -> int | None:
        if not any(pattern.is_match(text) for pattern in self._patterns):
            return None
        if text in self._ids:
            return self._ids[text]
        self._next_id += 1
        self._ids[text] = self._next_id
        return self._next_id


class Normalizer:
    """The conformance harness normalizer (see the module docstring)."""

    def __init__(self, id_patterns=(), mask_keys=()):
        self.id_patterns = tuple(id_patterns)
        self._patterns = tuple(_IdPattern(pattern) for pattern in id_patterns)
        self.mask_keys = frozenset(mask_keys)

    @classmethod
    def load_rules(cls, path: str | pathlib.Path = DEFAULT_RULES_PATH):
        """Read the rules JSON; the error texts mirror `normalize.rs`'s
        `load_rules` (`cannot read ...`, `bad json in ...`)."""
        path = pathlib.Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as err:
            raise ValueError("cannot read %s: %s" % (path, err)) from err
        try:
            rules = json.loads(text)
        except ValueError as err:
            raise ValueError("bad json in %s: %s" % (path, err)) from err
        if not isinstance(rules, dict):
            raise ValueError("bad json in %s: expected an object" % (path,))
        return cls(rules.get("id_patterns", ()), rules.get("mask_keys", ()))

    def walk(self) -> _Walk:
        """A fresh walk: call `value` on every part of one answer so ids are
        numbered by first appearance across the whole answer."""
        return _Walk(self._patterns, self.mask_keys)

    def normalize(self, value: Any) -> Any:
        return self.walk().value(value)


def _scalar_equal(left, right) -> bool:
    """JSON scalar equality, representation-strict the way serde_json's
    `Number` equality is: `1` and `1.0` are different numbers, `true` is
    not `1`, `null` equals only `null`."""
    left_kind, right_kind = _kind_of(left), _kind_of(right)
    if left_kind != right_kind:
        return False
    if left_kind == "number" and type(left) is not type(right):
        return False
    return left == right


def diff_json(reference: Any, flowtilla: Any, path: str = "$",
              max_diffs: int | None = None) -> list:
    """The structural diff of two normalized JSON values: a list of
    `(json path, detail)` pairs. Scalars compare with strict JSON semantics
    (`_scalar_equal`): `true` is not `1`, and `1` is not `1.0`."""
    diffs: list = []
    capped = [False]

    def walk(left: Any, right: Any, at: str) -> None:
        if max_diffs is not None and len(diffs) >= max_diffs:
            capped[0] = True
            return
        left_kind, right_kind = _kind_of(left), _kind_of(right)
        if left_kind != right_kind:
            diffs.append((at, "type differs: %s != %s" % (left_kind, right_kind)))
            return
        if left_kind == "object":
            for key in sorted(set(left) | set(right)):
                if max_diffs is not None and len(diffs) >= max_diffs:
                    capped[0] = True
                    return
                if key not in left:
                    diffs.append(("%s.%s" % (at, key), "present in Flowtilla only"))
                elif key not in right:
                    diffs.append(("%s.%s" % (at, key), "present in reference only"))
                else:
                    walk(left[key], right[key], "%s.%s" % (at, key))
        elif left_kind == "array":
            if len(left) != len(right):
                diffs.append((at, "array length %d != %d" % (len(left), len(right))))
            for index in range(min(len(left), len(right))):
                if max_diffs is not None and len(diffs) >= max_diffs:
                    capped[0] = True
                    return
                walk(left[index], right[index], "%s[%d]" % (at, index))
        elif not _scalar_equal(left, right):
            diffs.append((at, "value differs"))

    walk(reference, flowtilla, path)
    if capped[0]:
        diffs.append((path, "difference list capped at %d entries" % max_diffs))
    return diffs


def _sse_lines(body: str) -> list:
    """The line framing of `sse.rs`'s `lines`: split on LF, CR or CRLF; a
    trailing line without a newline is kept."""
    out = []
    start = 0
    index = 0
    size = len(body)
    while index < size:
        char = body[index]
        if char == "\n" or char == "\r":
            out.append(body[start:index])
            if char == "\r" and index + 1 < size and body[index + 1] == "\n":
                index += 1
            start = index + 1
        index += 1
    if start < size:
        out.append(body[start:])
    return out


def _sse_frame(event, id_, retry, data) -> dict:
    parsed = None
    if data is not None:
        try:
            parsed = json.loads(data)
        except ValueError:
            parsed = data
    out = {"event": event, "data": parsed}
    if id_ is not None:
        out["id"] = id_
    if retry is not None:
        out["retry"] = retry
    return out


def parse_sse(body: str) -> list:
    """The SSE frames of a body, parsed as `crates/flowtilla-conformance/src/
    sse.rs` parses them: a frame is {"event", "data", optional "id"/"retry"};
    comment lines flush nothing; a frame ends at an empty line and the last
    frame ends at the end of the body."""
    events = []
    event = None
    id_ = None
    retry = None
    data = None
    data_seen = False
    for line in _sse_lines(body):
        if line == "":
            if data_seen or event is not None or id_ is not None or retry is not None:
                events.append(_sse_frame(event, id_, retry, data))
            event = None
            id_ = None
            retry = None
            data = None
            data_seen = False
            continue
        if line.startswith(":"):
            continue
        if ":" in line:
            field, value = line.split(":", 1)
            if value.startswith(" "):
                value = value[1:]
        else:
            field, value = line, ""
        if field == "event":
            event = value
        elif field == "id":
            id_ = value
        elif field == "retry":
            retry = value
        elif field == "data":
            data_seen = True
            data = value if data is None else data + "\n" + value
    if data_seen or event is not None or id_ is not None or retry is not None:
        events.append(_sse_frame(event, id_, retry, data))
    return events


def _header_pairs(headers) -> tuple:
    if headers is None:
        return ()
    if isinstance(headers, dict):
        return tuple(headers.items())
    return tuple(headers)


def _header_map(headers) -> dict:
    out = {}
    for name, value in _header_pairs(headers):
        out.setdefault(str(name).lower(), []).append(value)
    return out


def _join_header_values(values: list) -> str | None:
    return ", ".join(values) if values else None


def _is_event_stream(headers) -> bool:
    """True when a `content-type` header says the answer is an SSE stream;
    the auto body kind uses it so comments and frame rules apply without
    the driver naming the kind."""
    return any(str(value).startswith("text/event-stream")
               for value in _header_map(headers).get("content-type", []))


def _compare_tracked_headers(ref_headers, flow_headers, cell, event) -> list:
    ref_map = _header_map(ref_headers)
    flow_map = _header_map(flow_headers)
    out = []
    for name in TRACKED_HEADERS:
        ref_joined = _join_header_values(ref_map.get(name, []))
        flow_joined = _join_header_values(flow_map.get(name, []))
        if ref_joined == flow_joined:
            continue
        if ref_joined is None:
            detail = "present in Flowtilla only: %s" % flow_joined
        elif flow_joined is None:
            detail = "present in the reference only: %s" % ref_joined
        else:
            detail = "values differ: %s != %s" % (ref_joined, flow_joined)
        out.append(Mismatch("header", cell, event, name, detail))
    return out


def _compare_cors_headers(ref_headers, flow_headers, request_headers, cell, event) -> list:
    request_map = _header_map(request_headers)
    if "origin" not in request_map:
        return []
    ref_map = _header_map(ref_headers)
    flow_map = _header_map(flow_headers)
    names = sorted({name for name in list(ref_map) + list(flow_map)
                    if name.startswith(CORS_PREFIX)})
    out = []
    for name in names:
        ref_joined = _join_header_values(ref_map.get(name, []))
        flow_joined = _join_header_values(flow_map.get(name, []))
        if ref_joined == flow_joined:
            continue
        if ref_joined is None:
            detail = "present in Flowtilla only: %s" % flow_joined
        elif flow_joined is None:
            detail = "present in the reference only: %s" % ref_joined
        else:
            detail = "values differ: %s != %s" % (ref_joined, flow_joined)
        out.append(Mismatch("cors-header", cell, event, name, detail))
    return out


@dataclasses.dataclass(frozen=True)
class Answer:
    """One server's answer to one request: the status, the headers as sent
    (pairs of name and value, in order) and the body as text."""

    status: int
    headers: tuple = ()
    body: str = ""

    @classmethod
    def from_record(cls, record: dict) -> "Answer":
        """Build from a recorder v1 record (tools/recorder/README.md): the
        status, `resp_headers` and the `chunks` joined in order (base64
        pieces decoded when `chunks_b64` says so)."""
        chunks = record.get("chunks") or []
        pieces = []
        for entry in chunks:
            pieces.append(entry[1] if isinstance(entry, (list, tuple)) else entry)
        if record.get("chunks_b64"):
            raw = b"".join(base64.b64decode(piece) for piece in pieces)
            body = raw.decode("utf-8", "surrogateescape")
        else:
            body = "".join(pieces)
        headers = tuple((name, value) for name, value in record.get("resp_headers") or [])
        return cls(status=int(record["status"]), headers=headers, body=body)


def _try_json(text: str):
    try:
        return json.loads(text), True
    except ValueError:
        return None, False


def _compare_json_bodies(ref_body: str, flow_body: str, normalizer: Normalizer,
                         cell, event, max_json_diffs: int) -> list:
    ref_value, ref_ok = _try_json(ref_body)
    flow_value, flow_ok = _try_json(flow_body)
    if not ref_ok or not flow_ok:
        sides = []
        if not ref_ok:
            sides.append("the reference body is not valid JSON")
        if not flow_ok:
            sides.append("the Flowtilla body is not valid JSON")
        return [Mismatch("json-body", cell, event, "$", "; ".join(sides))]
    ref_norm = normalizer.normalize(ref_value)
    flow_norm = normalizer.normalize(flow_value)
    return [Mismatch("json-body", cell, event, path, detail)
            for path, detail in diff_json(ref_norm, flow_norm, "$", max_json_diffs)]


def _sse_compare_value(frames: list) -> list:
    return [{"event": frame.get("event"), "data": frame.get("data")} for frame in frames]


def _compare_sse_bodies(ref_body: str, flow_body: str, normalizer: Normalizer,
                        cell, event, max_json_diffs: int) -> list:
    ref_frames = _sse_compare_value(parse_sse(ref_body))
    flow_frames = _sse_compare_value(parse_sse(flow_body))
    ref_norm = normalizer.walk().value(ref_frames)
    flow_norm = normalizer.walk().value(flow_frames)
    return [Mismatch("sse-frame", cell, event, path, detail)
            for path, detail in diff_json(ref_norm, flow_norm, "frames", max_json_diffs)]


def compare_answers(reference: Answer, flowtilla: Answer, normalizer: Normalizer, *,
                    request_headers=(), body_kind: str = "auto",
                    cell=None, event=None, max_json_diffs: int = 50) -> list:
    """Compare two answers per pass bar §1.1 item 1: the status, the six
    tracked headers (names case-insensitive, order free, repeated values
    joined), the CORS headers when the request carries an `Origin`, and the
    body.

    `body_kind` is one of `json`, `sse`, `text` or `auto` (the default: an
    SSE comparison when either side's `content-type` says
    `text/event-stream`, JSON when both bodies parse as JSON, an exact text
    comparison otherwise). A different split of the same SSE text across
    frames is a mismatch: frames compare position by position. The returned
    mismatches carry paths and structure only, never body text.
    """
    out = []
    if reference.status != flowtilla.status:
        out.append(Mismatch("status", cell, event, "status",
                            "%d != %d" % (reference.status, flowtilla.status)))
    out.extend(_compare_tracked_headers(reference.headers, flowtilla.headers, cell, event))
    out.extend(_compare_cors_headers(reference.headers, flowtilla.headers,
                                     request_headers, cell, event))
    if body_kind == "sse":
        out.extend(_compare_sse_bodies(reference.body, flowtilla.body, normalizer,
                                       cell, event, max_json_diffs))
    elif body_kind == "json":
        out.extend(_compare_json_bodies(reference.body, flowtilla.body, normalizer,
                                        cell, event, max_json_diffs))
    elif body_kind == "text":
        if reference.body != flowtilla.body:
            out.append(Mismatch("body", cell, event, "$", "bodies differ"))
    else:
        if _is_event_stream(reference.headers) or _is_event_stream(flowtilla.headers):
            out.extend(_compare_sse_bodies(reference.body, flowtilla.body, normalizer,
                                           cell, event, max_json_diffs))
            return out
        _, ref_ok = _try_json(reference.body)
        _, flow_ok = _try_json(flowtilla.body)
        if ref_ok and flow_ok:
            out.extend(_compare_json_bodies(reference.body, flowtilla.body, normalizer,
                                            cell, event, max_json_diffs))
        elif ref_ok != flow_ok:
            side = ("the reference body is not valid JSON" if not ref_ok
                    else "the Flowtilla body is not valid JSON")
            out.append(Mismatch("json-body", cell, event, "$", side))
        elif reference.body != flowtilla.body:
            out.append(Mismatch("body", cell, event, "$", "bodies differ"))
    return out


@dataclasses.dataclass(frozen=True)
class MaskRule:
    """One per-run value to mask out of an engine command stream (pass bar
    §1.2): `pattern` is a regex applied to every masked line, `replacement`
    its stand-in (`\\1` backreferences work)."""

    name: str
    pattern: str
    replacement: str = "<masked>"

    def compile(self):
        return re.compile(self.pattern)


#: The default per-run masks of pass bar §1.2. ASSUMPTION: the reference
#: Basalt tree is external, so the exact wire shape of its session numbers
#: and cache directories is not pinned by this repo; these three rules cover
#: the `session=<value>` word, the `--conversation-cache-dir <path>` pair and
#: a bare path token ending in `/conversations` (the shape
#: `with_conversation_dir` builds). Replace or extend them once the wrapper's
#: recording shows the real shapes - masking is symmetric, so a too-wide rule
#: hides a difference it should not, never invents one.
DEFAULT_ENGINE_MASKS = (
    MaskRule("session-number", r"\bsession=[^\s]+", "session=<masked>"),
    MaskRule("conversation-cache-dir", r"(--conversation-cache-dir[=\s]+)\S+", r"\1<masked>"),
    MaskRule("conversation-cache-path", r"\S*/conversations\b", "<masked>"),
)


class EngineMasks:
    """Compiled mask rules applied to every line of an engine command
    stream, in rule order."""

    def __init__(self, rules=DEFAULT_ENGINE_MASKS):
        self.rules = tuple(rules)
        self._compiled = tuple((rule.compile(), rule.replacement) for rule in self.rules)

    def apply(self, text: str) -> str:
        for pattern, replacement in self._compiled:
            text = pattern.sub(replacement, text)
        return text


_PROMPT_BODY_COMMANDS = ("GENT", "PROMPT")
_IDS_TAIL_COMMANDS = ("GEN", "GENI", "BGEN", "BGENI", "SGEN", "SGENI", "PROMPTI")
#: The protocol's stdin command words (`crates/flowtilla-engine/src/basalt/
#: wire.rs` `Command::to_parts`): a line starting with one is a command
#: boundary, which is where a `GENT`/`PROMPT` raw body ends.
_COMMAND_WORDS = frozenset((
    "GEN", "GENI", "GENT", "PROMPT", "PROMPTI", "PMATCH", "PFREE",
    "SGEN", "SGENI", "BGEN", "BGENI", "STOP", "BSTOP", "BYIELD",
    "VRAM", "SLEEP", "WAKE", "TRACE", "ENC", "ENCV", "STATS", "QUIT",
))
_EXCERPT_LIMIT = 160


def _group_streams(streams) -> dict:
    """A mapping engine id -> records, or a sequence of (engine id, record)
    pairs, becomes a mapping; a flat sequence keeps each engine's own record
    order and drops the order across engines (pass bar §1.2: no observable
    order exists there)."""
    if isinstance(streams, collections.abc.Mapping):
        out = {}
        for engine, records in streams.items():
            out[engine] = [records] if isinstance(records, (bytes, str)) else list(records)
        return out
    grouped = {}
    for engine, record in streams:
        grouped.setdefault(engine, []).append(record)
    return grouped


def _window_lines(records: list) -> list:
    """The window's records as lines: bytes are concatenated per engine (so
    chunk boundaries do not matter) and split on newlines; a trailing empty
    line after the final newline is dropped."""
    raw = b"".join(record if isinstance(record, bytes)
                   else record.encode("utf-8", "surrogateescape")
                   for record in records)
    text = raw.decode("utf-8", "surrogateescape")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _first_word(line: str) -> str:
    stripped = line.strip()
    return stripped.split(" ", 1)[0] if stripped else ""


def _truncate(text: str, limit: int = _EXCERPT_LIMIT) -> str:
    text = text.replace("\r", " ").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def _in_prompt_body(lines: list, index: int) -> bool:
    """True when line `index` is raw prompt body: a `GENT`/`PROMPT` header
    comes before it and no command line comes between them, so every line of
    a multi-line body is suppressed, not only the one after the header. A
    body line that happens to start with a protocol command word ends the
    suppression early (the conservative direction is the other one: showing
    body text would leak a prompt, the full detail stays outside git)."""
    if index <= 0:
        return False
    for back in range(index - 1, -1, -1):
        word = _first_word(lines[back])
        if word in _PROMPT_BODY_COMMANDS:
            return True
        if word in _COMMAND_WORDS:
            return False
    return False


def _masked_excerpt(lines: list, index: int) -> str:
    """The privacy-safe excerpt of one masked command line. ASSUMPTION: a
    `GENT`/`PROMPT` raw text body may span several lines; every line from the
    header to the next command boundary stands for `<prompt-body>` (see
    `_in_prompt_body`); a GEN-family line's last field is the token id list
    (or a held prompt's `#handle+ids`) and stands for `<ids>`. The full
    detail stays with the recordings outside git; this is the driver's
    structured mismatch field only and no report renderer prints it."""
    if index >= len(lines):
        return "<no command>"
    line = lines[index]
    word = _first_word(line)
    if word in _PROMPT_BODY_COMMANDS:
        return "%s <prompt-body>" % word
    if _in_prompt_body(lines, index):
        return "<prompt-body>"
    if word in _IDS_TAIL_COMMANDS:
        fields = line.split()
        if len(fields) > 1:
            fields[-1] = "<ids>"
            return _truncate(" ".join(fields))
    return _truncate(line)


def _pair_excerpt(ref_lines: list, flow_lines: list, index: int) -> str:
    return "reference: %s | Flowtilla: %s" % (_masked_excerpt(ref_lines, index),
                                              _masked_excerpt(flow_lines, index))


def _json_units(records: list, masks: EngineMasks) -> list:
    """Each record is one forwarded body, masked and parsed as a unit so
    record boundaries survive (a multi-line body is one record, two adjacent
    bodies stay two). A record that does not parse carries its masked text
    and no value; the caller turns the asymmetry into a mismatch."""
    units = []
    for record in records:
        text = record.decode("utf-8", "surrogateescape") if isinstance(record, bytes) else record
        text = masks.apply(text)
        value = None
        parsed = False
        try:
            value = json.loads(text)
            parsed = True
        except ValueError:
            pass
        units.append({"value": value, "raw": text, "parsed": parsed})
    return units


def _compare_engine_json(engine: str, ref_records: list, flow_records: list,
                         masks: EngineMasks, normalizer, cell, event,
                         max_per_engine: int) -> list:
    """The generic adapter's forwarded request bodies: equal as JSON. Each
    record is one body: masked, parsed and compared as a unit, position by
    position within the engine (its order matters, like the stdin lines').
    A record that parses on one side only is a structured mismatch naming
    the side; two records that both fail to parse still compare by their
    masked text. With a normalizer every parsed body is normalized with one
    walk across the engine's window, so ids are numbered by first appearance
    across records.
    """
    where = "engine:%s" % engine
    ref_units = _json_units(ref_records, masks)
    flow_units = _json_units(flow_records, masks)
    if normalizer is not None:
        ref_walk = normalizer.walk()
        flow_walk = normalizer.walk()
        for unit in ref_units:
            if unit["parsed"]:
                unit["value"] = ref_walk.value(unit["value"])
        for unit in flow_units:
            if unit["parsed"]:
                unit["value"] = flow_walk.value(unit["value"])
    out = []
    remaining = 0

    def add(mismatch):
        nonlocal remaining
        if len(out) < max_per_engine:
            out.append(mismatch)
        else:
            remaining += 1

    for index in range(min(len(ref_units), len(flow_units))):
        ref_unit, flow_unit = ref_units[index], flow_units[index]
        if ref_unit["parsed"] and flow_unit["parsed"]:
            for path, detail in diff_json(ref_unit["value"], flow_unit["value"],
                                          "%s[%d]" % (where, index)):
                add(Mismatch("engine-stream", cell, event, path, detail))
        elif ref_unit["parsed"] != flow_unit["parsed"]:
            side = "the reference" if flow_unit["parsed"] else "Flowtilla"
            add(Mismatch("engine-stream", cell, event, "%s[%d]" % (where, index),
                         "%s record %d is not valid JSON" % (side, index)))
        elif ref_unit["raw"] != flow_unit["raw"]:
            add(Mismatch("engine-stream", cell, event, "%s[%d]" % (where, index),
                         "record differs (neither side is valid JSON)"))
    if len(ref_units) != len(flow_units):
        out.append(Mismatch("engine-stream", cell, event, where,
                            "record count differs: %d != %d (reference, Flowtilla)"
                            % (len(ref_units), len(flow_units))))
    if remaining:
        out.append(Mismatch("engine-stream", cell, event, where,
                            "%d further record differences not shown (capped)"
                            % remaining))
    return out


def _compare_one_engine(engine: str, ref_records: list, flow_records: list,
                        masks: EngineMasks, normalizer, cell, event,
                        json_records: bool, max_per_engine: int) -> list:
    if json_records:
        return _compare_engine_json(engine, ref_records, flow_records, masks,
                                    normalizer, cell, event, max_per_engine)
    where = "engine:%s" % engine
    ref_lines = [masks.apply(line) for line in _window_lines(ref_records)]
    flow_lines = [masks.apply(line) for line in _window_lines(flow_records)]
    differing = [index for index in range(min(len(ref_lines), len(flow_lines)))
                 if ref_lines[index] != flow_lines[index]]
    out = []
    for index in differing[:max_per_engine]:
        out.append(Mismatch("engine-stream", cell, event, "%s[%d]" % (where, index),
                            "command differs after masking",
                            excerpt=_pair_excerpt(ref_lines, flow_lines, index)))
    if len(ref_lines) != len(flow_lines):
        out.append(Mismatch("engine-stream", cell, event, where,
                            "command count differs: %d != %d (reference, Flowtilla)"
                            % (len(ref_lines), len(flow_lines))))
    if len(differing) > max_per_engine:
        out.append(Mismatch("engine-stream", cell, event, where,
                            "%d further command differences not shown (capped)"
                            % (len(differing) - max_per_engine)))
    return out


def compare_engine_streams(reference, flowtilla, masks=None, *, cell=None, event=None,
                           json_records: bool = False, normalizer=None,
                           max_per_engine: int = 20) -> list:
    """Compare the stdin bytes/records one engine's router wrote between two
    snapshot windows (pass bar §1.1 item 2, §1.2).

    `reference` and `flowtilla` are either a mapping engine id -> records or
    a sequence of (engine id, record) pairs; a record is a chunk of bytes or
    text off the engine's stdin. Each engine's window is concatenated, split
    into lines and masked with `masks` (an `EngineMasks` or a sequence of
    `MaskRule`; `DEFAULT_ENGINE_MASKS` when None), then compared line by
    line: the same engine's command order matters, the order across engines
    inside the window does not. With `json_records` the records are
    forwarded HTTP request bodies: each record is one body, masked and
    compared as JSON as a unit (record boundaries survive; a record that
    does not parse is a structured mismatch), normalized with `normalizer`
    when given. A mismatch carries the engine id, the command or record
    index and a masked excerpt only - never a prompt.
    """
    if not isinstance(masks, EngineMasks):
        masks = EngineMasks(masks if masks is not None else DEFAULT_ENGINE_MASKS)
    ref_streams = _group_streams(reference)
    flow_streams = _group_streams(flowtilla)
    out = []
    for engine in sorted(set(ref_streams) | set(flow_streams)):
        if engine not in flow_streams:
            out.append(Mismatch("engine-stream", cell, event, "engine:%s" % engine,
                                "engine present in the reference window only"))
            continue
        if engine not in ref_streams:
            out.append(Mismatch("engine-stream", cell, event, "engine:%s" % engine,
                                "engine present in the Flowtilla window only"))
            continue
        out.extend(_compare_one_engine(engine, ref_streams[engine], flow_streams[engine],
                                       masks, normalizer, cell, event,
                                       json_records, max_per_engine))
    return out


@dataclasses.dataclass(frozen=True)
class SnapshotSchema:
    """Where residents and holds live in the four snapshot documents
    (pass bar §1.1 item 3: residents by model, replica, cards, placement
    shape and state; holds by holder, cards and state).

    ASSUMPTION: the two trees do not share one documented shape for these
    routes, so every field is found by trying candidate key names in order
    (the first candidate whose value is not None wins); a resident's state
    comes from a `state` string, else a `status` object's `value` string,
    else the first true boolean among `state_flags`; the boolean flags
    themselves travel with the resident so an `asleep` figure never drops
    out. Card lists compare as sorted canonical sets (a router may list a
    resident's cards in any order), and placement/shape figures compare in
    a canonical hashable form (dicts and lists included, ints and floats
    kept apart).

    The entry that owns a residents/holds container (`parent_id_keys`: a
    card row's `card` for the `/v1/cards` shape) travels with every resident
    and hold it yields, so moving a resident between two cards is a mismatch
    and not a false pass, and the mismatch path names the parent
    (`... card=0`). Adjust the candidates once the first real snapshots are
    seen; nothing else in the documents is compared."""

    resident_containers: tuple = ("residents", "models", "data", "loaded", "slots")
    hold_containers: tuple = ("holds", "reserved", "reservations")
    model_keys: tuple = ("model", "name", "id")
    replica_keys: tuple = ("replica", "replica_id", "engine")
    cards_keys: tuple = ("cards", "card", "gpu", "gpu_indices", "gpus")
    placement_keys: tuple = ("placement", "placements", "shape")
    state_keys: tuple = ("state",)
    status_key: str = "status"
    holder_keys: tuple = ("holder", "reserved_by", "owner")
    state_flags: tuple = ("loaded", "loading", "parked", "asleep", "unloaded")
    parent_id_keys: tuple = ("card", "slot", "id", "name")


def _child_path(parent: str, key: str) -> str:
    return "%s.%s" % (parent, key)


def _find_containers(value, keys: tuple, path: str = "$") -> list:
    """Every (path, list) in the document under one of `keys`, in document
    order: a dict's candidate keys first, then the same search in every
    value. Candidates are tried in order, so a document carrying several of
    them yields several containers."""
    found = []
    if isinstance(value, dict):
        for key in keys:
            item = value.get(key)
            if isinstance(item, list):
                found.append((_child_path(path, key), item))
        for key, item in value.items():
            found.extend(_find_containers(item, keys, _child_path(path, key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_find_containers(item, keys, "%s[%d]" % (path, index)))
    return found


def _canonical(value):
    """A hashable canonical form of any JSON value, so placement/shape
    figures (dicts and lists) survive the multiset comparison: object keys
    sorted, ints and floats kept apart the way `_scalar_equal` keeps them
    apart."""
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", value)
    if isinstance(value, str):
        return ("string", value)
    if isinstance(value, list):
        return ("array", tuple(_canonical(item) for item in value))
    if isinstance(value, dict):
        return ("object", tuple(sorted((_canonical(key), _canonical(item))
                                       for key, item in value.items())))
    return ("other", repr(value))


def _resolve(document, path: str):
    """The value a container path (`$.cards[0].residents`) points at, or
    None when it does not resolve (a key carrying a `.` or a `[` would)."""
    if not path.startswith("$"):
        return None
    rest = path[1:]
    current = document
    index = 0
    while index < len(rest):
        if rest[index] == ".":
            end = index + 1
            while end < len(rest) and rest[end] not in ".[":
                end += 1
            key = rest[index + 1:end]
            if not isinstance(current, dict) or key not in current:
                return None
            current = current[key]
            index = end
        elif rest[index] == "[":
            end = rest.find("]", index)
            if end < 0:
                return None
            try:
                position = int(rest[index + 1:end])
            except ValueError:
                return None
            if not isinstance(current, list) or position >= len(current):
                return None
            current = current[position]
            index = end + 1
        else:
            return None
    return current


def _parent_identity(parent, schema: SnapshotSchema):
    """The identity of an entry that may own a residents/holds container (a
    card row's `card` for the `/v1/cards` shape): `(key, value)` or None."""
    if not isinstance(parent, dict):
        return None
    for key in schema.parent_id_keys:
        value = parent.get(key)
        if value is not None:
            return (key, value)
    return None


def _parent_of(document, container_path: str, schema: SnapshotSchema):
    """The identity of the entry owning a residents/holds container: the
    container path minus its last key component names the owning entry (a
    card row's `card` for the `/v1/cards` shape's `$.cards[0].residents`).
    `(key, value)` or None."""
    if container_path == "$":
        return None
    head, sep, _ = container_path.rpartition(".")
    if not sep:
        return None
    return _parent_identity(_resolve(document, head), schema)


def _parent_element(parent):
    if parent is None:
        return None
    key, value = parent
    return (key, _canonical(value))


def _parent_suffix(parent) -> str:
    if parent is None:
        return ""
    key, value = parent
    return " %s=%s" % (key, value)


def _first_not_none(entry: dict, keys: tuple):
    for key in keys:
        value = entry.get(key)
        if value is not None:
            return value
    return None


def _cards_of(entry: dict, schema: SnapshotSchema):
    value = _first_not_none(entry, schema.cards_keys)
    if value is None:
        return None
    items = value if isinstance(value, list) else [value]
    return tuple(sorted(_canonical(item) for item in items))


def _state_of(entry: dict, schema: SnapshotSchema):
    for key in schema.state_keys:
        value = entry.get(key)
        if isinstance(value, str):
            return value
    status = entry.get(schema.status_key)
    if isinstance(status, dict) and isinstance(status.get("value"), str):
        return status["value"]
    for flag in schema.state_flags:
        if entry.get(flag) is True:
            return flag
    return None


def _flags_of(entry: dict, schema: SnapshotSchema):
    return tuple(flag for flag in schema.state_flags if entry.get(flag) is True)


def _resident_tuple(entry, schema: SnapshotSchema, parent):
    if isinstance(entry, dict):
        placement = _first_not_none(entry, schema.placement_keys)
        return (_hashable(_first_not_none(entry, schema.model_keys)),
                _hashable(_first_not_none(entry, schema.replica_keys)),
                _cards_of(entry, schema),
                None if placement is None else _canonical(placement),
                _state_of(entry, schema),
                _flags_of(entry, schema),
                _parent_element(parent))
    return (entry, None, None, None, None, (), _parent_element(parent))


def _hold_tuple(entry, schema: SnapshotSchema, parent):
    if isinstance(entry, dict):
        return (_hashable(_first_not_none(entry, schema.holder_keys)),
                _cards_of(entry, schema),
                _state_of(entry, schema),
                _flags_of(entry, schema),
                _parent_element(parent))
    return (entry, None, None, (), _parent_element(parent))


def _hashable(value):
    """Canonical form for comparison; scalars stay as they are."""
    return _canonical(value) if isinstance(value, (dict, list)) else value



def _extract_entries(document, schema: SnapshotSchema, containers, tuple_of) -> list:
    """Collect resident/hold tuples from one document's containers. The
    same tuple repeated under two containers of one parent counts once (the
    OpenAI `/v1/models` shape lists the same models under `data` and
    `models`), while repeated entries inside one list keep their multiplicity:
    two identical residents or holds in one container are two entries, so a
    count-only difference cannot false-pass."""
    out = []
    seen_by_parent: dict = {}
    for path, items, indices in containers:
        parent = _parent_of(document, path, schema)
        parent_key = None if parent is None else (parent[0], _canonical(parent[1]))
        seen = seen_by_parent.setdefault(parent_key, set())
        added = set()
        for index, entry in zip(indices, items):
            tuple_value = tuple_of(entry, schema, parent)
            if tuple_value in seen:
                continue
            added.add(tuple_value)
            out.append(("%s[%d]" % (path, index), tuple_value, parent))
        seen.update(added)
    return out


def _containers(document, keys: tuple) -> list:
    """A container list as `(path, items, [index, ...])` triples."""
    return [(path, items, range(len(items)))
            for path, items in _find_containers(document, keys)]


def extract_residents(document, schema: SnapshotSchema | None = None) -> list:
    """The residents of one (normalized) snapshot document: a list of
    `(json path, resident tuple, parent identity)` triples, in document
    order. An identical tuple repeated across containers of one parent counts
    once (the OpenAI `/v1/models` shape repeats the same list under `data`
    and `models`), so a mismatch is reported once, not per key; identical
    entries inside one container each count."""
    schema = schema or SnapshotSchema()
    return _extract_entries(document, schema,
                            _containers(document, schema.resident_containers),
                            _resident_tuple)


def extract_holds(document, schema: SnapshotSchema | None = None) -> list:
    """The holds of one (normalized) snapshot document: a list of
    `(json path, hold tuple, parent identity)` triples. Besides the hold
    containers, a card row that names a holder (the `/v1/cards` shape:
    `reserved_by` on a card row) stands for a hold on that card; identical
    tuples across containers count once as in `extract_residents`, while
    repeated identical entries inside one list keep their multiplicity."""
    schema = schema or SnapshotSchema()
    containers = _containers(document, schema.hold_containers)
    for path, items in _find_containers(document, ("cards",)):
        rows = [(index, entry) for index, entry in enumerate(items)
                if isinstance(entry, dict)
                and _first_not_none(entry, schema.holder_keys) is not None]
        if rows:
            containers.append((path, [entry for _, entry in rows],
                               [index for index, _ in rows]))
    return _extract_entries(document, schema, containers, _hold_tuple)


def _describe_tuple(value) -> str:
    text = json.dumps(value, default=str)
    return text if len(text) <= 200 else text[:200] + "…"


def _compare_entries(route: str, label: str, ref_entries: list, flow_entries: list,
                     kind: str, cell, event) -> list:
    """Residents/holds compare as multisets: nothing in the pass bar fixes
    their order between two snapshots, only what holds when the window
    closes. A tuple the reference holds more of is a mismatch at its first
    occurrence's path, and so is one Flowtilla holds more of; the path names
    the owning parent entry (`card=0`) when the extraction found one."""
    ref_counts = collections.Counter(tuple_value for _, tuple_value, _ in ref_entries)
    flow_counts = collections.Counter(tuple_value for _, tuple_value, _ in flow_entries)
    ref_first = {}
    for path, tuple_value, parent in ref_entries:
        ref_first.setdefault(tuple_value, (path, parent))
    flow_first = {}
    for path, tuple_value, parent in flow_entries:
        flow_first.setdefault(tuple_value, (path, parent))
    out = []
    for tuple_value, count in ref_counts.items():
        extra = count - flow_counts.get(tuple_value, 0)
        path, parent = ref_first[tuple_value]
        for _ in range(extra):
            out.append(Mismatch(kind, cell, event,
                                "%s:%s%s" % (route, path, _parent_suffix(parent)),
                                "%s present in the reference only: %s"
                                % (label, _describe_tuple(tuple_value))))
    for tuple_value, count in flow_counts.items():
        extra = count - ref_counts.get(tuple_value, 0)
        path, parent = flow_first[tuple_value]
        for _ in range(extra):
            out.append(Mismatch(kind, cell, event,
                                "%s:%s%s" % (route, path, _parent_suffix(parent)),
                                "%s present in Flowtilla only: %s"
                                % (label, _describe_tuple(tuple_value))))
    return out


def _doc_value(raw, route: str, side: str):
    """A snapshot route's answer as a value: None (the route did not answer)
    passes through; text is parsed, and a parse failure is a mismatch's
    detail."""
    if raw is None:
        return None, None
    if isinstance(raw, (str, bytes)):
        text = raw.decode("utf-8", "surrogateescape") if isinstance(raw, bytes) else raw
        value, ok = _try_json(text)
        if not ok:
            return None, "%s %s body is not valid JSON" % (side, route)
        return value, None
    return raw, None


def compare_snapshots(reference, flowtilla, normalizer: Normalizer, *,
                      schema: SnapshotSchema | None = None,
                      cell=None, event=None) -> list:
    """Compare the `/slots`, `/v1/cards`, `/v1/status` and `/v1/models`
    snapshots of one event window (pass bar §1.1 item 3).

    `reference` and `flowtilla` are mappings route -> the route's answer as
    text or an already parsed value; a missing key (or None) means the route
    did not answer. Every document is normalized with the conformance
    normalizer first (item 1), then only the residents and the holds are
    compared - as multisets, with a mismatch at the entry's JSON path when
    one differs; every other field is ignored."""
    schema = schema or SnapshotSchema()
    out = []
    for route in SNAPSHOT_ROUTES:
        ref_raw = reference.get(route) if isinstance(reference, collections.abc.Mapping) else None
        flow_raw = flowtilla.get(route) if isinstance(flowtilla, collections.abc.Mapping) else None
        if ref_raw is None and flow_raw is None:
            continue
        if ref_raw is None:
            out.append(Mismatch("snapshot", cell, event, route, "answered by Flowtilla only"))
            continue
        if flow_raw is None:
            out.append(Mismatch("snapshot", cell, event, route, "answered by the reference only"))
            continue
        ref_doc, ref_err = _doc_value(ref_raw, route, "reference")
        flow_doc, flow_err = _doc_value(flow_raw, route, "Flowtilla")
        if ref_err:
            out.append(Mismatch("snapshot", cell, event, route, ref_err))
            continue
        if flow_err:
            out.append(Mismatch("snapshot", cell, event, route, flow_err))
            continue
        ref_norm = normalizer.normalize(ref_doc)
        flow_norm = normalizer.normalize(flow_doc)
        out.extend(_compare_entries(route, "resident", extract_residents(ref_norm, schema),
                                    extract_residents(flow_norm, schema),
                                    "snapshot-resident", cell, event))
        out.extend(_compare_entries(route, "hold", extract_holds(ref_norm, schema),
                                    extract_holds(flow_norm, schema),
                                    "snapshot-hold", cell, event))
    return out


def _cell_label(cell) -> str:
    if isinstance(cell, (tuple, list)):
        return " / ".join(str(part) for part in cell)
    return str(cell)


@dataclasses.dataclass(frozen=True)
class RegisterRow:
    """One row of the register of allowed differences (pass bar §1.2).

    A row suppresses a mismatch only when every non-empty matcher fits:
    `kinds` against the mismatch kind, `cells` against its cell (compared as
    labels), `paths` against its path (an exact match, or a boundary prefix:
    `$.choices` covers `$.choices[0].message.content` but not `$.choice_x`)
    and `scripted_rows` against the scripted row the mismatch was recorded
    under. A row with no matcher at all covers every mismatch - deliberate,
    but the row still needs its `reason` and `acceptor` (an agent review and
    a DeepSeek check, as for code; a change of answer a client could read
    also needs the user)."""

    id: str
    reason: str
    acceptor: str
    kinds: tuple = ()
    cells: tuple = ()
    paths: tuple = ()
    scripted_rows: tuple = ()


def _row_covers(row: RegisterRow, mismatch, scripted_row) -> bool:
    if row.kinds and mismatch.kind not in row.kinds:
        return False
    if row.cells:
        wanted = {_cell_label(cell) for cell in row.cells}
        if mismatch.cell is None or _cell_label(mismatch.cell) not in wanted:
            return False
    if row.paths:
        path = "" if mismatch.path is None else str(mismatch.path)
        if not any(_path_matches(matcher, path) for matcher in row.paths):
            return False
    if row.scripted_rows:
        if scripted_row is None or scripted_row not in row.scripted_rows:
            return False
    return True


def _path_matches(matcher, path: str) -> bool:
    return (path == matcher
            or path.startswith(matcher + ".")
            or path.startswith(matcher + "["))


class _CellCounts:
    def __init__(self):
        self.matched = 0
        self.total = 0
        self.synthetic = 0
        self.kinds = set()
        self.kind_counts = {}


class Report:
    """The G1 report helper (pass bar §1.3, §1.4): per-cell request counts
    (API surface, model, synthetic flag, kinds seen), scripted-row counts,
    mismatches (kind, cell/event and path only - `Report` never renders a
    body), the register rows used and both commits; `verdict` answers
    pass/fail, `to_dict` and `render_markdown` render the run.

    `coverage` maps a cell (the same object `add_request` takes, typically an
    `(api surface, model)` tuple) to `{"min": N, "kinds": [...],
    "allow_all_synthetic": bool}` per pass bar §1.3; a cell's synthetic share
    is judged against its matched requests. `scripted_min` is the matched-
    runs floor of a scripted row (the pass bar's 5) and `required_scripted`
    names the scripted rows the replay had to run: a required row that was
    never added fails the verdict, so an omitted row cannot slip through.

    The register of allowed differences is a table of `RegisterRow`
    definitions (`register_rows` or `add_register_row`): a mismatch is
    explained only by a defined row whose matchers cover it; citing an
    unknown row id explains nothing and says so in the verdict.
    """

    def __init__(self, *, reference_commit=None, flowtilla_commit=None,
                 recording=None, coverage=None, scripted_min: int = 5,
                 required_scripted=None, register_rows=None):
        self.reference_commit = reference_commit
        self.flowtilla_commit = flowtilla_commit
        self.recording = dict(recording or {})
        self.coverage = coverage
        self.scripted_min = scripted_min
        self.required_scripted = tuple(required_scripted or ())
        self._register_rows: dict = {}
        for row in register_rows or ():
            self.add_register_row(row)
        self._cells: dict = {}
        self._scripted: dict = {}
        self._mismatches: list = []
        self._seen: set = set()

    def add_register_row(self, row) -> None:
        """Define one row of the register of allowed differences; the id must
        be a non-empty string and unique."""
        if not isinstance(row, RegisterRow):
            raise ValueError("register rows are RegisterRow definitions")
        if not isinstance(row.id, str) or not row.id:
            raise ValueError("a register row needs a non-empty id")
        if not row.reason or not row.acceptor:
            raise ValueError("a register row needs a reason and an acceptor")
        if row.id in self._register_rows:
            raise ValueError("duplicate register row id %s" % row.id)
        self._register_rows[row.id] = row

    def add_request(self, cell, *, kind=None, kinds=(), synthetic: bool = False,
                    request_id=None, matched: bool = True) -> None:
        """Count one distinct request of a cell. `request_id` dedupes:
        replaying the same request again does not add to the cell
        (pass bar §1.3); without one every call counts. `kind`/`kinds` are
        recorded for matched requests only; each distinct request increments
        each exhibited kind's count once."""
        counts = self._cells.setdefault(cell, _CellCounts())
        if request_id is not None:
            key = (cell, request_id)
            if key in self._seen:
                return
            self._seen.add(key)
        counts.total += 1
        if synthetic:
            counts.synthetic += 1
        if matched:
            counts.matched += 1
            exhibited = set(kinds or ())
            if kind is not None:
                exhibited.add(kind)
            for item in exhibited:
                counts.kinds.add(item)
                counts.kind_counts[item] = counts.kind_counts.get(item, 0) + 1

    def add_kind(self, cell, kind) -> None:
        """Add one coverage kind to an already-counted cell (one request can
        exhibit several kinds: streamed and a tool call, say)."""
        counts = self._cells.get(cell)
        if counts is not None and kind is not None:
            counts.kinds.add(kind)
            counts.kind_counts[kind] = counts.kind_counts.get(kind, 0) + 1

    def cell_counts(self, cell) -> dict:
        """Read one coverage cell's matched/total/synthetic counts and kinds."""
        counts = self._cells.get(cell)
        if counts is None:
            return {"matched": 0, "total": 0, "synthetic": 0, "kinds": set(),
                    "kind_counts": {}}
        return {"matched": counts.matched, "total": counts.total,
                "synthetic": counts.synthetic, "kinds": set(counts.kinds),
                "kind_counts": dict(counts.kind_counts)}

    def add_scripted_row(self, row, *, matched: int = 0, runs: int = 0) -> None:
        """Add (or grow) one scripted row's matched and total run counts."""
        entry = self._scripted.setdefault(row, {"matched": 0, "runs": 0})
        entry["matched"] += matched
        entry["runs"] += runs

    def add_mismatch(self, mismatch: Mismatch, register_row=None,
                     scripted_row=None) -> None:
        """Record one mismatch. `register_row` cites a defined register row
        by its id (pass bar §1.2); it explains the mismatch only when the
        row is defined and its matchers cover it. `scripted_row` names the
        scripted row the mismatch was recorded under, for rows scoped to
        scripted rows."""
        self._mismatches.append((mismatch, register_row, scripted_row))

    def _mismatch_note(self, mismatch, cited, scripted_row):
        """Why a cited register row does not explain the mismatch, or None
        when it does."""
        if cited is None:
            return "no register row cited"
        if not isinstance(cited, str):
            return "a mismatch cites a register row by its id"
        row = self._register_rows.get(cited)
        if row is None:
            return "register row %s is not defined" % cited
        if not _row_covers(row, mismatch, scripted_row):
            return "register row %s does not cover the mismatch" % cited
        return None

    def _check_coverage(self) -> tuple:
        details = []
        if not self.coverage:
            details.append("no coverage table configured")
        for cell, spec in (self.coverage or {}).items():
            counts = self._cells.get(cell)
            matched = counts.matched if counts else 0
            minimum = spec.get("min", 0)
            if matched < minimum:
                details.append("cell %s: %d matched requests, %d required"
                               % (_cell_label(cell), matched, minimum))
            kinds = counts.kinds if counts else set()
            missing = [kind for kind in spec.get("kinds", ()) if kind not in kinds]
            if missing:
                details.append("cell %s: kinds missing: %s"
                               % (_cell_label(cell), ", ".join(missing)))
            kind_min = spec.get("kind_min")
            if kind_min is not None and counts:
                for kind in spec.get("kinds", ()):
                    having = counts.kind_counts.get(kind, 0)
                    if having < kind_min:
                        details.append("cell %s: kind %s: %d matched requests, %d required"
                                       % (_cell_label(cell), kind, having, kind_min))
            if counts and not spec.get("allow_all_synthetic", False) \
                    and counts.synthetic * 2 > counts.matched:
                details.append("cell %s: %d synthetic of %d matched requests (more than half)"
                               % (_cell_label(cell), counts.synthetic, counts.matched))
        for row in self.required_scripted:
            if row not in self._scripted:
                details.append("scripted row %s: required but never added" % row)
        for row in sorted(self._scripted):
            entry = self._scripted[row]
            if entry["matched"] < self.scripted_min:
                details.append("scripted row %s: %d matched runs, %d required"
                               % (row, entry["matched"], self.scripted_min))
        return (not details), details

    def verdict(self) -> dict:
        """Pass/fail per pass bar §1.4: every cell and scripted row meets its
        count (and every required scripted row was added), no mismatch is
        left without a covering register row, and the recording set and both
        commits are named."""
        checks = []
        reasons = []

        coverage_ok, coverage_details = self._check_coverage()
        checks.append({"name": "coverage", "passed": coverage_ok})
        reasons.extend(coverage_details)

        unexplained = []
        for mismatch, cited, scripted_row in self._mismatches:
            note = self._mismatch_note(mismatch, cited, scripted_row)
            if note is None:
                continue
            entry = self._mismatch_entry(mismatch, cited, False)
            entry["note"] = note
            unexplained.append(entry)
            reasons.append("%s at %s: %s" % (mismatch.kind, mismatch.path, note))
        checks.append({"name": "mismatches", "passed": not unexplained,
                       "unexplained": unexplained})

        recording_ok = bool(self.recording and self.recording.get("start")
                            and self.recording.get("end"))
        checks.append({"name": "recording", "passed": recording_ok})
        if not recording_ok:
            reasons.append("the recording set is not named (start and end time required)")

        commits_ok = bool(self.reference_commit and self.flowtilla_commit)
        checks.append({"name": "commits", "passed": commits_ok})
        if not commits_ok:
            reasons.append("the reference and the Flowtilla commits must both be named")

        return {"pass": all(check["passed"] for check in checks),
                "checks": checks,
                "reasons": reasons}

    def _mismatch_entry(self, mismatch: Mismatch, cited, explained: bool) -> dict:
        entry = mismatch.to_dict()
        entry["cell"] = _cell_label(mismatch.cell) if mismatch.cell is not None else None
        entry["register_row"] = cited if isinstance(cited, str) else None
        entry["explained"] = explained
        return entry

    def _register_rows_used(self) -> list:
        used = set()
        for mismatch, cited, scripted_row in self._mismatches:
            if self._mismatch_note(mismatch, cited, scripted_row) is None:
                used.add(cited)
        return sorted(used)

    def to_dict(self) -> dict:
        """The run as a JSON-safe structure: commits, recording, cell counts,
        scripted rows, mismatches (kind, cell, event, path, cited register
        row, explained - never a body or an excerpt), the register rows
        defined and used, and the verdict."""
        cells = {}
        for cell in sorted(self._cells, key=_cell_label):
            counts = self._cells[cell]
            cells[_cell_label(cell)] = {
                "matched": counts.matched,
                "total": counts.total,
                "synthetic": counts.synthetic,
                "kinds": sorted(counts.kinds),
            }
        used = set(self._register_rows_used())
        return {
            "reference_commit": self.reference_commit,
            "flowtilla_commit": self.flowtilla_commit,
            "recording": dict(self.recording),
            "cells": cells,
            "scripted_rows": {row: dict(self._scripted[row]) for row in sorted(self._scripted)},
            "mismatches": [self._mismatch_entry(mismatch, cited,
                                                self._mismatch_note(mismatch, cited, scripted_row) is None)
                           for mismatch, cited, scripted_row in self._mismatches],
            "register_rows": [{"id": row.id, "reason": row.reason, "acceptor": row.acceptor,
                               "kinds": list(row.kinds),
                               "cells": [_cell_label(cell) for cell in row.cells],
                               "paths": list(row.paths),
                               "scripted_rows": list(row.scripted_rows),
                               "used": row.id in used}
                              for row in sorted(self._register_rows.values(), key=lambda r: r.id)],
            "register_rows_used": sorted(used),
            "verdict": self.verdict(),
        }

    def render_markdown(self) -> str:
        """The Markdown report of the run: counts, register rows, mismatch
        paths and the verdict only (pass bar §1.4: no bodies, prompts or
        answers)."""
        data = self.to_dict()
        lines = ["# Shadow report (G1 decision shadow)", ""]
        lines.append("- Reference commit: `%s`" % (data["reference_commit"] or "not named"))
        lines.append("- Flowtilla commit: `%s`" % (data["flowtilla_commit"] or "not named"))
        recording = data["recording"]
        if recording.get("start") and recording.get("end"):
            lines.append("- Recording: %s .. %s" % (recording["start"], recording["end"]))
        else:
            lines.append("- Recording: not named")
        verdict = data["verdict"]
        lines.append("- Verdict: **%s**" % ("PASS" if verdict["pass"] else "FAIL"))
        lines.append("")

        lines.append("## Cells")
        lines.append("")
        if data["cells"]:
            lines.append("| cell | matched | total | synthetic | kinds |")
            lines.append("| --- | --- | --- | --- | --- |")
            for cell, counts in data["cells"].items():
                lines.append("| %s | %d | %d | %d | %s |" % (
                    _md_escape(cell), counts["matched"], counts["total"],
                    counts["synthetic"],
                    _md_escape(", ".join(counts["kinds"])) or "-"))
        else:
            lines.append("none")
        lines.append("")

        lines.append("## Scripted rows")
        lines.append("")
        if data["scripted_rows"]:
            lines.append("| row | matched runs | runs |")
            lines.append("| --- | --- | --- |")
            for row, entry in data["scripted_rows"].items():
                lines.append("| %s | %d | %d |" % (_md_escape(row), entry["matched"], entry["runs"]))
        else:
            lines.append("none")
        lines.append("")

        lines.append("## Mismatches")
        lines.append("")
        if data["mismatches"]:
            lines.append("| kind | cell | event | path | register row | explained |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for entry in data["mismatches"]:
                lines.append("| %s | %s | %s | %s | %s | %s |" % (
                    _md_escape(entry["kind"]),
                    _md_escape(entry["cell"]) if entry["cell"] is not None else "-",
                    _md_escape(entry["event"]) if entry["event"] is not None else "-",
                    _md_escape(entry["path"]) if entry["path"] is not None else "-",
                    _md_escape(entry["register_row"]) if entry["register_row"] else "-",
                    "yes" if entry["explained"] else "no"))
        else:
            lines.append("none")
        lines.append("")

        lines.append("## Register rows")
        lines.append("")
        if data["register_rows"]:
            for row in data["register_rows"]:
                scope = []
                if row["kinds"]:
                    scope.append("kinds: %s" % ", ".join(row["kinds"]))
                if row["cells"]:
                    scope.append("cells: %s" % ", ".join(row["cells"]))
                if row["paths"]:
                    scope.append("paths: %s" % ", ".join(row["paths"]))
                if row["scripted_rows"]:
                    scope.append("scripted rows: %s" % ", ".join(row["scripted_rows"]))
                lines.append("- %s%s: %s - accepted by %s%s" % (
                    _md_escape(row["id"]), " (used)" if row["used"] else "",
                    _md_escape(row["reason"]), _md_escape(row["acceptor"]),
                    " [%s]" % _md_escape("; ".join(scope)) if scope else ""))
        else:
            lines.append("none")
        lines.append("")

        lines.append("## Verdict")
        lines.append("")
        lines.append("**%s**" % ("PASS" if verdict["pass"] else "FAIL"))
        for reason in verdict["reasons"]:
            lines.append("- %s" % _md_escape(reason))
        lines.append("")
        return "\n".join(lines)


def _md_escape(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")
