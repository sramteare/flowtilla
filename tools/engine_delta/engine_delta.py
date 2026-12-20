#!/usr/bin/env python3
"""The engine-delta tool (EU1): what changed between two Basalt engine versions.

usage:
  python3 tools/engine_delta/engine_delta.py --tree DIR --old REV --new REV
      [--served NAMES] [--python PY] [--fixtures-dir DIR] [--repo DIR]
      [--skip-goldens] --out REPORT.md [--json REPORT.json]

--tree DIR         a Basalt git checkout holding the history of both
                   revisions; its serve/ tree is what gets compared.
--old / --new REV  a commit or a tag in that tree (e.g. 0db0a4faa, v0.10.0).
--served NAMES     the dialects we serve, comma separated
                   (deepseek41,qwen4,museglimmer). Default none.
--python PY        the interpreter running the golden generators; default
                   <tree>/.venv/bin/python.
--fixtures-dir DIR where the golden generators live; default <repo>/tools.
--repo DIR         the Flowtilla repo root; default the directory two levels
                   above this file.
--skip-goldens     skip part 1; part 2 still runs and the HEAD check with it.
--out / --json     the markdown report and, with --json, the same data.

Part 1, the golden re-check (skipped with --skip-goldens): the tree must be
checked out at --new, else exit 2 (the goldens would otherwise compare a
different engine than the one reported). Every FIXTURES_DIR/*_fixtures.py,
sorted by name, is run as [PY, "-B", "-I", script, "--check"] with cwd=REPO,
BASALT_REF=TREE in the environment and no stdin, with a 900 s timeout: exit 0
is "unchanged", exit 1 with a Traceback line is "broke" (the reference API
the generator calls changed), exit 1 otherwise is "changed" (a changed
golden is a behaviour change to port), exit 2 naming required arguments
is "needs arguments", and any other exit, a timeout or a failure to start
the script is "failed". `git -C REPO status --porcelain=v1 -z
--untracked-files=all` plus a sha256 of every listed file's content is
taken before and after every script; any difference is reported in the
row's "wrote" list next to its exit result, which --check must never
do. Nothing is undone. A script whose text wires "--check" into no
add_argument call and no `in sys.argv` check is "not checkable" and is
never run. The last 20 lines of stdout+stderr are
kept for the changed and failed scripts.

Part 2, the classified serve/ diff: `git diff --name-status -M OLD NEW --
serve/`, every path classified by the FIRST matching rule of rules.py. The
wire class is move-aware: Basalt splits files (v0.10.0 split
serve/engine/process.py into process_*.py), so a per-file diff would show
whole files as new. Instead every *.py under serve/engine/ is read at OLD and
at NEW (`git ls-tree -r` plus `git show REV:path`) and compared as a multiset
(collections.Counter) of lines stripped of surrounding whitespace, dropping
blank lines and lines starting with '#'. Each file's whole source is read with
Python's own tokenizer (rules.file_wire_words): the STRING and FSTRING_MIDDLE
tokens give the wire words of every physical line, the lines of a docstring
(found with ast) carry none, and a file that will not tokenize falls back to
the hand scanner and is listed under "scanned without the Python tokenizer".
Doc lines still count in the multiset, so a file whose only change is a
docstring edit still shows as changed, but no wire word is ever taken from
one. A line whose NEW count exceeds its OLD count is added, attributed to the
NEW file holding the surplus; the reverse is removed, attributed to the OLD
file. The words of a changed line are the ones computed for it in its own
file, so a file whose changed lines carry a wire word is a MUST-PORT, one
whose changed lines carry none is reported under "shared behaviour" with the
note "engine file, no wire words changed", and one with no changed line at all
is a pure move.

Exit 0 when the report was written, whatever it found; exit 2 with a one-line
message on stderr for a usage error (a missing --tree directory, an unknown
revision, a tree HEAD not at --new while the goldens run). Every git call is
read-only and nothing outside --out and --json is ever written.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

try:  # run as a script: this directory is already sys.path[0]
    from . import rules
except ImportError:  # pragma: no cover - the script layout
    import rules

DEFAULT_REPO = Path(__file__).resolve().parents[2]
GOLDEN_TIMEOUT = 900
TAIL_LINES = 20
ENGINE_DIR = "serve/engine/"
SERVED_NOTE = "engine file, no wire words changed"


def die(message):
    """One line on stderr and exit 2: a usage error."""
    print(f"engine_delta: {message}", file=sys.stderr)
    raise SystemExit(2)


def first_line(text):
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return "no output"


def git(tree, *args):
    """A read-only git command in tree; its stdout, or exit 2 on failure."""
    proc = subprocess.run(
        ["git", "-C", str(tree), "-c", "core.quotePath=false", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        die(f"git {' '.join(args)} failed: {first_line(proc.stderr)}")
    return proc.stdout


def _run_git_bytes(tree, *args):
    """A read-only git command as raw bytes; never calls die().

    Returns (stdout_bytes, None) on success, or (None, error) on failure
    (a non-zero exit, or the process not starting). Per-blob callers turn
    the error into an "unparsable" row instead of stopping the run.
    """
    try:
        proc = subprocess.run(
            ["git", "-C", str(tree), "-c", "core.quotePath=false", *args],
            capture_output=True,
        )
    except OSError as exc:
        return None, str(exc)
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace") \
            if proc.stderr else ""
        return None, (
            f"git {' '.join(args)} failed: {first_line(stderr)}"
        )
    return proc.stdout, None


def _file_sha256(path):
    """sha256 hex of a file's content, or None when it cannot be read."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def repo_snapshot(repo):
    """{path: (XY, sha256)} of `git status --porcelain=v1 -z` in repo.

    `--untracked-files=all` lists every untracked file individually (not
    just its directory), and the -z form is NUL-separated with
    core.quotePath=false, so paths need no unquoting. A rename/copy
    record carries the destination first, then the source, which is
    consumed here. Returns None when repo is not a git repository.
    """
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "core.quotePath=false",
         "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    snapshot = {}
    fields = proc.stdout.split("\0")
    i = 0
    while i < len(fields):
        token = fields[i]
        i += 1
        if len(token) < 4:
            continue
        status, path = token[:2], token[3:]
        if status[0] in ("R", "C"):
            i += 1  # the source path of a rename/copy
        snapshot[path] = (status, _file_sha256(Path(repo) / path))
    return snapshot


def wrote_since(before, repo):
    """Sorted paths whose status or content hash changed since `before`."""
    after = repo_snapshot(repo)
    if before is None or after is None:
        return []
    return sorted(
        path for path in set(before) | set(after)
        if before.get(path) != after.get(path)
    )


def resolve(tree, rev):
    """The full commit hash a revision names, or exit 2 when it names none."""
    if rev.startswith("-"):
        die(f"revision looks like an option: {rev}")
    return git(tree, "rev-parse", f"{rev}^{{commit}}").strip()


# --------------------------------------------------------------------------
# Part 1: the golden re-check
# --------------------------------------------------------------------------


def tail_of(stdout, stderr):
    """The last TAIL_LINES lines of stdout+stderr, as one string."""
    lines = (stdout or "").splitlines() + (stderr or "").splitlines()
    return "\n".join(lines[-TAIL_LINES:])


_CHECKABLE_RE = re.compile(
    r'add_argument\s*\([^)]*["\']--check["\']'
    r'|["\']--check["\']\s+in\s+sys\.argv'
)


def is_checkable(text):
    """True when "--check" is wired up, not merely mentioned.

    The literal must appear inside an argparse add_argument(...) call or
    in a `"--check" in sys.argv` check; a mention in a comment or a
    plain string does not make a generator checkable.
    """
    return bool(_CHECKABLE_RE.search(text))


def golden_scripts(fixtures_dir):
    """Every *_fixtures.py of fixtures_dir, sorted by name, resolved."""
    fixtures_dir = Path(fixtures_dir).resolve()
    if not fixtures_dir.is_dir():
        die(f"--fixtures-dir is not a directory: {fixtures_dir}")
    return sorted(p.resolve() for p in fixtures_dir.glob("*_fixtures.py"))


def _output_lines(stdout, stderr):
    return (stdout or "").splitlines() + (stderr or "").splitlines()


def _last_non_empty(lines):
    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return ""


def classify_golden(code, stdout, stderr):
    """(result, reason) for a finished generator run.

    Exit 0 is "unchanged"; exit 1 with a line starting with the Traceback
    marker is "broke" (reason: the last non-empty output line); exit 1
    otherwise is "changed"; exit 2 naming required arguments is "needs
    arguments" (reason: the text after that phrase); any other exit is
    "failed" (reason: the last non-empty line, or the exit code).
    """
    lines = _output_lines(stdout, stderr)
    last = _last_non_empty(lines)
    if code == 0:
        return "unchanged", ""
    if code == 1:
        if any(line.startswith("Traceback (most recent call last):")
               for line in lines):
            return "broke", last
        return "changed", last
    if code == 2:
        for line in lines:
            marker = "the following arguments are required:"
            if marker in line:
                return "needs arguments", line.split(marker, 1)[1].strip()
        return "failed", last or f"exit {code}"
    return "failed", last or f"exit {code}"


def scrub_text(text, tree, repo, python):
    """Replace absolute paths in a tail/reason with stable placeholders.

    The resolved tree becomes "$BASALT_REF", the resolved repo ".", the
    python path "$PY" and the resolved home directory "~". Longest path
    first, so a path that is a prefix of another is not half-replaced.
    """
    if not text:
        return text
    replacements = []
    for value, placeholder in (
        (tree, "$BASALT_REF"),
        (repo, "."),
        (python, "$PY"),
        (os.path.expanduser("~"), "~"),
    ):
        for candidate in {str(value), str(Path(value).resolve())}:
            replacements.append((candidate, placeholder))
    for path, placeholder in sorted(
        replacements, key=lambda pair: len(pair[0]), reverse=True
    ):
        if path:
            text = text.replace(path, placeholder)
    return text


def golden_timeout():
    """GOLDEN_TIMEOUT, overridden by a positive ENGINE_DELTA_TIMEOUT."""
    raw = os.environ.get("ENGINE_DELTA_TIMEOUT", "")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return GOLDEN_TIMEOUT
    return value if value > 0 else GOLDEN_TIMEOUT


def run_golden(script, python, repo, tree, gen_args=None):
    """Run one generator's --check and classify its result.

    Returns {"script", "result", "reason", "tail", "wrote"}: result is
    "unchanged", "changed", "broke", "needs arguments", "failed" or
    "not checkable"; tail holds the last lines of the output; wrote is
    the sorted list of repo paths whose status or content hash changed
    while the script ran, reported next to the exit result.
    """
    name = script.name
    try:
        text = script.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        scrubbed = scrub_text(str(exc), tree, repo, python)
        return {"script": name, "result": "failed", "reason": scrubbed,
                "tail": scrubbed, "wrote": []}
    if not is_checkable(text):
        return {"script": name, "result": "not checkable", "reason": "",
                "tail": "", "wrote": []}

    before = repo_snapshot(repo)
    env = dict(os.environ)
    env["BASALT_REF"] = str(tree)
    command = [python, "-B", "-I", str(script), "--check"]
    if gen_args:
        command.extend(gen_args)
    try:
        proc = subprocess.Popen(
            command,
            cwd=str(repo),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as exc:
        scrubbed = scrub_text(str(exc), tree, repo, python)
        return {"script": name, "result": "failed", "reason": scrubbed,
                "tail": scrubbed, "wrote": []}
    try:
        stdout, stderr = proc.communicate(timeout=golden_timeout())
    except subprocess.TimeoutExpired:
        # The generator leads its own process group, so killing the
        # group takes its children (grandchildren of this process) too.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            stdout, stderr = proc.communicate()
        except Exception:
            stdout, stderr = "", ""
        tail = scrub_text(tail_of(stdout, stderr), tree, repo, python)
        return {"script": name, "result": "failed", "reason": "timeout",
                "tail": f"timeout: {tail}", "wrote": wrote_since(before, repo)}
    code = proc.returncode

    tail = tail_of(stdout, stderr)
    result, reason = classify_golden(code, stdout, stderr)
    return {"script": name, "result": result,
            "reason": scrub_text(reason, tree, repo, python),
            "tail": scrub_text(tail, tree, repo, python),
            "wrote": wrote_since(before, repo)}


def parse_gen_args(values):
    """{script name: [argv, ...]} from --gen-args NAME=ARGS values.

    ARGS is split with shlex, so a quoted value stays one token. A value
    without "=" (or with an empty name) is a usage error.
    """
    parsed = {}
    for value in values or []:
        if "=" not in value:
            die(f"--gen-args needs NAME=ARGS: {value}")
        name, _, args_text = value.partition("=")
        if not name:
            die(f"--gen-args needs NAME=ARGS: {value}")
        tokens = []
        try:
            tokens = shlex.split(args_text)
        except ValueError as exc:
            die(f"--gen-args cannot be split: {value}: {exc}")
        parsed.setdefault(name, []).extend(tokens)
    return parsed


def run_goldens(fixtures_dir, python, repo, tree, gen_args=None):
    """Part 1 over every golden generator; a list of result dicts."""
    gen_args = gen_args or {}
    scripts = golden_scripts(fixtures_dir)
    for name in sorted(gen_args):
        if name not in {script.name for script in scripts}:
            die(f"--gen-args names an unknown script: {name}")
    results = []
    for script in scripts:
        results.append(
            run_golden(script, python, repo, tree,
                       gen_args=gen_args.get(script.name))
        )
    return results


# --------------------------------------------------------------------------
# Part 2: the classified serve/ diff
# --------------------------------------------------------------------------


def changed_entries(tree, old, new):
    """The serve/ diff as [{"status", "old", "new"}], in git's order.

    `old` is None for an addition and `new` is None for a deletion; a rename
    or a copy carries both paths.
    """
    out = git(tree, "diff", "--name-status", "-M", "-z", old, new, "--", "serve/")
    entries = []
    fields = out.split("\0")
    i = 0
    while i < len(fields):
        token = fields[i]
        i += 1
        if not token:
            continue
        status = token[0].upper()
        digits = token[1:]
        similarity = int(digits) if digits.isdigit() else None
        if status in ("R", "C"):
            old_path, new_path = fields[i], fields[i + 1]
            i += 2
            entries.append({"status": status, "old": old_path,
                            "new": new_path, "similarity": similarity})
        elif status == "D":
            entries.append({"status": status, "old": fields[i], "new": None,
                            "similarity": similarity})
            i += 1
        else:
            entries.append({"status": status, "old": None, "new": fields[i],
                            "similarity": similarity})
            i += 1
    return entries


def numstat_counts(tree, old, new):
    """{path: (added, deleted)} of the same diff; "-" counts become None.

    With -z a rename record is "added<TAB>deleted<TAB><NUL>old<NUL>new",
    so the destination is the second path field, never a {old => new}
    string to expand by hand.
    """
    out = git(tree, "diff", "--numstat", "-M", "-z", old, new, "--", "serve/")
    counts = {}
    fields = out.split("\0")
    i = 0
    while i < len(fields):
        header = fields[i]
        i += 1
        if not header:
            continue
        parts = header.split("\t")
        if len(parts) < 2:
            continue
        added = None if parts[0] == "-" else int(parts[0])
        deleted = None if parts[1] == "-" else int(parts[1])
        if len(parts) >= 3 and parts[2]:
            path = parts[2]
        else:
            path = fields[i + 1]
            i += 2
        counts[path] = (added, deleted)
    return counts


def engine_files(tree, rev):
    """Every *.py under serve/engine/ at rev, sorted."""
    out = git(tree, "ls-tree", "-r", "-z", "--name-only", rev, "--", ENGINE_DIR)
    return sorted(p for p in out.split("\0") if p.endswith(".py"))


def served_match(name, served):
    """The served name `name` matches: equal, or served + '_' prefix."""
    for candidate in sorted(served, key=len, reverse=True):
        if name == candidate or name.startswith(candidate + "_"):
            return candidate
    return None


def _model_module(path):
    """The dotted module of a serve/models/*.py path, or None."""
    if not path.startswith("serve/models/") or not path.endswith(".py"):
        return None
    rest = path[len("serve/models/"):-len(".py")]
    if rest.endswith("/__init__"):
        rest = rest[: -len("/__init__")]
    elif rest == "__init__":
        return "serve.models"
    return "serve.models." + rest.replace("/", ".")


def _model_imports(text):
    """serve.models.* modules imported by one file's source (ast)."""
    try:
        tree = ast.parse(text)
    except Exception:
        return set()
    deps = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("serve.models."):
                    deps.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "serve.models":
                for alias in node.names:
                    deps.add("serve.models." + alias.name)
            elif node.module.startswith("serve.models."):
                deps.add(node.module)
    return deps


def served_imports(tree, rev, served):
    """{changed-file path: served dialect} for files imported at NEW.

    Seeds are the serve/models/*.py files at NEW whose name matches a served
    dialect (exact stem or served + '_'); their serve.models imports are
    followed transitively, so a file pulled in only through another imported
    file is served by the original dialect.
    """
    if not served:
        return {}
    out = git(tree, "ls-tree", "-r", "-z", "--name-only", rev, "--", "serve/models/")
    paths = sorted(p for p in out.split("\0") if p.endswith(".py"))
    by_module = {}
    for path in paths:
        module = _model_module(path)
        if module:
            by_module[module] = path
    graph = {}
    seeds = {}
    for path in paths:
        name = rules.dialect_name(path)
        hit = served_match(name, served) if name else None
        if hit:
            seeds[path] = hit
        graph[path] = _model_imports(git(tree, "show", f"{rev}:{path}"))
    imported = {}
    queue = [(path, origin) for path, origin in seeds.items()]
    visited = set(queue)
    while queue:
        path, origin = queue.pop(0)
        for dep in sorted(graph.get(path, ())):
            target = by_module.get(dep)
            if not target or target in seeds or (target, origin) in visited:
                continue
            visited.add((target, origin))
            if target not in imported:
                imported[target] = origin
            queue.append((target, origin))
    return imported


def meaningful_lines(tree, rev, path):
    """The lines of a file that take part in the wire comparison.

    Each line is a (stripped line, wire words) pair: the words are the ones
    rules.file_wire_words computed for that physical line in this file, so a
    docstring line carries none but still counts in the multiset (a file whose
    only change is a docstring edit still shows as changed). Blank lines and
    lines whose stripped text starts with '#' are dropped, as before. Returns
    (pairs, fallback): fallback is True when the file would not tokenize and
    the hand scanner was used instead.
    """
    text = git(tree, "show", f"{rev}:{path}")
    words_by_line, fallback = rules.file_wire_words(text)
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line and not line.startswith("#"):
            out.append((line, words_by_line.get(number, set())))
    return out, fallback


def surplus(per_file, pool, same_path):
    """Distribute one side's lines over the other side's multiset.

    `per_file` maps a path to the Counter of its meaningful lines, `pool` is
    the Counter of the whole other side, and `same_path` maps a path to the
    Counter of THAT SAME path on the other side (empty when the path is new).
    Every file is first matched against its own same path, so a line a file
    already held is never charged to it and never lets another file claim it;
    only the leftovers are then matched against the rest of the pool, which is
    consumed as it goes, so a line a split moved between files is claimed once
    and never reported twice. Whatever is still left is that file's addition
    (or removal).
    """
    remaining = Counter(pool)
    matched = {}
    for path in sorted(per_file):
        counterpart = same_path.get(path) or Counter()
        took = {}
        for line, count in per_file[path].items():
            take = max(0, min(count, counterpart[line], remaining[line]))
            remaining[line] -= take
            if take:
                took[line] = take
        matched[path] = took
    out = {}
    for path in sorted(per_file):
        gained = []
        for line, count in per_file[path].items():
            leftover = count - matched[path].get(line, 0)
            take = max(0, min(leftover, remaining[line]))
            remaining[line] -= take
            if leftover - take > 0:
                gained.append((line, leftover - take))
        if gained:
            out[path] = gained
    return out


def file_data(tree, rev):
    """({path: [(line, words)]}, [fallback paths]) for every engine file at rev."""
    data = {}
    fallback = []
    for path in engine_files(tree, rev):
        pairs, fell_back = meaningful_lines(tree, rev, path)
        data[path] = pairs
        if fell_back:
            fallback.append(path)
    return data, fallback


def line_words(pairs):
    """{stripped line: union of its wire words} for one file's meaningful lines."""
    out = {}
    for line, words in pairs:
        out.setdefault(line, set()).update(words)
    return out


def wire_changes(tree, old, new, renames):
    """The move-aware line comparison of serve/engine/ at OLD and NEW.

    `renames` maps a destination path to its source path for the R entries of
    the diff, so a rename destination is matched against its source's lines
    first (a move is not an addition). Returns (added, removed, old_words,
    new_words, fallback): added and removed are {path: [(line, count)]} over
    the NEW and the OLD files; old_words and new_words map a path to
    {stripped line: wire words} for the word lookup; fallback is the sorted
    list of files that would not tokenize.
    """
    old_data, old_fallback = file_data(tree, old)
    new_data, new_fallback = file_data(tree, new)
    old_counts = {
        path: Counter(line for line, _ in pairs) for path, pairs in old_data.items()
    }
    new_counts = {
        path: Counter(line for line, _ in pairs) for path, pairs in new_data.items()
    }
    old_total = Counter()
    for counter in old_counts.values():
        old_total += counter
    new_total = Counter()
    for counter in new_counts.values():
        new_total += counter
    old_words = {path: line_words(pairs) for path, pairs in old_data.items()}
    new_words = {path: line_words(pairs) for path, pairs in new_data.items()}
    fallback = sorted(set(old_fallback) | set(new_fallback))
    reverse = {source: dest for dest, source in renames.items()}
    new_same = {p: old_counts.get(renames.get(p, p)) for p in new_counts}
    old_same = {p: new_counts.get(reverse.get(p, p)) for p in old_counts}
    return (
        surplus(new_counts, old_total, new_same),
        surplus(old_counts, new_total, old_same),
        old_words,
        new_words,
        fallback,
    )


def word_changes(added, removed, old_words, new_words):
    """{path: {"words": [...], "lines": [...]}} for the wire-word changes.

    Only the changed lines that carry a wire word count: a line with no upper
    -case token and no `:word` inside its literals is not a protocol change.
    The words are the ones rules.file_wire_words computed for the line in its
    own file, so a docstring line (no words) never counts at all -- its words
    are prose, not protocol, however upper-case they look.
    """
    out = {}
    for path, gained in added.items():
        for line, _count in gained:
            words = new_words.get(path, {}).get(line)
            if words:
                entry = out.setdefault(path, {"words": set(), "lines": []})
                entry["words"] |= words
                entry["lines"].append(f"+{line}")
    for path, lost in removed.items():
        for line, _count in lost:
            words = old_words.get(path, {}).get(line)
            if words:
                entry = out.setdefault(path, {"words": set(), "lines": []})
                entry["words"] |= words
                entry["lines"].append(f"-{line}")
    for entry in out.values():
        entry["words"] = sorted(entry["words"])
    return out


# --------------------------------------------------------------------------
# Part 3: changed Python symbols (EU9 B2)
# --------------------------------------------------------------------------


def _is_docstring(node):
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _strip_docstrings(node):
    """A copy of `node` with every def/class/module docstring removed.

    Only a leading string statement of a Module, FunctionDef,
    AsyncFunctionDef or ClassDef is a docstring. A leading string in an
    if/for/while/try/with (or else/except/finally) body is ordinary body
    and is kept, so changing it changes the hash. Removing docstrings,
    together with ast.dump(include_attributes=False), makes a
    docstring/comment/blank-line/line-number/reformat-only edit hash the
    same. Comments and blank lines never reach the AST at all.
    """
    node = copy.deepcopy(node)
    for child in ast.walk(node):
        if isinstance(
            child,
            (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
        ):
            if child.body and _is_docstring(child.body[0]):
                del child.body[0]
    return node


def _symbol_hash(node):
    if isinstance(node, ast.ClassDef):
        # A class hash covers decorators, bases, keywords and non-def
        # body statements, plus the ordered list of method names -- not
        # method bodies (each method is its own symbol). Replace every
        # direct method with a name-only placeholder, recursively for
        # nested classes in non-def statements.
        node = _strip_docstrings(node)
        for child in ast.walk(node):
            if isinstance(child, ast.ClassDef):
                child.body = [
                    ast.parse(f"def {stmt.name}():\n    pass").body[0]
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else stmt
                    for stmt in child.body
                ]
        dumped = ast.dump(node, include_attributes=False)
    else:
        dumped = ast.dump(_strip_docstrings(node), include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()


def symbols_from_source(path, source):
    """([{"name", "path", "hash"}], unparsable-or-None) for one file.

    `source` is str or raw bytes: bytes go to ast.parse directly, which
    honours a coding cookie. Top-level functions and classes, plus direct
    methods as Class.method. Nested functions/classes are not symbols of
    their own; their bodies are part of the enclosing node's hash. A
    hashing error after a successful parse is reported as unparsable for
    the whole file, never raised.
    """
    try:
        tree = ast.parse(source)
    except Exception as exc:
        return [], {"path": path, "error": str(exc)}
    try:
        symbols = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(
                    {"name": node.name, "path": path,
                     "hash": _symbol_hash(node)}
                )
            elif isinstance(node, ast.ClassDef):
                symbols.append(
                    {"name": node.name, "path": path,
                     "hash": _symbol_hash(node)}
                )
                for child in node.body:
                    if isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        symbols.append(
                            {"name": f"{node.name}.{child.name}",
                             "path": path, "hash": _symbol_hash(child)}
                        )
    except Exception as exc:
        return [], {"path": path, "error": str(exc)}
    return symbols, None


def serve_py_files(tree, rev):
    """(sorted *.py paths, unparsable entries) for serve/ at rev.

    `git ls-tree -z` is read as bytes and decoded with surrogateescape, so
    a non-UTF-8 name is detected instead of crashing the decode; such a
    name is skipped and listed as unparsable (its display path uses
    replacement characters, so JSON/markdown stay writable). Ignored
    rules (serve/tests/*, serve/web/*) are excluded as before.
    """
    raw, error = _run_git_bytes(
        tree, "ls-tree", "-r", "-z", "--name-only", rev, "--", "serve/")
    if error is not None:
        die(error)
    paths, skipped = [], []
    for raw_name in raw.split(b"\0"):
        if not raw_name:
            continue
        name = raw_name.decode("utf-8", errors="surrogateescape")
        if any("\udc80" <= char <= "\udcff" for char in name):
            skipped.append({
                "path": name.encode("utf-8", errors="surrogateescape")
                .decode("utf-8", errors="replace"),
                "rev": rev,
                "error": "non-UTF-8 file name in ls-tree output",
            })
            continue
        if name.endswith(".py") and rules.classify(name) != rules.IGNORED:
            paths.append(name)
    return sorted(paths), skipped


def symbol_table(tree, rev):
    """(symbol entries, unparsable entries) for serve/**/*.py at rev.

    Each blob is fetched with the raw-bytes helper that never calls die():
    a failed `git show` (a gitlink, a missing object) becomes an
    unparsable row carrying the git error, and the run continues.
    """
    entries = []
    paths, unparsable = serve_py_files(tree, rev)
    for path in paths:
        raw, error = _run_git_bytes(tree, "show", f"{rev}:{path}")
        if error is not None:
            unparsable.append({"path": path, "rev": rev, "error": error})
            continue
        try:
            found, bad = symbols_from_source(path, raw)
        except Exception as exc:  # pragma: no cover - symbols_from_source catches
            unparsable.append({"path": path, "rev": rev, "error": str(exc)})
            continue
        if bad is not None:
            bad["rev"] = rev
            unparsable.append(bad)
        else:
            entries.extend(found)
    return entries, unparsable


def _symbol_row(name, old_path, new_path):
    return {"name": name, "old_path": old_path, "new_path": new_path}


def diff_symbols(old_entries, new_entries):
    """Move-aware delta of two symbol tables.

    Matching, in order: (1) by (name, path) -- same hash unchanged,
    different hash changed; (2) by (name, hash) when exactly one old and
    one new remain and the paths differ -- moved; (3) by name when exactly
    one old and one new remain -- changed (moved too). Anything left is
    removed (old only) or added (new only), reported by full path::Name
    so a duplicated name is never paired by guesswork.
    """
    changed, moved, added, removed = [], [], [], []
    old_left = list(range(len(old_entries)))
    new_left = list(range(len(new_entries)))

    old_by_key = {}
    for i in old_left:
        old_by_key.setdefault(
            (old_entries[i]["name"], old_entries[i]["path"]), []).append(i)
    new_by_key = {}
    for i in new_left:
        new_by_key.setdefault(
            (new_entries[i]["name"], new_entries[i]["path"]), []).append(i)
    for key in sorted(set(old_by_key) & set(new_by_key)):
        # Groups are in source order. Pair identical hashes first (each
        # old takes the first still-unpaired new with the same hash), then
        # pair the rest by source order -- never by hash order.
        old_group = list(old_by_key[key])
        new_group = list(new_by_key[key])
        pairs = []
        for old_i in list(old_group):
            for new_i in list(new_group):
                if new_entries[new_i]["hash"] == old_entries[old_i]["hash"]:
                    pairs.append((old_i, new_i))
                    old_group.remove(old_i)
                    new_group.remove(new_i)
                    break
        pairs.extend(zip(old_group, new_group))
        for old_i, new_i in pairs:
            old_left.remove(old_i)
            new_left.remove(new_i)
            if old_entries[old_i]["hash"] != new_entries[new_i]["hash"]:
                changed.append(_symbol_row(
                    key[0], key[1], key[1]))

    def remaining_groups(keyfn):
        old_groups, new_groups = {}, {}
        for i in old_left:
            old_groups.setdefault(keyfn(old_entries[i]), []).append(i)
        for i in new_left:
            new_groups.setdefault(keyfn(new_entries[i]), []).append(i)
        return old_groups, new_groups

    old_groups, new_groups = remaining_groups(
        lambda e: (e["name"], e["hash"]))
    for key in sorted(set(old_groups) & set(new_groups)):
        if len(old_groups[key]) == 1 and len(new_groups[key]) == 1:
            old_i, new_i = old_groups[key][0], new_groups[key][0]
            if old_entries[old_i]["path"] != new_entries[new_i]["path"]:
                old_left.remove(old_i)
                new_left.remove(new_i)
                moved.append(_symbol_row(
                    key[0], old_entries[old_i]["path"],
                    new_entries[new_i]["path"]))

    old_groups, new_groups = remaining_groups(lambda e: e["name"])
    for key in sorted(set(old_groups) & set(new_groups)):
        if len(old_groups[key]) == 1 and len(new_groups[key]) == 1:
            old_i, new_i = old_groups[key][0], new_groups[key][0]
            if old_entries[old_i]["path"] != new_entries[new_i]["path"]:
                old_left.remove(old_i)
                new_left.remove(new_i)
                changed.append(_symbol_row(
                    key, old_entries[old_i]["path"],
                    new_entries[new_i]["path"]))

    for i in old_left:
        removed.append(_symbol_row(old_entries[i]["name"],
                                   old_entries[i]["path"], None))
    for i in new_left:
        added.append(_symbol_row(new_entries[i]["name"], None,
                                 new_entries[i]["path"]))
    for rows in (changed, moved, added, removed):
        rows.sort(key=lambda r: (r["name"], r["old_path"] or "",
                                 r["new_path"] or ""))
    return {"changed": changed, "moved": moved, "added": added,
            "removed": removed}


def load_manifest(pin_path, explicit=False):
    """{stem: {"python": [...], "rust": [...]}} from a basalt-ref.toml.

    A missing python/rust key is an empty list, never an error. The
    default pin path missing stays empty owners; an explicitly given
    --pin-file that does not exist, cannot be read, is not UTF-8 or does
    not parse is a one-line exit 2.
    """
    path = Path(pin_path)
    if not path.is_file():
        if explicit:
            die(f"--pin-file does not exist: {path}")
        return {}
    try:
        raw = path.read_bytes()
    except OSError as exc:
        die(f"--pin-file cannot be read: {path}: {exc}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        die(f"--pin-file is not valid UTF-8: {path}: {exc}")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        die(f"--pin-file is not valid TOML: {path}: {exc}")
    goldens = data.get("goldens") if isinstance(data, dict) else None
    manifest = {}
    if not isinstance(goldens, dict):
        return manifest
    for stem, entry in goldens.items():
        if not isinstance(entry, dict):
            continue
        def _strings(key):
            value = entry.get(key)
            return [item for item in value
                    if isinstance(item, str)] if isinstance(value, list) else []
        manifest[stem] = {"python": _strings("python"),
                          "rust": _strings("rust")}
    return manifest


def _owner_maps(manifest):
    """(exact, by_name) owner maps: key -> {"goldens": set, "rust": set}.

    by_name (the fallback for a symbol whose path changed) is built only
    for a name that belongs to exactly one manifest path; a name claimed
    from two or more distinct paths has no by_name entry, so an owner is
    never guessed between paths. Exact (path, name) entries are always
    built.
    """
    exact = {}

    def add(table, key, stem, rust):
        slot = table.setdefault(key, {"goldens": set(), "rust": set()})
        slot["goldens"].add(stem)
        slot["rust"].update(rust)

    paths_by_name = {}
    specs_by_name = {}
    for stem, entry in manifest.items():
        for spec in entry["python"]:
            if "::" not in spec:
                continue
            path, name = spec.split("::", 1)
            add(exact, (path, name), stem, entry["rust"])
            paths_by_name.setdefault(name, set()).add(path)
            specs_by_name.setdefault(name, []).append((stem, entry["rust"]))
    by_name = {}
    for name, paths in paths_by_name.items():
        if len(paths) != 1:
            continue
        for stem, rust in specs_by_name[name]:
            add(by_name, name, stem, rust)
    return exact, by_name


def _owners_for(row, kind, exact, by_name):
    """(goldens, rust) for one delta row, sorted.

    Changed/removed/moved match by name AND the OLD path (a manifest is
    written against the old pin); a moved symbol also matches by name
    alone, since its path changed. Added symbols match by new path only.
    """
    if kind == "added":
        slot = exact.get((row["new_path"], row["name"]))
    elif row["old_path"]:
        slot = exact.get((row["old_path"], row["name"]))
        if slot is None and row["new_path"] and row["new_path"] != row["old_path"]:
            slot = by_name.get(row["name"])
    else:
        slot = None
    if not slot:
        return [], []
    return sorted(slot["goldens"]), sorted(slot["rust"])


def symbol_delta(tree, old, new, pin_path, pin_explicit=False):
    """The "symbols" report value: delta enriched with golden/Rust owners.

    A path that is unparsable at either ref is dropped from BOTH tables:
    its symbols are neither removed (old-only) nor added (new-only), and
    it appears only under "unparsable", once per failing ref.
    """
    old_entries, old_bad = symbol_table(tree, old)
    new_entries, new_bad = symbol_table(tree, new)
    bad_paths = {entry["path"] for entry in old_bad + new_bad}
    old_entries = [e for e in old_entries if e["path"] not in bad_paths]
    new_entries = [e for e in new_entries if e["path"] not in bad_paths]
    delta = diff_symbols(old_entries, new_entries)
    exact, by_name = _owner_maps(load_manifest(pin_path, explicit=pin_explicit))
    for kind in ("changed", "moved", "added", "removed"):
        for row in delta[kind]:
            goldens, rust = _owners_for(row, kind, exact, by_name)
            row["goldens"], row["rust"] = goldens, rust
    unparsable = []
    for entry in sorted(old_bad + new_bad,
                        key=lambda e: (e["path"], e["rev"])):
        unparsable.append({
            "name": "",
            "path": entry["path"],
            "rev": entry["rev"],
            "error": entry["error"],
            "old_path": entry["path"] if entry["rev"] == old else None,
            "new_path": entry["path"] if entry["rev"] == new else None,
            "goldens": [],
            "rust": [],
        })
    delta["unparsable"] = unparsable
    return delta


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------


def build_report(tree, args, old, new):
    """Every section of the report as one dict, the JSON's shape."""
    served = {name.strip() for name in args.served.split(",") if name.strip()}
    entries = changed_entries(tree, old, new)
    counts = numstat_counts(tree, old, new)
    renames = {
        entry["new"]: entry["old"]
        for entry in entries
        if entry["status"] == "R" and entry["old"] and entry["new"]
    }
    added, removed, old_words, new_words, fallback = wire_changes(
        tree, old, new, renames
    )
    changes = word_changes(added, removed, old_words, new_words)

    report = {
        "old": args.old,
        "new": args.new,
        "old_commit": old,
        "new_commit": new,
        "commits": int(
            git(tree, "rev-list", "--count", f"{old}..{new}").strip() or 0
        ),
        "must_port": [],
        "goldens": [],
        "goldens_skipped": bool(args.skip_goldens),
        "shared": [],
        "dialect_served": [],
        "dialect_not_served": [],
        "moved": [],
        "ignored": {},
        "fallback_scan": fallback,
        "symbols": {},
    }
    pin_path = getattr(args, "pin_file", None) or str(
        Path(getattr(args, "repo", DEFAULT_REPO)) / "tools" / "basalt-ref.toml"
    )
    report["symbols"] = symbol_delta(
        tree, old, new, pin_path,
        pin_explicit=bool(getattr(args, "pin_file_explicit", False)),
    )
    if not args.skip_goldens:
        report["goldens"] = run_goldens(
            Path(args.fixtures_dir), args.python, Path(args.repo), tree,
            gen_args=parse_gen_args(getattr(args, "gen_args", [])),
        )

    imported_by = served_imports(tree, new, served)
    seen = set()
    for entry in entries:
        path = entry["new"] or entry["old"]
        found = rules.match(path)
        if found is None:
            continue
        glob, klass = found
        if klass == rules.IGNORED:
            report["ignored"][glob] = report["ignored"].get(glob, 0) + 1
            continue
        status = entry["status"]
        if klass == rules.DIALECT:
            dialect = rules.dialect_name(path)
            row = {
                "file": path,
                "status": status,
                "dialect": dialect,
            }
            if served_match(dialect, served) if dialect else None:
                target = "dialect_served"
            elif path in imported_by:
                row["imported_by"] = imported_by[path]
                target = "dialect_served"
            else:
                target = "dialect_not_served"
            report[target].append(row)
            continue
        if klass == rules.WIRE:
            wire_entry(entry, added, removed, changes, report, seen,
                       tree, old, new, counts)
            continue
        added_count, deleted_count = counts.get(path, (None, None))
        report["shared"].append(
            {"file": path, "status": status, "added": added_count,
             "deleted": deleted_count, "note": ""}
        )

    # Never silently drop a file the multiset gave lines to but no diff entry
    # covered: it gets its own row (a task if it carries a wire word).
    for path in sorted(set(added) | set(removed) | set(changes)):
        if path in seen:
            continue
        seen.add(path)
        if path in changes:
            report["must_port"].append(
                {
                    "file": path,
                    "words": changes[path]["words"],
                    "lines": changes[path]["lines"][:3],
                }
            )
        else:
            report["shared"].append(
                {"file": path, "status": "M", "added": None,
                 "deleted": None, "note": SERVED_NOTE}
            )

    for key in ("shared", "dialect_served", "dialect_not_served", "moved"):
        report[key].sort(key=lambda row: row["file"])
    report["must_port"].sort(key=lambda row: row["file"])
    return report


def own_diff_wire_words(tree, old, new, path):
    """(sorted words, example lines) from one non-.py file's own -U0 diff.

    Non-.py wire files are not in the .py line multiset, so each changed
    line (+/-) of `git diff -U0 OLD NEW -- <path>` is scanned with the
    fallback scanner over the whole changed line.
    """
    out = git(tree, "diff", "-U0", old, new, "--", path)
    words = set()
    lines = []
    for line in out.splitlines():
        if not line or line[0] not in "+-" or line.startswith(("+++", "---")):
            continue
        content = line[1:]
        found = rules.fallback_wire_words(content)
        if found:
            words.update(found)
            lines.append(f"{line[0]}{content.strip()}")
    return sorted(words), lines


def non_py_wire_entry(entry, report, seen, tree, old, new, counts):
    """Classify one non-.py wire file from its own diff.

    Only an R entry at 100% similarity is a moved, unchanged file; every
    other M/A/D (and R below 100%) is decided by the wire words on its own
    changed lines: any word is a must-port (a D is a removal), none is shared.
    """
    status = entry["status"]
    new_path = entry["new"]
    old_path = entry["old"]
    path = new_path or old_path
    seen.add(path)
    if old_path and old_path != path:
        seen.add(old_path)
    if status == "R" and entry.get("similarity") == 100:
        report["moved"].append({"file": new_path, "old": old_path})
        return
    words, lines = own_diff_wire_words(tree, old, new, path)
    if words:
        row = {"file": path, "words": words, "lines": lines[:3]}
        if status == "D":
            row["removal"] = True
        report["must_port"].append(row)
        return
    added_count, deleted_count = counts.get(path, (None, None))
    report["shared"].append(
        {"file": path, "status": status, "added": added_count,
         "deleted": deleted_count, "note": SERVED_NOTE}
    )


def wire_entry(entry, added, removed, changes, report, seen, tree, old, new,
               counts):
    """Classify one wire-class diff entry: must-port, shared or a pure move.

    A rename (R) is ONE task for the destination path, with the old path's
    removed wire-word lines folded into that task's evidence; the old path is
    never a task of its own. A deletion (D) whose removed lines carry a wire
    word is a task marked as a removal ("port removal of <file>"). Otherwise a
    file whose changed lines carry a wire word is a must-port; one whose
    changed lines carry none is "shared behaviour"; one with no changed line at
    all moved.
    """
    status = entry["status"]
    new_path = entry["new"]
    old_path = entry["old"]
    if not (new_path or old_path or "").endswith(".py"):
        non_py_wire_entry(entry, report, seen, tree, old, new, counts)
        return
    if status == "R":
        wire_rename(new_path, old_path, added, removed, changes, report,
                    seen, counts)
        return
    sides = [path for path in (new_path, old_path) if path]
    changed = [path for path in sides if path in changes]
    for path in changed:
        if path in seen:
            continue
        seen.add(path)
        row = {
            "file": path,
            "words": changes[path]["words"],
            "lines": changes[path]["lines"][:3],
        }
        if status == "D":
            row["removal"] = True
        report["must_port"].append(row)
    if changed:
        return
    touched = [path for path in sides if path in added or path in removed]
    if touched:
        path = touched[0]
        if path in seen:
            return
        seen.add(path)
        added_count, deleted_count = counts.get(path, (None, None))
        report["shared"].append(
            {
                "file": path,
                "status": status,
                "added": added_count,
                "deleted": deleted_count,
                "note": SERVED_NOTE,
            }
        )
        return
    moved = new_path or old_path
    if moved in seen:
        return
    seen.add(moved)
    report["moved"].append({"file": moved, "old": old_path})


def wire_rename(new_path, old_path, added, removed, changes, report, seen,
                counts):
    """One task for a rename's destination; the old path is never a task.

    The old path's removed wire-word lines are folded into the destination's
    evidence. A rename with no wire-word change but changed lines is shared
    (with its numstat counts); one with no changed line at all is a pure move.
    """
    if new_path in seen:
        return
    seen.add(new_path)
    if old_path:
        seen.add(old_path)
    words = set()
    lines = []
    for path in (new_path, old_path):
        if path and path in changes:
            words.update(changes[path]["words"])
            lines.extend(changes[path]["lines"])
    if words:
        report["must_port"].append(
            {"file": new_path, "words": sorted(words), "lines": lines[:3]}
        )
    elif new_path in added or new_path in removed or old_path in added \
            or old_path in removed:
        added_count, deleted_count = counts.get(new_path, (None, None))
        report["shared"].append(
            {"file": new_path, "status": "R", "added": added_count,
             "deleted": deleted_count, "note": SERVED_NOTE}
        )
    else:
        report["moved"].append({"file": new_path, "old": old_path})


def render_markdown(report):
    """The markdown report as one string (revisions and commits only)."""
    header = (
        f"old {short(report['old_commit'])} (`{report['old']}`), new "
        f"{short(report['new_commit'])} (`{report['new']}`); "
        f"{report['commits']} commits in the range."
    )
    out = [
        f"# Engine delta: {report['old']} -> {report['new']}",
        "",
        header,
        "",
    ]
    section(out, "Must port before use (wire/protocol)", must_port_lines(report))
    section(out, "Changed Python symbols", symbol_lines(report))
    section(out, "Changed goldens", golden_lines(report))
    section(
        out,
        "Broken generators (the reference API they call changed: "
        "port the generator)",
        broken_lines(report),
    )
    section(out, "Port soon (shared behaviour)", shared_lines(report))
    section(out, "Port for served models (dialect)",
            dialect_lines(report["dialect_served"]))
    section(out, "Not served (dialect)", dialect_lines(report["dialect_not_served"]))
    section(out, "Moved, no change", moved_lines(report))
    golden_table(out, report)
    section(out, "Ignored", ignored_lines(report))
    if report.get("fallback_scan"):
        section(out, "Scanned without the Python tokenizer",
                [f"- scanned without the Python tokenizer: {path}"
                 for path in report["fallback_scan"]])
    return "\n".join(out).rstrip("\n") + "\n"


def short(commit):
    return commit[:7]


def section(out, title, lines):
    out.append(f"## {title}")
    out.append("")
    out.extend(lines if lines else ["none"])
    out.append("")


def must_port_lines(report):
    lines = []
    for row in report["must_port"]:
        words = ", ".join(row["words"])
        examples = "; ".join(row["lines"])
        verb = "port removal of" if row.get("removal") else "port"
        lines.append(
            f"- [ ] TASK: {verb} {row['file']}: wire words {words}; "
            f"e.g. `{examples}`"
        )
    return lines


def symbol_lines(report):
    symbols = report.get("symbols") or {}
    lines = []
    for kind in ("changed", "removed", "moved"):
        for row in symbols.get(kind, []):
            path = row["new_path"] or row["old_path"]
            if kind == "changed" and row["old_path"] and row["new_path"] \
                    and row["old_path"] != row["new_path"]:
                label = f"(changed, moved from {row['old_path']})"
            elif kind == "moved":
                label = f"(moved from {row['old_path']})"
            else:
                label = f"({kind})"
            line = f"- [ ] {path}::{row['name']} {label}"
            if row.get("goldens"):
                line += f" — goldens: {', '.join(row['goldens'])}"
                if row.get("rust"):
                    line += f" — rust: {', '.join(row['rust'])}"
            else:
                line += " — no golden covers it"
            lines.append(line)
    added = symbols.get("added", [])
    if added:
        lines.append(
            "Added: " + ", ".join(
                f"{row['new_path']}::{row['name']}" for row in added)
        )
    unparsable = symbols.get("unparsable", [])
    if unparsable:
        lines.append(
            "Unparsable: " + ", ".join(
                f"{entry['path']} ({entry['error']})" for entry in unparsable)
        )
    return lines


def _golden_tail(lines, row):
    if row.get("tail"):
        lines.append("")
        lines.extend(f"    {line}" for line in row["tail"].splitlines())
        lines.append("")


def _with_wrote(line, row):
    if row.get("wrote"):
        line += f" (wrote: {', '.join(row['wrote'])})"
    return line


def golden_lines(report):
    lines = []
    for row in report["goldens"]:
        if row["result"] not in ("changed", "failed", "needs arguments") \
                and not row.get("wrote"):
            continue
        if row["result"] == "needs arguments":
            reason = row.get("reason", "")
            if reason:
                line = (
                    f"- {row['script']}: needs arguments: {reason} "
                    f'(pass with --gen-args {row["script"]}="{reason} ...")'
                )
            else:
                line = f"- {row['script']}: needs arguments"
        else:
            line = f"- {row['script']}: {row['result']}"
        lines.append(_with_wrote(line, row))
        _golden_tail(lines, row)
    return lines


def broken_lines(report):
    lines = []
    for row in report["goldens"]:
        if row["result"] != "broke":
            continue
        if row.get("reason"):
            line = f"- {row['script']}: broke ({row['reason']})"
        else:
            line = f"- {row['script']}: broke"
        lines.append(_with_wrote(line, row))
        _golden_tail(lines, row)
    return lines


def shared_lines(report):
    lines = []
    for row in report["shared"]:
        if row["note"]:
            lines.append(f"- {row['file']} {row['status']} ({row['note']})")
        else:
            lines.append(
                f"- {row['file']} {row['status']} "
                f"(+{row['added']} -{row['deleted']})"
            )
    return lines


def dialect_lines(rows):
    lines = []
    for row in rows:
        line = f"- {row['file']} {row['status']} (dialect {row['dialect']}"
        if row.get("imported_by"):
            line += f" (imported by {row['imported_by']})"
        lines.append(line + ")")
    return lines


def moved_lines(report):
    lines = []
    for row in report["moved"]:
        if row["old"] and row["old"] != row["file"]:
            lines.append(f"- {row['file']} (was {row['old']})")
        else:
            lines.append(f"- {row['file']}")
    return lines


def golden_table(out, report):
    out.append("## Golden generators")
    out.append("")
    if report.get("goldens_skipped"):
        out.append("skipped")
        out.append("")
        return
    if not report["goldens"]:
        out.append("none")
        out.append("")
        return
    out.append("| script | result | reason | wrote |")
    out.append("| --- | --- | --- | --- |")
    for row in report["goldens"]:
        out.append(
            f"| {row['script']} | {row['result']} | {row.get('reason', '')} | "
            f"{', '.join(row.get('wrote', []))} |"
        )
    out.append("")


def ignored_lines(report):
    return [
        f"- {glob}: {count} files"
        for glob, count in sorted(report["ignored"].items())
    ]


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="engine_delta.py",
        description="Report what changed between two Basalt engine versions.",
    )
    parser.add_argument("--tree", required=True, help="the Basalt checkout")
    parser.add_argument("--old", required=True, help="the old revision")
    parser.add_argument("--new", required=True, help="the new revision")
    parser.add_argument("--served", default="", help="comma-separated dialects")
    parser.add_argument("--python", default=None,
                        help="the golden generator's interpreter")
    parser.add_argument("--fixtures-dir", default=None,
                        help="where the golden generators live")
    parser.add_argument("--repo", default=None, help="the Flowtilla repo root")
    parser.add_argument("--pin-file", dest="pin_file", default=None,
                        help="the basalt-ref.toml with python/rust owners; "
                             "default <repo>/tools/basalt-ref.toml")
    parser.add_argument("--skip-goldens", action="store_true",
                        help="skip the golden re-check")
    parser.add_argument("--gen-args", dest="gen_args", action="append",
                        default=[],
                        help="NAME=ARGS appended after --check for one "
                             "generator (NAME is its file name; repeatable)")
    parser.add_argument("--out", required=True, help="the markdown report")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="write the same data as JSON here")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    tree = Path(args.tree).resolve()
    if not tree.is_dir():
        die(f"--tree is not a directory: {args.tree}")
    args.repo = (
        str(Path(args.repo).resolve()) if args.repo else str(DEFAULT_REPO)
    )
    args.fixtures_dir = (
        str(Path(args.fixtures_dir).resolve())
        if args.fixtures_dir
        else str(Path(args.repo) / "tools")
    )
    args.python = (
        str(Path(args.python).resolve())
        if args.python
        else str(tree / ".venv" / "bin" / "python")
    )
    args.pin_file_explicit = bool(args.pin_file)
    args.pin_file = (
        str(Path(args.pin_file).resolve())
        if args.pin_file
        else str(Path(args.repo) / "tools" / "basalt-ref.toml")
    )

    old = resolve(tree, args.old)
    new = resolve(tree, args.new)
    if not args.skip_goldens:
        head = git(tree, "rev-parse", "HEAD").strip()
        if head != new:
            die(f"the goldens must run on a checkout of {args.new} "
                f"({short(new)}); the tree is at {short(head)}")

    report = build_report(tree, args, old, new)
    markdown = render_markdown(report)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")
    if args.json_path:
        json_path = Path(args.json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(report, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())