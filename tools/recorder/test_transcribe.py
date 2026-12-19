"""Tests for tools/recorder/transcribe.py.

They run the reference's Python service in-process, so they need the checkout named by
BASALT_REF. Without it every test is skipped, with a visible reason. Each test writes its
own records and --out into a tempfile.mkdtemp() directory (outside the repository) and runs
transcribe.py as a subprocess with the reference's interpreter.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BASALT_REF = os.environ.get("BASALT_REF")
HERE = Path(__file__).resolve().parent
TRANSCRIBE = str(HERE / "transcribe.py")
PY = str(Path(BASALT_REF) / ".venv" / "bin" / "python") if BASALT_REF else sys.executable
SKIP_REASON = "BASALT_REF not set: these tests run the Python reference"

GENERATION = ("GEN ", "BGEN ", "SGEN ")


def gen_max_news(engine_stdin):
    """The max-token value of every generate command line in the engine's stdin."""
    out = []
    for line in engine_stdin.splitlines():
        if line.startswith(GENERATION):
            fields = line.split()
            try:
                out.append(int(fields[2] if fields[0] in ("BGEN", "SGEN") else fields[1]))
            except (IndexError, ValueError):
                pass
    return out


def gen_prompt_ids(engine_stdin):
    """The prompt token ids of every generate command line in the engine's stdin."""
    out = []
    for line in engine_stdin.splitlines():
        if line.startswith(GENERATION):
            fields = line.split()
            try:
                out.append([int(t) for t in fields[-1].split(",")])
            except (IndexError, ValueError):
                pass
    return out


def has_run(ids_lists, run):
    """Whether any id list holds `run` as a consecutive run of ids."""
    n = len(run)
    return any(ids[i:i + n] == run for ids in ids_lists for i in range(len(ids) - n + 1))


def word_ids(word):
    """A word's ids under the ByteTokenizer: one id per UTF-8 byte."""
    return list(word.encode("utf-8"))


def record(rid, method, path, body):
    return {
        "v": 1,
        "id": rid,
        "start": "2026-01-01T00:00:00.000Z",
        "method": method,
        "path": path,
        "req_headers": [["content-type", "application/json"]],
        "req_body": body,
        "req_body_b64": False,
        "status": 200,
        "resp_headers": [],
        "chunks": [],
        "end_ms": 0,
        "error": None,
    }


def chat_body(text, max_tokens, stream=False):
    return json.dumps({"model": "basalt", "messages": [{"role": "user", "content": text}],
                       "max_tokens": max_tokens, "stream": stream})


def run_transcribe(records, slots=1, drop_ref=False):
    """Write `records`, run transcribe.py over them, and return (CompletedProcess, out_path)."""
    work = tempfile.mkdtemp()
    rec_file = os.path.join(work, "records.jsonl")
    out_path = os.path.join(work, "transcripts.jsonl")
    with open(rec_file, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    env = dict(os.environ)
    if drop_ref:
        env.pop("BASALT_REF", None)
    proc = subprocess.run(
        [PY, "-I", TRANSCRIBE, "--records", rec_file, "--out", out_path, "--slots", str(slots)],
        capture_output=True, text=True, env=env,
    )
    return proc, out_path


def read_rows(out_path):
    with open(out_path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@unittest.skipUnless(BASALT_REF, SKIP_REASON)
class TestTranscribe(unittest.TestCase):

    def test_three_records(self):
        records = [
            record("a1", "POST", "/v1/chat/completions", chat_body("hello", 16, False)),
            record("a2", "POST", "/v1/chat/completions", chat_body("world", 16, True)),
            record("a3", "GET", "/v1/models", ""),
        ]
        proc, out_path = run_transcribe(records)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = read_rows(out_path)
        self.assertEqual(len(rows), 3)
        for row in rows[:2]:
            self.assertEqual(row["status"], 200)
            self.assertTrue(row["engine_stdin"])
            self.assertTrue(gen_max_news(row["engine_stdin"]))
        self.assertEqual(rows[2].get("skipped"), "no engine")

    def test_each_row_only_its_own_commands(self):
        records = [
            record("b1", "POST", "/v1/chat/completions", chat_body("alpha", 16)),
            record("b2", "POST", "/v1/chat/completions", chat_body("bravo", 32)),
        ]
        proc, out_path = run_transcribe(records)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = read_rows(out_path)
        self.assertEqual(len(rows), 2)
        alpha, bravo = word_ids("alpha"), word_ids("bravo")
        b1, b2 = gen_prompt_ids(rows[0]["engine_stdin"]), gen_prompt_ids(rows[1]["engine_stdin"])
        self.assertTrue(b1, "row b1 has no generate command")
        self.assertTrue(b2, "row b2 has no generate command")
        self.assertTrue(has_run(b1, alpha), "row b1 carries no command with alpha's prompt ids")
        self.assertFalse(has_run(b1, bravo), "row b1 carries a command with bravo's prompt ids")
        self.assertTrue(has_run(b2, bravo), "row b2 carries no command with bravo's prompt ids")
        self.assertFalse(has_run(b2, alpha), "row b2 carries a command with alpha's prompt ids")

    def test_out_inside_git_refused(self):
        repo = tempfile.mkdtemp()
        subprocess.run(["git", "init", repo], capture_output=True, check=True)
        rec_file = os.path.join(repo, "records.jsonl")
        with open(rec_file, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(record("c1", "POST", "/v1/chat/completions", chat_body("hi", 8))) + "\n")
        out_path = os.path.join(repo, "transcripts.jsonl")
        proc = subprocess.run([PY, "-I", TRANSCRIBE, "--records", rec_file, "--out", out_path],
                              capture_output=True, text=True, env=dict(os.environ))
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(os.path.exists(out_path))

    def test_out_file_is_mode_0600(self):
        proc, out_path = run_transcribe(
            [record("c2", "POST", "/v1/chat/completions", chat_body("hi", 8))])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(os.stat(out_path).st_mode & 0o777, 0o600)

    def test_out_symlink_refused_without_writing_target(self):
        work = tempfile.mkdtemp()
        rec_file = os.path.join(work, "records.jsonl")
        with open(rec_file, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(record("c3", "POST", "/v1/chat/completions", chat_body("hi", 8))) + "\n")
        out_path = os.path.join(work, "transcripts.jsonl")
        target = os.path.join(work, "target.bin")
        os.symlink(target, out_path)
        proc = subprocess.run([PY, "-I", TRANSCRIBE, "--records", rec_file, "--out", out_path],
                              capture_output=True, text=True, env=dict(os.environ))
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(os.path.exists(target))

    def test_basalt_ref_unset_usage(self):
        proc, out_path = run_transcribe(
            [record("d1", "POST", "/v1/chat/completions", chat_body("hi", 8))], drop_ref=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage", proc.stderr.lower())
        self.assertFalse(os.path.exists(out_path))


if __name__ == "__main__":
    unittest.main()