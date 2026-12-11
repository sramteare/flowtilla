#!/usr/bin/env python3
"""Tests of the telemetry overhead harness (lane F, TM12).

Run from the repository root:

    python3 -m unittest discover -s tools/bench -p 'test_telemetry_overhead.py'

The scenarios are the ones the TM12 brief names: (a) the percentile and median
of the pure helpers, (b) the verdict on the pass bar's margins of
`docs/cutover/pass-bar.md` §2.1 - the decode 3%, the TTFT median's max(10%,
30 ms) and the TTFT p95's max(15%, 60 ms), and a failed request on either
side, (c) `parse_sse_lines` on a scripted frame list, where TTFT is the first
CONTENT frame and not a role-only frame's, (d) `write_config`'s file parses and
keeps `{port}` literal, (e) the fake engine streams a paced answer of five
pieces, and (f) the whole harness end to end, which runs only when
`FLOWTILLA_BIN` names an executable and skips with its reason otherwise.

Round 2's review fixes add: the decode pace bound (a median above 1.5 x the
engine's rate is coalesced frames, not speed), the alternating run order with
its four-round default, the fake's parent-death watchdog, SIGTERM and
interruption cleanup (exit 143, queued requests cancelled, no process left),
the absence of host-specific ports, the warm-up check, the start-error exit 2,
the `_sleep` docstring, and a pin that the fake really paces.

Scratch lives under `logs/tmp/tm12/` (never `/tmp`, never `/dev/null`); every
process a test starts is one the test itself started, and every one of them is
ended by the test that started it.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH = REPO_ROOT / "tools" / "bench"
FAKE = BENCH / "fake_openai_engine.py"
SCRATCH = REPO_ROOT / "logs" / "tmp" / "tm12"

sys.dont_write_bytecode = True
sys.path.insert(0, str(BENCH))
import fake_openai_engine  # noqa: E402
import telemetry_overhead as overhead  # noqa: E402


def scratch(name: str) -> Path:
    """A fresh scratch dir under `logs/tmp/tm12/`, cleared of the last run's."""
    path = SCRATCH / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return path


def figs(decode=200.0, ttft=100.0, p95=150.0, p99=180.0, failed=0, requests=40) -> dict:
    """One side's figures, every figure at its default but the ones named."""
    return {
        "requests": requests,
        "failed": failed,
        "decode_median": decode,
        "ttft_median_ms": ttft,
        "ttft_p95_ms": p95,
        "ttft_p99_ms": p99,
    }


def check_of(checks: list[dict], figure: str) -> dict:
    """One check of a verdict, by its figure name."""
    for check in checks:
        if check["figure"] == figure:
            return check
    raise AssertionError(f"no check named {figure}")


def record(
    content_frames: int = 2,
    tokens: int | None = 64,
    ttft_ms: float = 40.0,
    span_s: float = 0.3,
    status: int | None = 200,
    error: str | None = None,
) -> dict:
    """One measured request: the shape `stream_request` returns."""
    t_send = 1000.0
    t_first = t_send + ttft_ms / 1000.0
    return {
        "t_send": t_send,
        "t_first": t_first,
        "t_last": t_first + span_s,
        "completion_tokens": tokens,
        "status": status,
        "error": error,
        "content_frames": content_frames,
        "content": "x" * content_frames,
        "done": True,
    }


def sse_frame(delta: dict, finish=None, usage=None) -> str:
    """One `data:` line of a chat.completion.chunk."""
    frame = {
        "id": "fake",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        frame["usage"] = usage
    return "data: " + json.dumps(frame)


def wait_fake_ready(child: subprocess.Popen, port: int) -> None:
    """Poll the fake's `/health` until it answers, or raise an AssertionError."""
    deadline = time.monotonic() + 15.0
    last = "no answer"
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise AssertionError(f"the fake exited early: {last}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            response = conn.getresponse()
            body = response.read().decode("utf-8", "replace")
            conn.close()
            last = f"{response.status} {body}"
            if response.status == 200 and json.loads(body).get("status") == "ok":
                return
        except (OSError, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(0.05)
    raise AssertionError(f"the fake never answered /health: {last}")


def stop_fake(child: subprocess.Popen) -> None:
    """SIGTERM the fake's group, SIGKILL it past the bound, and reap it."""
    try:
        os.killpg(os.getpgid(child.pid), signal.SIGTERM)
    except OSError:
        child.terminate()
    try:
        child.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGKILL)
        except OSError:
            child.kill()
        child.wait(timeout=10.0)


class TestPercentileAndMedian(unittest.TestCase):
    """(a) the pure helpers' nearest-rank percentile and median."""

    def test_percentile_nearest_rank(self):
        self.assertEqual(overhead.percentile(list(range(1, 101)), 95), 95)
        self.assertEqual(overhead.percentile([5], 99), 5)
        self.assertEqual(overhead.percentile(list(range(1, 101)), 99), 99)
        self.assertEqual(overhead.percentile(list(range(1, 101)), 50), 50)
        self.assertIsNone(overhead.percentile([], 95))

    def test_median(self):
        self.assertEqual(overhead.median([3, 1, 2]), 2)
        self.assertEqual(overhead.median([1, 2, 3, 4]), 2.5)
        self.assertIsNone(overhead.median([]))


class TestFigures(unittest.TestCase):
    """The figures of one side, pooled over its requests."""

    def test_figures_pool_every_request(self):
        pooled = overhead.figures([record(), record(tokens=32, ttft_ms=60.0, span_s=0.1)])
        self.assertEqual(pooled["requests"], 2)
        self.assertEqual(pooled["failed"], 0)
        self.assertAlmostEqual(pooled["decode_median"], ((64 - 1) / 0.3 + (32 - 1) / 0.1) / 2.0)
        self.assertAlmostEqual(pooled["ttft_median_ms"], 50.0)
        self.assertAlmostEqual(pooled["ttft_p95_ms"], 60.0)
        self.assertAlmostEqual(pooled["ttft_p99_ms"], 60.0)

    def test_a_failed_request_is_counted_and_measures_nothing(self):
        pooled = overhead.figures([record(), record(status=500, error="boom", tokens=None)])
        self.assertEqual(pooled["requests"], 2)
        self.assertEqual(pooled["failed"], 1)
        self.assertAlmostEqual(pooled["decode_median"], (64 - 1) / 0.3)

    def test_a_stream_without_done_counts_as_failed(self):
        pooled = overhead.figures([{**record(), "done": False}])
        self.assertEqual(pooled["failed"], 1)

    def test_a_stream_without_content_frames_counts_as_failed(self):
        silent = {**record(content_frames=0), "t_first": None, "t_last": None, "content": ""}
        pooled = overhead.figures([silent])
        self.assertEqual(pooled["failed"], 1)


class TestVerdict(unittest.TestCase):
    """(b) the pass bar's margins, on figures no server produced."""

    def test_equal_figures_pass(self):
        ok, checks = overhead.verdict(figs(), figs())
        self.assertTrue(ok)
        self.assertEqual([check["figure"] for check in checks], ["decode_median", "ttft_median_ms", "ttft_p95_ms", "failed"])
        self.assertTrue(all(check["ok"] for check in checks))

    def test_decode_three_percent_lower_passes(self):
        ok, checks = overhead.verdict(figs(decode=200.0), figs(decode=194.0))
        self.assertTrue(ok, checks)
        self.assertAlmostEqual(check_of(checks, "decode_median")["change"], -3.0)

    def test_decode_three_and_a_half_percent_lower_fails(self):
        ok, checks = overhead.verdict(figs(decode=200.0), figs(decode=193.0))
        self.assertFalse(ok)
        self.assertFalse(check_of(checks, "decode_median")["ok"])

    def test_ttft_median_thirty_ms_on_a_hundred_ms_base_passes(self):
        ok, checks = overhead.verdict(figs(ttft=100.0), figs(ttft=130.0))
        self.assertTrue(ok, checks)
        self.assertEqual(check_of(checks, "ttft_median_ms")["allowed"], 30.0)

    def test_ttft_median_thirty_one_ms_fails(self):
        ok, checks = overhead.verdict(figs(ttft=100.0), figs(ttft=131.0))
        self.assertFalse(ok)
        self.assertFalse(check_of(checks, "ttft_median_ms")["ok"])

    def test_ttft_median_twelve_percent_on_a_thousand_ms_base_fails(self):
        ok, checks = overhead.verdict(figs(ttft=1000.0), figs(ttft=1120.0))
        self.assertFalse(ok)
        self.assertFalse(check_of(checks, "ttft_median_ms")["ok"])
        self.assertEqual(check_of(checks, "ttft_median_ms")["allowed"], 100.0)

    def test_ttft_p95_sixty_ms_on_a_hundred_ms_base_passes(self):
        ok, checks = overhead.verdict(figs(p95=100.0), figs(p95=160.0))
        self.assertTrue(ok, checks)
        self.assertEqual(check_of(checks, "ttft_p95_ms")["allowed"], 60.0)

    def test_ttft_p95_sixty_one_ms_fails(self):
        ok, checks = overhead.verdict(figs(p95=100.0), figs(p95=161.0))
        self.assertFalse(ok)
        self.assertFalse(check_of(checks, "ttft_p95_ms")["ok"])

    def test_one_failed_request_fails(self):
        ok, _ = overhead.verdict(figs(failed=1), figs())
        self.assertFalse(ok)
        ok, _ = overhead.verdict(figs(), figs(failed=1))
        self.assertFalse(ok)

    def test_p99_is_reported_not_gated(self):
        ok, checks = overhead.verdict(figs(p99=100.0), figs(p99=9000.0))
        self.assertTrue(ok, checks)
        self.assertNotIn("ttft_p99_ms", [check["figure"] for check in checks])


class TestPaceBound(unittest.TestCase):
    """1. a decode median above the engine's pace is coalesced frames, not speed."""

    def test_decode_above_the_pace_bound_fails_with_the_coalesced_reason(self):
        bound = 1.5 * (1000.0 / 5.0)
        ok, checks = overhead.verdict(figs(decode=200.0), figs(decode=bound + 1.0), step_ms=5)
        self.assertFalse(ok)
        row = check_of(checks, "decode_median")
        self.assertFalse(row["ok"])
        self.assertEqual(row["detail"], "decode above the engine's pace (frames coalesced)")

    def test_a_base_side_above_the_pace_bound_fails_too(self):
        ok, checks = overhead.verdict(figs(decode=9000.0), figs(decode=200.0), step_ms=5)
        self.assertFalse(ok)
        self.assertFalse(check_of(checks, "decode_median")["ok"])

    def test_decode_at_or_under_the_pace_bound_passes_as_before(self):
        bound = 1.5 * (1000.0 / 5.0)
        ok, checks = overhead.verdict(figs(decode=200.0), figs(decode=bound), step_ms=5)
        self.assertTrue(ok, checks)
        ok, checks = overhead.verdict(figs(decode=200.0), figs(decode=194.0), step_ms=5)
        self.assertTrue(ok, checks)


class TestCoalescedRequests(unittest.TestCase):
    """Round 3, item 5: a request with fewer content frames than tokens is coalesced.

    Every fake frame carries one piece, so a request is coalesced when its
    content-frame count is below its completion_tokens. One coalesced request on
    a side fails that side's decode row with the pace reason, on top of the 1.5x
    pace bound.
    """

    def test_a_coalesced_request_fails_the_decode_row(self):
        base_figs = overhead.figures([record(content_frames=64, tokens=64)])
        cand_figs = overhead.figures([record(content_frames=3, tokens=64)])
        ok, checks = overhead.verdict(base_figs, cand_figs)
        self.assertFalse(ok)
        row = check_of(checks, "decode_median")
        self.assertFalse(row["ok"])
        self.assertEqual(row["detail"], overhead.PACE_REASON)

    def test_equal_content_frame_counts_pass(self):
        base_figs = overhead.figures([record(content_frames=64, tokens=64)])
        cand_figs = overhead.figures([record(content_frames=64, tokens=64)])
        ok, checks = overhead.verdict(base_figs, cand_figs)
        self.assertTrue(ok, checks)

    def test_a_coalesced_request_on_the_base_side_fails_too(self):
        base_figs = overhead.figures([record(content_frames=1, tokens=64)])
        cand_figs = overhead.figures([record(content_frames=64, tokens=64)])
        ok, checks = overhead.verdict(base_figs, cand_figs)
        self.assertFalse(ok)
        self.assertFalse(check_of(checks, "decode_median")["ok"])


class TestRunOrder(unittest.TestCase):
    """2. odd rounds run BASE first, even rounds CANDIDATE first: no order bias."""

    def test_run_order_alternates_the_sides(self):
        self.assertEqual(
            overhead.run_order(4),
            ["base", "candidate", "candidate", "base", "base", "candidate", "candidate", "base"],
        )

    def test_run_order_pairs_every_round(self):
        self.assertEqual(overhead.run_order(1), ["base", "candidate"])
        self.assertEqual(len(overhead.run_order(6)), 12)

    def test_rounds_defaults_to_four(self):
        args = overhead.parse_args(["--base", "b", "--candidate", "c", "--work", "w"])
        self.assertEqual(args.rounds, 4)


class TestOddRoundsWarning(unittest.TestCase):
    """Round 3, item 7: an odd --rounds gives BASE one more first slot: warn.

    `run_order` alternates, so an odd number of rounds leaves BASE first in one
    more round than CANDIDATE. The harness says so out loud when --rounds is odd.
    """

    def run_main(self, rounds: int) -> tuple[int, str]:
        work = scratch(f"oddrounds-{rounds}")
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = overhead.main(
                [
                    "--base",
                    str(work / "no-such-binary"),
                    "--candidate",
                    str(work / "no-such-binary"),
                    "--work",
                    str(work),
                    "--requests",
                    "1",
                    "--rounds",
                    str(rounds),
                ]
            )
        return code, out.getvalue()

    def test_an_odd_rounds_prints_a_warning(self):
        code, text = self.run_main(3)
        self.assertEqual(code, 2)
        self.assertIn("odd", text)

    def test_an_even_rounds_prints_no_warning(self):
        code, text = self.run_main(4)
        self.assertEqual(code, 2)
        self.assertNotIn("odd", text)


class TestParseSseLines(unittest.TestCase):
    """(c) a scripted frame list: the role frame never starts the clock."""

    LINES = [
        sse_frame({"role": "assistant"}),
        sse_frame({"content": "good"}),
        sse_frame({"content": "bye"}),
        sse_frame({}, finish="stop", usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
        "data: [DONE]",
    ]
    TIMES = [100.0, 100.5, 100.9, 101.2, 101.3]

    def test_ttft_is_the_first_content_frame(self):
        parsed = overhead.parse_sse_lines(self.LINES, lambda index: self.TIMES[index])
        self.assertEqual(parsed["t_first"], 100.5)
        self.assertEqual(parsed["t_last"], 100.9)
        self.assertEqual(parsed["content_frames"], 2)
        self.assertEqual(parsed["content"], "goodbye")
        self.assertEqual(parsed["completion_tokens"], 2)
        self.assertTrue(parsed["done"])

    def test_derive_reads_ttft_and_decode_off_it(self):
        parsed = overhead.parse_sse_lines(self.LINES, lambda index: self.TIMES[index])
        parsed["t_send"] = 100.0
        parsed["status"] = 200
        parsed["error"] = None
        derived = overhead.derive(parsed)
        self.assertAlmostEqual(derived["ttft_ms"], 500.0)
        self.assertAlmostEqual(derived["decode"], 1.0 / 0.4)
        self.assertFalse(derived["failed"])

    def test_a_role_only_stream_measures_nothing(self):
        parsed = overhead.parse_sse_lines([self.LINES[0], "data: [DONE]"], lambda index: self.TIMES[index])
        self.assertIsNone(parsed["t_first"])
        self.assertIsNone(parsed["completion_tokens"])
        self.assertTrue(overhead.derive({**parsed, "t_send": 0.0, "status": 200, "error": None})["failed"])


class TestWriteConfig(unittest.TestCase):
    """(d) the config file parses and keeps `{port}` literal."""

    def test_the_config_keeps_the_port_placeholder(self):
        work = scratch("config")
        path = work / "config.json"
        pid_file = work / "fake.pid"
        overhead.write_config(path, FAKE, sys.executable, 7, 3, 11, pid_file)
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(config["version"], 2)
        self.assertEqual(config["server"], {})
        self.assertEqual(config["engine"], {})
        profile = config["profiles"][0]
        self.assertEqual(profile["name"], "fake")
        self.assertIn("{port}", profile["argv"])
        self.assertEqual(profile["argv"][:2], [sys.executable, str(FAKE)])
        self.assertEqual(profile["argv"][profile["argv"].index("{port}") - 1], "--port")
        self.assertEqual(profile["env"], [])
        self.assertEqual(
            profile["health"], {"path": "/health", "loading_status": [503], "ready_status": 200}
        )
        self.assertEqual(profile["stop"], "signals")
        self.assertEqual(
            profile["caps"],
            {
                "tools": False,
                "grammar": False,
                "logprobs": False,
                "vision": False,
                "prompt_cache": False,
                "multi_card": "one",
            },
        )
        self.assertEqual(
            config["models"],
            [{"model": "m.gguf", "alias": "m", "backend": "openai_child", "profile": "fake"}],
        )
        tail = profile["argv"][profile["argv"].index("--tokens") + 1:]
        self.assertEqual(tail, ["7", "--step-ms", "3", "--first-ms", "11", "--pid-file", str(pid_file)])


class TestFakeEngine(unittest.TestCase):
    """(e) the paced fake: five pieces, a finish frame with the counts, `[DONE]`."""

    def test_it_streams_five_paced_pieces(self):
        port = overhead.free_port()
        log_path = scratch("fake") / "fake.log"
        log = log_path.open("wb")
        try:
            child = subprocess.Popen(
                [sys.executable, str(FAKE), "--port", str(port), "--tokens", "5", "--step-ms", "1", "--first-ms", "1"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()
        try:
            self.wait_ready(child, port)
            lines = self.stream(port)
        finally:
            self.end(child)
        frames = [line for line in lines if line.startswith("data:")]
        payloads = [json.loads(frame[len("data:"):].strip()) for frame in frames[:-1]]
        contents = [frame["choices"][0]["delta"].get("content") for frame in payloads[:-1]]
        self.assertEqual(contents, ["t0 ", "t1 ", "t2 ", "t3 ", "t4 "])
        finish = payloads[-1]
        self.assertEqual(finish["choices"][0]["delta"], {})
        self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
        self.assertEqual(finish["usage"]["completion_tokens"], 5)
        self.assertEqual(frames[-1].strip(), "data: [DONE]")

    def wait_ready(self, child: subprocess.Popen, port: int) -> None:
        deadline = time.monotonic() + 15.0
        last = "no answer"
        while time.monotonic() < deadline:
            self.assertIsNone(child.poll(), f"the fake exited early: {last}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                conn.request("GET", "/health")
                response = conn.getresponse()
                body = response.read().decode("utf-8", "replace")
                conn.close()
                last = f"{response.status} {body}"
                if response.status == 200 and json.loads(body).get("status") == "ok":
                    return
            except (OSError, ValueError) as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(0.05)
        self.fail(f"the fake never answered /health: {last}")

    def stream(self, port: int) -> list[str]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20.0)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}),
                headers={"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            lines = []
            while True:
                raw = response.readline()
                if not raw:
                    break
                lines.append(raw.decode("utf-8", "replace").rstrip("\r\n"))
                if lines[-1].strip() == "data: [DONE]":
                    break
            return lines
        finally:
            conn.close()

    def end(self, child: subprocess.Popen) -> None:
        try:
            os.killpg(os.getpgid(child.pid), signal.SIGTERM)
        except OSError:
            child.terminate()
        try:
            child.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGKILL)
            except OSError:
                child.kill()
            child.wait(timeout=10.0)


class TestParentWatchdog(unittest.TestCase):
    """3. the fake is never orphaned: when its parent dies it shuts itself down."""

    PARENT = (
        "import subprocess, sys, time\n"
        "log_path = sys.argv[3]\n"
        "log = open(log_path, 'wb')\n"
        "child = subprocess.Popen([sys.executable, sys.argv[1], '--port', sys.argv[2],"
        " '--tokens', '5', '--step-ms', '50', '--first-ms', '1'], stdout=log, stderr=subprocess.STDOUT)\n"
        "deadline = time.time() + 10\n"
        "while time.time() < deadline:\n"
        "    try:\n"
        "        if open(log_path, 'rb').read():\n"
        "            break\n"
        "    except OSError:\n"
        "        pass\n"
        "    time.sleep(0.05)\n"
        "print('PID=%d' % child.pid, flush=True)\n"
    )

    def test_it_exits_when_its_parent_dies(self):
        port = overhead.free_port()
        work = scratch("watchdog")
        log_path = work / "fake.log"
        proc = subprocess.run(
            [sys.executable, "-c", self.PARENT, str(FAKE), str(port), str(log_path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        pid = None
        try:
            for line in proc.stdout.splitlines():
                if line.startswith("PID="):
                    pid = int(line[len("PID="):])
            self.assertIsNotNone(pid, f"the parent printed no pid: {proc.stdout!r} {proc.stderr!r}")
            self.wait_port_open(port, 10.0)
            self.assert_port_closed(port, 3.0)
        finally:
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass

    def wait_port_open(self, port: int, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        last = "no answer"
        while time.monotonic() < deadline:
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
                conn.request("GET", "/health")
                response = conn.getresponse()
                response.read()
                conn.close()
                last = str(response.status)
                if response.status == 200:
                    return
            except OSError as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(0.05)
        self.fail(f"the fake never answered /health: {last}")

    def assert_port_closed(self, port: int, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    pass
            except OSError:
                return
            time.sleep(0.05)
        self.fail(f"the fake still accepted connections on port {port} after {timeout:.0f} s")


def process_alive(pid: int) -> bool:
    """Whether a pid still names a process (a zombie does not count as left)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return False
    return not stat.rsplit(")", 1)[1].split()[0] == "Z"


def read_pids(work: Path) -> list[int]:
    """Every pid the harness wrote under `--work`, from its `pids.jsonl`."""
    path = work / "pids.jsonl"
    if not path.is_file():
        return []
    pids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        pid = entry.get("pid")
        if isinstance(pid, int):
            pids.append(pid)
    return pids


class TestNoHostPorts(unittest.TestCase):
    """5. no host-specific ports in any file: the ports come from binding 0 on 127.0.0.1."""

    def test_no_banned_ports_left_in_the_bench_files(self):
        """The forbidden words are built by concatenation so this file passes the scan too."""
        banned = ("BANNED" + "_PORTS", "80" + "0" * 3, "80" + "1" * 3)
        for name in ("telemetry_overhead.py", "fake_openai_engine.py", "test_telemetry_overhead.py"):
            text = (BENCH / name).read_text(encoding="utf-8")
            for word in banned:
                self.assertNotIn(word, text, f"{name} still mentions {word!r}")

    def test_free_port_still_returns_a_usable_port(self):
        port = overhead.free_port()
        self.assertIsInstance(port, int)
        self.assertGreater(port, 0)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", port))


class TestLoadCancellation(unittest.TestCase):
    """4b. an interruption cancels the queued requests before the server is stopped."""

    def test_send_load_cancels_queued_requests_on_interrupt(self):
        calls: list[dict] = []

        def fake_stream(port: int, body: dict, timeout: float = overhead.REQUEST_TIMEOUT_S) -> dict:
            calls.append(body)
            time.sleep(0.2)
            if len(calls) >= 3:
                raise KeyboardInterrupt
            return record()

        original = overhead.stream_request
        overhead.stream_request = fake_stream
        try:
            with self.assertRaises(KeyboardInterrupt):
                overhead.send_load(1, "base", 1, 20, 1)
        finally:
            overhead.stream_request = original
        self.assertLessEqual(len(calls), 4, f"{len(calls)} of 20 requests ran")
        self.assertLess(len(calls), 20, "the queued requests were not cancelled")


class TestTerminateCleanup(unittest.TestCase):
    """4a. SIGTERM exits 143 and leaves none of the processes the run started."""

    def test_sigterm_exits_143_and_leaves_no_process(self):
        binary = os.environ.get("FLOWTILLA_BIN")
        if not binary:
            self.skipTest("FLOWTILLA_BIN does not name a flowtilla binary")
        path = Path(binary)
        if not path.is_file() or not os.access(binary, os.X_OK):
            self.skipTest(f"FLOWTILLA_BIN={binary} is not an executable file")
        work = scratch("sigterm")
        proc = subprocess.Popen(
            [
                sys.executable,
                str(BENCH / "telemetry_overhead.py"),
                "--base",
                binary,
                "--candidate",
                binary,
                "--work",
                str(work),
                "--requests",
                "100",
                "--rounds",
                "2",
                "--out",
                str(work / "result.json"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        try:
            deadline = time.monotonic() + 90.0
            sent = False
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    break
                if not sent and "fake pid" in line:
                    time.sleep(0.5)
                    proc.send_signal(signal.SIGTERM)
                    sent = True
            self.assertTrue(sent, "the harness never printed its first fake pid line")
            code = proc.wait(timeout=10.0)
            self.assertEqual(code, 143, f"the harness exited {code}, not 143")
            pids = read_pids(work)
            self.assertTrue(pids, "the harness wrote no pids under --work")
            deadline = time.monotonic() + 10.0
            left = list(pids)
            while time.monotonic() < deadline and left:
                left = [pid for pid in left if process_alive(pid)]
                if left:
                    time.sleep(0.1)
            self.assertEqual(left, [], f"processes still alive: {left}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10.0)
            for pid in read_pids(work):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass


class TestTerminateIgnoresSecondSignal(unittest.TestCase):
    """Round 3, item 1: a second signal during the cleanup must not raise again.

    `_terminate` stays installed while `run_side`'s `finally` runs `stop_server`;
    a second SIGTERM or Ctrl-C inside that wait would raise again and skip the
    SIGKILL escalation and `child.wait()`. So the handler sets SIGTERM and SIGINT
    to SIG_IGN before raising SystemExit(143), and `main`'s `finally` restores the
    previous handlers.
    """

    def test_terminate_sets_sigterm_and_sigint_to_ignore(self):
        previous_term = signal.getsignal(signal.SIGTERM)
        previous_int = signal.getsignal(signal.SIGINT)
        try:
            with self.assertRaises(SystemExit) as caught:
                overhead._terminate(signal.SIGTERM, None)
            self.assertEqual(caught.exception.code, 143)
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
            self.assertIs(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)


class TestInterruptIgnoresSecondSignal(unittest.TestCase):
    """Round 4, N1: a second Ctrl-C during the cleanup must not raise again.

    `main` installs `_interrupt` for SIGINT; like `_terminate` it sets SIGTERM and
    SIGINT to SIG_IGN before raising, so the cleanup's SIGKILL escalation and
    `child.wait()` run to the end.
    """

    def test_interrupt_sets_sigterm_and_sigint_to_ignore(self):
        previous_term = signal.getsignal(signal.SIGTERM)
        previous_int = signal.getsignal(signal.SIGINT)
        try:
            with self.assertRaises(KeyboardInterrupt):
                overhead._interrupt(signal.SIGINT, None)
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
            self.assertIs(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)

    def test_main_installs_interrupt_for_sigint_and_restores_it(self):
        from unittest import mock

        work = SCRATCH / "main-sigint"
        seen = []

        def fake_run_side(side, *rest):
            seen.append(signal.getsignal(signal.SIGINT))
            raise overhead.SideFailed(side, "stub side", [])

        previous_int = signal.getsignal(signal.SIGINT)
        try:
            with mock.patch.object(overhead, "run_side", fake_run_side), contextlib.redirect_stdout(io.StringIO()):
                code = overhead.main(
                    ["--base", sys.executable, "--candidate", sys.executable, "--work", str(work), "--rounds", "2"]
                )
            self.assertEqual(code, 2)
            self.assertEqual(seen, [overhead._interrupt])
            self.assertIs(signal.getsignal(signal.SIGINT), previous_int)
        finally:
            signal.signal(signal.SIGINT, previous_int)
            shutil.rmtree(work, ignore_errors=True)


class TestStopServerReaped(unittest.TestCase):
    """Round 4, N2: a reaped server is never signalled (its pid may be reused)."""

    def test_a_reaped_server_is_never_signalled(self):
        from unittest import mock

        child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
        child.wait()
        with mock.patch.object(overhead.os, "killpg") as killpg, mock.patch.object(overhead.os, "getpgid") as getpgid:
            self.assertEqual(overhead.stop_server(child), 0)
        killpg.assert_not_called()
        getpgid.assert_not_called()


class TestFreshRunDir(unittest.TestCase):
    """Round 4, N3: a reused --work drops the old fake.pid before the server starts."""

    def test_a_stale_fake_pid_is_removed(self):
        work = SCRATCH / "fresh-run-dir"
        shutil.rmtree(work, ignore_errors=True)
        try:
            stale = work / "base-1" / "fake.pid"
            stale.parent.mkdir(parents=True)
            stale.write_text("4242\n", encoding="utf-8")
            run_dir = overhead.fresh_run_dir(work, "base", 1)
            self.assertEqual(run_dir, work / "base-1")
            self.assertTrue(run_dir.is_dir())
            self.assertFalse(stale.exists())
        finally:
            shutil.rmtree(work, ignore_errors=True)


class TestPidRecordFailure(unittest.TestCase):
    """Round 3, item 2: a failure between `Popen` and the `try` must not leak the server.

    `append_pid` and the pid print run after `Popen`; if either raised before the
    `try` whose `finally` stops the server, the server would be left running. The
    `try` opens immediately after `Popen`, so the pid record and the print sit
    inside the cleanup's reach.
    """

    def test_a_failing_append_pid_still_stops_the_server(self):
        binary = os.environ.get("FLOWTILLA_BIN")
        if not binary:
            self.skipTest("FLOWTILLA_BIN does not name a flowtilla binary")
        path = Path(binary)
        if not path.is_file() or not os.access(binary, os.X_OK):
            self.skipTest(f"FLOWTILLA_BIN={binary} is not an executable file")
        work = scratch("pidrecord")
        seen: list[dict] = []

        def failing_append_pid(work_dir: Path, entry: dict) -> None:
            seen.append(entry)
            raise OSError("the pid record fails on purpose")

        original = overhead.append_pid
        overhead.append_pid = failing_append_pid
        pid: int | None = None
        try:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                try:
                    overhead.main(
                        [
                            "--base",
                            binary,
                            "--candidate",
                            binary,
                            "--work",
                            str(work),
                            "--requests",
                            "1",
                            "--rounds",
                            "1",
                        ]
                    )
                except OSError:
                    pass
            self.assertTrue(seen, "append_pid was never called, so no server started")
            self.assertEqual(seen[0]["kind"], "server")
            server_pid = int(seen[0]["pid"])
            pid = server_pid
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and process_alive(server_pid):
                time.sleep(0.1)
            self.assertFalse(process_alive(server_pid), f"server pid {server_pid} survived the failed pid record")
        finally:
            overhead.append_pid = original
            for candidate in (pid, overhead.read_pid_file(work / "base-1" / "fake.pid")):
                if candidate is not None and process_alive(candidate):
                    try:
                        os.kill(candidate, signal.SIGTERM)
                    except OSError:
                        pass


class TestInterruptDuringHungLoad(unittest.TestCase):
    """Round 3, item 3: an interrupt during a hung load ends the side in seconds.

    `pool.shutdown(cancel_futures=True)` waits, so a stub server that accepts a
    request and never answers would hold the exit for the whole request timeout.
    On an interrupt the pool is shut down without waiting, the server is stopped
    - which breaks the open connections the in-flight requests wait on - and only
    then is the pool joined, so the side ends well inside the request timeout.
    """

    STUB = """#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index('--port') + 1])
marker = os.environ.get('STUB_MARKER')
NL = chr(10)
posts = {'n': 0}


def chunk(content=None, finish=None, usage=None):
    delta = {'content': content} if content is not None else {}
    frame = {
        'id': 'f',
        'object': 'chat.completion.chunk',
        'created': 0,
        'model': 'm',
        'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}],
    }
    if usage is not None:
        frame['usage'] = usage
    return 'data: ' + json.dumps(frame) + NL + NL


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_GET(self):
        body = json.dumps({'status': 'ok', 'loaded': True}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        if length:
            self.rfile.read(length)
        posts['n'] += 1
        if posts['n'] == 1:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(chunk(content='he').encode())
            self.wfile.write(chunk(content='llo').encode())
            self.wfile.write(chunk(finish='stop', usage={'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3}).encode())
            self.wfile.write(('data: [DONE]' + NL + NL).encode())
            self.wfile.flush()
            self.close_connection = True
            return
        if marker:
            try:
                with open(marker, 'a', encoding='utf-8') as handle:
                    handle.write('hung' + NL)
            except OSError:
                pass
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.flush()
        while True:
            time.sleep(3600)


ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
"""

    def test_an_interrupt_during_a_hung_load_ends_within_10s(self):
        work = scratch("hungload")
        stub = work / "stub.py"
        stub.write_text(self.STUB, encoding="utf-8")
        stub.chmod(0o755)
        marker = work / "marker.txt"
        log_path = work / "harness.log"
        log = log_path.open("wb")
        proc = None
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(BENCH / "telemetry_overhead.py"),
                    "--base",
                    str(stub),
                    "--candidate",
                    str(stub),
                    "--work",
                    str(work),
                    "--requests",
                    "2",
                    "--rounds",
                    "1",
                    "--base-env",
                    f"STUB_MARKER={marker}",
                    "--candidate-env",
                    f"STUB_MARKER={marker}",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline and not marker.exists():
                if proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")
                    self.fail(f"the harness exited early with {proc.returncode}: {tail}")
                time.sleep(0.05)
            self.assertTrue(marker.exists(), "the stub never took a load request to hang on")
            time.sleep(0.3)
            sent = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=75.0)
            except subprocess.TimeoutExpired:
                self.fail("the harness was still running 75 s after SIGTERM")
            elapsed = time.monotonic() - sent
            self.assertLess(elapsed, 10.0, f"the side took {elapsed:.1f} s to end after SIGTERM, not under 10 s")
            self.assertEqual(proc.returncode, 143, f"the harness exited {proc.returncode}, not 143")
        finally:
            log.close()
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10.0)
            for pid in read_pids(work):
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass


def aa_retry_worthy(code: int, checks: list[dict]) -> bool:
    """For the A/A end-to-end test ONLY (both sides the same binary): whether a failed run is noise.

    With one binary on both sides, a decode or TTFT row past its margin can only be
    noise, so the A/A test may run again. Never apply this to an A/B run: there a
    FAIL beyond the margin is the result, and retrying until PASS would hide a real
    cost. So it lives here, not in telemetry_overhead.py. Exit 2, a failing `failed`
    row, or the coalesced-frames reason is a deterministic defect: never retried.
    """
    if code != 1:
        return False
    saw_failure = False
    for check in checks:
        if check["ok"]:
            continue
        saw_failure = True
        figure = check["figure"]
        if figure == "failed":
            return False
        if figure == "decode_median":
            if check.get("detail") == overhead.PACE_REASON:
                return False
        elif not figure.startswith("ttft_"):
            return False
    return saw_failure


class TestNoRetryInTheHarness(unittest.TestCase):
    """Round 5, item 3: the harness module offers no retry a caller could loop until PASS."""

    def test_the_module_has_no_retry_helper(self):
        self.assertFalse(hasattr(overhead, "retry_worthy"))


class TestStopServerInterrupted(unittest.TestCase):
    """Round 5, item 1: a signal inside stop_server's wait still SIGKILLs and reaps the server."""

    def test_an_interrupt_in_the_wait_still_kills_and_reaps(self):
        from unittest import mock

        child = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)",
            ],
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            child.stdout.readline()
            with mock.patch.object(overhead.time, "sleep", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    overhead.stop_server(child)
            self.assertEqual(child.returncode, -signal.SIGKILL)
        finally:
            if child.returncode is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            child.stdout.close()


class TestRetryWorthy(unittest.TestCase):
    """Round 3, item 4: the A/A retry fires only on a noise-shaped failure.

    A run is worth repeating only when it exited 1 and every failing row is noise
    a re-run can plausibly clear: a `decode_median` row that is not the
    coalesced-frames reason, or a `ttft_*` row. Exit 2, a failing `failed` row,
    or the coalesced-frames reason is a deterministic defect: retrying hides it.
    """

    @staticmethod
    def row(figure: str, ok: bool, detail: str = "") -> dict:
        return {"figure": figure, "ok": ok, "detail": detail}

    def test_decode_noise_is_retryable(self):
        checks = [self.row("decode_median", False, "the decode median is at most 3% lower than the base")]
        self.assertTrue(aa_retry_worthy(1, checks))

    def test_ttft_noise_is_retryable(self):
        self.assertTrue(aa_retry_worthy(1, [self.row("ttft_median_ms", False)]))
        self.assertTrue(aa_retry_worthy(1, [self.row("ttft_p95_ms", False)]))

    def test_coalesced_frames_reason_is_not_retryable(self):
        checks = [self.row("decode_median", False, overhead.PACE_REASON)]
        self.assertFalse(aa_retry_worthy(1, checks))

    def test_a_failed_row_is_not_retryable(self):
        checks = [self.row("failed", False, "no request may fail on either side")]
        self.assertFalse(aa_retry_worthy(1, checks))

    def test_exit_two_is_not_retryable(self):
        self.assertFalse(aa_retry_worthy(2, [self.row("decode_median", False)]))

    def test_exit_zero_is_not_retryable(self):
        self.assertFalse(aa_retry_worthy(0, [self.row("decode_median", False)]))

    def test_several_noise_rows_are_retryable_together(self):
        checks = [
            self.row("decode_median", False, "the decode median is at most 3% lower than the base"),
            self.row("ttft_median_ms", False),
            self.row("ttft_p95_ms", True),
        ]
        self.assertTrue(aa_retry_worthy(1, checks))

    def test_one_defect_row_blocks_the_retry(self):
        checks = [
            self.row("decode_median", False, "the decode median is at most 3% lower than the base"),
            self.row("failed", False),
        ]
        self.assertFalse(aa_retry_worthy(1, checks))


class TestPidsTruncate(unittest.TestCase):
    """Round 3, item 6: a reused --work starts with an empty pids.jsonl.

    A pre-filled pids.jsonl must not carry old pids into a new run: the run
    truncates it at start, so only the pids this run started are recorded.
    """

    def test_a_prefilled_pids_file_is_empty_of_old_lines_after_a_run_starts(self):
        work = scratch("pidstrunc")
        stub = work / "stub.py"
        stub.write_text(TestWarmUpChecked.STUB, encoding="utf-8")
        stub.chmod(0o755)
        pids = work / "pids.jsonl"
        pids.write_text(
            '{"side": "base", "round": 99, "kind": "server", "pid": 424242, "port": 1}\n',
            encoding="utf-8",
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = overhead.main(
                [
                    "--base",
                    str(stub),
                    "--candidate",
                    str(stub),
                    "--work",
                    str(work),
                    "--requests",
                    "1",
                    "--rounds",
                    "1",
                ]
            )
        self.assertEqual(code, 2, out.getvalue())
        self.assertNotIn("424242", pids.read_text(encoding="utf-8"))


class TestWarmUpChecked(unittest.TestCase):
    """6b. a failed warm-up ends the side with exit 2 and a message."""

    STUB = (
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "\n"
        "\n"
        "class Handler(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *args):\n"
        "        pass\n"
        "\n"
        "    def _send(self, status, body):\n"
        "        self.send_response(status)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(body)\n"
        "\n"
        "    def do_GET(self):\n"
        "        self._send(200, json.dumps({'loaded': True}).encode())\n"
        "\n"
        "    def do_POST(self):\n"
        "        self._send(500, b'{\"error\": {\"message\": \"stub refuses\"}}')\n"
        "\n"
        "\n"
        "HTTPServer(('127.0.0.1', port), Handler).serve_forever()\n"
    )

    def test_a_failed_warm_up_ends_the_side_with_exit_2(self):
        work = scratch("warmup")
        stub = work / "stub.py"
        stub.write_text(self.STUB, encoding="utf-8")
        stub.chmod(0o755)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = overhead.main(
                [
                    "--base",
                    str(stub),
                    "--candidate",
                    str(stub),
                    "--work",
                    str(work),
                    "--requests",
                    "2",
                    "--rounds",
                    "1",
                ]
            )
        text = printed.getvalue()
        self.assertEqual(code, 2, text)
        self.assertIn("warm-up", text)


class TestStartError(unittest.TestCase):
    """6c. a side that would not start is exit 2, never a traceback."""

    def run_main(self, work: Path, base: str, candidate: str) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = overhead.main(
                [
                    "--base",
                    base,
                    "--candidate",
                    candidate,
                    "--work",
                    str(work),
                    "--requests",
                    "1",
                    "--rounds",
                    "1",
                ]
            )
        return code, out.getvalue(), err.getvalue()

    def test_a_non_executable_candidate_is_exit_2(self):
        work = scratch("starterr-nonexec")
        ok = work / "ok.sh"
        ok.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        ok.chmod(0o755)
        not_exec = work / "not-exec"
        not_exec.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        not_exec.chmod(0o644)
        code, out, err = self.run_main(work, str(ok), str(not_exec))
        self.assertEqual(code, 2, out + err)
        self.assertNotIn("Traceback", err)

    def test_a_binary_that_will_not_exec_is_exit_2(self):
        work = scratch("starterr-enoexec")
        broken = work / "broken"
        broken.write_text("this is not a binary\n", encoding="utf-8")
        broken.chmod(0o755)
        code, out, err = self.run_main(work, str(broken), str(broken))
        self.assertEqual(code, 2, out + err)
        self.assertIn("would not start", out)
        self.assertNotIn("Traceback", err)


class TestFakeSleepDoc(unittest.TestCase):
    """6d. the fake's `_sleep` docstring says what it does: it always returns True."""

    def test_the_sleep_docstring_matches_its_behaviour(self):
        doc = fake_openai_engine.FakeHandler._sleep.__doc__ or ""
        self.assertIn("always", doc)


class TestFakePaces(unittest.TestCase):
    """6e. the fake really paces: five pieces at --step-ms 20 span at least 80 ms."""

    def test_five_pieces_at_step_ms_20_span_at_least_80_ms(self):
        port = overhead.free_port()
        log_path = scratch("pace") / "fake.log"
        log = log_path.open("wb")
        try:
            child = subprocess.Popen(
                [
                    sys.executable,
                    str(FAKE),
                    "--port",
                    str(port),
                    "--tokens",
                    "5",
                    "--step-ms",
                    "20",
                    "--first-ms",
                    "1",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()
        try:
            wait_fake_ready(child, port)
            content_times = self.stream_with_times(port)
        finally:
            stop_fake(child)
        self.assertEqual(len(content_times), 5)
        span_ms = (content_times[-1] - content_times[0]) * 1000.0
        self.assertGreaterEqual(span_ms, 80.0, f"the pieces spanned only {span_ms:.1f} ms")

    def stream_with_times(self, port: int) -> list[float]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20.0)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": True}),
                headers={"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            times: list[float] = []
            while True:
                raw = response.readline()
                if not raw:
                    break
                taken = time.monotonic()
                text = raw.decode("utf-8", "replace").rstrip("\r\n")
                if text.startswith("data:"):
                    payload = text[len("data:"):].strip()
                    if payload != "[DONE]":
                        frame = json.loads(payload)
                        delta = frame["choices"][0].get("delta") or {}
                        if isinstance(delta.get("content"), str) and delta["content"]:
                            times.append(taken)
                if text.strip() == "data: [DONE]":
                    break
            return times
        finally:
            conn.close()


class TestEndToEnd(unittest.TestCase):
    """(f) the whole harness on one binary as both sides: it must pass.

    On a shared host a noise burst can push one side's decode median past the
    3% margin or spike a TTFT tail between the two servers' windows; a run that
    misses the bar on noise alone is therefore repeated up to three times, with
    a pause between runs so one burst does not span two of them. A repeat happens
    only when `aa_retry_worthy` says the failure is noise - exit 1 with every failing
    row a decode or TTFT figure, never a failed request or coalesced frames - so
    a deterministic defect fails at once; the test fails only when three noise
    failures run in a row.
    """

    def test_base_equal_candidate_passes(self):
        binary = os.environ.get("FLOWTILLA_BIN")
        if not binary:
            self.skipTest("FLOWTILLA_BIN does not name a flowtilla binary")
        path = Path(binary)
        if not path.is_file() or not os.access(binary, os.X_OK):
            self.skipTest(f"FLOWTILLA_BIN={binary} is not an executable file")
        code = None
        text = ""
        result: dict | None = None
        for attempt in (1, 2, 3):
            if attempt > 1:
                time.sleep(5.0)
            work = scratch(f"e2e-{attempt}")
            out = work / "result.json"
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                code = overhead.main(
                    [
                        "--base",
                        binary,
                        "--candidate",
                        binary,
                        "--work",
                        str(work),
                        "--requests",
                        "8",
                        "--rounds",
                        "2",
                        "--out",
                        str(out),
                    ]
                )
            text = printed.getvalue()
            print(text, end="", flush=True)
            result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
            if code == 0 and "RESULT PASS" in text:
                break
            checks = result.get("checks", []) if result else []
            if not aa_retry_worthy(code, checks):
                break
        self.assertEqual(code, 0, text)
        self.assertIn("RESULT PASS", text)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["result"], "PASS")
        self.assertEqual(result["base"]["requests"], 16)
        self.assertEqual(result["candidate"]["requests"], 16)


if __name__ == "__main__":
    unittest.main()