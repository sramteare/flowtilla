#!/usr/bin/env python3
"""The telemetry overhead harness (lane F, TM12).

It measures what telemetry costs a client, by running the same scripted stream
through the same fake engine twice: a BASE run (telemetry off) and a CANDIDATE
run (telemetry on), interleaved round by round so a slow moment on the host
lands on both sides alike. Every figure is taken on the client side, because a
router's cost shows only there: the engine's own timings sit behind either
binary.

The load is `--requests` streamed chat requests per side per round through
`fake_openai_engine.py`, `--concurrency` at a time, each one asking for
`stream_options.include_usage` so the answer carries its token counts. Per
request the harness records the time the request left, the time of the first
SSE frame carrying content (TTFT), the time of the last content frame, the
`completion_tokens` of the usage frame, the HTTP status and any error; the
decode rate is `(completion_tokens - 1) / (t_last - t_first)`.

The verdict is the pass bar of `docs/cutover/pass-bar.md` §2.1: the decode
median may be at most 3% lower, the TTFT median at most max(10% of the base,
30 ms) higher and the TTFT p95 at most max(15% of the base, 60 ms) higher;
p99 is reported, not gated, and one failed request on either side fails the
run. `docs/cutover/telemetry-overhead.md` records what the harness measures:
a plant that adds per-delta work must fail it.

What the decode gate can see is bounded by the engine's pace, and that is a
property of the measurement, not of the harness: the fake paces its pieces
`--step-ms` apart, so a cost per piece *under* that interval is pipelined away
- the router has the slack, the client reads the engine's rate, and the cost
shows only in the TTFT (the frames written before the first content one) and
in the tails. A per-piece cost *above* the interval makes the router fall
behind, and then the whole answer arrives in a burst, which the TTFT figures
catch. Reading a decode median therefore needs a plant that costs more per
piece than `--step-ms`; below it, the TTFT median and p95 are the figures that
move.

usage:
    python3 tools/bench/telemetry_overhead.py --base BIN --candidate BIN --work DIR
        [--base-env K=V ...] [--candidate-env K=V ...] [--requests 40] [--rounds 4]
        [--concurrency 1] [--tokens 64] [--step-ms 5] [--first-ms 20] [--out RESULTS.json]

`--work` is required and has no default: every config, log and result file of
the run goes under it. Exit 0 on PASS, 1 on FAIL, 2 on a usage error or a side
that would not start. Standard library only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

HEALTH_PATH = "/health"
COMPLETIONS_PATH = "/v1/chat/completions"

READY_WAIT_S = 60.0
STOP_WAIT_S = 30.0
POLL_S = 0.1
HEALTH_TIMEOUT_S = 2.0
REQUEST_TIMEOUT_S = 60.0

DECODE_MARGIN_PCT = 3.0
TTFT_MEDIAN_PCT = 10.0
TTFT_MEDIAN_FLOOR_MS = 30.0
TTFT_P95_PCT = 15.0
TTFT_P95_FLOOR_MS = 60.0

TOLERANCE = 1e-9

SIDES = ("base", "candidate")


def run_order(rounds: int) -> list[str]:
    """The sides of `rounds` rounds, flattened: odd rounds BASE first, even CANDIDATE first."""
    order: list[str] = []
    for round_no in range(1, rounds + 1):
        first, second = ("base", "candidate") if round_no % 2 else ("candidate", "base")
        order.extend((first, second))
    return order


class SideFailed(Exception):
    """A side that would not start: the harness names it and exits 2."""

    def __init__(self, side: str, reason: str, tail: Sequence[str]) -> None:
        super().__init__(reason)
        self.side = side
        self.reason = reason
        self.tail = list(tail)


def percentile(values: Sequence[float], p: float) -> float | None:
    """The nearest-rank percentile: the value at index ceil(p/100*n)-1."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    index = max(0, math.ceil(p / 100.0 * count) - 1)
    return float(ordered[index])


def median(values: Sequence[float]) -> float | None:
    """The middle value, or the mean of the two middle ones."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (float(ordered[middle - 1]) + float(ordered[middle])) / 2.0


def parse_sse_lines(lines: Sequence[str], t_of_line: Callable[[int], float]) -> dict:
    """The measured part of one streamed answer, from its SSE lines.

    `t_of_line` maps a line's index in `lines` to the monotonic time the client
    read it. TTFT is the first frame whose `choices[0].delta.content` is a
    non-empty string - a role-only frame, a keep-alive comment or the finish
    frame never starts the clock - and the decode span runs to the last such
    frame. `completion_tokens` comes from the usage frame, wherever it sits.
    """
    record: dict = {
        "t_first": None,
        "t_last": None,
        "completion_tokens": None,
        "content_frames": 0,
        "content": "",
        "done": False,
    }
    for index, line in enumerate(lines):
        text = line.strip()
        if not text.startswith("data:"):
            continue
        payload = text[len("data:"):].strip()
        if payload == "[DONE]":
            record["done"] = True
            continue
        try:
            frame = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(frame, dict):
            continue
        choices = frame.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            content = delta.get("content") if isinstance(delta, dict) else None
            if isinstance(content, str) and content:
                record["content_frames"] += 1
                record["content"] += content
                if record["t_first"] is None:
                    record["t_first"] = t_of_line(index)
                record["t_last"] = t_of_line(index)
        usage = frame.get("usage")
        if isinstance(usage, dict):
            tokens = usage.get("completion_tokens")
            if isinstance(tokens, int) and not isinstance(tokens, bool):
                record["completion_tokens"] = tokens
    return record


def derive(record: dict) -> dict:
    """One request's figures: TTFT in ms, the decode rate, and the failed mark."""
    out = dict(record)
    t_send = record.get("t_send")
    t_first = record.get("t_first")
    t_last = record.get("t_last")
    tokens = record.get("completion_tokens")
    if t_first is not None and t_send is not None:
        out["ttft_ms"] = (t_first - t_send) * 1000.0
    else:
        out["ttft_ms"] = None
    if tokens is not None and t_first is not None and t_last is not None and t_last > t_first:
        out["decode"] = (tokens - 1) / (t_last - t_first)
    else:
        out["decode"] = None
    out["failed"] = (
        bool(record.get("error"))
        or record.get("status") != 200
        or out["ttft_ms"] is None
        or tokens is None
        or not record.get("done")
        or int(record.get("content_frames") or 0) == 0
    )
    return out


def figures(records: Sequence[dict]) -> dict:
    """The figures of one side, over all of its requests."""
    derived = [derive(record) for record in records]
    decode = [item["decode"] for item in derived if item["decode"] is not None]
    ttft = [item["ttft_ms"] for item in derived if item["ttft_ms"] is not None]
    coalesced = sum(
        1
        for item in derived
        if item.get("completion_tokens") is not None
        and int(item.get("content_frames") or 0) < item["completion_tokens"]
    )
    return {
        "requests": len(derived),
        "failed": sum(1 for item in derived if item["failed"]),
        "coalesced": coalesced,
        "decode_median": median(decode),
        "ttft_median_ms": median(ttft),
        "ttft_p95_ms": percentile(ttft, 95),
        "ttft_p99_ms": percentile(ttft, 99),
    }


def _check(figure: str, base, candidate, change, allowed, unit: str, ok: bool, detail: str) -> dict:
    return {
        "figure": figure,
        "base": base,
        "candidate": candidate,
        "change": change,
        "allowed": allowed,
        "unit": unit,
        "ok": bool(ok),
        "detail": detail,
    }


PACE_FACTOR = 1.5
PACE_REASON = "decode above the engine's pace (frames coalesced)"


def verdict(base_figs: dict, cand_figs: dict, step_ms: float | None = None) -> tuple[bool, list[dict]]:
    """The pass bar of `docs/cutover/pass-bar.md` §2.1 on the two sides.

    `step_ms` is the fake's pace in ms between pieces: a decode median above
    1.5 x `1000 / step_ms` tok/s cannot have been read off paced frames - the
    router fell behind and the answer arrived in bursts - so the decode row
    fails with the coalesced-frames reason and the run fails.
    """
    checks: list[dict] = []

    pace_bound = None
    if step_ms is not None and step_ms > 0:
        pace_bound = PACE_FACTOR * 1000.0 / step_ms

    base_decode = base_figs.get("decode_median")
    cand_decode = cand_figs.get("decode_median")
    if base_decode is None or cand_decode is None or base_decode <= 0.0:
        checks.append(
            _check(
                "decode_median",
                base_decode,
                cand_decode,
                None,
                -DECODE_MARGIN_PCT,
                "percent",
                False,
                "no decode rate to compare",
            )
        )
    else:
        change = (cand_decode - base_decode) / base_decode * 100.0
        allowed = -DECODE_MARGIN_PCT
        ok = change >= allowed - TOLERANCE
        detail = f"the decode median is at most {DECODE_MARGIN_PCT:.0f}% lower than the base"
        if pace_bound is not None and (base_decode > pace_bound or cand_decode > pace_bound):
            ok = False
            detail = PACE_REASON
        if int(base_figs.get("coalesced") or 0) or int(cand_figs.get("coalesced") or 0):
            ok = False
            detail = PACE_REASON
        checks.append(
            _check(
                "decode_median",
                base_decode,
                cand_decode,
                change,
                allowed,
                "percent",
                ok,
                detail,
            )
        )

    for figure, pct, floor in (
        ("ttft_median_ms", TTFT_MEDIAN_PCT, TTFT_MEDIAN_FLOOR_MS),
        ("ttft_p95_ms", TTFT_P95_PCT, TTFT_P95_FLOOR_MS),
    ):
        base_value = base_figs.get(figure)
        cand_value = cand_figs.get(figure)
        if base_value is None or cand_value is None:
            checks.append(_check(figure, base_value, cand_value, None, floor, "ms", False, "no TTFT to compare"))
            continue
        change = cand_value - base_value
        allowed = max(pct / 100.0 * base_value, floor)
        ok = change <= allowed + TOLERANCE
        checks.append(
            _check(
                figure,
                base_value,
                cand_value,
                change,
                allowed,
                "ms",
                ok,
                f"{figure} is at most max({pct:.0f}% of the base, {floor:.0f} ms) higher",
            )
        )

    base_failed = int(base_figs.get("failed") or 0)
    cand_failed = int(cand_figs.get("failed") or 0)
    checks.append(
        _check(
            "failed",
            base_failed,
            cand_failed,
            cand_failed - base_failed,
            0,
            "count",
            base_failed == 0 and cand_failed == 0,
            "no request may fail on either side",
        )
    )

    return all(item["ok"] for item in checks), checks


def retry_worthy(code: int, checks: Sequence[dict]) -> bool:
    """Whether a failed run is worth repeating.

    Only a run that exited 1 with every failing row noise a re-run can clear is
    retryable: a `decode_median` row that is not the coalesced-frames reason, or
    a `ttft_*` row. Exit 2, a failing `failed` row, or the coalesced-frames
    reason is a deterministic defect that a retry would only hide.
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
            if check.get("detail") == PACE_REASON:
                return False
        elif not figure.startswith("ttft_"):
            return False
    return saw_failure


def write_config(path: Path, fake_path: Path, python: str, tokens: int, step_ms: int, first_ms: int, pid_file: Path) -> Path:
    """The one-profile, one-model `--config` of one run.

    `{port}` stays literal: the launcher fills it with the free port it picks
    for the child, exactly as it fills the placeholders of every profile
    (`crates/flowtilla-config/src/profile.rs`). `--pid-file` is literal: the
    fake writes its pid there at start, so the run knows which process to
    expect under `--work` even though the fake is the server's own child.
    """
    config = {
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [
            {
                "name": "fake",
                "argv": [
                    python,
                    str(fake_path),
                    "--port",
                    "{port}",
                    "--tokens",
                    str(tokens),
                    "--step-ms",
                    str(step_ms),
                    "--first-ms",
                    str(first_ms),
                    "--pid-file",
                    str(pid_file),
                ],
                "env": [],
                "health": {"path": HEALTH_PATH, "loading_status": [503], "ready_status": 200},
                "stop": "signals",
                "caps": {
                    "tools": False,
                    "grammar": False,
                    "logprobs": False,
                    "vision": False,
                    "prompt_cache": False,
                    "multi_card": "one",
                },
            }
        ],
        "models": [{"model": "m.gguf", "alias": "m", "backend": "openai_child", "profile": "fake"}],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def free_port() -> int:
    """A free loopback port, taken by binding 0 on 127.0.0.1 and letting go."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]
    except OSError as exc:
        raise SideFailed("harness", f"no free loopback port: {exc}", [])


def last_lines(path: Path, count: int) -> list[str]:
    """The last `count` lines of a log, for a failure that names its side."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ["(no log)"]
    return text.splitlines()[-count:]


def append_pid(work: Path, entry: dict) -> None:
    """One process the run started, as a line of `pids.jsonl` under `--work`."""
    with (work / "pids.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def read_pid_file(path: Path) -> int | None:
    """The pid the fake wrote at start, or None when it never got there."""
    try:
        return int(Path(path).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def wait_ready(child: subprocess.Popen, port: int) -> tuple[bool, str]:
    """Poll `GET /health` until it answers a loaded model, bound by READY_WAIT_S."""
    deadline = time.monotonic() + READY_WAIT_S
    last = "(no answer yet)"
    while time.monotonic() < deadline:
        if child.poll() is not None:
            return False, f"the server exited with {child.returncode} before /health answered loaded"
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=HEALTH_TIMEOUT_S)
            conn.request("GET", HEALTH_PATH)
            response = conn.getresponse()
            text = response.read().decode("utf-8", "replace")
            conn.close()
            last = f"{response.status} {text.strip()}"
            if response.status == 200:
                body = json.loads(text)
                if isinstance(body, dict) and body.get("loaded") is True:
                    return True, last
        except (OSError, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(POLL_S)
    return False, f"/health never answered a loaded model within {READY_WAIT_S:.0f} s (last: {last})"


def fresh_run_dir(work: Path, side: str, round_no: int) -> Path:
    """The run's folder, with no fake.pid left from an earlier run in a reused --work.

    A stale fake.pid would be recorded in the fresh pids.jsonl if the new fake died
    before writing its own, and the doc tells users to stop those pids by hand.
    """
    run_dir = work / f"{side}-{round_no}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "fake.pid").unlink(missing_ok=True)
    return run_dir


def stop_server(child: subprocess.Popen) -> int | None:
    """SIGTERM the process group this harness started, then SIGKILL it past the bound.

    The server runs in its own session (start_new_session), so its group id is its
    pid. A child already reaped (a second call, or wait_ready's poll saw it exit)
    is never signalled: its pid may now belong to an unrelated process.
    """
    if child.returncode is not None:
        return child.returncode
    group = child.pid
    try:
        os.killpg(group, signal.SIGTERM)
    except OSError:
        return child.wait()
    deadline = time.monotonic() + STOP_WAIT_S
    while time.monotonic() < deadline:
        if child.poll() is not None:
            return child.returncode
        time.sleep(POLL_S)
    try:
        os.killpg(group, signal.SIGKILL)
    except OSError:
        pass
    return child.wait()


def stream_request(port: int, body: dict, timeout: float = REQUEST_TIMEOUT_S) -> dict:
    """One streamed chat request, timed line by line on the client side."""
    record: dict = {
        "t_send": None,
        "t_first": None,
        "t_last": None,
        "completion_tokens": None,
        "status": None,
        "error": None,
        "content_frames": 0,
        "content": "",
        "done": False,
    }
    lines: list[str] = []
    times: list[float] = []
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        record["t_send"] = time.monotonic()
        conn.request(
            "POST",
            COMPLETIONS_PATH,
            body=json.dumps(body),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        response = conn.getresponse()
        record["status"] = response.status
        while True:
            raw = response.readline()
            if not raw:
                break
            times.append(time.monotonic())
            text = raw.decode("utf-8", "replace").rstrip("\r\n")
            lines.append(text)
            if text.strip() == "data: [DONE]":
                break
    except (OSError, http.client.HTTPException) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()
    record.update(parse_sse_lines(lines, lambda index: times[index]))
    return record


def request_body(side: str, round_no: int, index: int) -> dict:
    """The scripted request: one user message naming the side, the round and the index."""
    return {
        "model": "m",
        "messages": [{"role": "user", "content": f"bench {side} {round_no} {index}"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def send_load(
    port: int,
    side: str,
    round_no: int,
    count: int,
    concurrency: int,
    stop: Callable[[], None] | None = None,
) -> list[dict]:
    """`count` streamed requests, `concurrency` at a time, in order.

    `stop`, when given, stops the server on an interrupt: the pool is shut down
    without waiting, the server is stopped - which breaks the open connections
    the in-flight requests are waiting on - and only then is the pool joined, so
    an interrupted load ends in seconds rather than in the request timeout. The
    pool is joined on every path.
    """
    records: list[dict | None] = [None] * count

    def worker(index: int) -> None:
        try:
            records[index] = stream_request(port, request_body(side, round_no, index))
        except Exception as exc:
            records[index] = {
                "t_send": time.monotonic(),
                "t_first": None,
                "t_last": None,
                "completion_tokens": None,
                "status": None,
                "error": f"{type(exc).__name__}: {exc}",
                "content_frames": 0,
                "content": "",
                "done": False,
            }

    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
    try:
        try:
            list(pool.map(worker, range(count)))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            if stop is not None:
                stop()
            raise
    finally:
        pool.shutdown(wait=True)
    return [record for record in records if record is not None]


def parse_env_pairs(words: Sequence[str]) -> list[tuple[str, str]]:
    """`K=V` words as pairs; a word with no `=` is a usage error."""
    pairs: list[tuple[str, str]] = []
    for word in words:
        key, separator, value = word.partition("=")
        if not separator or not key:
            raise ValueError(f"an env word must be K=V, got {word!r}")
        pairs.append((key, value))
    return pairs


def run_side(
    side: str,
    binary: str,
    work: Path,
    round_no: int,
    env_pairs: Sequence[tuple[str, str]],
    args: argparse.Namespace,
    fake_path: Path,
) -> tuple[list[dict], dict]:
    """One run of one side: the config, the server, the load, the stop."""
    run_dir = fresh_run_dir(work, side, round_no)
    cache = run_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    config_path = write_config(
        run_dir / "config.json",
        fake_path,
        sys.executable,
        args.tokens,
        args.step_ms,
        args.first_ms,
        run_dir / "fake.pid",
    )
    port = free_port()
    log_path = run_dir / "server.log"
    env = dict(os.environ)
    env["XDG_CACHE_HOME"] = str(cache)
    for key, value in env_pairs:
        env[key] = value
    log = log_path.open("wb")
    child: subprocess.Popen | None = None
    info: dict = {"side": side, "round": round_no, "port": port, "exit_code": None}
    fake_recorded = False
    try:
        try:
            child = subprocess.Popen(
                [binary, "--config", str(config_path), "--host", "127.0.0.1", "--port", str(port)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(run_dir),
                start_new_session=True,
            )
        except OSError as exc:
            raise SideFailed(side, f"the binary would not exec: {type(exc).__name__}: {exc}", last_lines(log_path, 20))
        finally:
            log.close()
        append_pid(work, {"side": side, "round": round_no, "kind": "server", "pid": child.pid, "port": port})
        print(f"{side} round {round_no}: server pid {child.pid} port {port}", flush=True)
        ready, reason = wait_ready(child, port)
        if not ready:
            raise SideFailed(side, reason, last_lines(log_path, 20))
        fake_pid = read_pid_file(run_dir / "fake.pid")
        if fake_pid is not None:
            append_pid(work, {"side": side, "round": round_no, "kind": "fake", "pid": fake_pid, "port": port})
            print(f"{side} round {round_no}: fake pid {fake_pid} port {port}", flush=True)
            fake_recorded = True
        warm = stream_request(port, request_body(side, round_no, -1))
        warmup = derive(warm)
        if warmup["failed"]:
            detail = warm.get("error") or f"HTTP {warm.get('status')}"
            raise SideFailed(side, f"the warm-up request failed: {detail}", last_lines(log_path, 20))

        def stop_side_server() -> None:
            if child is not None:
                stop_server(child)

        records = send_load(port, side, round_no, args.requests, args.concurrency, stop=stop_side_server)
        (run_dir / "requests.json").write_text(
            json.dumps([derive(record) for record in records], indent=2) + "\n", encoding="utf-8"
        )
        return records, info
    finally:
        if child is not None:
            info["exit_code"] = stop_server(child)
        if not fake_recorded:
            fake_pid = read_pid_file(run_dir / "fake.pid")
            if fake_pid is not None:
                append_pid(work, {"side": side, "round": round_no, "kind": "fake", "pid": fake_pid, "port": port})


def fmt_value(value, unit: str) -> str:
    """A figure as the table shows it."""
    if value is None:
        return "-"
    if unit == "count":
        return f"{value:.0f}"
    return f"{value:.2f}"


def fmt_change(value, unit: str) -> str:
    """A change as the table shows it, signed and with its unit."""
    if value is None:
        return "-"
    if unit == "count":
        return f"{value:+.0f}"
    if unit == "percent":
        return f"{value:+.2f}%"
    return f"{value:+.2f} ms"


def render_table(checks: Sequence[dict], figs: dict) -> str:
    """The table: one line per figure, then the reported p99."""
    rows = [f"{'figure':<16}{'BASE':>12}{'CANDIDATE':>13}{'CHANGE':>14}{'ALLOWED':>14}{'PASS/FAIL':>11}"]
    for check in checks:
        unit = check["unit"]
        rows.append(
            f"{check['figure']:<16}"
            f"{fmt_value(check['base'], unit):>12}"
            f"{fmt_value(check['candidate'], unit):>13}"
            f"{fmt_change(check['change'], unit):>14}"
            f"{fmt_change(check['allowed'], unit):>14}"
            f"{('PASS' if check['ok'] else 'FAIL'):>11}"
        )
    unit = "ms"
    rows.append(
        f"{'ttft_p99_ms':<16}"
        f"{fmt_value(figs['base'].get('ttft_p99_ms'), unit):>12}"
        f"{fmt_value(figs['candidate'].get('ttft_p99_ms'), unit):>13}"
        f"{'-':>14}"
        f"{'not gated':>14}"
        f"{'-':>11}"
    )
    return "\n".join(rows)


def check_text(check: dict) -> str:
    """One failing check as the words of the RESULT line."""
    unit = check["unit"]
    return (
        f"{check['figure']}: base {fmt_value(check['base'], unit)}, "
        f"candidate {fmt_value(check['candidate'], unit)}, "
        f"change {fmt_change(check['change'], unit)}, allowed {fmt_change(check['allowed'], unit)}"
        f" ({check['detail']})"
    )


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """The command line; a bad word is a usage error (exit 2)."""
    parser = argparse.ArgumentParser(description="the telemetry overhead harness")
    parser.add_argument("--base", required=True, help="the binary of the telemetry-off side")
    parser.add_argument("--candidate", required=True, help="the binary of the telemetry-on side")
    parser.add_argument("--work", required=True, help="the scratch dir of the run (no default)")
    parser.add_argument("--base-env", nargs="*", default=[], metavar="K=V", help="extra env of the base side")
    parser.add_argument("--candidate-env", nargs="*", default=[], metavar="K=V", help="extra env of the candidate side")
    parser.add_argument("--requests", type=int, default=40, help="streamed requests per side per round")
    parser.add_argument("--rounds", type=int, default=4, help="interleaved rounds of both sides")
    parser.add_argument("--concurrency", type=int, default=1, help="requests in flight at a time")
    parser.add_argument("--tokens", type=int, default=64, help="content pieces per answer")
    parser.add_argument("--step-ms", type=int, default=5, help="ms between two pieces")
    parser.add_argument("--first-ms", type=int, default=20, help="ms before the first piece")
    parser.add_argument("--out", help="where the JSON result goes")
    args = parser.parse_args(argv)
    for name in ("requests", "rounds", "concurrency", "tokens"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.step_ms < 0 or args.first_ms < 0:
        parser.error("--step-ms and --first-ms must not be negative")
    return args


def _terminate(signum, frame) -> None:
    """SIGTERM ends the run: SystemExit(143) unwinds through the finally that stops the server.

    SIGTERM and SIGINT go to SIG_IGN before the raise, so a second signal while
    the cleanup runs cannot raise again inside the finally that stops the server.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise SystemExit(143)


def _interrupt(signum, frame) -> None:
    """Ctrl-C ends the run as KeyboardInterrupt (exit 130), guarded like _terminate.

    SIGTERM and SIGINT go to SIG_IGN before the raise, so a second Ctrl-C while the
    cleanup runs cannot skip the SIGKILL escalation and child.wait() in stop_server.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None) -> int:
    """The run: the interleaved rounds, the figures, the verdict, the output."""
    args = parse_args(argv)
    if args.rounds % 2:
        print(
            f"warning: --rounds {args.rounds} is odd: BASE runs first in one more round than CANDIDATE",
            flush=True,
        )
    try:
        base_env = parse_env_pairs(args.base_env)
        candidate_env = parse_env_pairs(args.candidate_env)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    work = work.resolve()
    (work / "pids.jsonl").write_text("", encoding="utf-8")
    fake_path = Path(__file__).resolve().parent / "fake_openai_engine.py"

    pooled = {"base": [], "candidate": []}
    runs = {"base": [], "candidate": []}
    binaries = {"base": args.base, "candidate": args.candidate}
    for side in SIDES:
        path = Path(binaries[side])
        if not path.is_file() or not os.access(path, os.X_OK):
            print(f"usage error: --{side} {binaries[side]} is not an executable file", file=sys.stderr)
            return 2
        binaries[side] = str(path.resolve())
    envs = {"base": base_env, "candidate": candidate_env}
    order = run_order(args.rounds)
    previous_term = signal.getsignal(signal.SIGTERM)
    previous_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _interrupt)
    try:
        for round_no in range(1, args.rounds + 1):
            round_sides = order[(round_no - 1) * 2 : round_no * 2]
            print(f"round {round_no}: {' then '.join(round_sides)}", flush=True)
            for side in round_sides:
                records, info = run_side(side, binaries[side], work, round_no, envs[side], args, fake_path)
                pooled[side].extend(records)
                runs[side].append(info)
    except SideFailed as failure:
        print(f"FAIL: {failure.side} would not start: {failure.reason}")
        for line in failure.tail:
            print(line)
        print(f"RESULT FAIL: {failure.side} would not start")
        return 2
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        print(f"interrupted: exiting {code}", file=sys.stderr)
        return code
    except KeyboardInterrupt:
        print("interrupted: exiting 130", file=sys.stderr)
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)

    sides = {side: figures(pooled[side]) for side in SIDES}
    for side in SIDES:
        sides[side]["runs"] = runs[side]
    ok, checks = verdict(sides["base"], sides["candidate"], args.step_ms)

    params = {
        "base": binaries["base"],
        "candidate": binaries["candidate"],
        "work": str(work),
        "requests": args.requests,
        "rounds": args.rounds,
        "concurrency": args.concurrency,
        "tokens": args.tokens,
        "step_ms": args.step_ms,
        "first_ms": args.first_ms,
        "base_env": [f"{key}={value}" for key, value in base_env],
        "candidate_env": [f"{key}={value}" for key, value in candidate_env],
        "fake": str(fake_path),
    }
    print(
        f"params: requests={args.requests} rounds={args.rounds} concurrency={args.concurrency} "
        f"tokens={args.tokens} step-ms={args.step_ms} first-ms={args.first_ms} "
        f"base={args.base} candidate={args.candidate}"
    )
    print(render_table(checks, sides))
    if ok:
        print("RESULT PASS")
    else:
        failed = [check_text(check) for check in checks if not check["ok"]]
        print(f"RESULT FAIL: {'; '.join(failed)}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "params": params,
                    "base": sides["base"],
                    "candidate": sides["candidate"],
                    "checks": checks,
                    "result": "PASS" if ok else "FAIL",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())