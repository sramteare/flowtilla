#!/usr/bin/env python3
"""EU5 step A: report the rollback signals a Flowtilla router answers.

Reads GET /v1/rollback_signals (falling back to the `rollback_signals`
key of GET /metrics for an older router without the route, on 404),
prints one line per `rollback_signals` entry:

    SIGNAL <model> <reason>: <detail> (engine <engine_bin>)

Exit status: 1 when there is a signal (for --model, only that model's),
0 when there is none, 2 when the signals cannot be read or are
malformed. With --watch S it polls every S seconds until a signal
appears (exit 1) or --timeout passes (exit 0); in watch mode an
unreadable answer before any good read means "not yet" until the
deadline (then exit 2), but once a read has succeeded, 3 consecutive
unreadable polls exit 2 at once - the router stopped answering.
Standard library only.
"""

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request

# Per-request bound for one read; the --timeout budget bounds the whole
# --watch polling, not a single read. In watch mode the per-request
# bound is also clamped to the time left to the deadline.
READ_TIMEOUT_S = 10.0


def positive_float(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value}") from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite positive number: {value}")
    return number


class MalformedSignals(Exception):
    """A readable answer whose `rollback_signals` entry is malformed."""


def _fetch_once(url, timeout):
    """One read of `url`: ("ok", signals), ("not_found", None) or
    ("unreadable", None). Raises MalformedSignals on a readable but
    malformed document."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            if response.status != 200:
                return ("not_found" if response.status == 404 else "unreadable"), None
            body = response.read()
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return "not_found", None
        return "unreadable", None
    except (urllib.error.URLError, OSError, ValueError):
        return "unreadable", None
    try:
        document = json.loads(body)
    except ValueError:
        return "unreadable", None
    if not isinstance(document, dict) or "rollback_signals" not in document:
        return "unreadable", None
    signals = document["rollback_signals"]
    if not isinstance(signals, list):
        raise MalformedSignals("rollback_signals is not a list")
    for entry in signals:
        if not isinstance(entry, dict):
            raise MalformedSignals("a rollback_signals entry is not an object")
        for key in ("model", "reason", "detail", "engine_bin"):
            if key not in entry:
                raise MalformedSignals(f"a rollback_signals entry is missing {key!r}")
        if not isinstance(entry["model"], str) or not isinstance(entry["reason"], str) or not isinstance(entry["detail"], str):
            raise MalformedSignals("a rollback_signals entry has a non-string model, reason or detail")
        if entry["engine_bin"] is not None and not isinstance(entry["engine_bin"], str):
            raise MalformedSignals("a rollback_signals entry has a non-string engine_bin")
    return "ok", signals


def fetch_signals(base_url, timeout=READ_TIMEOUT_S):
    """The `rollback_signals` list, or None when it cannot be read.

    Reads /v1/rollback_signals first and falls back to /metrics on a
    404 (an older router without the route). Raises MalformedSignals
    on a readable but malformed entry."""
    kind, signals = _fetch_once(base_url.rstrip("/") + "/v1/rollback_signals", timeout)
    if kind == "not_found":
        kind, signals = _fetch_once(base_url.rstrip("/") + "/metrics", timeout)
    return signals if kind == "ok" else None


def print_signals(signals, model):
    shown = [s for s in signals if model is None or s.get("model") == model]
    for signal in shown:
        engine_bin = signal.get("engine_bin")
        print(
            f"SIGNAL {signal.get('model')} {signal.get('reason')}: "
            f"{signal.get('detail')} (engine {engine_bin if engine_bin is not None else 'null'})"
        )
    return bool(shown)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Report rollback signals.")
    parser.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:PORT")
    parser.add_argument("--model", default=None, help="only report this model's signals")
    parser.add_argument("--watch", type=positive_float, default=None, help="poll every S seconds")
    parser.add_argument("--timeout", type=positive_float, default=None, help="watch budget in seconds")
    args = parser.parse_args(argv)
    if args.timeout is not None and args.watch is None:
        parser.error("--timeout requires --watch")

    if args.watch is None:
        try:
            signals = fetch_signals(args.url)
        except MalformedSignals as error:
            print(f"rollback_signal: malformed rollback_signals: {error}", file=sys.stderr)
            return 2
        if signals is None:
            print("rollback_signal: rollback_signals cannot be read", file=sys.stderr)
            return 2
        return 1 if print_signals(signals, args.model) else 0

    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    ever_read = False
    good_reads = 0
    consecutive_unreadable = 0
    while True:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if ever_read and consecutive_unreadable:
                    print(
                        f"rollback_signal: the router stopped answering after {good_reads} good reads "
                        "(it may have crashed: check the router's unit)",
                        file=sys.stderr,
                    )
                return 2 if not ever_read or consecutive_unreadable else 0
            timeout = min(READ_TIMEOUT_S, remaining)
        else:
            timeout = READ_TIMEOUT_S
        try:
            signals = fetch_signals(args.url, timeout)
        except MalformedSignals as error:
            print(f"rollback_signal: malformed rollback_signals: {error}", file=sys.stderr)
            return 2
        if signals is None:
            consecutive_unreadable += 1
            if ever_read and consecutive_unreadable >= 3:
                print(
                    f"rollback_signal: the router stopped answering after {good_reads} good reads "
                    "(it may have crashed: check the router's unit)",
                    file=sys.stderr,
                )
                return 2
            # Not yet: the router may be restarting. Before any good
            # read, exit 2 only at the deadline; after a good read,
            # 3 consecutive unreadable polls exit 2 above.
            if deadline is None:
                time.sleep(args.watch)
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if ever_read:
                    print(
                        f"rollback_signal: the router stopped answering after {good_reads} good reads "
                        "(it may have crashed: check the router's unit)",
                        file=sys.stderr,
                    )
                return 2
            time.sleep(min(args.watch, remaining))
            continue
        ever_read = True
        good_reads += 1
        consecutive_unreadable = 0
        if print_signals(signals, args.model):
            return 1
        if deadline is None:
            time.sleep(args.watch)
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 0
            time.sleep(min(args.watch, remaining))


if __name__ == "__main__":
    sys.exit(main())
