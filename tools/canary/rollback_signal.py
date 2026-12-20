#!/usr/bin/env python3
"""EU5 step A: report the rollback signals a Flowtilla /metrics answers.

Reads GET /metrics, prints one line per `rollback_signals` entry:

    SIGNAL <model> <reason>: <detail> (engine <engine_bin>)

Exit status: 1 when there is a signal (for --model, only that model's),
0 when there is none, 2 when /metrics cannot be read or has no
`rollback_signals` key (an older router). With --watch S it polls every
S seconds until a signal appears (exit 1) or --timeout passes (exit 0).
Standard library only.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

# Per-request bound for one /metrics read; the --timeout budget bounds
# the whole --watch polling, not a single read.
READ_TIMEOUT_S = 10.0


def positive_float(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be positive: {value}")
    return number


def fetch_signals(url):
    """The /metrics `rollback_signals` list, or None when it cannot be read."""
    try:
        with urllib.request.urlopen(url, timeout=READ_TIMEOUT_S) as response:
            if response.status != 200:
                return None
            body = response.read()
    except (urllib.error.URLError, OSError, ValueError):
        return None
    try:
        document = json.loads(body)
    except ValueError:
        return None
    if not isinstance(document, dict) or "rollback_signals" not in document:
        return None
    signals = document["rollback_signals"]
    return signals if isinstance(signals, list) else None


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
    parser = argparse.ArgumentParser(description="Report /metrics rollback signals.")
    parser.add_argument("--url", required=True, help="base URL, e.g. http://127.0.0.1:PORT")
    parser.add_argument("--model", default=None, help="only report this model's signals")
    parser.add_argument("--watch", type=positive_float, default=None, help="poll every S seconds")
    parser.add_argument("--timeout", type=positive_float, default=None, help="watch budget in seconds")
    args = parser.parse_args(argv)

    url = args.url.rstrip("/") + "/metrics"
    if args.watch is None:
        signals = fetch_signals(url)
        if signals is None:
            print("rollback_signal: /metrics cannot be read or has no rollback_signals key", file=sys.stderr)
            return 2
        return 1 if print_signals(signals, args.model) else 0

    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    while True:
        signals = fetch_signals(url)
        if signals is None:
            print("rollback_signal: /metrics cannot be read or has no rollback_signals key", file=sys.stderr)
            return 2
        if print_signals(signals, args.model):
            return 1
        if deadline is not None and time.monotonic() >= deadline:
            return 0
        if deadline is None:
            time.sleep(args.watch)
        else:
            time.sleep(min(args.watch, max(0.0, deadline - time.monotonic())))


if __name__ == "__main__":
    sys.exit(main())
