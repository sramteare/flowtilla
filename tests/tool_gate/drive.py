#!/usr/bin/env python3
"""TG1c (plan §10.2), the tool compatibility gate's driver.

Loads the operator tool `--tools-dir/llm-stats` as a module (the file has no
.py suffix, so it goes through importlib.machinery.SourceFileLoader), points
it at the running Flowtilla on `--port` through the tool's own `configure()`,
and runs the tool's OWN parsing against it: `detect()`, `server_info()`,
`server_cards()`, `basalt_counters()` of the tool's own `get("/metrics")` and
the `get("/slots")` rows of TG1b-1. One JSON object of the parsed fields goes
to stdout; a field that raises is recorded as `{"error": "<type>: <msg>"}` and
the run continues. The tool file is read from the tools dir at run time only -
it is never edited, copied or vendored, and no bytecode cache is written
beside it.

usage: python3 -I drive.py --tools-dir DIR --port N [--proc-root P]
"""

import argparse
import importlib.machinery
import importlib.util
import json
import os
import sys
import types

# The /slots row keys the gate projects every row on: the figures `llm-stats`
# reads from a row (llm-stats 258-264 row_ctx, 960-1000 model_header,
# 1024-1140 total_sample, 1580-1625 the slot lines), past the three R5.4 tags
# (`resident`, `cards`, `gpu_mode`) the tagged rows carry, and past the three
# console figures (`accept_pos`, `accept_hist`, `hit`) - the review LOW of
# TG1b-1 round 2 also records `api`, `model`, `draft_len` and `path`, so a
# regression in any of the 23 keys fails the gate. `card` is NOT among them:
# the tool reads one at 1543 and Python never sends it.
ROW_KEYS = (
    "id", "n_ctx", "is_processing", "state", "ctx_used", "tok_s", "generated",
    "max_tokens", "prompt_tokens", "prefill_done", "reused", "ttft_s",
    "prompt_ms", "started", "drafts_offered", "drafts_accepted", "hit",
    "api", "model", "draft_len", "path", "accept_pos", "accept_hist",
)


def load_tool(path):
    """The tool as a module: SourceFileLoader on the extension-less file."""
    loader = importlib.machinery.SourceFileLoader("llm_stats_tool", path)
    spec = importlib.util.spec_from_loader("llm_stats_tool", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(
        description="run llm-stats' own parsing against a running server")
    ap.add_argument("--tools-dir", required=True,
                    help="the directory holding llm-stats")
    ap.add_argument("--port", type=int, required=True,
                    help="the running Flowtilla's port")
    ap.add_argument("--proc-root", default=None,
                    help="LLM_STATS_PROC override for the tool (none of the "
                         "parsed fields reads /proc today)")
    args = ap.parse_args()

    if args.proc_root:
        # The tool's own override (server_gpus/server_gpu_flags read it at
        # call time); the parsed fields do not read /proc.
        os.environ["LLM_STATS_PROC"] = args.proc_root
    # Nothing is ever written beside the tool: no bytecode cache in the
    # tools dir, the file stays exactly as the operator left it.
    sys.dont_write_bytecode = True

    out = {}
    try:
        mod = load_tool(os.path.join(args.tools_dir, "llm-stats"))
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1

    # The tool's own start-up path, as `llm-stats --host 127.0.0.1 --port N
    # --once` would take it: configure() builds the target's state and loads
    # it into the globals the parsing functions read (BASE among them).
    try:
        mod.configure(types.SimpleNamespace(
            host="127.0.0.1", port=[args.port], engine="auto",
            gpus="auto", once=True, rediscover=None))
    except Exception as e:
        print(json.dumps({"error": f"configure: {type(e).__name__}: {e}"}))
        return 1

    def call(name, *a):
        fn = getattr(mod, name, None)
        if not callable(fn):
            return {"error":
                    f"AttributeError: llm-stats defines no callable '{name}'"}
        return fn(*a)

    def field_info():
        r = call("server_info")
        if isinstance(r, dict):          # the recorded error of call()
            return r
        if isinstance(r, tuple) and len(r) >= 2:
            return {"model": r[0], "ctx": r[1]}
        return {"error": f"TypeError: server_info() returned "
                         f"{type(r).__name__}, not (model, ctx, data)"}

    def field_counters():
        if not callable(getattr(mod, "get", None)):
            return {"error":
                    "AttributeError: llm-stats defines no callable 'get'"}
        body = mod.get("/metrics")       # the tool's own read; an HTTP error raises
        return call("basalt_counters", body)

    def field_slots():
        """TG1b-1: the tool's own `/slots` read, every row projected on the
        keys the tool reads from one, and the resident groups the tool's own
        `model_groups()` splits them into (llm-stats 921-936: one `None` group
        for rows that name no resident)."""
        if not callable(getattr(mod, "get", None)):
            return {"error":
                    "AttributeError: llm-stats defines no callable 'get'"}
        rows = mod.get("/slots")         # the tool's own read; an HTTP error raises
        # The tool's own guard (llm-stats 1189-1190): a body that is not a list
        # - a null one, a failed read - renders as no rows at all.
        rows = rows if isinstance(rows, list) else []
        if not callable(getattr(mod, "model_groups", None)):
            return {"error":
                    "AttributeError: llm-stats defines no callable 'model_groups'"}
        return {"rows": [{key: row.get(key) for key in ROW_KEYS}
                         for row in rows if isinstance(row, dict)],
                "groups": [group[0] for group in mod.model_groups(rows)]}

    for name, field in (("engine", lambda: call("detect")),
                        ("info", field_info),
                        ("cards", lambda: call("server_cards")),
                        ("counters", field_counters),
                        ("slots", field_slots)):
        try:
            out[name] = field()
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}"}

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
