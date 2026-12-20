# Engine-upgrade canary

`upgrade_canary.py` checks one model, one card, two engines — the CURRENT
engine and the CANDIDATE engine — one after the other on the same card, then
compares them and ends in a pass/fail report. It reserves the card itself
through the card holds (router `POST /v1/cards`), so run it through the same
booking that gives it the card; it waits until the card is clear, runs the
candidate through `tools/smoke/basalt_smoke.sh`, then boots each engine under
`flowtilla` in turn and probes it:

- conversation: 3 turns, one `x-session-id` session; turns 2 and 3 must
  report cached prompt tokens;
- tool: a required `get_weather` tool call, streaming and non-streaming;
- image: a small generated PNG, when vision is on (`--vision on`, or `auto`
  and `/props` reports vision for the model);
- `--model-vision off|on|dynamic` is written into the model entry as
  `"vision"` — `"off"` for `off`, and `"dynamic"` for both `on` and `dynamic`
  (the config schema accepts `off`/`dynamic`/`cpu`/a GPU number, not `on` or a
  boolean). If `--model-vision` is given it is the effective model vision;
  otherwise the effective vision is `off` when `--vision off` and `dynamic`
  otherwise, so the default asks for vision. `--vision on` with
  `--model-vision off` and `--vision off` with `--model-vision on` or
  `dynamic` are rejected. A text-only pack therefore needs `--model-vision
  off` (or `--vision off`). `--vision` still decides, in `auto` mode from
  `/props` modalities, whether the image probe runs. When vision was asked
  for (`on` or `dynamic`) but an engine's `/props` reports vision as not
  true, that engine FAILs `vision:<engine>` with "vision was asked
  (--model-vision <value>, written as <written>) but the model reports no
  vision" instead of SKIP; when `/props` is missing or not 2xx, or the
  engine never became ready, the note is "cannot tell whether the model
  reads images (/props missing)". Effective `off` keeps the image probe
  SKIP and the vision check SKIP.
- compare set: 4 fixed prompts, streaming — prompt tokens, finish reason
  and SSE event shape are compared (text is not: decode is not
  deterministic);
- perf: median of `--runs` long-prompt runs — TTFT, decode tok/s and
  prefill tok/s, compared against `--threshold` percent. Each perf run
  starts its prompt with a unique nonce line, so no run reuses the prefix
  cache from a previous run.
- conversation: the first turn uses a fixed generated text of at least
  ~1500 tokens, and the generated config sets
  `conversation-cache-min-tokens` to 1024, so the conversation cache
  applies to that first turn. The generated config also sets
  `server.model-cache-mib` to 0.

## Real run

    python3 tools/canary/upgrade_canary.py \
      --card 1 --router http://127.0.0.1:8000 \
      --flowtilla target/release/flowtilla \
      --current-engine <current engine binary> \
      --candidate-engine <candidate engine binary> \
      --pack <model pack> --alias <alias> --out <report dir>

Add `--skip-smoke` to skip the smoke step. The card is released on every
exit path, including SIGINT/SIGTERM.

## Dry run

    python3 tools/canary/upgrade_canary.py --dry-run --card 0 \
      --current-engine <current knobs.json> --candidate-engine <candidate knobs.json> \
      --pack <any file> --out <report dir>

`--dry-run` uses `fake_flowtilla.py` next to the script (or `--flowtilla
fake_flowtilla.py`), skips the smoke step, and otherwise runs the same code
path. The "engines" are JSON knob files:
`{"decode_tok_s": 200, "ttft_ms": 200, "decode_scale": 1.0, "drop_tool_call": false,
"vision": true, "finish": "length", "never_ready": false, "usage_chunk": true}`.

## Capturing wire transcripts

Add `--wire-tap` and run the canary on a spare card (not the live router).
Each engine gets its own `wire-tap` directory, and transcripts are laid out
as `<out>/wire/<engine>/<alias>/<generation>.wire`, and the report lists the
resulting `*.wire` files relative to `--out`; a `wire:<engine>` check fails
when an engine writes no transcript with the `# flowtilla wire tap v1`
header. The canary's probes are synthetic (no user data), so captured
transcripts contain only the canary's own prompts and replies.

Never set wire-tap on the live router.

After a passing capture, check the files for local paths and review them
before copying:

    find <out>/wire -type f -name '*.wire' -exec grep -n -e "/h""ome/" -e "/U""sers/" -e "/r""oot/" -e "~""/" {} +

No matches are allowed. Also scan by eye for hostnames, user names and
tokens. Then copy the reviewed files to
`crates/flowtilla-engine/tests/data/wire/<engine version>/` and run:

    cargo nextest run -p flowtilla-engine -E 'test(wire)'

## Report and exit codes

`<out>/report.md` is a table (check, current, candidate, result, note)
followed by the overall PASS/FAIL; `<out>/report.json` records everything
(the per-engine probe results, `/props` bodies, perf runs and medians).
Each check also prints one line: `PASS <check>`, `FAIL <check>: <why>` or
`SKIP <check>: <why>`.

Exit 0 when every non-SKIP check passes, 1 when any check FAILs, 2 for a
setup error (bad option, missing file, router refused the reservation).

## Tests

    python3 -m unittest discover -s tools/canary/tests -p 'test_upgrade_canary.py'
