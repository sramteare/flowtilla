# MVP cutover: telemetry overhead

Status: TM12. The harness is in `tools/bench/`; the telemetry-on/off record below is filled in once TM8 and TM10
are merged, and is read before PB1's performance gate (plan, telemetry §5).

Telemetry must cost a client nothing it can measure: handlers run on the telemetry thread, and the inference path
only makes non-blocking sends of data it already holds (plan, telemetry §3 and §5). This page says how that is
checked on the fake engines, what the check can and cannot see, and what it recorded. The real-GPU backstop is the
PB1 `llm-bench` performance gate ([pass-bar.md](pass-bar.md) §2.1).

## 1. What the harness does

`tools/bench/telemetry_overhead.py` runs two Flowtilla binaries, BASE (telemetry off) and CANDIDATE (telemetry on),
each in front of the paced fake engine `tools/bench/fake_openai_engine.py` (the `openai_child` profile). Per round it
starts one side, sends `--requests` streamed chat requests (`--concurrency` at a time, each with
`stream_options.include_usage`), stops it, then does the same for the other side. Rounds alternate the order
(BASE first in odd rounds, CANDIDATE first in even ones), so a slow moment on the host and any warm-up effect land
on both sides alike.

```
python3 tools/bench/telemetry_overhead.py --base BIN --candidate BIN --work DIR
    [--base-env K=V ...] [--candidate-env K=V ...] [--requests 40] [--rounds 4]
    [--concurrency 1] [--tokens 64] [--step-ms 5] [--first-ms 20] [--out RESULTS.json]
```

`--work` has no default: every config, log, pid record and result of the run goes under it. Exit 0 is PASS, 1 is
FAIL, 2 is a usage error or a side that would not start (including a failed warm-up request). SIGTERM ends the run
with 143 and Ctrl-C with 130; both stop the servers and the fakes the run started (`pids.jsonl` under `--work`
lists them). The fake also exits on its own when its parent goes away. A harness killed with SIGKILL cannot clean
up: the server runs in its own session and keeps the fake alive, so stop the pids in `pids.jsonl` by hand. Standard
library only; the unit tests are
`python3 -m unittest discover -s tools/bench -p 'test_*.py'`, and set `FLOWTILLA_BIN` to a built binary to run the
end-to-end ones.

Every figure is taken on the client, because that is where a router's cost shows:

- **TTFT**: from sending the request to the first SSE frame that carries content.
- **Decode rate**: `(completion_tokens - 1) / (t_last - t_first)`, from the first to the last content frame, with
  `completion_tokens` from the usage frame.
- **Failed**: an HTTP error, a transport error, no TTFT, no `[DONE]` frame, or no content frame.

## 2. The verdict

The pass bar of [pass-bar.md](pass-bar.md) §2.1, CANDIDATE against BASE:

| figure | allowed |
|---|---|
| decode median | at most 3% lower |
| TTFT median | at most max(10% of the base, 30 ms) higher |
| TTFT p95 | at most max(15% of the base, 60 ms) higher |
| failed requests | none on either side |
| TTFT p99 | reported, not gated |

The decode row also fails, with the reason "decode above the engine's pace (frames coalesced)" (section 3), when
a side's decode median is above 1.5 × `1000 / --step-ms` tok/s, or when any of its requests had fewer content frames
than `completion_tokens` (the fake sends one piece per frame, so fewer frames means pieces were merged).

## 3. What it can see

The fake sends one piece every `--step-ms`. That pace bounds what the decode figure can show:

- **A cost per piece below `--step-ms`** is hidden from the decode rate: the router has the slack between pieces,
  and the client still reads the engine's pace. Such a cost shows in the TTFT figures (the frames before the first
  content one) and in the tails, and only if it is large enough to clear their margins.
- **A cost per piece above `--step-ms`** makes the router fall behind. The pieces queue and reach the client in one
  burst (in the 8 ms plant below, still one piece per frame, but all at once): a much later TTFT and a decode rate
  far *above* the engine's pace. A router that merges pieces into fewer frames shows the same way, and the frame
  count catches it exactly. Read naively, that is a faster decode, and it would pass a "no more than
  3% lower" gate. The pace check in section 2 turns it into a FAIL.

So the harness is a check for per-delta work that costs more than the engine's step and for any added latency before
the first token, not a microbenchmark of a send. A cost under the step needs a smaller `--step-ms` to show in the
decode figure, and the PB1 gate on real engines remains the final word.

## 4. Proof that it fails a plant

Two plants, each a busy-wait added per streamed delta in the router's SSE writer, built as CANDIDATE against an unchanged
BASE, at the defaults (`--step-ms 5`, 40 requests × 4 rounds, concurrency 1, 64 tokens):

- **2 ms per delta** (under the step): the decode and TTFT figures stay inside the margins, so the run PASSes. This
  is the bound in section 3, and is why the proof plant costs more than the step.
- **8 ms per delta** (over the step): FAIL, exit 1.

To reproduce: `bash tools/bench/plant_per_delta.sh` builds BASE and the planted CANDIDATE from the working tree,
restores `sse.rs` byte for byte before the run, and exits 0 only when the harness FAILs the plant on its decode row
(`PLANT_MS=2` gives the plant under the step, which PASSes, so the script then exits 1).

| figure | BASE | CANDIDATE (8 ms plant) | change | allowed | |
|---|---|---|---|---|---|
| decode median (tok/s) | 196.76 | 7877.45 | +3903.64% | -3.00% | FAIL (frames coalesced) |
| TTFT median (ms) | 21.36 | 534.27 | +512.92 ms | +30.00 ms | FAIL |
| TTFT p95 (ms) | 22.64 | 539.55 | +516.91 ms | +60.00 ms | FAIL |
| failed | 0 | 0 | +0 | +0 | PASS |
| TTFT p99 (ms) | 34.50 | 542.83 | | not gated | |

The A/A run (the same binary as both sides) PASSes at the same settings:

| figure | BASE | CANDIDATE | change | allowed | |
|---|---|---|---|---|---|
| decode median (tok/s) | 197.03 | 194.97 | -1.05% | -3.00% | PASS |
| TTFT median (ms) | 21.23 | 21.47 | +0.23 ms | +30.00 ms | PASS |
| TTFT p95 (ms) | 26.52 | 22.71 | -3.81 ms | +60.00 ms | PASS |
| failed | 0 | 0 | +0 | +0 | PASS |
| TTFT p99 (ms) | 36.33 | 46.06 | | not gated | |

The A/A decode change (about 1% here) is the noise floor on a shared host; the 3% decode margin leaves room for it,
but a busy host can exceed it. Run the record on a quiet host, and repeat an A/A next to it.

## 5. The off switch

BASE and CANDIDATE are the SAME binary: BASE runs with `FLOWTILLA_TELEMETRY=off` (passed with `--base-env
FLOWTILLA_TELEMETRY=off`), CANDIDATE with the variable unset. Python has no such switch: Basalt always runs its telemetry
(basalt @ 0db0a4faa serve/server.py 816). The switch exists only for this record and is not in `--help`.

- It is read once, at boot. Only the exact value `off` turns telemetry off; unset, empty, `OFF`, `0` and every other
  value leave it on.
- An OFF boot logs one warning line naming what does not run: the hardware sampler, the telemetry hub, the monitor
  rings and the engine-log tails, and the routes `/api/logs`, `/api/logs/stream`, `/api/monitor` and
  `/api/monitor/clear`, which then answer the fallback's 404.
- Everything else is the ON server's: the books, the registry, the loads and every other route. A chat answer is the
  same on and off (`crates/flowtilla-server/tests/telemetry_off_switch_bin.rs`).
- `/metrics` answers normally in an OFF boot: today it is built from the router core's own state (the status rows the
  actor reports), not from the telemetry hub, so the switch does not touch it. When TM10b-2 wires the hub into
  `/metrics`, the switch has to cover that block too: the warning names it and the test asserts what it answers.
- Two telemetry pieces still run in an OFF boot, so BASE pays for them and the record understates their cost: the
  `srv` log tee (the tracing layer installed at start-up, before the switch is read; with no ring task its sends
  return at once, but each flowtilla INFO-and-up event is still formatted before the send, so BASE pays a per-log
  cost) and the per-request spans (`telemetry/spans.rs`; exported only when an OTLP endpoint is set).

## 6. The record

Taken 2026-12-13 on the quiet host at the defaults (40 requests, 4 rounds, concurrency 1, 64 tokens, `--step-ms 5`,
`--first-ms 20`), one release binary built from `6b234c1` (`cargo build --release -p flowtilla-server`) used as both
sides. BASE ran with `FLOWTILLA_TELEMETRY=off`, CANDIDATE with it unset.

### Telemetry OFF (BASE) vs ON (CANDIDATE)

| figure | BASE | CANDIDATE | change | allowed | |
|---|---|---|---|---|---|
| decode median (tok/s) | 196.71 | 196.67 | -0.02% | -3.00% | PASS |
| TTFT median (ms) | 21.43 | 21.42 | -0.01 ms | +30.00 ms | PASS |
| TTFT p95 (ms) | 22.38 | 21.79 | -0.58 ms | +60.00 ms | PASS |
| failed | 0 | 0 | +0 | +0 | PASS |
| TTFT p99 (ms) | 23.40 | 23.36 | | not gated | |

### A/A (the same binary on both sides)

| figure | BASE | CANDIDATE | change | allowed | |
|---|---|---|---|---|---|
| decode median (tok/s) | 196.66 | 196.60 | -0.03% | -3.00% | PASS |
| TTFT median (ms) | 21.43 | 21.44 | +0.01 ms | +30.00 ms | PASS |
| TTFT p95 (ms) | 21.84 | 21.85 | +0.01 ms | +60.00 ms | PASS |
| failed | 0 | 0 | +0 | +0 | PASS |
| TTFT p99 (ms) | 22.48 | 22.61 | | not gated | |

The margin read before PB1's performance gate is the CANDIDATE's change on each gated row: none of the gated rows
moves beyond the noise floor at this commit.

Scope note: this commit carries TM10b-2a's telemetry and this item's off switch, but not yet TM8 (per-request
records) or TM10's JSON `/metrics` hub assembly. Re-take this record once those merge; when the hub is wired into
`/metrics`, make the OFF switch cover that block too, as section 5 requires.

## Changes

- TM12: the harness, the plant proof and the A/A.
- TM12: the `FLOWTILLA_TELEMETRY` off switch (section 5).
