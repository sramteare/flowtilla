# EU0120 nemo-ds: Basalt 0.10.0 -> 0.12.0 for NemoChonk and DeepSeek V4.1 Flash

Status: canaries done 2026-12-31. Nothing is promoted; the orchestrator promotes after this report. Method: the Qwen4
lane's run, `eu-catchup-0120.md` (same canary tool, same build options, same promote and rollback path). Counts and
timings only; every prompt is synthetic.

Verdicts:

- **NemoChonk: GO.** Every correctness row passes on both engines. 0.12.0 is faster on every timing, by 25-40%.
- **DeepSeek: GO, with one flagged item.** Every correctness row passes on 0.12.0. Decode is level or faster:
  +4.4% split, +3.8% one card (Basalt's own bench). Prefill is level or faster. Flagged: in split mode, a prompt
  of about 2k tokens takes 0.10 s longer to its first token (+11%). At 28k tokens it is level, and at 93k it is
  faster. No sign of the 0.10 -> 0.11 bus-share slowdown.

## 1. Builds

Both builds are v0.12.0 09a63c289, each in its own git worktree of the Basalt source. The cmake options match the
Qwen4 0.12.0 build: Ninja, Release, `CMAKE_CUDA_ARCHITECTURES=120`, `BASALT_PYTHON_ENV=OFF`. Both builds end rc=0.

| model | build | `BASALT_MODELS` | wrapper (not referenced by any live config) |
|---|---|---|---|
| NemoChonk | `basalt-builds/basalt-0120-m5` | `qwen4exp;museglimmer;mistral5` | `engine-bin-0120m5.sh`: the `engine-bin-0100m5.sh` shape, `--max-running 6` |
| DeepSeek | `basalt-builds/basalt-0120-ds` | `deepseek41` | `engine-bin-0120ds.sh`: the `engine-bin-0100ds.sh` shape, split 6 / otherwise 4, `--list-flags` to the binary alone |

Flag lists against 0.10.0 (`--list-flags`):

- NemoChonk build: drops `--control-vector*` and `--cvec-*`, which no config or code uses. Adds `--adapter`,
  `--conversation-cache-page-lock`, `--conversation-cache-park-mode`, `--diag-tensor-link`, `--kv-disk` and
  `--late-edit-checkpoint`.
- DeepSeek build: adds only, nothing dropped.
- EU8's flag probe sends no flag a binary does not list.

## 2. Setup

- Test router: the checkpoint 25 binary (main 0c2ecbb8, wire profile v011), on its own port. Every card came
  through a placed hold on the live router (`POST /v1/cards {"place": {"cards": 1|2, "max-s": ...}}`), released on
  every exit. A placed hold picks its own card, so a model did not always run on its home card. Both engines of a
  pair always ran on the same card, one after the other.
- Three kinds of runs:
  1. `tools/canary/upgrade_canary.py`, as in the Qwen4 lane: the pack, `max-running 2`, context 8,192, vision
     dynamic, wire tap, raw binaries, 5 perf runs.
  2. **Live-entry A/B**: the checkpoint 25 config entry copied whole. Only `engine-bin` (the 0.10.0 or 0.12.0
     wrapper), the conversation-cache folder and a wire tap change. So the same pack, slot count, context, VRAM
     budget, cache settings, vision and default reasoning effort. Probes: tool calls, thinking off, forced
     calls, short decode, a 93k-token needle prompt, parallel slots, `/metrics`.
  3. DeepSeek only: `basalt-bench` from the 0.10.0 build for both engines, as ds-bisect did. Decode fixtures
     conv, struct and prose with seed 1, prefill at 16,384 and 65,536 tokens, 3 repetitions. Order: 0.10, 0.12,
     0.12, 0.10, giving 6 samples per engine per figure.
- Engine choice that differs, not a flag we pass: Basalt's own `auto flags` pick 15 pool workers on 0.10.0 and 23 on
  0.12.0, on both models. Everything else in the engine's INFO line is identical apart from the version
  (context, `batch_slots`, `spec`, `lookup`, resident size).

## 3. NemoChonk (Mistral 5 Nano, MXFP4 pack)

Each line is 0.10.0 -> 0.12.0.

| check | 0.10.0 | 0.12.0 | result |
|---|---|---|---|
| canary: conversation, tool (stream and not), image, vision fields | PASS | PASS | PASS |
| canary compare 1-4: prompt tokens / finish / SSE shape | 22, 20, 22, 22 / stop / 6 events | the same | PASS |
| canary decode tok/s (median of 5) | 313.5 (runs 311-336) | 440.8 (runs 414-447) | +40.6% |
| canary prefill tok/s | 10,570 | 14,190 | +34.3% |
| canary TTFT s | 0.192 | 0.143 | -25.5% |
| live entry, short decode, ~2k prompt (median of 3; two A/Bs, both orders) | 300 / 286 | 371 / 362 | +24% / +27% |
| live entry, short prompt TTFT s | 0.185 / 0.191 | 0.130 / 0.139 | faster |
| live entry, long context: 92,907-token prompt, TTFT s | 7.21 | 5.20 | -28% |
| long context prefill / decode tok/s | 12,890 / 303 | 17,880 / 403 | +39% / +33% |
| long context needle found | yes | yes | PASS |
| 6 parallel slots: answered / aggregate tok/s / TTFT s | 6 of 6 / 607 / 0.46 | 6 of 6 / 821 / 0.28 | PASS, +35% |
| tool call, auto (2 runs) | PASS | PASS | PASS |
| forced named call: thinking on / off; `tool_choice: required` | PASS | PASS | PASS |
| `not_understood` (malformed / unknown_word) | 0 / 0 | 0 / 0 | PASS |
| `wire_profile` | v010, 0.10.0 | v011, 0.12.0, not unverified | PASS |
| `/v1/rollback_signals` | `[]` | `[]` | PASS |

Same on both engines, so not a regression:

- **Thinking off.** With `reasoning_effort: "none"` or `enable_thinking: false`, NemoChonk still returns about 100 to
  230 characters of reasoning on 0.10.0 and on 0.12.0. The answer itself is right. The family passes `none`
  through to `[MODEL_SETTINGS]`, as Python does. Follow-up question, not part of this move: does Mistral 5 Nano
  honour `none`?
- **The smoke step's chat check.** `basalt_smoke.sh` allows 16 tokens. The model can spend them all on reasoning
  and end at `length` with no content. It failed once on each engine, and passed on 0.12.0 in the rerun. The
  stream, cancel, unload and VRAM steps passed on both.

## 4. DeepSeek V4.1 Flash (1214 UD-Q2_K_XL mxfp8engram vision pack)

Live runs DeepSeek split on both cards, with a single card 0 as its second placement, so both modes were measured.

### Basalt's bench: decode and prefill

Means of 6 samples, 0.10.0 -> 0.12.0:

| mode | conv | struct | prose | decode, all tokens | pp16384 | pp65536 |
|---|---|---|---|---|---|---|
| split, 2 cards | 145.3 -> 155.7 | 262.0 -> 270.2 | 122.2 -> 130.7 | 212.8 -> 222.2 (+4.4%) | 4,405 -> 4,456 (+1.2%) | 5,609 -> 5,736 (+2.3%) |
| one card | 105.2 -> 107.8 | 204.5 -> 212.2 | 89.9 -> 94.7 | 161.5 -> 167.6 (+3.8%) | 4,017 -> 4,414 (+9.9%) | 5,012 -> 5,929 (+18.3%) |

- The one-card pp16384 on 0.12.0 has one slow sample (sd 466). Every other figure has an sd of 2-31.
- These are tok/s, decode fixtures and prefill.
- Host load rose to 13 during the one-card runs, from other work on the box. That affects both engines, in the
  interleaved order.

### Router A/B with the live entry

Short prompt is about 2k tokens, median of 3. Long is the 92.9k needle prompt, or 27.9k in the order-swapped split
rerun.

| check | split: 0.10.0 | split: 0.12.0 | one card: 0.10.0 | one card: 0.12.0 |
|---|---|---|---|---|
| short TTFT s (two A/Bs in split, both orders) | 0.915 / 0.933 | **1.022 / 1.037** | 1.127 | 0.950 |
| short prefill tok/s | 2,215 / 2,173 | 1,981 / 1,952 | 1,795 | 2,132 |
| short decode tok/s | 113.5 / 110.4 | 116.9 / 111.2 | 88.0 | 182.7 |
| long 92.9k: TTFT s / prefill tok/s | 14.13 / 6,573 | 13.64 / 6,811 | 14.20 / 6,544 | 12.86 / 7,226 |
| long 92.9k: decode tok/s | 123.7 | 120.6 | 92.8 | 97.9 |
| long 27.9k (split rerun): TTFT s / decode tok/s | 4.85 / 118.2 | 4.87 / 125.6 | - | - |
| needle found | yes | yes | yes | yes |
| parallel slots (6 split, 4 one card): answered / aggregate tok/s | 5 of 6 and 6 of 6 / 373 and 395 | 6 of 6 twice / 457 and 473 | 4 of 4 / 224 | 4 of 4 / 249 |
| tool call auto; forced on / off; required | PASS | PASS | PASS | PASS |
| thinking off (both switches): no reasoning, an answer | PASS | PASS | PASS | PASS |
| `not_understood` (malformed / unknown_word) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| `wire_profile`, `rollback_signals` | v010 0.10.0, `[]` | v011 0.12.0, not unverified, `[]` | v010, `[]` | v011, `[]` |

Notes on the router A/B:

- The single-run decode figures on this pack swing with lookup drafting on the repeated filler text. One short run
  on one card read 86, then 219, then 88 tok/s. Read decode from the bench above.
- The 5 of 6 on 0.10.0 split: one stream came back with no timed tokens. That was on the current engine, and the
  order-swapped rerun answered 6 of 6.

### Canary, one card

`upgrade_canary.py`, smoke skipped because of its 16-token budget:

| check | 0.10.0 | 0.12.0 | result |
|---|---|---|---|
| conversation, tool, image, vision fields | PASS | PASS | PASS |
| compare 1-4: prompt tokens / finish / SSE shape | 37, 35, 37, 37 / stop / 6 events | the same | PASS |
| decode tok/s (median of 5) | 93.8 | 122.0 | +30% (repeated perf prompt, lookup-sensitive; see the bench) |
| prefill tok/s | 1,751 | 2,020 | +15.4% |
| TTFT s | 1.169 | 1.013 | -13.4% |

The report's `compare:N` columns show completion tokens. Prompt tokens are the ones in the table, equal on both
engines.

### Flagged: split-mode TTFT on short prompts

- In split mode, a prompt of about 2k tokens reaches its first token about 0.10 s later on 0.12.0: 1.02-1.04 s
  against 0.91-0.93 s. The A/B was run in both orders, with 3 runs each and a spread of 0.04 s.
- At 27.9k tokens TTFT is level (4.87 against 4.85 s). At 92.9k, 0.12.0 is faster (13.64 against 14.13 s). On one
  card, 0.12.0 is faster at every length.
- Bench prefill at 16k and 64k in split mode is level or faster.
- So this is a fixed cost of about 0.1 s on short split prompts, not a throughput loss.
- DeepSeek is the reviewer, and its prompts are long, so the effect on its traffic is small. It is over the 3%
  bar, so the promotion call is the orchestrator's.

## 5. Promote and rollback

Rehearsed on the test router with the live entry copied whole, both orders, for each model: 0.12.0 started and
answered, then 0.10.0 started and answered. `wire_profile`, `not_understood` 0/0 and `rollback_signals` `[]`
held on each side. The checkpoint 25 router accepts 0.12.0 engines; Qwen4 already runs on 0.12.0 since that
restart.

Promote, one model at a time:

1. NemoChonk: in the live config's `nemochonk` entry, set
   `"engine-bin"` -> `engine-bin-0120m5.sh`.
2. DeepSeek: in the live config's `deepseek-v4.1-flash` entry, set `"engine-bin"` -> `engine-bin-0120ds.sh`.
   Keep `stall-seconds` 300 and both placements.
3. Roll the router with the drained restart. Watch
   `tools/canary/rollback_alert.sh http://127.0.0.1:8000 <alias> <questions file> 1800`.
   Check `/metrics?model=<alias>`: `wire_profile` should read v011 / 0.12.0 and `not_understood` 0/0.

Roll back, per model: put its `"engine-bin"` back to `engine-bin-0100m5.sh` or `engine-bin-0100ds.sh`, then
restart. Nothing else changes. Keep `basalt-0100-m5` and `basalt-0100-ds` for at least 24 h.

Watch items after promotion:

- DeepSeek split TTFT on short prompts (section 4).
- Host CPU: 0.12.0 picks 23 pool workers instead of 15, on both models, while they share the host.
- The `WAIT` heartbeat gap from the Qwen4 report: a KV-room wait beside a disk write, longer than the batch silence
  limit.

Not covered:

- An 8-hour soak.
- A KV-full batch beside a disk write (the only case that prints `WAIT`).
- NemoChonk and DeepSeek co-resident under real traffic on 0.12.0.
- The 0.12.0 wire transcripts are not committed: they are synthetic and kept with the run notes, with no path scan
  done for the repo.
