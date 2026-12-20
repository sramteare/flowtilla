# Card share: two models on one card

Status: design, 2026-12-20. Pulls forward part of the modular plan's phase-6 swap-policy note
(`docs/modular-plan.md`, "Later (phase 6): swap policy"): this is the first rule that lets the router avoid a swap
the Python reference would make. It departs from the reference's `_clash` (`docs/design-rules-scheduling.md` S6) on
purpose, and only when the new option is on.

## Why

Muse Glimmer 1.5 and Qwen4-35B-A3B are both configured on card 0. With `co-resident` on, S6 still treats any shared
card as a clash, so a Qwen4 turn swaps Glimmer out and back (15-48 s each way, 73 swaps in one evening on 2026-12-20).
The coders therefore avoid Qwen4, the fastest model. Both fit on the card together with room for their KV.

## What co-resident does today

`co-resident` lets models on DIFFERENT cards stay loaded together. Every reading of "can these two be loaded
together" goes through `choice::clash` (cards intersect, or either is unknown):

- `choice::conflicts` - the S5 olds list (`schedule/coresident.rs::olds`), the T5 admission (`may_grant`), and
  T14's load beside (`load_beside`);
- `choice::free_of` / `free_key` - R1.4, which placement a model picks;
- `choice::load_of` - R1.5's busy-ness ranking;
- `holds/drain.rs`, `holds/booking.rs` - card holds, which reserve whole cards.

## How the engines size VRAM (Basalt 0.10.0, both builds)

Read in the 0.10.0 source and docs (the `-q4` build has the same flag table, same commit):

- **No engine takes all free VRAM at start.** Glimmer is dense: weights 14.6 GiB plus the DFlash 2 drafter
  (1.74 GiB), vision and batch buffers. Qwen4 places every expert on a 96 GB card (no RAM tier) and about 4.5 GiB of
  fixed overhead.
- **The KV pool is elastic at run time.** `--kv-pool on` (the default) backs cells as conversations grow, up to
  "the free VRAM above the reserve" of the CARD, re-read as other allocations take or free VRAM. The pool shrinks as
  conversations end or park. When the card runs short: Glimmer's new requests wait and a running slot is preempted
  (cells to RAM); Qwen4's elastic KV first takes its own expert cache's last slots (those experts go to RAM, slower
  decode), then waits and preempts. Neither engine crashes when another process takes the room.
- **There is no per-process VRAM ceiling flag.** `--vram-reserve-mib` is the card-wide free VRAM an engine keeps
  untouched, not a cap on its own size. `--kv-pool N` (tokens) or `full` is a FLOOR: N tokens of KV allocated at
  start and never trimmed; a floor that does not fit refuses the start (exit 78, not retried).
- The conversation cache (`conversation-cache-mib`) and `checkpoint-pool-mib` are host RAM, not VRAM.
- `--gpu-plan` (dry run, reads only pack metadata) gives Qwen4's per-card memory plan and `kv.per_token`; Glimmer
  answers `memory: null`.

So two engines on one card cannot be held to a budget by the engine. What can be guaranteed is:

1. each engine STARTS only where its whole budget is free (router gate, below);
2. each holds a KV floor from start (`--kv-pool N`), so the other cannot starve it below that floor;
3. above the floors, the spare is first come, first served, and both engines degrade gracefully when it runs out.

## Live numbers (card 0, 97,887 MiB)

| Measured | Used | Free |
| --- | ---: | ---: |
| Glimmer alone, 6 slots busy at ~100-150k tokens (2026-12-20) | 24.7 GB | 72.0 GB |
| Qwen4 alone (orchestrator's reading) | ~36 GB | ~60 GB |

Glimmer's KV at fp16 is 13 KiB a position: a full 524,288-token conversation is 6.5 GiB, six of them 39 GiB. Its
fixed part is about 19.5 GiB. Worst case alone: ~58.5 GiB. With `kv: int8` (6.9 KiB a position) six full
conversations are 20.7 GiB, worst case ~40 GiB.

Proposed budgets (each includes the engine's CUDA context and its fixed part; the shared reserve is the existing
`engine.vram-reserve-mib` 3,772):

| Model | Budget | Fixed part | KV room in budget | Floor (`--kv-pool`) |
| --- | ---: | ---: | ---: | --- |
| Muse Glimmer 1.5 | 48,000 MiB | ~19.5 GiB | ~27 GiB (~2.1M tokens fp16) | 1M tokens (~13 GiB fp16) |
| Qwen4-35B-A3B | 44,000 MiB | ~36 GB | ~7 GiB | sized from `--gpu-plan` `kv.per_token` at the GPU check |

48,000 + 44,000 + 3,772 = 95,772 MiB, leaving 2,115 MiB of margin on the card. Today's coding load (six Glimmer slots
around 130k tokens) is ~10 GiB of KV, well inside the budget. The budgets are a first cut: the GPU check measures both
engines loaded together and adjusts them.

Decision for the orchestrator: with fp16 KV Glimmer alone can grow past 48,000 MiB (six full-context conversations),
and then Qwen4 cannot join and the router swaps as today (no regression, just no gain at that moment). `kv: int8` on
Glimmer would make its worst case ~40 GiB and the budget would hold by construction. It changes Glimmer's KV
precision, so it is a separate call.

## The rule

Two models may share a card when ALL of these hold; otherwise S6 applies unchanged:

1. the server option `card-share` is on (default off), which requires `co-resident` (refused at start otherwise);
2. both models declare `vram-budget-mib`, and both have known cards (unknown still conflicts with everything);
3. on every card they share, no third model is resident or queued ahead on that card: at most two models per card
   in this version (N-way sharing needs a sum over residents that the pairwise `conflicts` cannot give; later);
4. on every card they share, `budget(a) + budget(b) + vram-reserve-mib <= the card's total MiB` (NVML total; an
   unreadable total means no share);
5. when exactly one of the two is not loaded yet, the card's live free MiB (the router's existing R1.3 reading) is at
   least that model's budget. This is what turns "the resident grew past its budget" into a swap instead of a failed
   start.

Holds keep whole cards: a `CardHold` still clashes with any model on its cards (rule 2 is false for a hold).

## Config keys

- `server."card-share"`: switch, default off. A server option like `co-resident`.
- model entry `"vram-budget-mib"`: integer MiB, the most VRAM the model may hold on each of its cards, the weights,
  its KV and its CUDA context together. Router-only: never passed to the engine. A model without it never shares.
- No new engine keys. Each model's floor uses the engine's `--kv-pool N`. Note: the config schema still reads
  `kv-pool` as a 0.7-era switch (`true` / `false`, and `false` renders `--kv-pool off`, which Basalt 0.8+ refuses). For the
  live roll the floor goes in each engine wrapper (`--kv-pool N`, one wrapper per model already); fixing the
  schema to take a token count or `"full"` is a small separate change in `flowtilla-config`, offered as a follow-up.

## What changes in the router

One new reading, `choice::shares(core, a, b) -> bool` (rules 1-5), and `conflicts(a, b)` becomes
`clash(cards a, cards b) && !shares(a, b)`. Through it:

- **Admission (T4/T5):** a turn of a resident is no longer held behind a queued model that only shares its card
  within budget.
- **Swaps (S5):** a sharing pair is not in each other's olds, so no swap. If rule 5 fails (resident over budget, or
  free VRAM short for any reason), the head conflicts as today and S5 swaps the resident out: the fallback is
  exactly today's behaviour.
- **Load beside (T14) and placement (R1.4 `free_of`/`free_key`):** a model may load beside or pick a placement on a
  card a resident shares within budget.
- **Unchanged:** `load_of` (R1.5) keeps the plain card overlap, since compute is still shared; holds (R2) keep the
  plain clash; `nowhere` (R1.10) is unchanged.
- **Load gate:** a load that goes beside a sharer also passes the existing VRAM gate (`schedule/vram.rs`) with
  `needed = max(min-free-vram-mib, vram-budget-mib)`, bounded by `MIN_FREE_VRAM_WAIT_S` as today, so a reading that
  dropped between the decision and the start waits instead of starting an engine that cannot hold its floor.
- **Card total:** the core keeps NVML's `total_mib` beside each card's free reading (`FreeReading`), from the same
  hardware snapshot.
- **Over budget:** the router cannot cap an engine. When a card's sharers together exceed their budgets (total
  minus free minus outside processes, per card), the router logs one line per crossing and `/v1/cards` shows it
  (`"over_budget": [model]`). It does not end an engine mid-turn. The next load that needs the room swaps per
  rule 5.

## Engine flags each model needs

| Model | Flags (wrapper or entry) |
| --- | --- |
| Muse Glimmer 1.5 | `--kv-pool 1000000` (or the GPU check's figure); optional `kv: int8` (decision above) |
| Qwen4-35B-A3B | `--kv-pool N` from `--gpu-plan` `kv.per_token`; Basalt recommends `kv: int8` for Qwen4 |
| Both | the shared `engine.vram-reserve-mib` (3,772) stays; `max-running 6` stays |

## Tests (router crate, fake hardware)

- `conflicts` with the option off: unchanged on every existing case (all S6 tests stay green).
- Option on: two budgeted models on card 0 that fit do not conflict; one missing a budget conflicts; budgets plus
  reserve over the total conflict; an unreadable total conflicts; unknown cards conflict.
- Rule 3: a third model on the card conflicts with both sharers.
- Rule 5: a non-loaded model whose budget exceeds the live free conflicts; it shares once free comes up.
- Scheduling: a Qwen4 turn with Glimmer resident and fitting loads beside, with no unload effect, and Glimmer's
  queued turns keep being granted while Qwen4 loads; with free short, the same turn swaps Glimmer out as today.
- Holds: a `CardHold` on card 0 still drains both sharers.
- Load gate: a load beside waits for `vram-budget-mib` free and starts when the reading comes up.
- Config: `card-share` without `co-resident` refused; `vram-budget-mib` accepted on an entry and not rendered into
  engine words; the every-option and parity sweeps updated.
- Over-budget line and `/v1/cards` field.

## Live roll (the orchestrator's)

1. GPU check, nothing live touched: `--gpu-plan` for Qwen4 with the chosen `--kv-pool` and `kv`, to set its floor
   and confirm its fixed part.
2. Build the PR's router; run it on a spare port with a copy of `config-eu.json` plus `card-share: true` and the two
   budgets, and the wrappers with `--kv-pool`. Load Glimmer, then send a Qwen4 request: expect no swap line, both
   resident on card 0, and `nvidia-smi` card 0 under 95,772 MiB. Run a Glimmer and a Qwen4 coding turn together.
3. Reverse the order (Qwen4 first, then Glimmer) and repeat.
4. Force the fallback: fill Glimmer's KV (long contexts on all six slots) until card 0's free is under 44,000 MiB,
   then send Qwen4: expect today's swap, not a failed start.
5. Roll at the next checkpoint: config gets `card-share: true` and the budgets; wrappers get `--kv-pool`. Rollback
   is `card-share: false` (behaviour is exactly today's) and a router restart, which keeps sessions.
