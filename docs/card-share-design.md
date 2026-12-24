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

Decided (2026-12-20): Glimmer keeps fp16 KV. With fp16, Glimmer alone can grow past 48,000 MiB (six full-context
conversations); Qwen4 then cannot join and the router swaps as today, which is the designed fallback. `kv: int8` would
cap Glimmer's worst case at ~40 GiB, but it changes the coders' model output, so it stays a later, separate decision
backed by the fallback and over-budget lines' counts.

## The rule

Two models may share a card when ALL of these hold; otherwise S6 applies unchanged:

1. the server option `card-share` is on (default off), which requires `co-resident` (refused at start otherwise);
2. both models declare `vram-budget-mib` for that card (a per-card budget that leaves the card out never shares it), and
   both have known cards (unknown still conflicts with everything);
3. on every card they share, no third model is resident or queued ahead on that card: at most two models per card
   in this version (N-way sharing needs a sum over residents that the pairwise `conflicts` cannot give; later);
4. on every card they share, `budget(a, card) + budget(b, card) + vram-reserve-mib <= the card's total MiB` (NVML total; an
   unreadable total means no share);
5. when exactly one of the two is not loaded yet, the card's live free MiB (the router's existing R1.3 reading) is at
   least that model's budget on that card. This is what turns "the resident grew past its budget" into a swap instead of a failed
   start.

Holds keep whole cards: a `CardHold` still clashes with any model on its cards (rule 2 is false for a hold).

## Config keys

- `server."card-share"`: switch, default off. A server option like `co-resident`.
- model entry `"vram-budget-mib"`: the most VRAM the model may hold on its cards, the weights, its KV and its CUDA
  context together. Either an integer MiB for every card, or an object of card numbers to MiB for one figure per card
  (`{"0": 94000, "1": 40000}`; keys are card numbers as `"gpu"` numbers them, digits with no leading zero; on the
  command line `--vram-budget-mib 0:94000,1:40000`). A card a per-card budget leaves out is never shared. Router-only:
  never passed to the engine. A model without it never shares. The over-budget lines and the `/v1/cards` `usage`
  rows read the budget of each card.
- No new engine keys. Each model's floor uses the engine's `--kv-pool N`. The config schema used to read `kv-pool`
  as a 0.7-era switch, and `false` rendered `--kv-pool off`, which Basalt 0.8+ refuses. It now takes `true` (sent as
  `on`), `"full"` or a token count (`1000000`, `"300k"`, `"1M"`), and refuses `false`, `"off"` and `--no-kv-pool`.
  So the floor goes in each model entry as `"kv-pool": N`.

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
- **No separate load gate:** rule 5 reads the live free VRAM each time the router decides, so a short reading
  turns into a swap before any engine starts. (The first draft also routed the load through `schedule/vram.rs`'s
  wait; that gate's `min-free-vram-mib` is not wired at start-up today, and rule 5 covers the same case.) A reading
  that drops between the decision and the engine's start can still fail that start (the engine refuses a floor that
  does not fit); it then takes the ordinary failed-load path.
- **Reserve:** `card_share_reserve_mib` is the model's `vram-reserve-mib` engine word when the config gives one,
  else 1,024 MiB (Basalt's largest per-model default).
- **Card total:** the core keeps NVML's `total_mib` beside each card's free reading (`FreeReading`), from the same
  hardware snapshot.
- **Fallback line:** when a swap ends a resident that the head would have shared with had rule 3, 4 or 5 held, the
  router logs `[server] card-share: {head} cannot join {old} on card {c}: {why}; swapping`. Counting these lines
  measures how often sharing falls back to a swap.
- **Over budget:** the router cannot cap an engine. Each hardware snapshot sums the VRAM each budgeted model's own
  engine pids hold per card. Crossing above the budget logs
  `[server] card-share: {model} holds {used} MiB on card {c}, over its budget {budget} MiB` once, and dropping back
  logs a "back within its budget" line. While the option is on, every `/v1/cards` row carries
  `"over_budget": [model, ...]` and `"usage": [{"model", "budget_mib", "used_mib"}, ...]` (every resident on the card, its budget and what its pids hold there, null when unknown); with it off the rows are unchanged. The router does not end an engine mid-turn: the
  next load that needs the room swaps per rule 5.

## Sharing one card of a two-card model (P6.15)

A per-card budget lets a model that spans two cards share only one of them. The case that prompted it: DeepSeek in
peer mode (card 0 runs everything, card 1 holds experts) beside NemoChonk on card 1, so a NemoChonk request never
shrinks DeepSeek to one card. Basalt's `peer-reserve-mib` is the VRAM card 1 keeps free beyond what is already in use
when DeepSeek starts, so with NemoChonk loaded first it is a small margin (2,000 MiB), not NemoChonk's size; DeepSeek's
card-1 budget is what that start leaves it (about 37 GB here, beside NemoChonk's 56-58 GB).

Measured 2026-12-24 on Basalt 0.10.0 (the live build), DeepSeek V4.1 Flash UD-Q2_K_XL, `max-running 4`, vision off,
512-token answers, Basalt's own server, one run each (3 single-stream rounds, 4 rounds of 4 streams); NemoChonk
"busy" is 6 parallel 768-token streams on the live router for the whole run. Tokens per second:

| DeepSeek placement | 1 stream | 4 streams, total | NemoChonk, 6 streams |
| --- | ---: | ---: | ---: |
| split, both cards | 133.6 | 242.1 | not loaded |
| peer, both cards | 131.7 | 188.3 | not loaded |
| peer beside NemoChonk, NemoChonk idle | 120.1 | 168.4 | idle |
| peer beside NemoChonk, NemoChonk busy | 30.7 | 78.5 | 527.9 |
| one card, NemoChonk idle | 94.7 | 130.8 | idle |
| one card, NemoChonk busy | 93.7 | 127.8 | 585.0 |

What it says:

- Split is the fastest two-card placement under load (242 against peer's 188 with 4 streams); one stream is even.
- Peer beside an idle NemoChonk keeps most of peer's speed (120 against 132 for one stream, 27% above one card).
- While NemoChonk is busy, both lose: DeepSeek falls to a third of its one-card speed (31 against 94), because its
  card-1 experts wait for card 1's compute, and NemoChonk loses about 10% (528 against 585).
- One card beside NemoChonk costs nothing either way: busy and idle are the same within the run's noise.

So the per-card budget is in place, but the live config keeps DeepSeek's split placement with its shrink to one card
when NemoChonk is needed. Peer beside NemoChonk pays only when NemoChonk is idle most of the time DeepSeek works.

The same runs with Muse Glimmer 1.5 on card 1 instead (2026-12-24, same build and method; Glimmer "busy" is 6
parallel streams with reasoning off, Glimmer budget 48,000 MiB):

| DeepSeek placement | 1 stream | 4 streams, total | Glimmer, 6 streams |
| --- | ---: | ---: | ---: |
| peer beside Glimmer, Glimmer idle | 128.8 | 153.3 | idle |
| peer beside Glimmer, Glimmer busy | 41.1 | 97.5 | 469.9 |
| one card, Glimmer busy | 94.2 | 130.0 | 538.7 |

The picture is the same as beside NemoChonk. With Glimmer idle, one stream nearly matches split (129 against 134),
but 4 streams stay far below split (153 against 242), only a little above one card (130). With Glimmer busy, DeepSeek drops to under half its one-card speed (41 against 94) and Glimmer loses
about 13% (470 against 539). Glimmer's smaller budget leaves DeepSeek more of card 1, which shows in the better
idle and busy figures than beside NemoChonk, but not enough to change the choice: split stays live.

## Engine flags each model needs

| Model | Settings (model entry) |
| --- | --- |
| Muse Glimmer 1.5 | `"kv-pool": 1000000` (or the GPU check's figure); `"vram-budget-mib": 48000`; KV stays fp16 |
| Qwen4-35B-A3B | `"kv-pool": N` from `--gpu-plan` `kv.per_token`; `"vram-budget-mib": 44000` |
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
- Fallback line: the swap after a grown resident names `free ... < budget ...`.
- Recursion: two queued, not-yet-placed budgeted models plus a resident on the card decide without looping (the
  third-model reading of a queued model never picks a placement).
- Config: `card-share` without `co-resident` refused; `vram-budget-mib` accepted on an entry and not rendered into
  engine words; the every-option and parity sweeps updated.
- Over-budget line and `/v1/cards` field.

## Live roll (the orchestrator's)

1. GPU check, nothing live touched: `--gpu-plan` for Qwen4 with the chosen `--kv-pool` and `kv`, to set its floor
   and confirm its fixed part.
2. Build the PR's router; run it on a spare port with a copy of `config-eu.json` plus `card-share: true` and the two
   budgets, and `"kv-pool"` on both entries. Load Glimmer, then send a Qwen4 request: expect no swap line, both
   resident on card 0, and `nvidia-smi` card 0 under 95,772 MiB. Run a Glimmer and a Qwen4 coding turn together.
3. Reverse the order (Qwen4 first, then Glimmer) and repeat.
4. Force the fallback: fill Glimmer's KV (long contexts on all six slots) until card 0's free is under 44,000 MiB,
   then send Qwen4: expect today's swap, not a failed start.
5. Roll at the next checkpoint: config gets `card-share: true`, the budgets and the `"kv-pool"` floors. Rollback
   is `card-share: false` (behaviour is exactly today's) and a router restart, which keeps sessions.
