# Web UI design note (P7.1)

Status: the user answered the open questions on 2026-12-21 (section 7, Decided); the answers are folded into the
sketches below. The work items the live check found are in section 8. Amended the same day, at the user's request, so the
Overview follows the terminal dashboard in daily use (llm-stats' router view) under router-wide grand totals; section
9 compares the three.
It serves every Phase 7 row of `docs/plan.md`: each section names the row it feeds.

The starting point is the front end P4.8 ported from Basalt v0.10.0 and rebranded (#347), with the request monitor ring
wired (#354): one page with two views (Console at `/`, Requests at `/api-monitor`), a chat drawer, Share and Bench
cards, and a lock screen. The files are under `crates/flowtilla-server/web/`. This note was grounded on the live router
on 127.0.0.1:8000, looked at read only, while DeepSeek held card 0 and NemoChonk card 1, with a swap from NemoChonk to
Glimmer under way.

## 1. Who uses it, and for what

| user | where | the questions | what they need on screen |
| --- | --- | --- | --- |
| the operator at the desk | a wide screen, often left open all day | what is loaded where; is a swap under way and why; what is slow; what failed | cards and residents, the swap in progress, decode and prefill rates, queue, errors, the log |
| a phone glance | a phone on the same network, a few seconds | is it up; which models are loaded; is anything stuck or failing | one screen, no scrolling: a health word, the residents per card, the queue, the last error |
| the dogfooding lane | the chat drawer and Bench, plus the P7.8 harness | can I use Flowtilla's own UI for real work; does every page still render | chat that names the model it sends to, Bench and Share; stable element ids for the harness |

The dogfooding lane is two things: a person using the chat drawer for real tasks against the live router, and the P7.8
harness, which drives every page in a real browser. Both need the same thing from the design: every page works from the
live APIs alone, and every element the harness checks has a stable `id` or `data-k`.

What the live UI does not answer today (seen on :8000):

- Which model is on which card is only in the "N models loaded" menu and the Slots pane; there is no card view.
- A swap in progress shows only in the top bar's status word; its phase (`unloading`, `loading`) and wait count are in
  the state stream (`swap`) but not drawn.
- At phone width the three hero blocks (Decode, Prefill, Experts) fill the screen before any model or card shows, and
  Share sits left of the wordmark.
- The Experts map shows `-` and an empty grid for a dense model (NemoChonk).
- The console logs a 404 on every load: the chat drawer asks `api/docs/search?q=basalt`, a v0.10.0 route Flowtilla does
  not have (`web/chat.js` 529). Work item W1.
- The Requests view showed "0 of 400" while the Console listed 12 recent requests: expected until #354 is live
  (checkpoint 14). Work item W4.

## 2. Pages

Five pages and two overlays. Card and model names in the sketches are the live ones; other figures (versions, temperatures, past events) are illustrative. Paths are served by the one shell page, as `/` and `/api-monitor` are today (P7.3-P7.5 add
page routes in `routes/web.rs`).

| page | path | row | status |
| --- | --- | --- | --- |
| Overview (the Console) | `/` | P7.7 | kept, re-laid out |
| Cards | `/cards` | P7.3, P7.6 | new |
| Timeline | `/timeline` | P7.4 | new |
| Engines | `/engines` | P7.5 | new |
| Requests | `/api-monitor` | P7.7 | kept |
| Chat (drawer), Share and Bench (cards) | overlays on any page | P7.7 | kept |

### 2.1 Overview `/`

The Overview is the terminal dashboard the operator already uses every day, `llm-serve --stats` (llm-stats' router
view, "layout E"), with the router-wide totals on top. The order: grand totals, the per-model table, a GPU line and a
swap line, slots grouped per model, then the kept panel.

```
+------------------------------------------------------------------------------------+
| Flowtilla  | Overview Cards Timeline Engines Requests |   Chat  (theme)  ...         |  shell
+------------------------------------------------------------------------------------+
| busy 3/10   queue 6   ready 4/4                                                      |  header facts
+---------------------------+---------------------------+----------------------------+
| DECODE  287.4 tok/s       | PREFILL  7.6k tok/s       | EXPERTS [D] (busiest MoE)  |  grand totals
| all models, all cards     | 1 prompt reading          | 6,600 of 15,360 in VRAM    |
| [chart, 60 s]             | [chart, 60 s]             | [map]                      |
+---------------------------+---------------------------+----------------------------+
|     MODEL                STATE      MODE GPU   BUSY  PREFILL    GEN  CACHE  REQS      |  model table
| [D] deepseek-v4.1-flash  * idle     single 0    0/4   1.2k/s   82/s   90%    10      |
| [N] nemochonk            * decode   single 1    3/6   7.6k/s  205/s   95%   539      |
| [M] muse-glimmer-1.5     o unloaded -             -        -      -     -    23      |
| [Q] qwen4-35b-a3b        o unloaded -             -        -      -     -     0      |
|     total                           3/10          7.6k/s  287/s                      |
| GPU0  0%  90/95G [D]    GPU1 100%  61/95G [N]    swap 12:10 [N] load ->1 10.6s        |  GPU line, swap line
+------------------------------------------------------------------------------------+
| [N] s1  * gen  28k/524k [#-------]  28k in    -  ttft 1.71s  332 out  69.3 tok/s     |  slots per model
| [N] s2  * gen  25k/524k [#-------]  25k in    -  ttft 4.49s   87 out  49.6 tok/s     |
| [N] s0 s4 s5 idle   [D] s0-s3 idle                                                   |
+------------------------------------------------------------------------------------+
| Requests 12 | Stats | Hardware 2 GPUs | Logs 10 warn                                 |  panel (kept)
+------------------------------------------------------------------------------------+
| 11:54:22 engine basalt batch: slot 3 takes 71734 tokens | 10 req 635k ...           |  footer (kept)
```

**As built (2026-12-21, after the gallery review).** The page opens with the totals block: DECODE and PREFILL tok/s
summed over every model and card, busy, queue and ready, always shown (0 when idle). The model table, GPU line, swap
line and slots follow it, then the kept hero (the shown model's Decode and Prefill charts, and the Experts map). The hero
is not drawn while no model is loaded (no screen saver). Its Experts column shows only while a MoE model is loaded, and
never at phone width. At phone width Share is in the "..." menu and the wordmark comes first, and the footer sits at the
page's end, so it never covers the content above the bottom bar.

**Model tags.** Every configured model gets one letter, assigned as llm-stats' `router_tags` does: in `/v1/models`
order, the first letter of the name, else its next unused letter, else a digit. Each tag gets one of llm-stats' four
Okabe-Ito colours (`TAG_COLORS`), in that order. The tag stands for the model on every page: the table, the GPU line, the
swap line, slot lines, Cards, Timeline and Requests. Chips are filled with the tag colour, and the letter's colour is
picked for 4.5:1 in both themes. The letter carries the meaning; the colour only helps.

**Grand totals.** These are the at-a-glance figures, summed over every loaded model on every card. They are not one
engine's figures, which is what Basalt's single-engine hero shows today. The table's live figures add up to them.

| figure | definition | source |
| --- | --- | --- |
| DECODE tok/s | sum of each loaded model's live decode rate | state stream `total.decode_tok_s` (W5: the sum of `live.models[].tok_s`) |
| PREFILL tok/s | sum of each model's live prefill rate, over the models reading a prompt | state stream `total.prefill_tok_s` (W5: the sum of `live.models[].prefill_tok_s_mean`) |
| busy x/y | busy slots over all slots, every model | state stream `total.busy`, `total.slots` (W5, from `slots[]`) |
| queue N | every model's queued requests plus the router's own waiting turns | state stream `total.queued` (W5: `models[].queued` + `live.queue`, as llm-stats adds them) |
| ready n/n | models that passed start-up checks over configured models, plus "(k failed)" | state stream `startup` (`checked`, `total`, `failed`) |
| 60 s charts | the per-second sums of the same figures | kept client-side, as the hero keeps `history` today |

The state stream's top-level `live.tok_s` already pools the other loaded models' decode rates into the shown model's
(`apply_combined`, the v0.10.0 "combined" branch), but no field sums prefill, busy slots or the queue over every model.
W5 adds them: a separate `total` key in the state-stream frame only (`decode_tok_s`, `prefill_tok_s`, `busy`, `slots`,
`queued`), computed in the server from the same per-model figures, so the page and llm-stats share one definition.
`/metrics` stays byte-equal to the Python reference.

**Experts map.** It cannot be summed: it shows the experts of one MoE model. It shows the busiest MoE model (the most
busy slots; on a tie, the one with the newest request). A click on a model's tag in the table pins another one, and
the column header names the model shown (`EXPERTS [D]`). With no MoE model loaded, the column is hidden and the other
two widen. Source: `/metrics?model=<id>` `experts_map`, fetched for the chosen model when it is not the stream's shown
model. A per-model `experts_map` in the state stream would save that fetch (W6).

**Model table.** One row per configured model, unloaded ones included, in llm-stats' order: loaded models first, by the
card they sit on, then the rest in `/v1/models` order.

| column | source |
| --- | --- |
| tag, name | `/v1/models` order (state stream `models[]`) |
| state (`decode`, `prefill`, `idle`, `loading`, `unloading`, `unloaded`, `asleep`, `failed`) | state stream `models[].status`, `slots[].state`, `swap` |
| mode GPU (`single 0`, `split 0,1`, `peer 0,1`) | first `slots[]` row with `resident` = the model: `gpu_mode` and `cards` |
| busy x/y | `slots[]` rows of that resident |
| PREFILL, GEN | live rate while the model is busy (`live.models[]`), else llm-stats' average since router start, dimmed: from `/metrics?model=<id>` `totals`, PREFILL = (`prompt` - `reused`) / `prompt_ms`, GEN = `written` / `decode_ms` |
| CACHE % | `/metrics?model=<id>` `totals`: `reused` / `prompt` |
| REQS | `/metrics?model=<id>` `totals.requests` |
| total row | the busy sum and the live PREFILL and GEN sums: the grand totals |

The page reads each model's block once a second, when `loaded_models` or `swap` changes, and on page load.
llm-stats reads it once per frame.

**GPU line.** One segment per card: util %, VRAM used/total, the resident tags. Sources: `/v1/cards` (residents) and the
state stream `hardware` (util, memory). This is the card strip of the earlier draft in llm-stats' shape. A click on a
segment opens that card on Cards (2.2), which has the full detail and the controls.

**Swap line.** While a swap runs, it shows `now [M]->[N] loading 12.1 s, 9 waiting`, from the state stream `swap`
(`from`, `to`, `phase`, `elapsed_s`, `waiting`). Otherwise it shows the newest op in the swap event files: `12:10 [N]
load ->1 10.6s`, or `FAILED`. A load that re-places an earlier unload of the same model shows as
`[D] 0,1->1 for [G]`, found as llm-stats' `swap_replace_of` finds it. The rule: within the 6 newest ops, an ok unload
of the same model on other cards, ended at most 120 s before this ok load, with no load of the model and no unload on
these cards in between. Source: the events route of 2.3 (`GET /api/events?limit=8`). With no events directory the line
shows only a running swap.

**Slots per model.** These replace the panel's Slots tab. Slots are grouped per loaded model, tag first, one line per
in-use slot: context used/max as a bar, prompt tokens in, cache %, ttft, tokens out, tok/s. Each model's idle slots
fold into one line (`[D] s0-s3 idle`). Source: state stream `slots[]` (`resident`, `state`, `ctx_used`, `n_ctx`,
`prompt_tokens`, `reused`, `ttft_s`, `generated`, `tok_s`). At phone width each slot line wraps to two rows.

**Kept.** The panel (Requests, Stats, Hardware, Logs) and the footer are kept from the v0.10.0 Console. Sources: the
state stream `requests`, `totals`, `hardware`, `history`, and `/api/logs/stream`.

### 2.2 Cards `/cards` (P7.3, the controls of P7.6)

```
+-- card 0 ---------------------------------+ +-- card 1 ---------------------------------+
| RTX ...  util 42%  71 C  PCIe Gen4 x16    | | RTX ...  util 88%  77 C                   |
| VRAM [#############.......] 4.5 GiB free  | | VRAM [######..............] 35.8 GiB free |
| reserved_by: -                            | | reserved_by: -          last_error: -      |
|  deepseek-v4.1-flash  loaded  single      | |  nemochonk  loaded  single  OVER BUDGET   |
|   slots 0/2 busy  ctx 700k   [Unload] [..]| |   slots 2/4 busy         [Unload] [..]    |
+-------------------------------------------+ +-------------------------------------------+
Not loaded:  muse-glimmer-1.5 [Load]   qwen4-35b-a3b [Load]           VRAM reserve: - [Set]
```

A split model is drawn once, spanning the cards it uses, with `split` as its placement; a shared card lists every
resident; `peer` shows as a link between two cards. Residents carry their model tags (2.1). Cards is the full view of
the Overview's GPU line: the same cards and residents, with VRAM detail, budgets and the controls.

| element | source |
| --- | --- |
| cards, residents, free VRAM, `over_budget`, `reserved_by`, `last_error` | `/v1/cards` |
| placement per resident (`single`, split, peer) and its cards | state stream `slots[].resident`, `slots[].cards`, `slots[].gpu_mode` |
| util, temperature, PCIe, total VRAM | state stream `hardware`, `hardware_static` |
| loaded / unloaded / loading / asleep | state stream `models[]` (or `/v1/models`) |
| budgets, holds and waiting placements | `/v1/cards` with `--card-share`: each row's `usage` lists every resident on the card as `{"model", "budget_mib", "used_mib"}` (W2, shipped in P7.3; `budget_mib` is that card's `vram-budget-mib` figure, or null where the model has none for the card, `used_mib` what its engine pids hold on the card from the last reading, null when unknown). Holds stay the card's `reserved_by`; with `--placed-holds` the answer's `places` and `place_errors` (P6.10) list the placements still waiting, which Cards shows under the boxes |

### 2.3 Timeline `/timeline` (P7.4)

```
model [all v]  kind [all v]  from [today 00:00]  to [now]                        [live]
---------------------------------------------------------------------------------------
11:52:31.2  swap   nemochonk -> muse-glimmer-1.5   unload   card 1   2.2 s   1 waiting
11:41:08.0  swap   qwen4-35b-a3b -> nemochonk      load     card 1  38.4 s   ok
10:02:55.9  shrink nemochonk  ctx 524k -> 393k     card 1                     (needs a log line)
09:58:12.4  boost  deepseek-v4.1-flash  on                                    (needs a log line)
---------------------------------------------------------------------------------------
card 0 |=========deepseek==========================================================|
card 1 |==qwen4==|-|=====nemochonk=====|-|=glimmer=..                             |   lanes
```

| element | source |
| --- | --- |
| past events | `GET /api/events?limit=N` (shipped with the Overview, #365): the newest swap-file lines, oldest first, 13 whitelisted keys, keyed, `enabled: false` when `FLOWTILLA_EVENTS_DIR` is unset; the page pairs start and end lines itself (llm-stats' `_swap_file_ops`). The Timeline asks for 500 and filters by model and kind in the page |
| the event in progress | state stream `swap` |
| card lanes | the same events, joined start to end per card |
| kinds today | the swap log writes `load`, `unload`, `park`, `evict`, `sleep`, `wake` (`swap_kind_word` in the router's `core_task.rs`) |
| notes (W3, shipped) | the shrink, the grow, a grow-evict, a cancelled drain and the card-share "cannot join" fallback each emit a structured `Effect::SwapNote` beside their `[server]` text line. The actor prints it as an `event: "note"` line on `flowtilla::swap`: `kind` is `shrink`, `grow`, `grow_evict`, `drain_cancelled` or `cannot_join`; `model` is the model the note is about (the evictee for `grow_evict`, the newcomer for `cannot_join`); `cards` is the `", "`-joined cards (the target placement for `shrink`, `grow` and `grow_evict`, the card for `cannot_join`, empty for `drain_cancelled`); `for_model` is the grower for `grow_evict` and the resident for `cannot_join`, empty otherwise; `message` is the text line without `[server] `. The Timeline draws each `note` line as one row |
| re-places | until the W3 lines exist, a re-place is derived from load and unload pairs exactly as the Overview's swap line does (llm-stats' `swap_replace_of`, 2.1), and drawn as one row: `[D] 0,1->1 for [G]` |

### 2.4 Engines `/engines` (P7.5)

```
model                 engine      version  wire profile  not_understood  rollback  last canary
deepseek-v4.1-flash   basalt      0.10.0   basalt-v2     0               -         pass 12-20
nemochonk             basalt      0.10.0   basalt-v2     3 (tool_call)   -         -
muse-glimmer-1.5      (unloaded)
```

| element | source |
| --- | --- |
| engine name and version | `/v1/status` `engine`; per model from `/metrics?model=` `engine` |
| `not_understood` counters | `/metrics?model=` `engine.not_understood` (EU2 step B) |
| rollback signals | `/v1/rollback_signals` (also in the state stream) |
| wire profile, binary path | `/metrics?model=` `engine.wire_profile` (`protocol`, `version`, `fallback`, `unverified`, `pmatch_turn`, `media_cache`) and `engine.engine_bin`; `engine.flags_checked: false` marks an unchecked start (shipped in P7.5) |
| last canary result | **missing**: no route has it; the column shows "-" until the EU track adds one |

### 2.5 Requests `/api-monitor` (kept)

The two-pane monitor stays as ported: filter, All / Active / Errors, the request reader with tabs, `j`/`k`/`1-4`/`c`.
Source `/api/monitor` and its clear route. At phone width it is already a list, then a reader with a Back button.

### 2.6 Overlays (kept)

Chat drawer (`web/chat.js`), Share and Bench cards (`web/share.js`, `web/bench.js`), the lock screen (`web/lock.js`).
They keep working from any page because the shell makes them once.

## 3. Shell, navigation, themes, phone width

**Shell.** One page, as today: `shell.js` switches views with `history.pushState` and starts and stops each view; the one
state stream belongs to the shell and is handed to the view on screen. P7.3-P7.5 register as views
(`BTViews[name] = { start, stop, state }`); no page opens a second state stream. Each page has its own path so it can be
bookmarked and opened in a tab.

**Top bar.** The wordmark (no icon; the favicon is a plain "F", decided Q3), the nav (Overview, Cards, Timeline,
Engines, Requests), Chat, then the theme switch and the server menu (language, Share, Bench, sleep/wake). The "N
models loaded" button gives way to the Overview's header facts and model table; its unload items move to Cards, where
they get confirmations (section 5).

**Keys.** `g o`, `g c`, `g t`, `g e`, `g r` go to a page; `?` lists keys; `L` opens Logs (kept); every control is
reachable by Tab with a visible focus ring.

**Themes.** Light and dark, from design tokens (CSS custom properties) in one stylesheet, `app.css` (P7.2). The default
follows `prefers-color-scheme`; the switch overrides it and is kept in `localStorage`. Charts read the same tokens, so
no colour is written in JS. Both themes pass WCAG AA contrast for text and for the state colours (ok, busy, warn, error).

**Phone width (under 640 px).** The nav becomes a bottom bar of icons with labels (decided Q6): the five pages (Overview, Cards, Engines, Requests, Timeline) and Chat, which opens its drawer full height above the bar (shipped in P7.7). Overview reorders to: status strip,
card strip, then one compact line each for decode and prefill (no charts), then the panel; Experts is hidden. Cards stack
one per row. The Timeline drops the lanes and keeps the list. Engines becomes one block per model. The phone glance is
the first screen of Overview with no scrolling.

## 4. What stays from the v0.10.0 pages and what changes

| part | decision |
| --- | --- |
| shell (`shell.js`), view registry, one state stream | kept; gains three views |
| top bar (`topbar.js`) | kept and reworked: new nav, theme switch; models menu moves to the status strip and Cards |
| Console hero, panel tabs, footer (`app.js`, `console-*.js`, `logs.js`) | the hero becomes the grand totals (summed over all models); the llm-stats model table, GPU line, swap line and per-model slot lines are added under it; the Slots tab gives way to the slot lines; Experts shows the busiest MoE model and hides when none is loaded |
| Requests (`monitor.js`) | kept as is, restyled |
| chat drawer (`chat.js`) | kept, restyled; the `api/docs/search` and `api/salty/config` calls go (no such routes; the 404 is a console error P7.8 would fail on; W1); the persona stays "Assistant" (decided Q4) |
| Share, Bench (`share.js`, `bench.js`) | kept, restyled to the new identity |
| lock screen (`lock.js`) | kept; the sessionStorage key `basalt.key` becomes `flowtilla.key`, reading the old one once |
| i18n (nine languages) | kept (the default, Q9); new strings go into `i18n-en.js` and fall back to English until translated |
| fonts (Geist, Geist Mono) | kept unless P7.2 picks otherwise |
| `app.css` | replaced by a token-based stylesheet (P7.2) |

## 5. Controls (P7.6)

| control | where | route | body |
| --- | --- | --- | --- |
| Load | Cards, a not-loaded model | `POST /v1/load` | `{"model": N}` |
| Unload | Cards, a resident | `POST /v1/unload` | `{"model": N}` |
| Answer now | Requests reader and Overview's running row | `POST /v1/answer_now` | the request id |
| VRAM reserve | Cards footer | `POST /v1/vram` | `{"reserve_mib": n or null}` |

Rules for every control:

1. **Behind the key.** Each call sends the key the lock screen keeps. When the server has a key and the browser has none,
   controls are drawn disabled with "needs the API key" and a link to the lock screen. When the server has no key, the
   controls work only from 127.0.0.1 (decided Q5): a new server check refuses load, unload, answer_now and VRAM from
   any other address with a 403 naming the reason, and the UI draws the controls disabled there with "set an API key to
   use controls from another machine". The check is P7.6's server half, with its own route tests. Load, unload and VRAM are own-page routes (the server refuses them from another page with a 403); the UI shows
   that refusal like any other.
2. **A confirmation for each.** A small dialog names the action, the model and card, and the effect ("unload nemochonk
   from card 1: 2 requests are running and will be refused"). Confirm has focus off by default; Escape cancels. Answer
   now confirms in one line, since it only ends thinking early.
3. **The API's own answer is shown.** The dialog stays open with a spinner until the reply, then shows the status word
   and the body's message verbatim: `{"status": "loaded"}`, the 409 `model_busy` ("a request is running or queued"), a
   403, a 503. A refusal is never hidden or turned into a generic error.
4. **No optimistic state.** The page changes only when the state stream and `/v1/cards` say so; a load in progress shows
   from the stream's `swap` block.

## 6. Test plan (P7.8)

A local script under `tools/ui-check/`, no CI, run before each P7 PR and on request.

| check | how |
| --- | --- |
| every page loads | a real headless Chromium opens each path at desktop width; the page's main element and its key ids are present |
| totals add up | with two busy models on the fake, the Overview's DECODE, PREFILL and busy figures equal the sums of the table's rows, and the model table matches `llm-stats --once` on the same fake state |
| live updates over SSE | against a fake router state (two cards, a split model, a shared card, a swap in progress): change the fake's state and wait for the page to show it, with a time limit |
| no console errors | any `console.error` or failed request fails the page (the current `api/docs/search` 404 would fail) |
| keyboard | Tab reaches every control in order, focus is visible, the `g` keys switch pages, Escape closes dialogs |
| both themes | each page in light and dark; contrast of the token pairs checked by script |
| phone width | each page at 375 x 812: no horizontal scroll, the bottom nav shows, Overview's first screen holds the status and card strips |
| controls | key set and unset; with no key, controls work from 127.0.0.1 and are refused (403, shown) from another address; a refused unload (`model_busy`) shows its message; a 403 from another origin shows |
| screenshots | one per page, theme and width, written outside the repo, reviewed by a person; never taken from the live router (live data is never recorded) |

The harness runs against the fakes, never against :8000. Each page row (P7.3-P7.7) adds its page to the harness in the
same PR.

**Shipped (P7.8, 2026-12-21).** `tools/ui-check/run.sh` is the one command. It builds `flowtilla`, writes a fixture
(`tools/ui-check/fixture.py`: a minimal pack, an engine-bin that runs `conformance/fake-engine/fake_batch.py`, two
models, three swap notes), starts the router on a free port in 127.0.0.1:18700-18799, and drives headless Chrome over
CDP with plain Node (`tools/ui-check/check.mjs`, no npm packages). It needs `google-chrome` (or `CHROME=<path>`) and
`node`. Output goes to `logs/ui-check/<stamp>/` (git-ignored): `index.html`, a gallery for a person, `report.json`, and
the router log. The exit code is 1 when any check fails. It covers:

- every page loads, in both themes, at 1280 x 800 and 375 x 812;
- no console errors or exceptions;
- phone width: no horizontal scroll past 375 px, and the bottom nav fixed at the bottom;
- live updates: after a chat completion the streamed state changes, and a new row shows in Requests without a reload;
- keyboard: Tab reaches the Cards link, and Enter opens Cards without a reload;
- a screenshot per page, theme and width.

Each check was planted, and failed: a `console.error` in `shell.js` failed all 20 console checks, and a 520 px body
failed the 10 phone checks, and a broken state-stream URL failed the live state check.

Added the same day (P7.8b):

- WCAG AA contrast of every visible text element against its painted background, on each page, theme and width. CSS transitions are switched off first, so a colour is never read half-way;
- a visible focus ring on the first 15 Tab stops;
- the `g o`, `g c`, `g t`, `g e` and `g r` page keys (added to `shell.js` in the same change); they are ignored in a text field;
- Escape closes the controls dialog and returns focus to the button that opened it;
- a 403 from the no-key control gate shows in the dialog (the request is intercepted with the gate's exact body, standing in for a call from another machine);
- an unload while 12 requests run is refused with `model_busy`, shown in the dialog;
- the Overview's header and model table equal `llm-stats --once` on the same router once it is idle. llm-stats is not in this repo: set `LLM_STATS` or have it on `PATH`, else the check is reported as skipped. This check found that the Overview showed a not-loaded model's old rates; it now dashes them as llm-stats does.

Each new check was planted and failed, and nothing else did.

**Two scenes, fake GPUs (2026-12-21).** The router runs on two fake 96 GB GPUs (`tools/shadow/fakehw`: a fake NVML library
and `nvidia-smi`), so the pages never show this machine's cards. The models carry placements and VRAM budgets. Every
page is shot in two scenes:

- idle: nothing loaded;
- busy: ui-alpha split over cards 0 and 1, ui-beta on card 1, four requests kept running, and the swaps their loads logged.

Checks added with them, per scene: the totals block is the page's first visible block and shows the four figures; no
Experts column and no screen saver while no MoE model is loaded, or on a phone; at phone width the footer sits after the
view, and the top bar shows the wordmark first with Share in the "..." menu; in the busy scene the decode total is above 0.
The busy scene found that the GPU line's chips drew light letters on their tag colour in the dark theme (fixed). Not
checked yet: the `?` key list (not built) and the `L` key.

## 7. Decided (the user, 2026-12-21)

| question | decision |
| --- | --- |
| Q1 product name in the UI (P7.2) | "Flowtilla", as today |
| Q2 palette (P7.2) | keep near-black with the orange accent; add a light theme from the same accent |
| Q3 icon (P7.2) | the wordmark only, with a plain "F" monogram as the favicon |
| Q4 persona name in the chat drawer (P7.2) | "Assistant", as today |
| Q5 controls when the server has no API key | allowed only from 127.0.0.1; a new server check (section 5) |
| Q6 phone navigation | a bottom bar of five icons with labels (section 3) |
| Q7 default page | Overview, as today |
| Q8 Timeline history | the event log files: `FLOWTILLA_EVENTS_DIR` set on the live router, swap events only, no request content (section 2.3) |
| Q9 languages | the default, not asked: keep all nine; new strings go into English and fall back to it until translated (section 4) |

## 8. Work items from the live check

| id | item | row | done when |
| --- | --- | --- | --- |
| W1 | the chat drawer's `api/docs/search` (and `api/salty/config`) calls: remove them, so no 404 shows in the console on load | P4.8 follow-up | a page load on :8000 logs no console error |
| W2 | `/v1/cards` per-resident `usage` (`model`, `budget_mib`, `used_mib`), with card-share on (shipped, §2.2); holds are the existing `reserved_by` and `places` | P7.3 | the route's tests and the Cards page show them |
| W3 | swap notes for shrink, grow, grow-evict, a cancelled drain and the card-share fallback ("cannot join"), as `event: "note"` lines on the `flowtilla::swap` target (shipped, §2.3) | P7.4 | the lines land in the events file and the Timeline draws them |
| W4 | the Requests view is empty on :8000: expected until #354 is live in checkpoint 14; re-check after that checkpoint | P7.7 | requests made after checkpoint 14 show in `/api-monitor` |
| W5 | a summed `total` key (decode and prefill tok/s, busy, slots, queued) in the state-stream frame only (not `/metrics`), so the page and llm-stats share one definition of the grand totals | P7.7 | a server test: it equals the sum of `live.models[]` |
| W6 | optional: `experts_map` per MoE model in the state stream, so the Overview needs no extra `/metrics?model=` fetch for a pinned model | P7.7 | the stream carries one map per loaded MoE model |
| W7 | `chat.js` still names its internals after the v0.10.0 persona (`SALTY_PROMPT`, `SALTY_TOOLS`, `streamingSalty`, `saltyTokens`, the "Salty" comments): rename them to neutral names, and drop the now unused `chat.ctxNoDocs` string from the nine i18n files. Not user-visible; done when `chat.js` is next touched | P7.7 | `grep -i salty` finds nothing in `web/` |

## 9. llm-stats, the planned UI and the v0.10.0 page

| area | llm-stats router view | planned Overview | Basalt v0.10.0 Console | wins |
| --- | --- | --- | --- | --- |
| headline figures | busy x/y and queue in the header; no summed rates | grand totals summed over all models (decode, prefill, busy, queue), with 60 s charts | one engine's decode and prefill, with charts | planned UI: the totals llm-stats lacks, in the v0.10.0 hero's shape |
| per-model view | one row per configured model, tags, state, mode, rates, cache, reqs | the same table and tags, plus a total row | none (one model at a time) | llm-stats, kept as is |
| cards | one GPU line: util, VRAM, residents | the same line; Cards has the detail | Hardware tab, per card, no residents | llm-stats on the Overview; Cards for depth |
| swaps | running swap, else the newest op, with re-place detection | the same, plus the Timeline | the top bar's status word only | llm-stats' derivation, kept |
| slots | grouped per model, idle folded | the same | Slots tab of one engine | llm-stats |
| experts | none | busiest MoE model's map, pinnable | the shown model's map | v0.10.0's map, chosen per model |
| history and logs | none (one frame) | kept panel: Requests, Stats, Hardware charts, Logs | the same panel | v0.10.0 |
| controls | none | Cards, behind the key (section 5) | load/unload in the models menu, no confirmation | planned UI |
| reach | a terminal on the desk | any browser, phone width included | any browser | planned UI |

The rule: llm-stats decides what the Overview shows and in which order; v0.10.0 keeps its charts, map, panel and
footer; the page adds the totals, the Timeline and the controls.
