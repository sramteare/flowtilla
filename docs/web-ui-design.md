# Web UI design note (P7.1)

Status: the user answered the open questions on 2026-12-21 (section 7, Decided); the answers are folded into the
sketches below. The work items the live check found are in section 8.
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

```
+----------------------------------------------------------------------------+
| Flowtilla  | Overview Cards Timeline Engines Requests |  Chat  (theme) ...  |  shell
+----------------------------------------------------------------------------+
| (o) Ready   swap nemochonk -> muse-glimmer-1.5  unloading 2.2 s  1 waiting  |  status strip
| card 0  deepseek-v4.1-flash  4.5 GiB free | card 1  nemochonk  35.8 GiB free |  card strip
+-------------------------------+-------------------------------+------------+
| DECODE   376.9 tok/s          | PREFILL  859 tok/s            | EXPERTS    |  hero (kept)
| 4 slots, 2 busy  [chart]      | 101,172 tok, 99% cached       | (MoE only) |
+-------------------------------+-------------------------------+------------+
| Requests 12 | Stats | Slots 2 of 4 | Hardware 2 GPUs | Logs 10 warn       |  panel (kept)
| 11:54:28 r_0439 nemochonk s4 chat 2.8 s 82.8k 87% ...                      |
+----------------------------------------------------------------------------+
| 11:54:22 engine basalt batch: slot 3 takes 71734 tokens | 10 req 635k ...  |  footer (kept)
```

| element | source |
| --- | --- |
| status word, swap line | `/api/state/stream`: `startup`, `swap` (`from`, `to`, `phase`, `elapsed_s`, `waiting`), `models[].status` |
| card strip | `/v1/cards` (`card`, `residents`, `free_mib`, `over_budget`, `last_error`), refetched when a state event's `loaded_models` or `swap` changes |
| hero, panel tabs, footer | `/api/state/stream` (`slots`, `live`, `best`, `experts_map`, `requests`, `totals`, `hardware`, `history`) and `/api/logs/stream`, as today |

Changes from today: the status strip and card strip are new; the Experts column is hidden when `experts_map` is empty (a
dense model) and the other two widen.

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
resident; `peer` shows as a link between two cards.

| element | source |
| --- | --- |
| cards, residents, free VRAM, `over_budget`, `reserved_by`, `last_error` | `/v1/cards` |
| placement per resident (`single`, split, peer) and its cards | state stream `slots[].resident`, `slots[].cards`, `slots[].gpu_mode` |
| util, temperature, PCIe, total VRAM | state stream `hardware`, `hardware_static` |
| loaded / unloaded / loading / asleep | state stream `models[]` (or `/v1/models`) |
| budgets and holds | **missing**: `/v1/cards` names who is over budget but not the budget figure or a hold. New field: per resident `budget_mib`, `used_mib`, `hold` on `/v1/cards` (work item W2; P7.3 names the exact shape) |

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
| past events | **new route** `GET /api/events?since=&until=&model=&kind=&limit=`: reads the `swaps.YYYY-MM-DD.jsonl` files under `FLOWTILLA_EVENTS_DIR` (SWAPLOG r2; set on the live router, decided Q8), newest first, behind the auth key; the files hold swap events only, never request content; `404` with a clear message when the directory is unset |
| the event in progress | state stream `swap` |
| card lanes | the same events, joined start to end per card |
| kinds today | the swap log writes `load`, `unload`, `park`, `evict`, `sleep`, `wake` (`swap_kind_word` in the router's `core_task.rs`) |
| kinds missing | shrink, grow, card-share fallbacks ("cannot join") and the DeepSeek boost are not swap log lines yet. P7.4 adds them to the `flowtilla::swap` target first (work item W3), then draws them |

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
| wire profile, binary path | **missing** unless `engine` carries them; P7.5 names the field |
| last canary result | **missing**: no route has it. New field or route, settled with the EU track |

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
Engines, Requests), Chat, then the theme switch and the server menu (language, Share, Bench, sleep/wake). The "N models loaded" button moves into the status strip; its
unload items move to Cards, where they get confirmations (section 5).

**Keys.** `g o`, `g c`, `g t`, `g e`, `g r` go to a page; `?` lists keys; `L` opens Logs (kept); every control is
reachable by Tab with a visible focus ring.

**Themes.** Light and dark, from design tokens (CSS custom properties) in one stylesheet, `app.css` (P7.2). The default
follows `prefers-color-scheme`; the switch overrides it and is kept in `localStorage`. Charts read the same tokens, so
no colour is written in JS. Both themes pass WCAG AA contrast for text and for the state colours (ok, busy, warn, error).

**Phone width (under 640 px).** The nav becomes a bottom bar of five icons with labels (decided Q6). Overview reorders to: status strip,
card strip, then one compact line each for decode and prefill (no charts), then the panel; Experts is hidden. Cards stack
one per row. The Timeline drops the lanes and keeps the list. Engines becomes one block per model. The phone glance is
the first screen of Overview with no scrolling.

## 4. What stays from the v0.10.0 pages and what changes

| part | decision |
| --- | --- |
| shell (`shell.js`), view registry, one state stream | kept; gains three views |
| top bar (`topbar.js`) | kept and reworked: new nav, theme switch; models menu moves to the status strip and Cards |
| Console hero, panel tabs, footer (`app.js`, `console-*.js`, `logs.js`) | kept; status and card strips added; Experts hidden for dense models |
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
| live updates over SSE | against a fake router state (two cards, a split model, a shared card, a swap in progress): change the fake's state and wait for the page to show it, with a time limit |
| no console errors | any `console.error` or failed request fails the page (the current `api/docs/search` 404 would fail) |
| keyboard | Tab reaches every control in order, focus is visible, the `g` keys switch pages, Escape closes dialogs |
| both themes | each page in light and dark; contrast of the token pairs checked by script |
| phone width | each page at 375 x 812: no horizontal scroll, the bottom nav shows, Overview's first screen holds the status and card strips |
| controls | key set and unset; with no key, controls work from 127.0.0.1 and are refused (403, shown) from another address; a refused unload (`model_busy`) shows its message; a 403 from another origin shows |
| screenshots | one per page, theme and width, written outside the repo, reviewed by a person; never taken from the live router (live data is never recorded) |

The harness runs against the fakes, never against :8000. Each page row (P7.3-P7.7) adds its page to the harness in the
same PR.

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
| W2 | `/v1/cards` budget and hold fields per resident (`budget_mib`, `used_mib`, `hold`; exact shape in the P7.3 brief) | P7.3 | the route's tests and the Cards page show them |
| W3 | swap log lines for shrink, grow, card-share fallback ("cannot join") and the DeepSeek boost, on the `flowtilla::swap` target | P7.4 | the lines land in the events file and the Timeline draws them |
| W4 | the Requests view is empty on :8000: expected until #354 is live in checkpoint 14; re-check after that checkpoint | P7.7 | requests made after checkpoint 14 show in `/api-monitor` |
