# MVP cutover: the pass bar

Status: PROPOSED (PB1, 2026-12-10). Written before the shadow, as plan §10.1 asks; the user reviews and accepts it
before any shadow run counts. After it is accepted, a change to a number or a rule needs the user's go and a dated
line in "Changes" at the end; it is never relaxed during a run to make that run pass.

The pass bar says when Flowtilla may be offered to the user as the replacement for the Python router. Passing it does
not switch anything: the user decides the switch (plan §10.5).

Terms used below:
- **Reference**: the Python router tree that serves live traffic when the shadow runs. Today that is
  basalt @ 0db0a4faa (plan §1a). If the live tree moves before the shadow, the drift log
  ([drift.md](drift.md)) names the new commit and the goldens are re-pinned first.
- **Recording**: what the recorder (RC1) captured from live traffic: request bodies and the engine's stdin and
  stdout, with their timing. Recordings stay out of git (plan §10.1).
- **Cell**: one (API surface, model) pair of the coverage table below.
- **Replayer**: the tool that sends recorded or synthetic requests, drives the fake engines and takes the snapshots
  of §1.1 (G1), and sends the perf set and the soak load (G2, G3). The recorder task (RC1) owns the record format,
  the recording proxy (an opt-in proxy in front of a live port, the only way to record the Python's traffic without
  changing it) and the replay client; the shadow's two-server driver and its comparison are a task of their own,
  to be added to the plan's MVP cutover table before the shadow.

The bar has three gates. G1 must pass before the window is booked. In the window, G2's checks (§2.2) run first
and must pass before G3 starts; G2's performance runs (§2.1) are taken at the end of the window, after G3, so that
Flowtilla's runs sit next to the Python's second bracket, and the performance verdict is judged after the window.

| gate | where | what it compares | pass |
| --- | --- | --- | --- |
| G1 decision shadow | fakes only, no GPU | answers, engine command streams, router decisions | zero unexplained mismatches, every cell covered |
| G2 real-GPU window | a GPU-QUEUE window on the live cards | performance against the Python, the tool gate, the checklist | within the margins below |
| G3 soak | in the same window, after G2's checks (§2.2) and before G2's perf runs (§2.1) | errors, holds, RAM, children, memory | inside the error budget |

## 1. G1: the decision shadow

Recorded traffic and engine transcripts are replayed into both servers, each over fake engines and fake hardware
(plan §10.1). Nothing runs on real cards.

### 1.1 The match rule

A replayed request matches when all three of its parts match. Anything not listed in §1.2 is a mismatch.

1. **The answer.** The status code is equal. The headers the conformance harness tracks are equal
   (`TRACKED_HEADERS` in `crates/flowtilla-conformance/src/runner.rs`: `content-type`, `retry-after`, `allow`,
   `cache-control`, `x-accel-buffering`, `location`); the CORS headers are compared on the requests that carry an
   `Origin`. A JSON body is equal after the
   normalizer of the conformance harness (`conformance/normalize.json`): every id matching one of its `id_patterns` is
   replaced by a placeholder numbered by first appearance (so two answers that reuse one id in the same places still
   match, and two that do not, do not), and the values under its `mask_keys` are masked. An SSE answer is compared
   frame by frame after the same normalizing: the same events, in the same order, with the same `event:` names and
   equal `data:` after normalizing. SSE comment lines (a line starting with `:`, such as a keep-alive ping) are
   not compared, as the harness skips them. A different split of the same text across frames is a mismatch: the fake engines
   send the same tokens to both servers, so the frames are expected to be equal.
2. **The engine command stream.** For a Basalt engine, the bytes the router writes to the engine's stdin, line by line,
   are equal after masking the run-specific values listed in §1.2 (the conversation-cache paths and the per-run
   session numbers). For an engine behind the generic adapter, the forwarded HTTP request bodies are equal as JSON. A
   command the Python sends and Flowtilla does not (or the other way), or a different order of commands within one
   session, is a mismatch.
3. **The router decisions.** Neither router writes a decision log, and the Python tree does not change (plan
   §10.3), so decisions are read from what both servers already expose. The replayer drives the replay as a list of
   **events** (a request arrives, a request ends, a scripted command, a fake-engine death, a clock jump). After
   each event, once both servers are quiet (no engine command written for 200 ms), it takes a
   **snapshot** of each: `/slots`, `/v1/cards`, `/v1/status` and `/v1/models`, normalized as in item 1. The router
   decisions match when, after every event, the two snapshots are equal in the residents (model, replica, cards,
   placement shape, state: loading, ready, parked, asleep) and the holds (holder, cards, state); when each request's
   replica and cards, read from the engine command stream that carried it, are equal; and the engine command streams of item 2 put the loads, unloads, parks and wakes in the
   same order between the same two events. Order within one event's window is not compared: only what holds
   when the window closes. So that short requests are still seen in flight, the fake engines hold every answer
   open after its first token until the snapshot of the request's arrival event is taken.

A request whose Python answer is itself a 5xx, a stall or a cut stream in the recording is kept: Flowtilla must
answer the same way under the same fake-engine script, or the difference is a mismatch that needs a register row.

### 1.2 Allowed differences

These are allowed without a register row:

| what | why |
| --- | --- |
| ids matched by `conformance/normalize.json` `id_patterns`, compared as numbered placeholders | random per answer |
| the values under `mask_keys` (`created`, `created_at`, `completed_at`, `timings`, `started`, `uptime_s`, `last_request_at`, `last_timings`, `machine`, `percent`) | clock and host values |
| header order and header-name case | transport, no client reads them |
| per-run Basalt session numbers and conversation-cache directory paths in the engine stdin | chosen at run time |
| the order of engine commands of different engines within one event's window (§1.1 item 3) | no observable order exists |
| every response header not tracked in §1.1 item 1 (`content-length`, `date`, `server`, `connection`, ...) | transport |

Every other difference is a mismatch until it has a row in the **register of allowed differences**, a table in the
shadow report with: an id, the JSON path or header or stdin field, which cells it applies to, the reason, and who
accepted it (an agent review and a DeepSeek check, as for code; a change of answer a client could read also needs
the user). Known candidates for the register, to be decided before G1 starts:

- error `message` wording where a test of the Python pins the status and the `type` but not the text;
- a reference fix newer than the reference commit, carried by Flowtilla on purpose (a row in [drift.md](drift.md)
  with the decision **port ahead** is then a mismatch by design and goes in the register with the drift
  row's id).

### 1.3 Coverage

The coverage table has one row per API surface and one column per model of the live config at shadow time. A cell
passes when it has at least the number of matched requests below, with every listed kind present. Each distinct
request counts once: replaying the same request again does not add to a cell.

Recorded requests count first. A cell the recording cannot fill is filled with **synthetic** requests: a request
body from a conformance scenario (`conformance/scenarios/`) or from the live request shapes
(`crates/flowtilla-api/tests/data/*/live/`), with its `model` set to the cell's model, replayed into both servers
over the same live config and fake engines as the recording. The report marks them as synthetic. At most half of a
cell's requests may be synthetic, except for the error kinds, which may all be synthetic. The conformance goldens
themselves (mock mode, one model) are a separate check that must also be green; they fill no cell.

| API surface | per model, at least | kinds that must be present |
| --- | --- | --- |
| OpenAI `/v1/chat/completions` | 200 | streamed and not; tool calls (one call, two calls, a call with grammar on); a reasoning answer; `max_tokens` reached; a stop string; a client cancel mid-stream |
| OpenAI `/v1/completions` | 20 | streamed and not |
| Anthropic `/v1/messages` | 100 | streamed and not; `tool_use` and `tool_result`; thinking; a stop sequence; `max_tokens` reached; a client cancel mid-stream; the errors of scenario 059 |
| Anthropic `/v1/messages/count_tokens` | 20 | with and without tools |
| Responses `/v1/responses` | 100 | streamed and not; a function tool round trip; a custom tool; reasoning; `previous_response_id`; an incomplete stream; `POST /v1/responses/{id}` 404 |
| errors, not per model | 5 each | an unknown model; a bad JSON body; a missing `messages`; a GET on a POST-only route; an unknown `/v1/` route (the 02x scenarios) |
| security, not per model | 5 each | a missing key and a wrong key (each API); a Host not allowed; a CORS preflight from an allowed and from a refused origin; a body over the payload cap; a chunked request body |
| router and admin routes | 20 per route, not per model | `/v1/models`, `/health`, `/v1/status`, `/slots` (all, `?model=`, 404), `/v1/cards` (read, a hold, a release), `/props`, `/metrics`, `/metrics?model=`, `/tokenize`, `/detokenize`, `/apply-template`, `/v1/load`, `/v1/unload`, `/sleep`, `/wake` |

Vision is out of G1: the fake engines have no image path, so the vision cells (each API that takes images, per
vision model: one image, two images, an image with tools; 20 requests each) are checked in the real-GPU window
instead, as part of G2 (§2.2), and recorded vision requests are counted in the G1 report but not compared (shadow
design, [shadow.md](shadow.md) §5).

Router behaviour the recording rarely shows is driven on purpose in a scripted part of the replay, counted in its
own rows: a load that must make room (park or unload another model), a RAM-guard refusal, a card hold that waits for
a busy card, a wake from sleep, an idle unload, an engine that dies mid-stream, and the conversation cache
(a conversation continued after its model slept and woke, and after an engine restart: the same restore commands
reach the engine). Each needs at least 5 matched runs.

### 1.4 G1 passes when

- every cell and every scripted row meets its count, and
- there is no mismatch left that has no register row, and
- the replay ran on the recording set named in the report (start and end time, request count per cell), with the
  reference commit and the Flowtilla commit named.

The report goes in git with counts, register rows and commit ids only: no request bodies, prompts or answers.

## 2. G2: performance and checks in the real-GPU window

The window is booked as a row in GPU-QUEUE.md and run by its owner session (plan §10.3); the runbook (RB1) gives the
steps. G2 compares Flowtilla against the Python on the same cards, the same config and the same model files.

### 2.1 The performance gate

The gate measures what a client sees, on the client side, because Flowtilla's cost shows only there: the engine's
own `timings` (prefill and decode rates) are the same behind either router. The load is the **perf set**: per model,
200 streamed chat requests chosen from the recording (or synthetic as in §1.3 where it is thin), each sent with
`stream_options.include_usage` so the answer carries its token counts, the same set for
both servers, sent one at a time and then two at a time where the model serves two slots, at temperature 0 and with
512 tokens out at most. It is sent by the recorder's replay client (RC1) through the recording proxy, which keeps
the time of every chunk; the proxy is in the path of both servers alike.

Per request: **TTFT** is the time from the request leaving the client to the first chunk carrying content or
reasoning; the **decode rate** is the tokens out (from the answer's usage) over the time from that first chunk to
the last; the **prefill rate** is the prompt tokens over TTFT. Only one router holds the cards at a time, so the Python's runs
bracket Flowtilla's:

1. **Before bracket**: inside the booked window, right before the switch, the Python runs the perf set three times
   per model.
2. **Flowtilla's runs**: three times per model, at the end of the window, after the soak and right before the
   teardown.
3. **After bracket**: right after the rollback has brought the Python back (the first thing after its checks), the
   Python runs the perf set three times per model.

Every perf run is preceded, per server, bracket and model, by one **warm-up** run that is discarded (Flowtilla's
first run would otherwise be cold).

Flowtilla runs with its own conversation-cache directory for every Basalt model (never the Python's), as the
runbook requires: the engine's store deletes block files it does not know, so a shared directory would destroy the
Python's cache, and it would also let Flowtilla start warm from the Python's conversations.

**No prompt is measured warm.** Neither router has a switch that turns its prompt and conversation caches off for
one request. So every run (warm-up runs included) sends the same perf set, with a fresh **run nonce** as the first
bytes of every prompt: a line `run <random id>` at the start of the first system message (one is added when the
request has none). No prefix cache can hit across runs or across servers, and prompt lengths stay equal to within
the nonce's few tokens, so all runs compare like with like, and a re-measure just uses new nonces. The soak (§3)
sends its own prompts, never perf-set requests.

**Drift rule.** For each figure, the median of the Python's before bracket and the median of its after bracket are
compared. If they differ by more than the figure's margin (for TTFT, the percentage part of the margin), the card or
the host drifted during the window: the window's performance result is **void** and the perf runs are taken again
in a perf-only window (both brackets and Flowtilla's runs, no soak); the window's other results stand. A perf result voided twice is not taken a third time: it is reported to the
user with both windows' figures. Only when the
brackets agree are the Python's six runs pooled. Each figure is then taken over all requests of a server's runs
together (six runs for the Python, three for Flowtilla).

| figure | Flowtilla may be at most |
| --- | --- |
| decode rate, median over requests | 3% lower than the Python's |
| prefill rate, median over requests | 5% lower than the Python's |
| TTFT, median | 10% or 30 ms higher than the Python's, whichever is larger |
| TTFT, p95 | 15% or 60 ms higher than the Python's, whichever is larger |

A run's **spread** for a figure is (largest run value - smallest run value) / median of the run values, taken on
the Python's six runs. If the spread of a figure is wider than its margin (for TTFT, the percentage part of
the margin), that figure is measured again in a perf-only window with five runs per bracket and per server;
if it is still wider, the figure is reported, not gated, and the user is told. The engines' own
`timings` rates, and an `llm-bench` run per model, are reported beside the gate as a cross-check that the engines
ran alike; they do not gate.

Router overhead alone is measured on the fakes before the window: the time from a request arriving to its first
engine command, p99 with 8 concurrent clients, for both servers on the same host and the same fakes: the replayer
stamps the time it sends a request, and the fake engine stamps the time the request's first command reaches it.
Flowtilla's p99 may be at most 10% or 1 ms higher than the Python's, whichever is larger. This catches a regression before the window is spent on it.

### 2.2 The checks in the window

- The tool compatibility gate (TG1, plan §10.2) passes against Flowtilla on the live port: `llm-stats` and
  `llm-serve` read the same fields from Flowtilla as from the Python.
- The vision cells (§1.3): per vision model and API that takes images, 20 requests with every kind present (one
  image, two images, an image with tools), sent live, each answering 2xx with its streamed answers ending in their
  terminator. This is the only comparison of vision answers, so the same vision set goes to three runs, each sending
  one request at a time, at temperature 0, with a fixed seed where the engine honours one, on the same card, and
  with one shared run nonce (§2.1) so the prompts are identical: the Python in its before bracket, Flowtilla, and
  the Python in its after bracket. Real cards are not always bit-deterministic even then, so:
  - a request whose two Python answers agree (by the match rule of §1.1 item 1 with the allowed differences of
    §1.2) gates on Flowtilla's answer matching them by the same rule;
  - a request whose two Python answers differ gates only on the shape: status, the tracked headers, the SSE event
    names and their order, the finish reason, and the tool calls' names with arguments that parse; its text is
    reported, not gated.
- One request per cell of §1.3, sent live, answers 2xx (or the expected error), with streamed answers ending in their
  terminator.
- Card holds: a `POST /v1/cards` hold is granted, shows in `/slots` and `/v1/cards`, and its release frees the card.
- The RAM guard: available host RAM (`MemAvailable` in `/proc/meminfo`, the figure the Python's guard reads) stays
  above the configured floor throughout, sampled every 5 s by the runbook's sampler.

## 3. G3: the soak and the error budget

The soak runs after G2, in the same window, with the agreed load: the recorded API traffic replayed at its recorded
pace against the live port (real engines), plus, every 10 minutes, the soak's own fixed set of 20 streamed requests
at concurrency 2 (never perf-set requests). Recorded admin and
router calls (`/v1/load`, `/v1/unload`, `/load`, `/unload`, `/models/load|unload`, `/sleep`, `/wake`, `POST` and
`DELETE` on `/v1/cards`) are left out of the soak load: G2 and the scripted rows cover them, and replaying them
against live engines would reload models at random. The runbook lists every request kind the soak sends; that list
is the **test plan** below.

If the soak ends early on a breach, the window rolls back (runbook) and Flowtilla's perf runs are not taken: the
performance verdict then waits for a later perf-only window, after the cause of the breach is fixed.

- **Length**: 60 minutes for the window. The optional canary (CN1) soaks for 8 hours on one card.
- **Error budget** (each is a hard limit; any breach ends the soak and is a rollback trigger in the runbook):

| what | budget |
| --- | --- |
| 5xx answers to requests the test plan does not expect to fail | 0 |
| streams cut without their terminator | 0 |
| a card hold still shown in `/v1/cards` 10 s after its release call answered | 0 |
| available host RAM (`MemAvailable`) under the configured floor | 0 samples (sampled every 5 s) |
| engine processes or GPU memory left on a card after an unload | 0 |
| an engine restart not caused by the test load | 0 |
| a 4xx where the Python answered 2xx for the same replayed request | 0 |
| Flowtilla's own resident memory growth from minute 10 to the end | under 10% |
| a tool gate (TG1) check failing, run at the start and again at the end of the soak | 0 |

After Flowtilla's perf runs (§2.1), which follow the soak, teardown is checked as the runbook states: streams still in flight get 120 s to finish and are
then cut (each cut is counted and reported, not a budget breach, since teardown causes it); Flowtilla's engines end,
and their pids, GPU memory and host RAM are seen released before the Python unit starts again.

## 4. What the pass bar does not cover

- Features outside the MVP cutover set (plan §5, phases 3 and 4): web UI, disk parking, telemetry history,
  Prometheus text, monitor, totals and pricing, `/v1/vram`, `/v1/trace`, `/v1/answer_now`, the KoboldCpp and
  llama.cpp-compatible routes, and the request features not in the MVP set (logprobs, `logit_bias`, structured
  output beyond tools and grammar, documents). Recorded requests that use them are counted in the report but not
  compared or gated; the report lists their count per route and feature so the user sees what traffic they carry.
- Answer quality of the models: both servers drive the same engines; the bar compares the router, not the model.
- A second router on real cards: G1 is fakes only, and G2 and G3 run Flowtilla alone on the cards (plan §10.1).

## Changes

- 2026-12-10: vision moved from G1 to G2 (the shadow's fakes have no image path; integrator's SH1 decision 3).
- 2026-12-10: first version (PB1), revised after its agent review and the integrator's review (the Python's
  brackets, the drift rule, warm-up runs): decisions read from snapshots (no decision log
  exists), the performance gate measured on the client side, headers as the harness tracks them, security and
  conversation-cache rows, the error budget's bounds made exact.
