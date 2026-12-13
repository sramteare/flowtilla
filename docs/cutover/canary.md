# The canary: Flowtilla on one reserved card

Status: PROPOSED. A canary is real use of Flowtilla by one client on one card while the incumbent router carries
everything else. It is not the switch (the user decides that), not the shadow and not the real-GPU window. This page
says how it is set up, kept up, watched and rolled back. Nothing here is a number that changed after a run without a
dated line in "Changes" at the end.

## 1. What it is

- Flowtilla (a release build at a pinned commit) serves one model on one physical card, on its own port (the examples
  use 8020), for one opt-in client first. The incumbent router keeps its own port and every request that does not name
  the canary's model.
- **Parking 0**: `server.model-cache-mib` is 0, so Flowtilla never parks a model in host RAM; the model is either on the
  card or unloaded. Reasoning effort is the same as the incumbent's entry for that model.
- Telemetry work keeps first claim on slots, cards and windows: the canary never displaces it.
- **Duty cycle**: the canary runs only between the review windows that need every card, and stops at each window request
  (section 4.1); it is started again after the window's hold is released. It is never up through a window.

## 2. What the canary takes from the host

- The reserved card is **not available to the incumbent router** while the canary runs. With two cards that means a model
  that needs both cards (a split placement) cannot load, and models that fit one card share the other by swapping.
- Host RAM: the canary's engine and its conversation cache come out of the same `MemAvailable` the incumbent's RAM guard
  reads (section 6).
- A window that needs every card stops the canary for real for its length (a stop, not a pause: a paused process holds
  its VRAM and RAM) and starts it again after (section 4.1).

A canary window is booked and agreed with whoever owns the GPUs, with the card and the length named, like any other job.

## 3. The shape

| item | value |
| --- | --- |
| process | `flowtilla` built in release mode from a pinned commit (the commit goes in the booking) |
| address | `127.0.0.1:<port>`, a port nothing else listens on |
| card | one physical card `<card>` (PCI order, the numbering the engine itself uses), read from the incumbent router at booking time and never written into a script, a unit or this page |
| engine | a Basalt engine at least as new as the incumbent's, passed by path (`--engine-bin`), checked by `--check` (version and checksum printed) |
| pack | the model's pack file for that engine (the same pack the incumbent serves) |
| name | an explicit model alias, so the canary's name never depends on a file name |
| effort | the incumbent's value for that model (`reasoning-effort`) |
| parking | 0 (`server.model-cache-mib`) |
| conversation cache | an explicit `conversation-cache-dir` owned by the canary (under its state directory), never the engine's shared default: two live processes must not share one disk cache, and the pool replicas of the incumbent each get their own directory for the same reason; the directory goes only when a person removes the canary's state directory at its end (no script deletes it), and it must never be pointed under the engine's own cache folders |
| vision | off: chat completions has no vision yet (section 9) |
| engine env | Flowtilla sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=<card>` for its engine itself |
| unit | a user systemd unit started by the supervisor script (section 4) |

## 4. Starting it, keeping it up, stopping it

The supervisor script (`tools/canary/canary.sh`) runs under a user systemd unit with a high OOM score, so the canary is
killed before the incumbent if memory runs out. It takes the card as `--card <card>` and:

1. `--check` (read-only, run first): the port is free; the engine's checksum matches; the pack exists; the Flowtilla
   binary exists and its commit is printed; `MemAvailable` is above the floor plus the canary's need (section 6); the card
   is present.
2. Reserves the card at the incumbent router as outside work with the supervisor's own pid, so a crash of the supervisor
   releases it; the router first clears the card.
3. Starts Flowtilla with the config of section 3, waits for `/health` and for `/v1/models` to list the alias, and logs
   `ready`.
4. **Survives a router restart.** The incumbent keeps reservations in memory, so a restart drops the hold. Every 10 s the
   supervisor reads the router's card list; when the card is no longer held by the canary it posts the reservation again
   and logs `re-reserved after a router restart`. Flowtilla and its engine are not children of the router, so they keep
   serving; only the hold is restored.
5. On SIGTERM or exit it stops Flowtilla (SIGTERM, then a bounded wait), **releases the card, and only then exits**: a
   `systemctl stop` of the unit returns after the release call has returned.

What the incumbent does when it restarts while a foreign process holds a card's memory is not known; the first smoke
observes it and this section is corrected from what it shows.

A start script (`tools/canary/start.sh`) starts the unit with the right arguments and reads the card from the router
itself, for tools that restart the canary after a window.

### 4.1 Windows that need every card

At the start of such a window the window tool stops the unit (`systemctl --user stop <unit>`; this ends Flowtilla and its
engine and releases the card), and starts it again after the hold is released (the pack loads in 15-20 s cold). The
client of the canary is paused by the same registration as every other lane.

## 5. The opencode provider (opt-in)

The client's owner adds this entry under `provider` in the opencode config; nothing edits that file for them:

```json
"flowtilla": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "Flowtilla canary",
  "options": {
    "baseURL": "http://127.0.0.1:8020/v1",
    "apiKey": "sk-local",
    "headerTimeout": 600000,
    "chunkTimeout": 300000
  },
  "models": {
    "<alias>": {
      "id": "<alias>",
      "name": "Flowtilla canary model",
      "tool_call": true,
      "reasoning": true,
      "temperature": true,
      "limit": { "context": 524288, "output": 65536 },
      "modalities": { "input": ["text"], "output": ["text"] }
    }
  }
}
```

The client that tries it names the model (`-m flowtilla/<alias>`); every other run keeps its existing provider. It uses
`/v1/chat/completions` only.

## 6. The RAM-floor check

The incumbent's guard refuses to keep a model parked or to load one when `MemAvailable` would fall below its floor (the
largest `--ram-reserve-mib`, default 2048, plus a 1024 MiB beat: 3072 MiB; basalt @ 0db0a4faa, `serve/server.py`
`ram_floor_of`, checked every 2 s). The canary's engine and cache take RAM the same guard counts, so:

- The canary's resident set is **measured on its first boot** (engine plus conversation cache) and the incumbent's parked
  cache is lowered by that much; this paragraph is corrected with the measured figure. Until it is measured, `--check`
  requires 40 GiB of headroom above the floor.
- **During the window** a sampler records `MemAvailable` every 5 s (the pass bar's section 2.2 sampler); a sample under the
  floor is a rollback trigger and a budget breach.

## 7. What to watch

The soak is the pass bar's section 3 error budget at the canary's length (8 hours on one card): no unexpected 5xx; no
stream cut without its terminator; no hold still visible 10 s after its release; no `MemAvailable` sample under the floor;
no engine or GPU memory left after an unload; no engine restart not caused by the load; no 4xx where the incumbent
answers 2xx; Flowtilla's memory growth under 10% from minute 10 to the end; no tool-gate failure.

Watched live (a sampler writes one CSV): `/health`, `/v1/models`, `/slots` every 30 s with status codes and latency;
`MemAvailable` every 5 s; the card's used VRAM; Flowtilla's and the engine's resident sets; the client's own error lines
and every non-2xx in Flowtilla's log by status; the incumbent's card list every 30 s (the hold still the canary's).

## 8. Rollback

- **Command, in this order**: (1) stop the unit, which stops Flowtilla and its engine and releases the card (if the
  supervisor is gone, release the card at the router by hand, then end the unit's remaining processes by pid);
  (2) restore the incumbent's previous configuration with its usual swap command, which refuses to run while an engine
  process is alive, so the canary's engine must be gone first. The client drops the canary provider.
- **Triggers (any one)**: a 5xx Flowtilla caused; a stream cut without its terminator; `MemAvailable` under the floor
  once; the engine dies or restarts without cause; Flowtilla's process dies and does not return within 60 s; the card
  shows a hold that is not the canary's after the supervisor's re-reservation; the user's call for any reason, including
  the client judging its answers worse than the incumbent's for the same prompt.
- The canary runs only inside a booked job, between the windows that need every card, and is stopped at each window request.

## 9. Known gaps (do not judge the canary by these)

- **`grammar_bans_thinking` is not ported**: the incumbent's Qwen dialect tells the engine when thinking is off and a
  request carries a grammar (a forced tool call, a structured output); it shows only on a thinking-off request that also
  carries a grammar.
- **No vision on chat completions**: an image part is refused.
- **Alias-less names differ** from the incumbent's, so the canary names its model explicitly.
- **Sampling defaults**: a request that names no temperature, top_k or top_p gets them from the model's defaults only once
  the per-model defaults are wired into the routes; until then it differs from the incumbent.
- **Document parts** in a chat request keep today's refusal.
- The messages and responses routes on Basalt are closed; the template and tokenizer helper routes answer 503.

## 10. The first run

1. Build: `cargo build --release -p flowtilla-server` in a worktree on disk, under a memory cap, with no window open;
   the pinned commit goes in the booking.
2. `tools/canary/canary.sh --check`, then a **smoke** (about 15 minutes): start, `/health`, `/v1/models` lists the alias,
   a chat, a stream, a tool call, a cancel, `usage` present, the card's VRAM before and after, the RAM figures of
   section 6, a router restart in the middle (the hold is re-posted), the stop (the card is released, no engine left).
   Every step prints PASS or FAIL; exit 1 on any FAIL.
3. Only after a clean smoke: the **soak**, 8 hours, one client on the canary provider, the sampler running, judged by
   section 7.

## Changes

(none yet)
