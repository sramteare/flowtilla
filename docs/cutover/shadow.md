# MVP cutover: the shadow (design)

Status: DESIGN (SH1, 2026-12-10), implementation in progress (2026-12-17): `tools/shadow/compare.py`, `wrapper/`,
`fakehw/` and `driver.py` implement the full-G1 driver path (concurrent replay, synthetic coverage fill and the
scripted rows); `driver.py --sequential` keeps the slice-1 sequential mode. Known limits are recorded in the
report's own limitations: the quiet wait approximates the full timer-aware rule (the declared hardware settle is
applied after hardware-changing scripted rows); scripted and synthetic coverage run after the recorded timeline;
the model-to-engine pairing is one engine per model; and the real-router G1 run over a recording set, the vision
cells in the G2 window and the real-GPU perf/soak window remain to be run. It implements G1 of the pass bar
([pass-bar.md](pass-bar.md) §1): recorded traffic replayed into the Python router and into Flowtilla, both over fake
engines and fake hardware, and compared request by request.

## 1. What runs

```
            recordings (RC1, outside git)
                     |
               shadow driver  -----------------------------+
              /             \                              |
     Python router       Flowtilla                    snapshots and
   (reference tree,    (commit under test,            engine streams
    unchanged)          same config)                       |
         |                   |                        comparison
   engine wrapper      engine wrapper                 (pass bar §1.1)
         |                   |
     fake engine         fake engine
```

- **The two routers** each read the live config at shadow time, on free loopback ports, with the one declared
  shadow-only override of decision 2 (§5): shorter idle timers, the same in both. The Python runs from a
  checkout of the reference commit the drift log names; nothing in it is changed (plan §10.3). Flowtilla runs the
  commit under test.
- **The engine wrapper** (`tools/shadow/`, SH1; RC1a has a record-only tee for its own row, which this extends) is
  the `--engine-bin` of both routers, and a vision sidecar stand-in sits beside it, since the Python looks for the
  sidecar next to the engine binary. The wrapper:
  - answers the probes a router makes before it starts an engine. `--list-flags` comes from the real binary's answer
    (flag names only). `--gpu-plan` is **built** from the fake hardware state (below), in the real answer's format,
    keyed by the exact argv: a recorded answer would carry the real cards' count, identities and free memory and
    disagree with the fake hardware. An argv it has no rule for fails loudly, and the run stops;
  - otherwise starts the fake engine (`tools/shadow/fakehw/fake_batch_cached.py`, the conformance
    `conformance/fake-engine/fake_batch.py` with conversation-cache persistence through the real
    `--conversation-cache-dir` flag) with the same words, sets the fake's parent-death signal so a SIGKILL of the
    wrapper (both routers stop engines that way) takes the fake with it, and exits with the fake's own status (the
    engine-death event kills the fake);
  - copies every byte the router writes to the fake's stdin into the engine-stream record;
  - **answers the engine commands the fake does not know** (`VRAM`, `SLEEP`, `WAKE`, `TRACE`; `fake_batch.py`
    answers only `QUIT`, `BYIELD`, `STATS`, `BSTOP`, `PFREE`, `PMATCH` and the generate commands), with replies built
    from the fake hardware state in the real engine's formats, taken from replies recorded from the real engine (by
    RC1's engine tee in a GPU window) and from the engine's own protocol source, never from the shapes a router's
    tests use (both routers would then accept the same wrong reply and the rows would prove nothing). The fake
    hardware also stages a small `libcuda.so.1` (`fakehw/fake_cuda.c`) whose `cuInit` and `cuCheckpointProcess*`
    succeed, so both routers' sleep capability and `/sleep`/`/wake` routes run over the fake engines; sleep, wake
    and parking therefore run without a real GPU driver. `ENC` (image input) is not answered: vision is out of G1
    (decision 3, §5). If the fakes' owners later add these, the wrapper passes them through instead;
  - **holds an answer open**: after the first token line of a request it forwards nothing more for it until the
    driver releases it over a control socket. It holds by slot in batch mode (`BT`/`BP`/`BDONE <slot>`) and by
    request in solo mode (`T`/`DONE`), and always passes `BWAIT`, `BADM` and `PMATCH` through; a `BSTOP` from the
    router reaches the fake while its slot is held. A released burst may split SSE frames differently from a live
    stream; the clean test (§4) checks that both routers frame it alike;
  - registers itself in its router's fake-hardware state when it starts (its pid, the cards from
    `CUDA_VISIBLE_DEVICES`, the MiB the fake engine claims) and removes the entry when it exits.
- **Each Basalt model gets its own conversation-cache directory per router** (a fresh directory per run, never a
  live router's): the engine's store deletes block files it does not know, so two engines on one directory destroy
  each other's cache.
- **Fake hardware.** The Python is not changed, so the hardware is faked under both alike. **Each router has its own
  fake-hardware state** (a file named by an environment variable): the routers count memory as their own by matching
  NVML process pids against their engines' pids, and those pids differ between the two, so one shared script cannot
  list them. The driver steps both states alike (card totals, memory held by outside processes, host RAM); the
  per-engine entries come from each router's own wrappers. Free memory per card = total - outside - registered.
  - GPU memory: a fake NVML library (exporting the NVML calls both routers make) that reads its router's state. Both
    open the library by name (`libnvidia-ml.so.1`, the Python then `libnvidia-ml.so`), so the library search path
    picks the fake. `nvidia-smi`, which the Python calls for numbered vision cards, gets a fake on the `PATH` that
    reads the same state.
  - Host RAM: both routers run in a user and mount namespace (no root needed) in which a file the driver writes is
    mounted over `/proc/meminfo`, with every field `psutil` and the routers read (`MemTotal`, `MemFree`,
    `MemAvailable` and the rest).
  - Engine RSS: both routers read an engine's `/proc/<pid>/status` (`RssAnon` + `RssShmem`) for parking and the RAM
    guard. The wrapper (root inside the namespace) mounts a scripted status file over its own, with the RSS the
    fake engine claims, so both routers see the same figure; it unmounts it just before it exits, and the driver
    unmounts any that are left when the run ends, so a mount never outlives its pid.
  - Card holds whose holder pid the recording names: that pid is dead at replay, so the driver substitutes a live
    stand-in process per holder, the same mapping for both routers.
  Which NVML calls and `/proc` files are read is listed from both routers' sources when the wrapper is built
  (Python: basalt @ 0db0a4faa `serve/util/telemetry.py`, `serve/util/vram.py`, `serve/service.py`,
  `serve/engine/process.py`, `serve/router.py`; Flowtilla: its hw crate).

## 2. The replay

The driver turns a recording set into one ordered list of **events**:

| event | source |
| --- | --- |
| a request arrives | each record, at its recorded offset (pace kept, or compressed by a fixed factor, the same for both routers) |
| a request ends | the fake finishes it after the driver releases it |
| a client cancel | a record whose client disconnected (`error: "client disconnected"`) is cut at the same byte count |
| a scripted command | the pass bar §1.3 scripted rows: a load that must make room, a RAM-guard refusal (the meminfo file lowered), a hold on a busy card, a wake, an idle unload (the shortened idle timers of decision 2, §5), an engine death (the wrapper kills the fake), a conversation continued after sleep and after a restart |

Recorded vision requests (any request carrying an image part) are left out of the replay and only counted: the
wrapper does not answer `ENC`, so replaying them would hang. They are checked in G2 (decision 3, §5). The report says so,
since the vision models' loads and residency then drop out of the snapshots of the replay.

The same list drives both routers, one event at a time: the driver applies an event to both, waits until both are
**quiet**, then takes the **snapshot**. Quiet means: no byte to or from any engine wrapper for 200 ms, every request
that should have reached an engine has, and two snapshots taken one timer period apart are equal. After an event
that changes the hardware (memory, RAM, a hold) the wait is at least the longest decision timer of either router
plus a margin, since both act on timers longer than 200 ms (the Python: cached free VRAM and the RAM-floor beat at
2 s, a busy park wait at 3 s, a hold answer at 1 s; basalt @ 0db0a4faa `serve/router.py`:37-46). The snapshot is `/slots`, `/v1/cards`, `/v1/status` and `/v1/models`
from each, normalized with `conformance/normalize.json`. Then it releases the requests the event lets finish and goes on.

## 3. The comparison

Per pass bar §1.1, with its allowed differences (§1.2) and its register:

1. **Answers**: status, the tracked headers, and the body (JSON after the normalizer, SSE frame by frame) of every
   request.
2. **Engine streams**: per engine, the stdin bytes between two events, after masking the per-run values (session
   numbers, cache paths) the pass bar lists; the order of commands across different engines inside one event's
   window is not compared.
3. **Snapshots**: residents and holds after every event; each request's replica and cards, read from the engine
   stream that carried it.

Also from the pass bar: the CORS headers are compared on requests that carry an `Origin`; recorded 5xx answers,
stalls and cut streams are replayed as they happened (the wrapper reproduces a stall or a cut); the coverage counts
per cell include synthetic requests (pass bar §1.3), marked as such.

The report (in git) carries counts per cell and per scripted row, each mismatch's kind and JSON path (never a body),
the register rows used, and both commits; the full mismatch detail stays with the recordings, outside git.

## 4. Tests of the driver itself

Its row's test: **a planted difference is reported; a clean replay passes.**

- clean: a recording made by the driver's own test client, replayed twice into the Python over the wrapper and the
  fake engine (both "sides" the same router, so the wrapper, the holds and the fake hardware are all exercised): no
  mismatch; and the same into Flowtilla twice;
- planted: the same with a wrapper that changes one stdin byte, one with a router that answers one request with a
  different status, one whose snapshot shows a different resident: each is reported as exactly that mismatch, at
  that event.

## 5. Decisions (integrator, 2026-12-10)

1. **`--gpu-plan`**: the wrapper mirrors the engine's rules as the Python uses them (basalt @ 0db0a4faa
   `serve/server.py`:150-160, 318-345). Where that proves too much to mirror, the scripted rows that need a refused
   placement move to the real-GPU window; each moved row is logged here:

   | moved row | why | checked in |
   | --- | --- | --- |
   | (none yet) | | |

2. **Idle timers and co-residency**: declared shadow-only config overrides, the same values in both routers'
   configs, written in the shadow report's header. The idle timers keep their order (unload after sleep where both
   exist) and stay well above a turn's length, so the shortening changes timing only, not which event happens. The
   copied config enables `server.co-resident` so the pass bar's card-hold coverage and its scripted row can run.
   The security cell also uses a declared second **keyless profile** (same two routers, no API key) for
   `host-not-allowed`: both routers skip the Host check when an API key is configured (Python handler.py 205,
   Flowtilla gates.rs), while missing/wrong-key refusals require a key; the keyed profile covers the auth kinds and
   the keyless profile covers the Host kind, both reported in the header.
3. **Vision**: the vision cells are out of G1 and are checked in the real-GPU window (pass bar G2). No fake image
   path.
4. **The generic adapter**: LB0's scripted HTTP fake behind the same wrapper idea; low priority, since the live config
   has none; done after G1's Basalt rows pass.
