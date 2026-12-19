# tools/shadow/wrapper: the engine wrapper and the fake-hardware state (SH1)

The MVP cutover shadow ([docs/cutover/shadow.md](../../docs/cutover/shadow.md) §1) runs recorded traffic into the
Python router and into Flowtilla, both over **fake engines** and **fake hardware**, and compares them request by
request. This directory is the SH1 slice: the engine wrapper both routers use as their `--engine-bin`, and the
fake-hardware state file it registers in. It extends RC1a's record-only tee
([tools/recorder/engine_tee.py](../recorder/engine_tee.py)). Python 3 standard library only; no GPU, no live engine.

| file | does |
| --- | --- |
| `engine_bin.py` | the wrapper: the `--engine-bin` of both routers (probes, serve, holds, registration) |
| `state.py` | reads and writes the fake-hardware state JSON (atomic, locked, prunes dead engines) |
| `test_wrapper.py` | the tests (subprocess the wrapper over a scripted child; bounded, deterministic) |
| `fake_child.py` | a small scripted stand-in for the fake engine, for the tests only |
| `stub_real.py` | a stand-in for the real engine binary, for the `--list-flags` tests only |

`engine_bin.py` and `stub_real.py` are executable (`engine_bin.py` is run directly as `--engine-bin`; `stub_real.py`
is run directly by the wrapper in the tests). `fake_child.py` is run through `sys.executable` and needs no exec bit.

## What the wrapper is

The routers start an engine by running `--engine-bin` with a set of words. In the shadow that binary is this
wrapper. It has three modes, chosen by its argv:

1. **`--list-flags`** (exactly this one word) — answer the flag list the real engine binary lists.
2. **`--gpu-plan`** (anywhere in the argv) — answer a placement plan **built from the fake-hardware state**, in the
   real answer's format, keyed by the exact argv.
3. **anything else** (a serve run) — start the fake engine and stand between the router and it.

### Environment

| variable | mode | meaning |
| --- | --- | --- |
| `SHADOW_REAL_ENGINE` | `--list-flags` | the real engine binary whose flag list is relayed (the tests stub it) |
| `SHADOW_HW_STATE` | `--gpu-plan`, serve | the fake-hardware state JSON (below); created if absent |
| `SHADOW_FAKE_ENGINE` | serve | the fake engine to start; default `conformance/fake-engine/fake_batch.py` under the repo root (found from this file's location). The tests point it at `fake_child.py` |
| `SHADOW_STREAM_FILE` | serve | the engine-stream record: every byte the router writes to the wrapper's stdin is appended here (the RC1a tee's `RC1_TEE_FILE`, renamed) |
| `SHADOW_CONTROL_SOCK` | serve | the control socket the driver releases holds and scripts deaths over (below). An AF_UNIX path is capped at 107 chars on Linux, so keep it short |

A serve run missing any of `SHADOW_HW_STATE`, `SHADOW_STREAM_FILE`, `SHADOW_CONTROL_SOCK` exits `2` with a message;
so does `--list-flags` without `SHADOW_REAL_ENGINE` and `--gpu-plan` without `SHADOW_HW_STATE`.

## The probes

### `--list-flags`

The wrapper runs `[SHADOW_REAL_ENGINE, --list-flags]` (30 s bound, as `serve/config.py` does) and relays the real
binary's **stdout, stderr and exit code** whole. The flag names are the `--` words on its stdout
(`config.py:36-47`, `probe.rs:353-377`). The wrapper never invents a flag list; if the real binary cannot be run it
exits `2`.

### `--gpu-plan`

A recorded `--gpu-plan` answer would carry the real cards' count, identities and free memory and disagree with the
fake hardware, so the wrapper **builds** the answer from the fake-hardware state instead, in the real format the
routers read (`serve/engine/vision.py:48-69` `model_plan`, `serve/server.py:150-185`, pinned by
`crates/flowtilla-engine/tests/basalt_probe.rs`). The plan is the JSON object on stdout's last line:

```json
{"devices": "1,0",
 "cards": [{"smi": 1, "token": "GPU-fake-…", "visible": 0},
           {"smi": 0, "token": "GPU-fake-…", "visible": 1}],
 "mode": "peer", "shares": "3,1", "notes": [], "warning": "", "error": "",
 "visible_count": 2, "spec": 4096}
```

`devices` is the chosen cards' CUDA_VISIBLE_DEVICES spelling (main first); each `cards` entry carries the state's
`smi` number, `token` and its `visible` position. **Card identities come from the state's `cards`, never from a
recorded real answer.** `visible_count` is the state's total card count (the machine's), not the number this plan
chooses - a plan choosing one of two cards still reports `visible_count: 2`. **This is an assumption pending the real
engine's recorded answer**; pin `basalt_probe.rs` / the reference server's `--gpu-plan` before scripting any
partial-placement row. `spec` appears only when the rule sets it.

A rule is matched by the **exact argv** (the words after the program, list-equal). An argv with no rule **fails
loudly (exit `3`) and stops the run** — the driver scripts a rule for every argv it will ask. A rule's fields:

| field | meaning |
| --- | --- |
| `argv` | (required) the exact argv words this rule answers |
| `cards` | the chosen cards' indices into the state's `cards`, main first. Absent: derived from the argv's `--gpu` word (`all`/nothing → every card; a list → by `smi` number or `token`) |
| `mode`, `shares` | the `gpu-mode` / `gpu-share` strings (default `""`) |
| `spec` | the `spec=N` window the engine will run (absent: no `spec` key) |
| `notes`, `warning` | the plan's `notes` list and `warning` string |
| `error` | when truthy, the plan **is** `{"error": <error>}` and the routers raise it (a refused placement). `0.0` is falsy, as the Python's truthiness makes it |
| `no_plan` | when true, no plan JSON is written at all — only `stderr` and `code` (a refused flag: `flag_refused` reads `unknown argument: <flag>` off stderr) |
| `code` | the exit code (default `0`) |
| `stderr` | text written to stderr (the real engine's notices and `error: ` lines) |

A rule whose `cards` name an index the state does not have, or whose derived `--gpu` word names no card, exits `2`.

## The serve run

The wrapper starts the fake engine — `[sys.executable, SHADOW_FAKE_ENGINE, *the router's words]` — and then:

- **Parent-death signal.** The child gets `PR_SET_PDEATHSIG = SIGKILL` in `preexec`, so a `SIGKILL` of the wrapper
  (how both routers stop engines) takes the fake with it. `SIGTERM` and `SIGINT` are forwarded to the child.
- **stdin → record → child.** Every byte the router writes is appended to `SHADOW_STREAM_FILE` (flushed per chunk,
  as the RC1a tee does), then passed on — except the wrapped commands below, which the wrapper answers itself and
  does not forward. On the fake's death, any bytes already waiting on stdin are still appended to the record before
  exit (non-blocking drain), so the engine-stream comparison keeps the tail. The bytes of a `PROMPT`/`GENT` body
  are passed through whole and never read as commands.
- **stdout relay.** The child's stdout is relayed line by line, through the hold gate (below). Its stderr is relayed
  to the wrapper's stderr (the routers log it per engine).
- **Exit status.** The wrapper exits with the child's status: the child's exit code, or `128 + signal` when a signal
  killed it (as `engine_tee.py` does).

### The commands the fake does not know

`fake_batch.py` answers only `QUIT`, `BYIELD`, `STATS`, `BSTOP`, `PFREE`, `PMATCH` and the generate commands. The
wrapper answers the rest itself, in the real engine's wire formats, from the fake-hardware state and scripted values
(`process.py:31-38`, `:833-901`):

| command | the wrapper's answer |
| --- | --- |
| `VRAM [mib]` | `VRAM expert_slots=N vram_free_mib=M` — `N` from the state's `vram.expert_slots`, `M` the state's scripted `vram.vram_free_mib` when it has one, else the card's free MiB (below) |
| `SLEEP` | the engine's entry claims `0` MiB until `WAKE` (what it claimed is set aside as `before_mib`), then `VRAM expert_slots=0 vram_free_mib=M` |
| `WAKE` | the entry claims its MiB again (`before_mib`, else `engine_claim_mib`), then `VRAM expert_slots=N vram_free_mib=M` |
| `TRACE` | `TRACE path=<file>` from the state's `trace.path`, `TRACE ERR <why>` from `trace.err`, else the refusal of an engine without `--trace-ring` |
| `ENC …`, `ENCV …` | **not answered** (vision is out of G1, decision 3): `ENC ERR …` and a loud note on stderr. A vision request reaching the wrapper is a setup error, not a reply to relay |

These answers are not held: a `TRACE` is answered even while a request's tokens are held (the real engine answers it
mid-decode, `process.py:867-901`). The wrapper currently intercepts these command words unconditionally; if the fake engine later
grows native handling for one, remove it from `WRAPPED` so the two implementations cannot race (shadow.md §1's
hand-over note).

### Holding answers open

After the first output token line of a request the wrapper forwards **nothing more for that request** until the
driver releases it over the control socket (shadow.md §1). The hold set depends on the mode, read from the engine's
`INFO batch_slots=` line (`>= 2` is batch, else solo):

- **batch** — the first `BT` of a slot is forwarded together with the `BP` logprob lines and continuing `BADM`
  (`1`/`2`) that arrived ahead of it; that atomic BP+BADM+BT group is the first token and nothing is held before it
  (a premature `RELEASE` is a no-op; `STATUS` lists such a prefix under `pending_slots`, not `slots`). Every later
  line for the slot — further `BT`/`BP`, continuing `BADM`, and `BDONE` — is held until `RELEASE <slot>`. `BWAIT`,
  `PMATCH`, and a done `BADM <slot> 0` (nothing follows) pass immediately. A released slot runs on to its `BDONE`
  unheld, then the next request's first token line holds again.
- **solo** — the `T` lines (and the `P` logprob lines that ride with them) and `DONE` hold from the first `T`.
- an `ERR` ends only a solo hold; it names no slot, so held batch slots survive it. The engine's death drops
  everything held (a run that ends on an error has no `DONE`).

A `BSTOP` from the router is stdin, so it reaches the fake while its slot is held (the gate holds stdout only).

### The control socket

`SHADOW_CONTROL_SOCK` is a Unix stream socket. The driver connects, writes one line per command, and reads one line
back. The reply goes out **before** the command's effect, so a `KILL` cannot end the wrapper before the driver has
its answer.

| command | reply | effect |
| --- | --- | --- |
| `RELEASE` | `OK` | release the solo hold (batch mode answers `ERR`: name a slot) |
| `RELEASE <slot>` | `OK` | release that batch slot's hold (before its first `BT` this is a no-op) |
| `STATUS` | `OK {json}` | `{mode, solo_held, solo_held_lines, slots, pending_slots, released_slots, child_pid, child_alive, wrapper_pid}`; `pending_slots` are pre-first-BT prefixes, `slots` are the held/released batch slots |
| `KILL [SIG]` | `OK killing <SIG>` | send `SIG` (`KILL`/`TERM`/`INT` or a number; default `SIGKILL`) to the fake — the scripted engine-death event. The wrapper then exits with the fake's status |
| anything else | `ERR …` | — |

## The fake-hardware state

One JSON document per router (`SHADOW_HW_STATE`): the routers count memory as their own by matching NVML process pids
against their engines' pids, and those differ between the two, so one shared script cannot list them (shadow.md §1).
The driver steps it; each router's wrappers register in it. The fake NVML library, the fake `nvidia-smi` and the
driver read the same document (their slices come after this one).

```json
{
  "v": 1,
  "cards": [{"index": 0, "total_mib": 8192, "smi": 0, "token": "GPU-fake-…"},
            {"index": 1, "total_mib": 16384, "smi": 1, "token": "GPU-fake-…"}],
  "outside": [{"pid": 999, "cards": [0], "mib": 512}],
  "engines": [{"pid": 1234, "child_pid": 1235, "cards": [0], "mib": 4096,
               "argv": ["--serve", "--model", "…"], "started": "2026-12-17T…Z"}],
  "engine_claim_mib": 4096,
  "vram": {"expert_slots": 7},
  "trace": {"path": "…"},
  "gpu_plan_rules": [{"argv": ["…"], "cards": [0]}],
  "ram": {"MemTotal": 0, "MemFree": 0, "MemAvailable": 0}
}
```

| key | who writes it | meaning |
| --- | --- | --- |
| `cards` | the driver | the card totals: `index`, `total_mib`, and the `smi` number / `token` a plan and CUDA name them by |
| `outside` | the driver | memory held by processes outside the engines (the recording's card holds, as live stand-ins): `pid`, `cards`, `mib` |
| `engines` | the wrappers | one entry per live engine (below) |
| `engine_claim_mib` | the driver | the MiB a freshly started fake engine claims; a new entry's `mib` |
| `vram` | the driver | the `VRAM` answer's `expert_slots`, and an optional scripted `vram_free_mib` override |
| `trace` | the driver | the `TRACE` answer's `path` (or `err`) |
| `gpu_plan_rules` | the driver | the `--gpu-plan` rules above |
| `ram` | the driver | host RAM for the `/proc/meminfo` mount (a later slice; the wrapper never reads it) |

**Free memory per card = `total_mib` − the `outside` and `engines` entries whose `cards` name it** (shadow.md §1:
"Free memory per card = total - outside - registered"). `state.card_free_mib` computes it; the `VRAM` answer's
`vram_free_mib` is that figure for the first visible card (or the state's first card when `CUDA_VISIBLE_DEVICES` is
unset). The subtraction matches by exact membership, so every `cards` list — a card's own `smi`, and the `cards` of
each `outside` and `engines` entry — uses **one vocabulary**: the CUDA_VISIBLE_DEVICES spelling (the `smi` number for
a digit card, the `token` otherwise). A card is named by that same word in `CUDA_VISIBLE_DEVICES`, in a plan's
`devices`, and in an entry's `cards`.

### The engine entries

The wrapper registers an entry when it starts and removes it when it exits:

| key | meaning |
| --- | --- |
| `pid` | the **wrapper's** pid — the pid the router matches against its NVML process list (the router's engine process *is* the wrapper) |
| `child_pid` | the fake engine's pid |
| `cards` | the cards from the wrapper's `CUDA_VISIBLE_DEVICES` (ints for digit words, strings for the rest), or every state card's `smi`/`token` when it is unset, so the free-MiB math counts the engine |
| `mib` | the MiB the fake claims: `engine_claim_mib` at start, `0` while asleep, restored on wake |
| `argv`, `started` | the serve words and an ISO 8601 UTC stamp, for the driver's records |

Removal runs on every exit path the wrapper controls (normal exit, a forwarded signal, an error) in a `finally`. A
wrapper that is `SIGKILLed` cannot run its `finally`, so its entry would leak: every `register` therefore **prunes
entries whose pid is gone** first, and the driver should also drop leftovers when the run ends (as it does for the
`/proc` mounts).

### Concurrency

Every writer (the driver, every wrapper) takes `flock` on `<state>.lock` around its read-modify-write and writes
atomically (a temp file in the same directory, `fsync`, `os.replace`). Readers read the document directly:
`os.replace` leaves them either the old or the new one, whole. Two wrappers registering side by side never lose an
entry, and a reader never sees a half-written file. The state file and its lock are mode `0600`; the temp file is
created `0600` and removed if the write or replace fails. The control socket path is also mode `0600` (set right
after bind), so another local user cannot connect to `RELEASE` or `KILL`.

## Tests

```
python3 -m unittest -v tools/shadow/wrapper/test_wrapper.py
python3 -m py_compile tools/shadow/wrapper/*.py
```

The tests subprocess the wrapper over `fake_child.py` (a small scripted stand-in, not the fake engine) and over the
actual `conformance/fake-engine/fake_batch.py`, with bounded timeouts and no live engine or GPU. They cover: both
probes (relayed flags, a built plan, an error plan, a refused flag, no-rule and missing-env failures); stdin
recording and relay (including a `GENT` body with protocol words in it); the `VRAM`/`SLEEP`/`WAKE`/`TRACE` replies and
the `ENC` refusal; the holds (batch by slot, solo,
a done `BADM` passing while a slot is held, a premature release before the first `BT` keeping a BP+BADM prefix
with its token, a side command answered mid-hold, `BSTOP` reaching the fake while its slot is
held); the death event (`KILL` exiting with the fake's status); registration (entry fields, removal, two wrappers
side by side, dead-entry pruning, the free-MiB math); stdout relay and child status; `SIGTERM` forwarding; and a
`SIGKILL` of the wrapper killing the child. Scratch lives under `logs/tmp/sh1-wrapper/` (git-ignored), never `/tmp`.

## Deferred (with reasons)

- **The vision sidecar stand-in** (shadow.md §1: it "sits beside" the wrapper, since the Python looks for the
  sidecar next to the engine binary). Vision is out of G1 (decision 3) and `ENC` is refused, so there is nothing for
  a sidecar to answer in this slice; it belongs with the G2 vision window.
- **The scripted `/proc/<pid>/status` RSS mount** (shadow.md §1: the wrapper, root inside the namespace, mounts a
  scripted status file over its own so both routers see the same engine RSS). It needs root and a mount namespace,
  which the driver sets up; the wrapper slice here does not.
- **The fake NVML library, the fake `nvidia-smi` and the `/proc/meminfo` mount.** These read the state documented
  above; they are separate slices. This slice fixes the schema they read and the entries the wrappers write.
- **The driver itself** (the replay, the events, the snapshots, the comparison) — shadow.md §2-§4.
- **`ENC`/`ENCV` answers.** Refused by design in G1; the real wire shapes are in `process.py:903-914` for G2.

## Caveats

- **A released burst may reframe SSE.** The shadow notes a released burst can split SSE frames differently from a
  live stream; the clean test (§4) checks both routers frame it alike. The wrapper forwards held bytes in order, so
  the bytes are identical — only their grouping into writes can differ.
- **Held lines die with the engine.** If the fake dies while a request is held, the gate drops what it holds (the
  request ends with the death note, as in the live routers).
- **`PR_SET_PDEATHSIG` is per-thread and best-effort.** It is armed in `preexec` from the wrapper's main thread,
  which lives as long as the process, so it tracks process death here. A platform without `prctl` leaves the fake to
  its stdin's EOF, and a wrapper `SIGKILLed` in the narrow window before the child arms the signal can orphan it.
- **The `VRAM` free figure is one card's.** It is the first visible card's free MiB (the state's first card when
  `CUDA_VISIBLE_DEVICES` is unset); a multi-card engine's per-card figures are the fake NVML's to read from the state.
- **`--gpu-plan` mirrors only what the rules say.** The wrapper does not re-derive the engine's placement rules
  (shadow.md decision 1): the driver scripts a rule per argv, and an unscripted argv stops the run rather than guess.