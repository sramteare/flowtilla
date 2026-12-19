# tools/shadow/fakehw: the fake-hardware runtime (SH1)

The MVP cutover shadow ([docs/cutover/shadow.md](../../docs/cutover/shadow.md) §1 "Fake hardware") runs recorded
traffic into the Python router and into Flowtilla, both over **fake engines** and **fake hardware**. The engine
wrapper ([tools/shadow/wrapper](../wrapper/README.md)) fixes the fake-hardware state schema and registers the engines
in it; **this directory is the hardware half**: an executable fake NVML shared library, a fake `nvidia-smi`, and the
runtime helper that puts both - plus a fake `/proc/meminfo` - on the routers' paths. The later SH1 shadow driver
drives them; nothing here talks to a GPU, the live server or the network. Python 3 standard library only; the C
source is compiled at run time (the host's `cc`), never committed as a binary.

| file | does |
| --- | --- |
| `fake_nvml.c (the NVML shim) and fake_cuda.c (a minimal CUDA checkpoint driver for the sleep/wake rows)` | the fake `libnvidia-ml.so.1`: C11, reads the state document fresh on every call |
| `build.py` | compiles it into a caller-chosen directory as `libnvidia-ml.so.1` (+ `.so` alias); reports compiler errors |
| `fake_nvidia_smi.py` | the fake `nvidia-smi`: the query forms the routers and the driver use, over the same state |
| `runtime.py` | the driver's API: stage the fakes, build the router environment, write the fake meminfo, the bwrap prefix |
| `test_fakehw.py` | the tests (ctypes + subprocesses over a scripted state; bounded, deterministic) |

`fake_nvidia_smi.py` is staged as an executable `nvidia-smi` by `runtime.build_fake_hardware`; the source file itself
carries the shebang and runs under `python3` directly.

## The state file

One JSON document per router (`SHADOW_HW_STATE`), the wrapper's schema - the full table is in
[tools/shadow/wrapper/README.md](../wrapper/README.md#the-fake-hardware-state); this slice reads:

```json
{"v": 1,
 "cards":   [{"index": 0, "total_mib": 8192, "smi": 0, "token": "GPU-fake-…", "name": "…"}],
 "outside": [{"pid": 999, "cards": [0], "mib": 512}],
 "engines": [{"pid": 1234, "child_pid": 1235, "cards": [0], "mib": 4096}],
 "ram":     {"MemTotal": 0, "MemFree": 0, "MemAvailable": 0}}
```

* **`cards`** - the NVML device list. A card's NVML index is its **position in the array** (the `index` field is
  informational). The `smi` number (int, or string) and the `token` are the card's identities in the routers'
  vocabulary; `name` is optional (absent: the deterministic fake name below).
* **`outside` / `engines`** - memory claims. An entry **names** a card when any word of its `cards` list equals the
  card's `smi` (int words) or its `smi`/`token` (string words) - exact membership, the one vocabulary of the wrapper
  README. The entry's `pid` is what NVML lists (for engines, the **wrapper's** pid - the pid the router matches
  against its engine); `mib` is what it holds. `child_pid` and the rest are the wrapper's/driver's, not read here.
* **`ram`** - host RAM in kB for the fake `/proc/meminfo` (below). `v`, `engine_claim_mib`, `vram`, `trace`,
  `gpu_plan_rules` belong to the wrapper/driver; this slice ignores unknown keys.

**Free memory per card = `total_mib` − the `outside` and `engines` entries that name it.** An entry names a card
when any word of its `cards` list equals the card's `smi` (int words) or the card's `smi`/`token` (string words), so
the library counts a claim through **either** of the card's identities. `wrapper/state.py::card_free_mib(word)`
counts only entries containing the **queried word** exactly - the two readings are equal under the wrapper's
one-vocabulary contract (every entry naming a card uses the same word for it); a state that names one card by its
`smi` in one entry and its `token` in another is outside that contract, and there the library counts the claim where
`card_free_mib` of the other word would not. The tests pin the library, the fake `nvidia-smi` and `card_free_mib`
against each other on contract-shaped states. The wire figures are unsigned, so an **over-committed** card (held >
total, where `card_free_mib` says negative) answers `free = 0`, `used = total`.

## The fake NVML library

`build.py` compiles `fake_nvml.c` (`cc -std=c11 -O2 -fPIC -shared -Wall -Wextra`) into a scratch directory as
`libnvidia-ml.so.1` with a `libnvidia-ml.so` symlink; the compiler is the system `cc`, overridable with the `cc`
argument or `$SHADOW_FAKEHW_CC`. A build is reused only while it is whole - library present, the alias still
resolving to it (a dangling alias is not a reuse), the library not older than the source, and the recorded compiler
command (`.fake-nvml.build`) unchanged, so a different compiler or flags rebuild; the compiler's warnings stay
visible (in `BuildError` on a failed build, on stderr on a successful one). Both routers open the library **by name** - the
Python tries `libnvidia-ml.so.1` then `libnvidia-ml.so` (`serve/util/telemetry.py` `_load_nvml`), Flowtilla's
nvml-wrapper 0.13 loads `libnvidia-ml.so.1` - so the scratch directory goes first on `LD_LIBRARY_PATH`
(`runtime.router_env`) and the fake is what loads. No binary is committed.

The state document is **re-read and re-parsed on every call** (no cache of readings), so the driver's edits are
visible to the next call. A small self-contained JSON reader covers the schema - objects, arrays, strings with
escapes incl. `\uXXXX` pairs - and is **strict where the schema is**: numbers follow the JSON grammar (no leading
`+`, no leading zeros, every part carrying its digits; `strtoll`/`strtod` overflow is refused rather than wrapped),
a NUL byte in the document - raw or as a `\u0000` escape, which decodes to an embedded NUL - is refused rather than
truncating at it, and a lone surrogate escape is refused. The
fields that feed the figures are bounded at parse time - `total_mib` and `mib` in `[0, 2^40]` (a MiB figure shifted
by 20 stays inside `unsigned long long`), `pid` in `[0, 2^32 - 1]` (the wire field) - and the held-memory sum
saturates instead of overflowing, so no signed-overflow UB is reachable. Strings longer than 255 bytes are
schema-invalid in **both** fakes (refused, never truncated, so they cannot diverge). A missing, unreadable or
schema-violating document fails the call with `NVML_ERROR_UNKNOWN` and writes **one terse line to stderr, once per
process** (C11 atomics guard the once-per-process state) - both routers read any non-zero return as "NVML
unavailable" and carry on. Calls before a successful `nvmlInit*` answer `NVML_ERROR_UNINITIALIZED`, as the real
library does. **The driver must write the state file before starting a router**: `nvmlInit` fails loudly while it is
missing, which is the routers' "no NVML" (the Python retries init on the next reader; Flowtilla's `Nvml::new`
errors).

### Supported calls

Error codes: `NVML_SUCCESS=0`, `UNINITIALIZED=1`, `INVALID_ARGUMENT=2`, `NOT_SUPPORTED=3`, `NOT_FOUND=6`,
`INSUFFICIENT_SIZE=7`, `UNKNOWN=999`.

| group | symbols |
| --- | --- |
| lifecycle | `nvmlInit_v2`, `nvmlInit`, `nvmlShutdown`, `nvmlErrorString` |
| list/handles | `nvmlDeviceGetCount_v2`, `nvmlDeviceGetCount`, `nvmlDeviceGetHandleByIndex_v2`, `nvmlDeviceGetHandleByIndex`, `nvmlDeviceGetHandleByUUID`, `nvmlDeviceGetHandleByPciBusId_v2` |
| memory | `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetMemoryInfo_v2` |
| processes | `nvmlDeviceGetComputeRunningProcesses`, `_v2`, `_v3` |
| identity/probe | `nvmlDeviceGetUUID`, `nvmlDeviceGetName`, `nvmlDeviceGetPciInfo`, `_v2`, `_v3` |
| statistics | `nvmlDeviceGetCurrPcieLinkGeneration`, `nvmlDeviceGetMaxPcieLinkGeneration`, `nvmlDeviceGetCurrPcieLinkWidth`, `nvmlDeviceGetPcieThroughput`, `nvmlDeviceGetTemperature`, `nvmlDeviceGetPowerUsage`, `nvmlDeviceGetEnforcedPowerLimit`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetClockInfo`, `nvmlDeviceGetCurrentClocksEventReasons`, `nvmlDeviceGetCurrentClocksThrottleReasons` |
| system | `nvmlSystemGetDriverVersion`, `nvmlSystemGetCudaDriverVersion_v2`, `nvmlSystemGetCudaDriverVersion` |

The handle functions cover both routers' lookup paths: the Python probes indices (`vram.py` `gpu_count`) and takes
handles by index; Flowtilla's kept-card list looks cards up by UUID and by PCI bus id
(`crates/flowtilla-hw/src/nvml_read.rs` `read_nvml`), so those two are exported too.

### ABI assumptions

Taken from what the routers actually link - `nvml-wrapper-sys` 0.10.0's `bindings.rs`, `nvml-wrapper` 0.13.0's
wrappers, and the ctypes structures in basalt's `serve/util/telemetry.py` / `serve/util/vram.py` - not guessed. The
source pins the layouts it produces with `_Static_assert` (LP64: `unsigned long long` 64-bit, as on this host):

* `nvmlMemory_t` = total/free/used (u64 each, 24 B); `nvmlMemory_v2_t` = version (u32) + pad + total/reserved/free/used
  (u64, 40 B) - the layout both routers' structs have.
* `nvmlDeviceGetMemoryInfo_v2` accepts exactly the version both routers send, `NVML_STRUCT_VERSION(Memory, 2)` =
  `sizeof(nvmlMemory_v2_t) | (2 << 24)` - 40 | (2 << 24) on this LP64 host (telemetry.py's `MemV2` construction;
  nvml-wrapper's `memory_info`) - checking **both** the major and the low size field; any other value, a wrong-size
  variant included (`0x02000000`, `…_V2_VERSION - 8`), is `INVALID_ARGUMENT`. `reserved` answers 0.
* `nvmlDeviceGetComputeRunningProcesses_v3` takes the v2 element layout (pid u32, usedGpuMemory u64, gpuInstanceId,
  computeInstanceId - 24 B); the legacy form takes the v1 element (16 B). The count query - a NULL array, as
  nvml-wrapper's `running_compute_processes_count` makes - gets the needed count back with `INSUFFICIENT_SIZE` (or
  `SUCCESS` with 0 when the card is empty); a too-small buffer is left untouched and answers `INSUFFICIENT_SIZE`
  with the needed count (nvml.h's contract). Basalt's fixed 64-entry array (`vram.py` `processes`) is the ordinary
  case. `gpuInstanceId`/`computeInstanceId` answer `0xFFFFFFFF` - NVML's "not applicable", which nvml-wrapper
  filters to `None` and Basalt ignores. `usedGpuMemory` is always `mib << 20`, never `NVML_VALUE_NOT_AVAILABLE`.
* `nvmlPciInfo_t` = busIdLegacy[16] + domain/bus/device/pciDeviceId/pciSubSystemId + busId[32] (68 B); the legacy,
  v2 and v3 calls all fill it. `busId` is the v3 spelling `%08X:%02X:%02X.0`, `busIdLegacy` the `%04X:%02X:%02X.0`;
  `nvmlDeviceGetHandleByPciBusId_v2` matches either.
* Handles are **opaque**: the value `(index + 1)` cast to a pointer, never dereferenced, revalidated against the
  current state on every call (a handle for a card a rewritten state no longer has answers `INVALID_ARGUMENT`).
* `nvmlSystemGetCudaDriverVersion` and `_v2` both take an `int*` - the `nvml-wrapper-sys` 0.10 bindings declare the
  same signature for both, and telemetry.py calls each with `byref(c)` - and both answer `12080` (CUDA 12.8, which
  both routers format "12.8").

### Deterministic readings

The non-memory readings are fixed values, the same for every card and run, so both routers see one fake (the driver
does not script them in this slice): driver `570.86.16` (below nvml-wrapper's 580 field-id threshold), CUDA `12080`,
utilization 0/0, temperature 33 °C (GPU sensor; other sensors `NOT_SUPPORTED`), power 42000 mW, enforced limit
350000 mW, PCIe link gen 1 (max 4), width 16, throughput 0 KB/s (other counters `NOT_SUPPORTED`), clocks SM 1500 /
MEM 6000 MHz (other clock types `NOT_SUPPORTED`), clock event/throttle reasons 0 (nothing holds the clocks down).
UUID answers the card's `token`; a card the state gives no token (or an empty one) answers `NOT_SUPPORTED`, so
Flowtilla's kept-card identity falls back to the PCI bus id instead of binding an empty UUID; a buffer too small is
`INSUFFICIENT_SIZE` (both routers pass 96 - keep tokens ≤ 95 bytes for the UUID read to fit). The name is the
state's `name` or `Fake GPU <index>`. PCI identities are deterministic and injective
per position (domain 0, bus `0x10 + index`, device 0, device/subsystem ids `0x1000 + index` / `0x2000 + index`), so
CUDA's PCI-bus-id ordering (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `crates/flowtilla-hw/src/nvml.rs` `cuda_indices`) is
stable and identical for both routers.

## The fake nvidia-smi

`fake_nvidia_smi.py` reads `SHADOW_HW_STATE` and answers the forms the reference and the driver use:

```
nvidia-smi -i N --query-gpu=name --format=csv,noheader        # the vision sidecar's card-name query
nvidia-smi --query-gpu=index,memory.free --format=csv[,noheader[,nounits]]
nvidia-smi --query-gpu=index --format=csv,noheader
```

`-i N` picks one card by its `smi` number (digits) or `token` - `==` semantics, as `state.py`'s `find_card`, so a
digit word matches a digit `smi` and a string word matches a string `smi` or a token; there is **no position
fallback for `-i` itself** - a card the state gives no `smi` cannot be picked by position (position answers the
`index` field only); fields are `index` (the card's `smi`, its position when the state names no `smi`), `name`,
`uuid`, `memory.free`, `memory.used`,
`memory.total`; `--format=csv` with
the optional `noheader` and `nounits` as the real tool spells them (units stay unless `nounits`). The memory figures
are the fake NVML's, computed the same way (above). Anything else - an unknown field, an unknown format word, a
missing `--query-gpu`/`--format`, an unknown card, a missing state file - **exits 2 with a message on stderr, never
fake data**; success exits 0. The state schema is validated before any figure is answered (the same bounds as the
library: non-negative in-range `total_mib`/`mib`/`pid`, integer-or-string `smi` with integer `smi` numbers and
claim words inside signed 64-bit - the range the library's `strtoll` accepts - string `token`/`name`/words within
255 bytes and holding no NUL and no lone surrogate, lists where the schema says lists); a document that does not
fit is refused the same way - exit 2 with the reason, never a traceback and never a made-up number.

## runtime.py: the driver's API

```python
fake = runtime.build_fake_hardware(out_dir)   # compile + stage into the scratch dir; FakeHardware(dir, nvml, nvml_so, smi)
fake = runtime.locate_fake_hardware(out_dir)  # the staged set already there and whole - the library present and
                                              # the alias still resolving to it (a dangling or repointed alias is
                                              # not a reuse, as for a rebuild) - or None
env  = runtime.router_env(fake, hw_state, base_env=None)   # copy of the env: SHADOW_HW_STATE set,
                                                            # fake dir first on LD_LIBRARY_PATH and PATH
runtime.write_meminfo(path, state["ram"])     # fake /proc/meminfo (kB), written atomically (mkstemp temp,
                                              # fsync, os.replace; the temp is never a preexisting symlink);
                                              # MemTotal/MemFree/MemAvailable required, the
                                              # conventional psutil fields 0 unless the state names them
cmd  = runtime.meminfo_bwrap(["python3", "-m", "serve"], meminfo_path)   # the bwrap prefix; RuntimeError without bwrap
```

`router_env` keeps every existing variable (nothing is dropped) and does not mutate the input; prepending is
idempotent. `meminfo_bwrap` runs the command in a user and mount namespace (bubblewrap, no root) with the file bound
read-only over `/proc/meminfo` - **the order matters and is verified here**: `--bind / /` first, then
`--ro-bind <file> /proc/meminfo`, so the file bind lands on top of the procfs mount the root bind brought in
(`bwrap 0.11.1` on this host). Without bwrap it raises with a clear message. `runtime` loads its sibling `build.py`
under a unique module name on purpose: a plain `import build` could pick up the system's unrelated `build` package.

Scratch lives under `logs/tmp/sh1-fakehw/` (git-ignored), never `/tmp`; the tests build there and remove it after.

## What is deferred (with reasons)

- **The engine RSS mount**: both routers read an engine's `/proc/<pid>/status` (`RssAnon` + `RssShmem`) for parking
  and the RAM guard (shadow.md §1). The scripted status mount belongs to the wrapper/driver slice (it needs the
  namespace and the wrapper's pid); this slice fakes the cards and the host RAM only.
- **The card-holder stand-ins**: the recording's holder pids are dead at replay; the driver substitutes a live
  stand-in per holder and scripts the `outside` entries - the library reads what the state says, it does not create
  holders.
- **The vision sidecar stand-in** and **`ENC`/`ENCV`**: out of G1 (decision 3), as in the wrapper slice.
- **The driver itself** (replay, events, snapshots, comparison) - shadow.md §2-§4.
- **Scripted telemetry**: the fixed readings above are enough for G1; if a row must move a card's temperature or
  utilization, the state schema grows a key and this slice reads it.

## Tests

```
python3 -m unittest -v tools/shadow/fakehw/test_fakehw.py
python3 -m py_compile tools/shadow/fakehw/*.py
```

Deterministic and bounded: the library is compiled once into scratch, loaded with ctypes and read against scripted
states - card count/handles and the invalid index/handle cases; the memory math against the wrapper's own
`card_free_mib` on contract-shaped states (outside + engine claims, both vocabularies, the exact v2 version value
with wrong-major and wrong-size variants refused, the over-commitment clamp, a dynamic state rewrite seen without
reload, a stale handle after a shrink); the process lists (pids and bytes, the wrapper's pid for engines, v1/v2/v3,
the capacity and count-query contracts); UUID/name/PCI and the by-UUID/by-bus-id lookups, including `NOT_SUPPORTED`
for a card with no token; the fixed readings (both CUDA version forms, the legacy one taking the `int*`); the strict
state reading (malformed numbers, out-of-bound figures, raw and `\u0000`-escaped NUL bytes, lone surrogates all
refused with `NVML_ERROR_UNKNOWN` and no fabricated figure; bound values accepted; 20000 max claims over-commit
without overflow); the loud-once state failure and the uninitialized gate (subprocesses, so the once-per-process
flags start fresh); every supported nvidia-smi form plus the refusals, the malformed-schema refusals (exit 2, no
traceback - over-long strings, strings holding a NUL or a lone surrogate and out-of-range `smi`/claim-word integers
included) and the `-i` selection rules (string `smi`; no position fallback for `-i` - a card the state gives no
`smi` is not picked by position, while the `index` field falls back to it); `write_meminfo` (failure leaves no temp
and the old document whole, a preexisting temp symlink is not followed, concurrent writers stay whole) + the bwrap
mount (skipped without bwrap) read back with the reference's `meminfo_mib`; `router_env` keeps the environment; the
build/locate/stage API (dangling or repointed alias not a reuse - locate returns None for it - compiler change
invalidates, compiler-error report). Scratch is
removed when the module finishes.

**Plant/red checks** (run against this slice's tests, restored exactly afterwards - the pre/post hashes matched):
removing the outside subtraction from the library's held-memory math fails the five memory tests
(`TestMemoryMath`); removing the engines loop from the process list fails `TestProcessList.test_pids_and_bytes`;
loosening the v2 version check back to major-only fails `TestMemoryMath.test_v2_agrees_and_checks_the_version`;
loosening the number parser back to lenient fails `TestStrictState.test_malformed_numbers_are_refused`; removing
the decoded-NUL guard (`\u0000`) fails `TestStrictState.test_escaped_nul_strings_are_refused`.

## Caveats

- **LP64 only** (`unsigned long long` 64-bit), as on this host and in the crates' bindings; the `_Static_assert`
  block fails the build where a layout differs.
- **The state must exist before the routers start** (init fails loudly otherwise); a state file that vanishes
  mid-run fails every call the same way, which the routers read as "NVML unavailable" until it is back.
- **Tokens ≤ 95 bytes** for the UUID read to fit the routers' 96-byte buffers (96..255 bytes answer
  `INSUFFICIENT_SIZE` there but still work through `nvidia-smi --query-gpu=uuid` and the by-UUID handle lookup);
  tokens over 255 bytes are schema-invalid - both fakes refuse the document, neither truncates.
- **One vocabulary per card** (the wrapper README's contract) keeps the library and `card_free_mib` in lockstep; a
  state that names one card by both its `smi` and its `token` across entries is outside the contract - the library
  counts either reading, `card_free_mib` counts the queried word.
- **A number that overflows the C parser anywhere in the document** - a 20-digit `engine_claim_mib`, `1e400`, in a
  key the library ignores - makes the library refuse the whole document (its parser is strict about every number
  in the tree), while the smi fake ignores that key and answers. The library's refusal is the conservative
  direction ("NVML unavailable"), the driver never writes such a document, and every field that feeds a figure or
  an identity (`total_mib`/`mib`/`pid`, `smi`, claim words, `token`/`name`) is refused identically by both fakes.
- **The fixed readings never move.** A row that needs a card to look busy must script it through the state's memory
  claims, not through telemetry.