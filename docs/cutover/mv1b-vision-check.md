# MV1b slice 7: the real-GPU vision check

Status: RUN on 2026-12-18 (GPU-QUEUE rows 29, 32 and 33; results in plan row MV1b). This page is the checklist the
GPU window runs for the three live vision models (`DeepSeek-V4.1-Flash-1214`, `qwen3.8-flash-next-vision` and
`qwen4-35b-a3b`, the shapes the live config serves: all `vision: dynamic`, the first reading images only, the other
two reading video too). It is a public-repo page, so it names no host, path, port,
card or unit name: every value marked `<like this>` is filled in the window's GPU-QUEUE row before the window, read
from the running system on the day, never from memory. Nothing in this file is a window result: the results are in
the plan's MV1b row. The orchestrator schedules the window; this page is what the window owner runs in it.

The slices before this one are proven without a GPU (slices 1-4 by unit tests and real local sockets, slices 5-6 by
the extended fake engine and its wire goldens). What a GPU is needed for is exactly what this page checks: the real
embedding bytes and pad counts, the real template and tokenizer on both packs, and the video sampling end to end.
The sidecar vision (`--vision-external`, the `basalt-vision` process) is phase 4 and is NOT checked here; dynamic
only.

## 1. What the window books

- One window on `<card>` (the card the GPU-QUEUE row names), long enough for:
  the canary stop/swap below, two Flowtilla boots, two Python reference boots, the requests, and the readback.
- The canary's duty cycle (canary.md §1): a window that needs the card stops the canary for real for its length. The
  user has allowed the stop/swap for this check; the window owner stops the canary at the window's start and starts
  it again at the end (canary.md §4.1 names the commands), or serves the check from the swap window if the booking
  shape is the swap one. Nothing else on the card runs during the check.
- The three packs: the SAME pack files the incumbent router serves for the three models (read from the live config's
  model entries on the day, never from an older note), and the engine binary at least as new as the incumbent's.

## 2. Pre-checks before any request

For each of the three models, with `<pack>` the pack's path and `<engine-bin>` the engine binary:

1. Record `<engine-bin> --version` and the sha256 of the engine binary and of `<pack>` in the GPU-QUEUE row (the
   engine has no `--check` argument).
2. The pack opens: the Flowtilla server's start-up reads it (a pack that cannot be read refuses the model at
   start-up; the model must reach `loaded` before the requests run).
3. The Flowtilla config for the check carries, per model:
   - `"vision": "dynamic"` (the live config's own word for all three models - `serve/server.py`'s EngineVision shape);
   - the image policy the live config names (`--image-dir` / `--image-url-host` / `--image-remote-only` equivalents:
     `image-dir`, `image-url-host`, `image-remote-only`), or the defaults if the live config names none;
   - `video-max-tokens` as the live config names it (unset: the dialect's figure, then 8192 -
     `serve/server.py` 503);
   - its OWN `conversation-cache-dir` under the check's state directory, never the engine's shared default and never
     the incumbent's (canary.md §3's rule: two live processes must not share one disk cache);
   - `model-cache-mib` 0 (parking 0, the canary's shape) so the check's model never parks mid-window.
4. The Python reference tree is at the commit the goldens are pinned to - the `_reference` field every
   `conformance/golden/python/*.json` golden carries names it - with its `.venv`.
5. The window's GPU-QUEUE row carries, before the window: `<card>`, the three `<pack>` paths and their checksums,
   `<engine-bin>` and its version, the Flowtilla config path, the Python config path, the two ports, and the
   stop/start commands for the canary.

## 3. Boot and status readback (per model)

Boot Flowtilla on `<port-ft>` with the check's config and `--engine-bin <engine-bin>`; wait for `/health` to say
`loaded`. Then read the three status routes and compare them with the expected rows below - the slice-7 parity the
CPU side pins (`mv1b_status.rs`, `openai_lc2_props_status.rs`, `tg1a_identity.rs`):

| route | `DeepSeek-V4.1-Flash-1214` (dynamic, images only) | `qwen3.8-flash-next-vision` (dynamic, video too) |
| --- | --- | --- |
| `/v1/models` row `architecture.input_modalities` | `["text", "image"]` | `["text", "image", "video"]` once the engine's `VIDEO` line says `on...`, `["text", "image"]` before it or on `off ...` |
| `/v1/models` row `asleep` | `false` while loaded | `false` while loaded |
| `/v1/status` `vision` | `{"enabled": true, "available": true, "error": null}` | same |
| `/props` `modalities` | `{"vision": true, "video": false}` | `{"vision": true, "video": true}` once the line says `on...` |
| `/props` `basalt.capabilities` | the fixed three | the fixed three plus `video` once the line says `on...` |
| `/health` `images` | `true` | `true` |

`qwen4-35b-a3b` (dynamic, video too) expects the same values as `qwen3.8-flash-next-vision` in every row.

The `video` words are LIVE reads of the engine's `VIDEO on|off <why>` line (the engine dlopens FFmpeg and reports at
READY; `/usr/bin/ffmpeg` presence is irrelevant). Record the engine's log line verbatim: an
`off ...` line is a finding (the check still runs its image request; the video request must then refuse with
`this server cannot read video: <why>`).

Also boot the Python reference on `<port-py>` with the same pack and `--vision dynamic` (its own config, its own
ports, no shared cache) and read the same routes: the rows must match. This is the parity the whole slice owes.

## 4. The requests (per model)

One image request and - for each model that reads video - one video request, through each of the three generation
routes (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`), non-streaming first, then one streaming pass.

1. **Image** (all three models): a user turn of a text part and one image
   part whose source the encoder can read - a `data:` URL of a small real PNG (the same source both servers get,
   byte for byte; record its sha256 in the row). Expected: 200, a reply, and on the Flowtilla side an `ENC` line
   carrying the image and one `ENC OK` reply, then a `req-*.sve` embeddings file the GENI line names, unlinked at
   the request's teardown (the engine's log carries the GENI word; the scratch file must be gone after the reply).
2. **Video** (`qwen3.8-flash-next-vision` and `qwen4-35b-a3b`): a user turn of a text part and one video part - a `data:` URL of a
   short real clip, with `fps` and `max_frames` in the engine's ranges (`fps (0,60]`, `max_frames [4,768]`).
   Expected: 200, an `ENCV` line, an `ENC OK <groups> <nx> <ny> <ms> <times>` reply, the video marker spliced into
   the prompt as per-group `<t seconds>` rows with pre-expanded pads, and the same GENI/sve lifecycle as the image.
3. **Video refusal** (`DeepSeek-V4.1-Flash-1214`): the same video request must refuse 400
   `this model reads no video` - the model's dialect reads no video, so the check refuses before any read. (If the
   engine's `VIDEO` line is `off ...`, the image-only model's video request refuses with the `_video_state_check`
   text instead; either refusal is recorded verbatim.)
4. **Python comparison**: the same requests, byte-identical bodies, to `<port-py>`. Compare: the reply texts (the
   same greedy decode must come out), the engine's `ENC OK` figures (`<n> <nx> <ny>` per image, `<groups> <nx> <ny>`
   per video), and the embeddings file's record counts. The ids themselves need the real tokenizer on both sides -
   that is the point of the window.
5. **Busy interplay** (cheap, same boot): hold the model's single slot with one long request, send the image
   request behind it, release: the second must answer 200 after the first (an encode job waits for the control
   queue to clear before it writes its line - the encode seam's serialization), never 500.

## 5. Evidence to capture

Into the GPU-QUEUE row (or the report it feeds), per model:

- the three status-route bodies from Flowtilla AND from the Python reference, side by side;
- the engine's `VIDEO` line verbatim, and every `ENC`/`ENCV`/`ENC OK`/`GENI` line the two requests produce;
- the request bodies (with the image/video sources' sha256), the reply bodies, and the status of each;
- the `req-*.sve` record counts (the embeddings the GENI names) and proof the scratch file is unlinked after;
- the three packs' checksums and the engine version;
- the canary's stop and start readbacks (canary.md §4.1).

A mismatch anywhere in §3 or §4 is a finding: record it, roll the check back (the canary restart), and report - the
switch stays the user's decision (plan §10.5). Nothing in this check changes traffic.

## 6. What stays out of this window

- The sidecar vision (`--vision-external`, the `basalt-vision` process, cpu/GPU-number modes): phase 4. A
  `vision: cpu` model's lazy-drop refusal (`mv1b_boot_gate.rs`, `basalt_s_binary.rs`) is already pinned on the
  CPU side.
- AVIF/HEIF/TIFF/WEBP decode: the codec-set divergence - a source in those formats refuses
  `the image could not be read: not a format this server decodes` on both the fake and real sides until the
  integrator vendors the codecs; not a window finding.
- Known gaps this checklist does NOT close: there is no Python-mock conformance scenario or media prompt corpus
  for the server routes - the Python reference's mock engine has no `ENC`/`ENCV` support, so a Python-vs-Rust
  media scenario cannot be recorded against it without changing the reference tree. The media goldens that do
  exist are engine-level (the fake engine's `ENC`/`ENCV`/`VIDEO` wire lines, `basalt_mv1b_enc.rs` /
  `basalt_mv1b_media.rs`) and API-level (the `flowtilla-api` translation corpus); the server-level media tests
  are hermetic fake-engine tests (`mv1a_media.rs`, `mv1a_media_video.rs`, `mv1b_status.rs`). This window is the
  first place the Python reference itself encodes.
- The optional tokenizer golden ids (the `parse_special`/plain-span goldens from the real tokenizer): a filed
  followup, run only if the window has room after §4.
