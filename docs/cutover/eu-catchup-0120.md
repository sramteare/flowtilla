# EU0120: Basalt 0.10.0 -> 0.12.0 for Qwen4 (the engine-upgrade pipeline's second run)

Status: canary PASS (2026-12-30). Nothing is promoted; the user decides promotion. Model run: `eu6-catchup-0100.md`.

## 1. Delta report (E1)

`tools/engine_delta` over both steps, v0.10.0 (a4cfc94f7) -> v0.11.0 (14a54d723) -> v0.12.0 (09a63c289), 1823
commits, served dialects deepseek41, museglimmer, qwen, qwen4, mistral5. The engine side (`src/program/serve/`) was
read directly as well, because the tool only reads `serve/`.

### Must-port (wire, Qwen4's path)

| item | what | why it blocks | PR |
|---|---|---|---|
| version gate | a verified wire profile `v011` for `[0.11.0, 0.13.0)`, with every v010 rule (PMATCH `:turn`) | today a 0.11.0+ engine is refused at start (`boot_failed`) unless `allow-unverified-engine` | #436 |
| `WAIT` heartbeat | `WAIT <slot> <positions>`, printed every 10 s while a batch slot waits for KV room beside a disk write (0.11.0, `session_swap.cpp`); Python 0.12.0 stamps `batch_progress`, puts it in no queue, never logs it | flowtilla routed it to the control queue and counted it `not_understood.unknown_word`, a rollback signal | #437 |

Checked and not needed: every command flowtilla sends is still accepted by 0.12.0 (the engine's command set is a
superset: new `LEFT`, `PHEAD`; `PFREE` moved to the input thread, same form). `LEFT`/`PHEAD` replies only answer
commands flowtilla never sends, so they stay unknown words on purpose. New `INFO` words (`prefix_min`, `left=1`) are
read by the generic INFO path. The 0.12.0 binary drops `--control-vector*` and `--cvec-*`; no flowtilla config
or code uses them, and the EU8 flag probe stops sending any flag a binary does not list.

### Should-port (parity, not engine-blocking; follow-ups, not built now)

- `ERR engine_exit: <why>` (0.12.0, every family): the engine says it is exiting on a fatal request-read or checkpoint
  error; Python ends the run at once with that text as the reason and no trailing DONE. flowtilla today hands it to the
  request as an ordinary ERR and sees EOF next; the client gets an error either way.
- Batch progress stamp (every family, older than this move): Python since 0.10.0 refreshes `batch_progress` only for
  a token-bearing `BT` or a `BDONE` (`slot_progress`); flowtilla's `route` still stamps every line while batched
  (0db0a4faa semantics). A waiting request can be kept alive longer than Python's.
- Slot choice (every family): `pick_slot` prefers a free empty slot in one more case (pmatch_turn golden
  "turn but no session": want 1 -> 0) and 0.12.0 adds `PHEAD` shared-head scoring. Performance, not correctness.
- Qwen4 dialect: the parser's orphan tool-call close also matches a CRLF form; the template takes an opt-in
  `terse` keyword (Qwen Sharp block). The default render is unchanged (the Qwen4 render corpus regenerated with the
  live pack differs only in the next item).
- Messages API: `tool_result.is_error: true` puts `[tool error]` before the result (one Qwen4 render-corpus row).
- Tool grammar: an OpenAI tool with `strict: true` no longer gets `additionalProperties: true` (grammar_open golden).
- Other families (not Qwen4): Mistral 5 marked controls `[TOOL_CALLS]`/`[ARGS]`, Gemma 4 `reasoning_ban`, a
  harmony-style family's wrap-up text (specs.json); large Mistral 5 / Hy4 Flash / GLM 5 / ERNIE / Gemma 4 parser and
  render corpus changes. DeepSeek stays on 0.10.0 by the user's decision; Glimmer and NemoChonk get their own runs.

### No-op for flowtilla

`serve/web/*` and `serve/tests/*` (ignored by the tool), the config editor (`config_edit.py`, `config_text.py`),
`doctor.py`, the Python router and queue (`router*.py`, flowtilla has its own), `web_files.py`, the buddy/share UI,
the media-file path (`SVI1`, Python's own named-media transport), and `lifeline.py` (Python's child-signal setup).

### Golden re-check against v0.12.0

Every v0.10.0-pinned generator regenerated against v0.12.0 with its own venv (throwaway worktree): 25 report
"changed" on `--check`, but 14 differ only in the `basalt_commit` header. Content changes: Qwen4 path - le4 render
corpus (1 row, `is_error`), grammar_open (`strict`), pmatch_turn pick_slot (1 row), vision (pillow 13 in the header
only); other families - specs.json, Mistral 5, Hy4 Flash, GLM 5, ERNIE, Gemma 4 corpora. Broken against v0.12.0
(their reference API moved; port the generator when the item is ported): inkling2, metrics_combined, and the
v0.7.1-70-pinned metrics, pricing, qwen_render, router_view, watched_cards. Goldens stay pinned at their refs; only
the new WAIT golden is pinned at v0.12.0.

## 2. PRs

| PR | what | tip | gate | review |
|---|---|---|---|---|
| #437 | WAIT heartbeat (merge first) | 34facdfe | `tools/check.sh fast` all passed (run alone) | Opus: no HIGH; MEDIUM below |
| #436 | wire profile v011 | see the PR | `tools/check.sh fast` all passed | Opus: no HIGH; its MEDIUM (claimed WAIT handled) fixed |

Both coded by NemoChonk through opencode from pasted Python, goldens from the real v0.12.0 Python for the WAIT port.

Known gap from the #437 review, older than this move: flowtilla records the batch progress stamp but nothing reads
it (`session_run.rs`, "not wired"), so a `WAIT` heartbeat does not yet keep a slot alive that waits for KV room
through a disk write longer than the batch silence limit; Python's does. No regression against 0.10.0 (no
heartbeat on either side). Follow-up: wire it, together with Python's `slot_progress` rule.

## 3. Canary (E4)

`tools/canary/upgrade_canary.py`, card 1 (Qwen4's own card) under a live card hold, the live pack
`Qwen4-35B-A3B-MXFP8.basalt`; current = the live 0.10.0 build (`BASALT_MODELS="qwen4exp;museglimmer"`), candidate =
v0.12.0 (09a63c289) built the same way; flowtilla = a local release build of integration plus #436 and #437;
`--model-vision dynamic --wire-tap`. The candidate's transcript reads `engine=0.12.0`, and it replays clean
through `wire_replay` under the v011 profile (not committed).

| check | current (0.10.0) | candidate (0.12.0) | result |
|---|---|---|---|
| smoke, start, release | - | - | PASS |
| conversation (3 turns, cached) | PASS | PASS | PASS |
| tool (stream and not) | PASS | PASS | PASS |
| image | PASS | PASS | PASS |
| vision fields | vision, video true | vision, video true | PASS |
| compare 1-4 (prompt tokens, finish, SSE shape) | 33 / 48 / 48 / 48 | 33 / 48 / 48 / 48 | PASS |
| decode tok/s | 455.3 | 465.6 (+2.28%) | PASS |
| prefill tok/s | 15,070 | 15,320 (+1.70%) | PASS |
| TTFT s | 0.1353 | 0.1333 (-1.53%) | PASS |
| not_understood (malformed / unknown_word) | - | 0 / 0 | - |

Overall: PASS. Against the 0.10.0 move's own canary (decode 465.9, prefill 14,620, TTFT 0.1398) the 0.12.0 numbers
are level. This run also covers the image probe and vision fields the 0.10.0 run skipped. Not covered: a KV-full
batch beside a disk write (the only case that prints `WAIT`), an 8-hour soak, and the live slot count (the canary
runs `max-running 2`, context 8,192).

## 4. Rollback

Rehearsed on card 1 under a second live hold, with the live Qwen4 entry copied whole (wrappers, `max-running 6`,
45,000 MiB budget, `kv-pool` 300,000, vision dynamic) on a test router: promote = `engine-bin` ->
`engine-bin-0120q4.sh`: `/metrics` `wire_profile` v011 / 0.12.0, not unverified, `not_understood` 0/0,
`/v1/rollback_signals` `[]`, a chat answered. Roll back = `engine-bin` -> `engine-bin-0100q4.sh` and restart:
v010 / 0.10.0, signals `[]`, a chat answered. The flag probe dropped nothing the router sends (0.12.0 removes only
`--control-vector*` / `--cvec-*`, which no config uses).

## 5. Verdict

GO for promoting Qwen4 to 0.12.0, once both are true: #437 and #436 are merged and rolled to live in a checkpoint
(the live binary at 474dd203 refuses a 0.12.0 engine), and the promotion follows `engine-upgrade.md`: set Qwen4's
`"engine-bin"` to `engine-bin-0120q4.sh` in the live config, restart, watch `rollback_alert.sh` for 30 minutes.
Rollback is the one key back to `engine-bin-0100q4.sh`. Keep the 0.10.0 build for 24 h. Watch item: a long
KV-room wait during a conversation-cache disk write (the batch silence gap above).
