# TG1b-2: the /slots running rows

Golden corpus for the rows `GET /slots` answers for a loaded model: what `Service.slot_table`
returns as its `rows` (one per request slot) and its `queue` (the requests waiting for one).
Made ONLY by running basalt @ 0db0a4faa's own code - never written by hand and never derived
from Rust - so every expected value here is what the reference answered, re-derived by nothing:
fixing a line by hand fixes nothing. Regenerate instead (below).

## Files

- `NN-<name>.json` - one case per file, 14 of them, each named for what it pins.
- The generator is `tools/slots_fixtures.py` in this repository. It imports
  `serve.service.Service` from the reference tree named by `$BASALT_REF` and calls
  `Service.slot_table` UNBOUND on a stub service built from the case's `input`; `slot_stats`
  (basalt @ 0db0a4faa `serve/service.py` 1078-1087), `_engine_slots` (1089-1093) and the
  staticmethod `_rate_of` (1054-1063) are the real ones bound onto that stub, and
  `serve.service.time.time` is patched to the case's `now` for the whole call. Nothing is
  copied: no row, no rate and no queue entry in these files was authored here.

## Reading a case

    {"name": <str>, "input": {...}, "expected": {"rows": [...], "queue": [...]}}

`input` holds everything the stub was built from, so a test can rebuild the same state:

- `now` - the patched `time.time`, which pins `tok_s`, `ttft_s` and the queue's `waited_s`.
- `engine` - `batch` (the slot count, `serve/service.py` 1080), `max_context` (every row's
  `n_ctx`, 1148), `queue_depth` (what `engine.queue_depth()` answers, 1084-1085), `slot_view`
  (the engine's own rows, or null: `ProcessEngine.slot_view`, basalt @ 0db0a4faa
  `serve/engine/process.py` 2008-2015, `{"owner": <thread or null>, "held": <tokens>}`), and
  `progress` (the engine's `[read, total]`, or null, 1133).
- `live` - the live requests, in `live_reqs` insertion order. Each carries the keys
  `slot_table` reads of a real request's status (basalt @ 0db0a4faa `serve/service.py`
  1852-1858): `started`, `thread` (the engine's owner names it - `threading.get_ident()`,
  process.py 2003), `slot` (the sticky slot `_slot_of` gave it, 1659-1667), `first_token`,
  `generated`, `prompt_tokens`, `max_tokens`, `prompt_ms`, `reused`, `api`, `model`, `path`,
  `busy`, the window counts `windows` / `window_tokens` / `run_windows` / `run_tokens` (read
  `or 0`, 1164-1165), and `rate`: the request's ring, `[[time, n], ...]` oldest first.

`rate` is ONE sample PER TOKEN, `n` counting on from 1 to `generated` - that is how the
service feeds it (`serve/service.py` 1647, one append per token note; the ring is
`collections.deque(maxlen=RATE_SAMPLES)`, 242 and 1796, and a request clears it when its turn
starts, 1863). A case with more tokens than `RATE_SAMPLES` = 1024 (76) therefore keeps only its
newest 1024 samples: case 12.

`expected.rows` is one row per slot, in the key order the dict literal at `serve/service.py`
1148-1155 builds it in (the order is part of the contract, so the files are written with no key
sorting). `expected.queue` is the waiting requests (1126-1128): the live ones the engine gave no
slot to in owner mode, or the ones past the active cut, then the service's own `waiting` - empty
in every case here.

The stub's engine has no `console` attribute, so `cons` is the three nulls (1134, 1146-1147) and
the engine-console figures (`accept_pos`, `accept_hist`, `hit`, and a slot's draft counts) are a
non-goal of this corpus; its `info` is `{}` (no preempted slot, 1131-1132), its `slot_drafts`
`{}` (1143) and its `history` empty, so an idle row is the plain base row (1142-1155). These
fixtures are the RUNNING rows.

## What each case pins

- `01-no-owner-prefill` - no engine slot view, two slots, one live request reading its prompt:
  the plain prefill row on slot 0 (the lowest free one, 1120-1124), one idle row, an empty
  queue. `tok_s` 0.0 with no first token (`_rate_of` 1056-1057) and `prefill_done` null with no
  engine progress (1162).
- `02-active-cut` - three slots, four live requests, `queue_depth` 1: `slot_stats`' active count
  (1085-1087, `running - waiting` clamped to the slot count) cuts the running list to the three
  oldest (1119) and the fourth waits, with its `waited_s` (1126-1128).
- `03-sticky-slots` - no engine slot view: two running requests keep the slots 1 and 0 they hold
  and a third with none takes the lowest free one (1120-1124), so the rows are NOT in `started`
  order (row 0 runs the request that started second).
- `04-owner-mode` - the engine's slot view names its owners (1104, 1113-1118): the request it
  names runs on that row whatever its own `slot` said, a view owner with no live request behind
  it leaves its row idle, and a live request in no row waits. An idle row's `ctx_used` is the
  view's `held` (1156-1157); a running row's is `prompt + generated` over it (1168).
- `05-owner-mode-decoding` - the running row's own figures: `ttft_s` (1169-1170), `draft_len`
  over the finished windows and the run in progress, `(window_tokens + run_tokens) / (windows +
  run_windows)` rounded to 2 (1164-1165, 1171), the windowed `tok_s` (1167) and `ctx_used`.
- `06-single-reader` - one row reading and the engine's progress: `prefill_done` is
  `min(read, prompt)` when that row is the only reader (1130, 1162).
- `07-two-readers` - two rows reading with the same progress: `prefill_done` is null on both,
  the engine cannot say which prompt the read belongs to (1162).
- `08-null-prompt-fields` - a decoding row with `prompt_tokens`, `reused` and `prompt_ms` all
  null: `prompt` reads 0 through `int(... or 0)` (1160), `ctx_used` is 0 + generated, `prefill_done`
  is that 0, and the two nulls stay null (1168, 1172). An injected shape: a real decoding row
  carries a read time and a reuse count (`_note`, 1643-1646).
- `09-zero-windows` - a decoding row with no window at all: `draft_len` null (1171).
- `10-tok-s-stall` - 100 tokens 10 ms apart, 5 s of nothing, then 10 tokens 100 ms apart, `now`
  0.9 s after the resumption: the rate is the last `RATE_WINDOW_S` = 2.0 s of samples alone
  (75, 1057-1060), the stalled ones dropped, so 9 tokens over 0.9 s - not the mean over the
  whole request.
- `11-tok-s-young` - 3 tokens over 0.1 s, `now` 0.1 s after the first: the window spans less
  than `RATE_MIN_SPAN_S` = 0.25 s (84, 1061), so the mean takes the floored span, 3 / 0.25.
- `12-tok-s-ring-1024` - 2000 tokens (1000 at 1 us spacing, then 1000 at 1 ms) through a
  `RATE_SAMPLES` = 1024 ring (76, 242, 1647): the oldest sample the rate can see is the 977th,
  not the first, so 1023 tokens over 0.999024 s. Keeping all 2000 would answer 1999.0.
- `13-max-tokens-none` - a running row whose request never named a maximum: `max_tokens` null
  (1167).
- `14-first-token-zero-generated` - a running row whose `first_token` is set with `generated` 0:
  Python calls it decoding, because decoding IS `first_token is not None` (1161), its rate is
  the floored mean of 0 tokens (1063), and its `prefill_done` is the whole prompt (1162).

## Regenerate

    BASALT_REF=<a basalt checkout at 0db0a4faa, with its .venv>
    $BASALT_REF/.venv/bin/python -I tools/slots_fixtures.py

(from the worktree root; `$BASALT_REF` names the reference tree and nowhere else does the tool
look for it). Then, to compare the files on disk against a fresh generation without writing
anything - exit 1 and the first differing file and the JSON path into it:

    $BASALT_REF/.venv/bin/python -I tools/slots_fixtures.py --check