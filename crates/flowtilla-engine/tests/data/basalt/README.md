# Basalt wire goldens

Golden files of what the Basalt Python reference puts on (and reads from) the engine
wire. Every expected value was produced by calling the reference in `BASALT`
(commit in each file's header), never by re-implementing it. `BASALT` is a checkout
of the Basalt repository at the commit named in each generated file's header.

- `sampling_keys.json` — `ProcessEngine.sampling_keys(sampling)` for every prototype
  sampling fixture plus branch-covering cases.
- `pyfmt.json` — Python float formatting the wire uses: `repr(float)` and
  `format(x, "g")`, for the prototype pyfmt fixture bits and edge values.
- `done_lines.json` — what `_parse_done` leaves in `self.last` for each DONE line.
- `bdone_lines.json` — what `_note_bdone` records and `_bdone_last` leaves in
  `self.last` for each BDONE line, from one fixed `prior_last`.
- `gen_wire_goldens.py` — the generator.

In `sampling_keys.json`, each case's `typed` is the fed dict (after the `_logit_bias`
conversion) in key order, each value tagged: `bool`, `int` (decimal text), `float`
(Python `repr` text), `str`, `null`, `map` (a list of `[key, value]` pairs), `list`;
`_grammar` is `["json", compact json.dumps text with ensure_ascii=False]`, which is what
the Rust side receives as `GenRequest.grammar`.

Regenerate (from the repo root):

    BASALT/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_goldens.py \
      --basalt BASALT

Check the files on disk match a fresh generation (exit 1 and the differing file
otherwise):

    BASALT/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_goldens.py \
      --basalt BASALT --check

Never hand-edit: regenerate.

## Transcripts

`transcripts/*.txt` — full wire transcripts of fixed scenarios: the exact lines the
reference `ProcessEngine` writes to the fake engine's stdin and the lines the fake
answers, recorded by running the real `ProcessEngine` with `subprocess.Popen`
patched to start `tee_engine.py` in front of `conformance/fake-engine/fake_batch.py`
(see the `# ` header of each file for the flags, the scenario and the code path).
Every line the engine receives is logged as `> <line>`, every line it sends as
`< <line>`; each direction is recorded by its own tee thread.

All 13 transcripts (`solo_*` take the solo path; `heldprompt_solo_*` run one
`generate_batched` solo on a held prompt — the prompt's GEN with its held-prompt ref, no
BGEN/BADM/BT/BDONE; `slot_*` run on `--continuous`, where even a lone request runs in a
slot, so the wire shows BGEN/BADM/BT/BDONE; requests are always driven one at a time):

- `solo_greedy` — one `generate(list(b'hello'), 8, {}, cancel)`.
- `solo_sampling` — one `generate(list(b'hello'), 8, {temperature, top_p, top_k, seed, repetition_penalty}, cancel)`.
- `solo_cancel` — `generate(list(b'LONGREPLY'), 200, {}, cancel)` cancelled after the 3rd token (STOP, a short DONE).
- `solo_windows_drafts` — one `generate(list(b'hello'), 8, {}, cancel)` on an engine with `--windows --draft-counts`.
- `heldprompt_solo_one` — one `generate_batched(list(b'hello'), 8, {}, cancel)` on `--max-running 2`.
- `heldprompt_solo_two` — two `generate_batched(list(b'hello'/'again'), 8, {}, cancel)` one after the other on `--max-running 2 --bdone-drafts --windows`; each runs solo, so there is no BDONE line and `--bdone-drafts` changes nothing on this wire.
- `heldprompt_solo_draft_counts` — one `generate_batched(list(b'hello'), 8, {}, cancel)` on `--max-running 2 --draft-counts` (the solo run's DONE carries the draft counts).
- `heldprompt_solo_cancel` — `generate_batched(list(b'LONGREPLY'), 200, {}, cancel)` cancelled after 3 tokens on `--max-running 2` (STOP and a `DONE ... cancel`).
- `slot_one` — one `generate_batched(list(b'hello'), 8, {}, cancel)` on `--max-running 2 --continuous`.
- `slot_drafts_windows` — two `generate_batched(list(b'hello'/'again'), 8, {}, cancel)` one after the other on `--max-running 2 --continuous --bdone-drafts --windows`.
- `slot_draft_counts` — one `generate_batched(list(b'hello'), 8, {}, cancel)` on `--max-running 2 --continuous --draft-counts`.
- `slot_cancel` — `generate_batched(list(b'LONGREPLY'), 200, {}, cancel)` cancelled after the 3rd token on `--max-running 2 --continuous` (BSTOP, then BDONE).
- `slot_sampling` — one `generate_batched(list(b'hello'), 8, {temperature, top_p, top_k, seed, repetition_penalty}, cancel)` on `--max-running 2 --continuous`.

Reading the transcripts: the order within a direction (the `>` lines among themselves,
the `<` lines among themselves) is meaningful, the cross-direction order is not — the
interleaving is only the order in which the two tee threads happened to observe the
lines. In the `*_cancel` scenarios the number of tokens before the STOP/BSTOP and the
DONE/BDONE token count are timing-dependent; apart from those, only the masked fields
(the ones containing ".") vary between runs.

Regenerate (from the repo root):

    BASALT/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py \
      --basalt BASALT

Check the files on disk match a fresh run (exit 1 and the differing scenario
otherwise; the `# ` header lines are compared too and hold no timing; the `>` lines
and the `<` lines are compared each in their own order, not interleaved; the number
fields with a "." on DONE/BDONE lines are timings and are masked, and in the
`*_cancel` scenarios the `< T`/`< BT` lines are dropped and the DONE/BDONE token
count is masked before comparing):

    BASALT/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py \
      --basalt BASALT --check

The per-run wire logs are kept under `logs/transcripts/`. Never hand-edit a
transcript: regenerate.
