# Basalt wire goldens

Golden files of what the Basalt Python reference puts on (and reads from) the engine
wire. Every expected value was produced by calling the reference under
`/home/ripper/dev/basalt-builds/basalt-live-main` (commit in each file's header),
never by re-implementing it.

- `sampling_keys.json` — `ProcessEngine.sampling_keys(sampling)` for every prototype
  sampling fixture plus branch-covering cases.
- `pyfmt.json` — Python float formatting the wire uses: `repr(float)` and
  `format(x, "g")`, for the prototype pyfmt fixture bits and edge values.
- `done_lines.json` — what `_parse_done` leaves in `self.last` for each DONE line.
- `bdone_lines.json` — what `_note_bdone` records and `_bdone_last` leaves in
  `self.last` for each BDONE line, from one fixed `prior_last`.
- `gen_wire_goldens.py` — the generator.

Regenerate (from the repo root):

    /home/ripper/dev/basalt-builds/basalt-live-main/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_goldens.py \
      --basalt /home/ripper/dev/basalt-builds/basalt-live-main

Check the files on disk match a fresh generation (exit 1 and the differing file
otherwise):

    /home/ripper/dev/basalt-builds/basalt-live-main/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_goldens.py \
      --basalt /home/ripper/dev/basalt-builds/basalt-live-main --check

Never hand-edit: regenerate.

## Transcripts

`transcripts/*.txt` — full wire transcripts of fixed scenarios: the exact lines the
reference `ProcessEngine` writes to the fake engine's stdin and the lines the fake
answers, recorded by running the real `ProcessEngine` with `subprocess.Popen`
patched to start `tee_engine.py` in front of `conformance/fake-engine/fake_batch.py`
(see the `# ` header of each file for the flags, the scenario and the code path).
Every line the engine receives is logged as `> <line>`, every line it sends as
`< <line>`, in the order they pass through the tee.

Slot scenarios (all on `--continuous`, where even a lone request runs in a slot, so the
wire shows BGEN/BADM/BT/BDONE; requests are still driven one at a time):

- `slot_one` — one `generate_batched(list(b'hello'), 8, {}, cancel)` on `--max-running 2 --continuous`.
- `slot_drafts_windows` — two `generate_batched(list(b'hello'/'again'), 8, {}, cancel)` one after the other on `--max-running 2 --continuous --bdone-drafts --windows`.
- `slot_draft_counts` — one `generate_batched(list(b'hello'), 8, {}, cancel)` on `--max-running 2 --continuous --draft-counts`.
- `slot_cancel` — `generate_batched(list(b'LONGREPLY'), 200, {}, cancel)` cancelled after the 3rd token on `--max-running 2 --continuous` (BSTOP, then BDONE).
- `slot_sampling` — one `generate_batched(list(b'hello'), 8, {temperature, top_p, top_k, seed, repetition_penalty}, cancel)` on `--max-running 2 --continuous`.

Regenerate (from the repo root):

    /home/ripper/dev/basalt-builds/basalt-live-main/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py \
      --basalt /home/ripper/dev/basalt-builds/basalt-live-main

Check the files on disk match a fresh run (exit 1 and the differing scenario
otherwise; the number fields with a "." on DONE/BDONE lines are timings and are
masked before comparing):

    /home/ripper/dev/basalt-builds/basalt-live-main/.venv/bin/python -I \
      crates/flowtilla-engine/tests/data/basalt/gen_wire_transcripts.py \
      --basalt /home/ripper/dev/basalt-builds/basalt-live-main --check

The per-run wire logs are kept under `logs/transcripts/`. Never hand-edit a
transcript: regenerate.
