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
