#!/bin/bash
# Re-extract conformance/fake-engine/fake_batch.py from the Python reference's FAKE_BATCH string.
#
# The Flowtilla vision fake (tools/fakes/fake_vision.py, MV1b slice 5) is its OWN script - it is
# not extracted from the reference, and the verbatim fake_batch.py above stays exactly as the
# reference wrote it. This step keeps that vision fake safe across a regeneration: it requires the
# file and its VERSION marker to be present and never overwrites a file that is there, so a
# re-extraction can no longer silently drop it (the deliverable's "so regeneration preserves it").
set -eu
cd "$(dirname "$0")/.."

VISION=tools/fakes/fake_vision.py
if [ ! -f "$VISION" ]; then
  echo "extract_fake_engine: $VISION is missing - it is the Flowtilla vision fake (MV1b slice 5)," >&2
  echo "  committed beside the verbatim fake; restore it. Regeneration never overwrites a present file." >&2
  exit 1
fi
if ! grep -q "VERSION: flowtilla-mv1b-vision" "$VISION"; then
  echo "extract_fake_engine: $VISION carries no 'VERSION: flowtilla-mv1b-vision' marker." >&2
  exit 1
fi
echo "preserving the Flowtilla vision fake: $VISION ($(grep -m1 -o 'flowtilla-mv1b-vision-v[0-9]*' "$VISION"))"

REF=${REF:-}
if [ -z "$REF" ]; then
  echo "usage: REF=<Basalt checkout> tools/extract_fake_engine.sh" >&2
  exit 2
fi
"$REF/.venv/bin/python" -I - "$REF/serve/tests/test_parallel.py" <<'PY'
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
val = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
           and any(getattr(t, "id", None) == "FAKE_BATCH" for t in n.targets))
hdr = ("# Fake Basalt engine speaking the --serve stdin/stdout protocol, for tests without a GPU.\n"
       "# Extracted verbatim from Basalt serve/tests/test_parallel.py (FAKE_BATCH), MIT, Copyright (c) 2026 Jesus Gulfo.\n"
       "# Regenerate with tools/extract_fake_engine.sh; do not edit by hand.\n")
pathlib.Path("conformance/fake-engine/fake_batch.py").write_text(hdr + val, encoding="utf-8")
PY