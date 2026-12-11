#!/bin/bash
# Re-extract conformance/fake-engine/fake_batch.py from the Python reference's FAKE_BATCH string.
set -eu
REF=${REF:-}
if [ -z "$REF" ]; then
  echo "usage: REF=<Basalt checkout> tools/extract_fake_engine.sh" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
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
