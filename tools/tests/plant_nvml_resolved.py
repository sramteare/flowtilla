#!/usr/bin/env python3
"""Plant: drop `features = ["nvml"]` from the flowtilla-hw dependency in
crates/flowtilla-server/Cargo.toml; the tripwire (tools/nvml_resolved.sh) must
catch it. The manifest is always restored afterwards.

Run from the repository root:

    python3 tools/tests/plant_nvml_resolved.py

Exits 0 when the plant bit and the restore matched, 1 otherwise. Do not run
while any other command is running in this tree.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "crates" / "flowtilla-server" / "Cargo.toml"
BACKUP_DIR = ROOT / "logs" / "plant-backup"
BACKUP = BACKUP_DIR / "Cargo.toml.orig"
TRIPWIRE = ROOT / "tools" / "nvml_resolved.sh"
BASH = shutil.which("bash") or "/bin/bash"

ANCHOR = re.compile(
    r'^flowtilla-hw = \{ path = "\.\./flowtilla-hw", features = \["nvml"\] \}$',
    re.M,
)
MUTATED = 'flowtilla-hw = { path = "../flowtilla-hw" }'


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def restore(orig_md5: str) -> bool:
    if md5(TARGET) != orig_md5:
        shutil.copy2(BACKUP, TARGET)
    os.utime(TARGET, None)
    final_md5 = md5(TARGET)
    print(f"restored {TARGET.relative_to(ROOT)}: md5 {final_md5} (recorded {orig_md5})")
    if final_md5 != orig_md5:
        print("restore failed: md5 differs from the recorded one")
        return False
    return True


def main() -> int:
    original = TARGET.read_text()
    orig_md5 = md5(TARGET)

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TARGET, BACKUP)

    bites = False
    restore_ok = True
    try:
        mutated, n = ANCHOR.subn(MUTATED, original)
        if n != 1:
            print(f"plant refused: anchor matched {n} times, expected 1")
            return 1
        TARGET.write_text(mutated)
        proc = subprocess.run(
            [BASH, str(TRIPWIRE)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        output = proc.stdout + proc.stderr
        if proc.returncode == 1 and "FAIL nvml" in output:
            bites = True
        else:
            print(f"tripwire did not bite: rc={proc.returncode} output={output!r}")
    finally:
        restore_ok = restore(orig_md5)

    if not restore_ok:
        return 1
    if bites:
        print("BITES nvml")
        return 0
    print("SURVIVED nvml")
    return 1


if __name__ == "__main__":
    sys.exit(main())