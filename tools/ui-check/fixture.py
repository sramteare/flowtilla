from __future__ import annotations

import hashlib
import importlib.util
import json
import shlex
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_DIR = REPO_ROOT / "crates" / "flowtilla-server" / "tests" / "data" / "lc5b_tok"
HEADER_SIZE = 65536
ENTRY_SIZE = 128
FLAGS = (
    "--list-flags",
    "--serve",
    "--model",
    "--max-context",
    "--max-running",
    "--ready",
    "--grammar",
    "--more-samplers",
    "--gbnf-grammar",
    "--debug",
    "--vision",
    "--kv-pool",
    "--conversation-cache-dir",
    "--multi",
    "--reuse",
    "--slotcache",
    "--slot0solo",
    "--soloany",
    "--continuous",
    "--kv",
    "--spec",
    "--gpu-plan",
)


def write_pack(path, sections):
    path = Path(path)
    sections = list(sections)
    bodies = [body for _, body in sections]
    total_size = HEADER_SIZE + sum(len(body) for body in bodies)
    header = bytearray(HEADER_SIZE)
    header[:64] = struct.pack(
        "<8sIIQ", b"BASALTMF", 2, len(sections), total_size
    ) + b"\0" * 40
    if 64 + len(sections) * ENTRY_SIZE > HEADER_SIZE:
        raise ValueError("too many sections for the Basalt header")
    offset = HEADER_SIZE
    for index, (name, body) in enumerate(sections):
        name_bytes = name.encode("utf-8")
        if len(name_bytes) > 64:
            raise ValueError("section name exceeds 64 bytes")
        entry = 64 + index * ENTRY_SIZE
        header[entry : entry + len(name_bytes)] = name_bytes
        struct.pack_into("<Q", header, entry + 64, offset)
        struct.pack_into("<Q", header, entry + 72, len(body))
        header[entry + 80 : entry + 112] = hashlib.sha256(body).digest()
        offset += len(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(header)
        for body in bodies:
            stream.write(body)


def write_engine_bin(path: Path) -> None:
    fake_batch = REPO_ROOT / "conformance" / "fake-engine" / "fake_batch.py"
    flags = "\n".join(FLAGS)
    script = f"""#!/bin/sh
if [ "${{1:-}}" = "--list-flags" ]; then
    cat <<'FLAGS'
{flags}
FLAGS
    exit 0
fi
exec python3 {shlex.quote(str(fake_batch))} "$@" --max-running 2 --ready 4096
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)


def write_fixture(out_dir) -> dict:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = out_dir / "fake.basalt"
    meta = json.dumps(
        {
            "name": "ui-alpha",
            "gguf_kv": {
                "general.architecture": "qwen4exp",
                "tokenizer.chat_protocol": "qwen4",
            },
        }
    ).encode()
    sections = [("meta", meta)]
    for filename in (
        "vocab.json",
        "merges.txt",
        "token_type.json",
        "tokenizer.json",
    ):
        sections.append((f"tokenizer/{filename}", (TOKENIZER_DIR / filename).read_bytes()))
    write_pack(pack, sections)

    engine_bin = out_dir / "engine-bin"
    write_engine_bin(engine_bin)

    config = out_dir / "config.json"
    config.write_text(
        json.dumps(
            {
                "server": {"lazy": True},
                "models": [
                    {
                        "model": str(pack),
                        "alias": "ui-alpha",
                        "placements": [
                            {"gpu": [0, 1], "gpu-mode": "split"},
                            {"gpu": 0},
                        ],
                        "vram-budget-mib": 40000,
                    },
                    {
                        "model": str(pack),
                        "alias": "ui-beta",
                        "placements": [{"gpu": 1}, {"gpu": 0}],
                        "vram-budget-mib": 40000,
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    now = datetime.now(timezone.utc)
    events_dir = out_dir / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    events = events_dir / f"swaps.{now.date().isoformat()}.jsonl"
    rows = (
        (
            30,
            "cannot_join",
            "ui-beta",
            "ui-alpha",
            "card-share: ui-beta cannot join ui-alpha on card 0: free 1000 MiB < budget 40000 MiB; swapping",
        ),
        (
            20,
            "shrink",
            "ui-alpha",
            "",
            "ui-alpha: will reload on placement 2 of 2 once it is ended (shrink)",
        ),
        (
            10,
            "grow_evict",
            "ui-beta",
            "",
            "ui-beta: grows onto card 0 (evicts nothing)",
        ),
    )
    lines = []
    for minutes, kind, model, for_model, message in rows:
        timestamp = (now - timedelta(minutes=minutes)).strftime(
            "%Y-%m-%dT%H:%M:%S.000000Z"
        )
        lines.append(
            json.dumps(
                {
                    "timestamp": timestamp,
                    "level": "INFO",
                    "target": "flowtilla::swap",
                    "event": "note",
                    "kind": kind,
                    "model": model,
                    "cards": "0",
                    "for_model": for_model,
                    "message": message,
                }
            )
        )
    events.write_text("\n".join(lines) + "\n", encoding="utf-8")

    hw_dir = out_dir / "hw"
    fakehw_dir = REPO_ROOT / "tools" / "shadow" / "fakehw"
    sys.path.insert(0, str(fakehw_dir))   # runtime.py loads its sibling build.py by path; removed again right after
    try:
        spec = importlib.util.spec_from_file_location("ui_check_fakehw_runtime", fakehw_dir / "runtime.py")
        fakehw_runtime = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fakehw_runtime)
    finally:
        sys.path.remove(str(fakehw_dir))

    fakehw_runtime.build_fake_hardware(hw_dir)
    hw_state = hw_dir / "state.json"
    hw_state.write_text(
        json.dumps(
            {
                "v": 1,
                "cards": [
                    {
                        "index": 0,
                        "total_mib": 98304,
                        "smi": 0,
                        "token": "GPU-fake-0",
                        "name": "Fake GPU 96G",
                    },
                    {
                        "index": 1,
                        "total_mib": 98304,
                        "smi": 1,
                        "token": "GPU-fake-1",
                        "name": "Fake GPU 96G",
                    },
                ],
                "outside": [],
                "engines": [],
                "ram": {
                    "MemTotal": 263000000,
                    "MemFree": 200000000,
                    "MemAvailable": 220000000,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "pack": str(pack),
        "engine_bin": str(engine_bin),
        "config": str(config),
        "events": str(events),
        "hw_dir": str(hw_dir),
        "hw_state": str(hw_state),
    }


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: fixture.py <out_dir>")
    print(json.dumps(write_fixture(sys.argv[1])))


if __name__ == "__main__":
    main()
