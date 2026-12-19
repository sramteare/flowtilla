#!/usr/bin/env python3
# Flowtilla phase 4: a fake `basalt-vision` sidecar encoder, for the external
# vision sidecar's ENC/ENCV pipe tests without a GPU or a real projector.
# VERSION: flowtilla-p4-sidecar-v1.
#
# This is a Flowtilla-written fake (the same option (b) `tools/fakes/fake_vision.py`
# took): the conformance fake-engine stays verbatim, and this script adds the
# SIDECAR protocol on top. It is NOT the engine's pipe fake - the sidecar is a
# separate process (`serve/engine/vision.py` 180-643 `Vision`), and its wire is
# the sidecar's own:
#
#   start   -> an optional `VIDEO <state>` line then `READY <ctx>` - the VIDEO
#              line before READY is what the adapter captures at the handshake
#              (`vision.py` 247-256); `--no-video` omits it.
#   ENC     -> `ENC <img> <out>` (ONE pair per line, `vision.py` 554 - unlike the
#              engine's batched `ENC`): a bare `OK <n> <nx> <ny> <ms>` line, or
#              `ERR <why>`. NO `ENC ` prefix on the reply (`vision.py` 541-546
#              reads the line as it comes).
#   ENCV    -> `ENCV <video> <out> [k=v ...]` (`vision.py` 486): a bare
#              `OK <groups> <nx> <ny> <ms> <time,...>` line, or `ERR <why>`.
#   QUIT    -> exit (`vision.py` 619-631).
#
# The reply strings mirror the Python reference's own fakes and the real
# sidecar's shapes: `test_server.py` 1246's `ENC OK 64 8 8 12` carries the
# `ENC ` prefix on the ENGINE pipe; the sidecar's is the bare `OK 64 8 8 12`.
#
# Encode modes (--enc-mode, applied to ENC and ENCV alike):
#   ok       (default) write the deterministic out bytes, answer OK.
#   err      answer `ERR cannot read the <image|video> <path>`.
#   refuse   answer a bare `ERR` (no why).
#   mute     never answer: the adapter's bound ends the sidecar and the next
#            request starts a fresh one (`vision.py` 260-280, 561-565).
#   crash    exit at once WITHOUT answering (`os._exit`): the reader sees the
#            pipe's EOF, the request earns "the vision encoder stopped" (400),
#            and the next request restarts the sidecar - the crash-recovery row
#            (`test_server.py` SharingTheGpu::test_crashed_vision_sidecar_...).
#
# The crash-once mode (--crash-first <statefile>): the FIRST launch crashes on
# its first encode and later launches (the restart) do not - the statefile is
# created at the first launch's start, so a restart sees it and answers. This is
# the recovery row's shape with a real process: one request fails with the
# sidecar's death, the next restarts it and succeeds.
#
# The out bytes are deterministic per kind (--enc-bytes / --encv-bytes) so a
# test can assert exactly what the sidecar wrote to each out path.
import os
import sys
import threading

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


video_state = word("--video", "on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62")
no_video = "--no-video" in args
ready_line = word("--ready", "READY 4096")
enc_mode = word("--enc-mode", "ok")
enc_delay = float(word("--enc-delay", "0"))
enc_bytes = word("--enc-bytes", "sve").encode()
encv_bytes = word("--encv-bytes", "rows").encode()
# The image reply's figures: <n> <nx> <ny> <ms> (test_server.py 1246's shape).
enc_n = word("--enc-n", "7")
enc_nx = word("--enc-nx", "2")
enc_ny = word("--enc-ny", "2")
enc_ms = word("--enc-ms", "5")
# The video reply's figures: <groups> <nx> <ny> <ms> <time,...> (test_video.py 191).
encv_groups = word("--encv-groups", "3")
encv_nx = word("--encv-nx", "3")
encv_ny = word("--encv-ny", "2")
encv_ms = word("--encv-ms", "12")
encv_times = word("--encv-times", "0.29999999999999999,1.5,2.3999999999999999")
# The crash-once recovery mode: the statefile marks the first launch.
crash_first = word("--crash-first")
first_launch = crash_first is not None and not os.path.exists(crash_first)
if crash_first is not None and first_launch:
    with open(crash_first, "w") as fh:
        fh.write("1\n")

_out_lock = threading.Lock()
# Every stdin line the fake receives, in order (the wire a test asserts on).
log_path = word("--log")
_log_lock = threading.Lock()


def note(line):
    if log_path:
        with _log_lock:
            with open(log_path, "a") as fh:
                fh.write(line + "\n")


def emit(line):
    """One protocol line out, whole and flushed (the fake's stdout is a pipe)."""
    with _out_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def refuse(kind, path):
    """The bare `ERR <why>` the sidecar answers for an unreadable source."""
    emit(f"ERR cannot read the {kind} {path}")


# The handshake (vision.py 247-256): an optional VIDEO line, then READY.
if not no_video:
    print(f"VIDEO {video_state}", flush=True)
print(ready_line, flush=True)

while True:
    raw = sys.stdin.buffer.readline()
    if not raw:
        break
    line = raw.decode("utf-8", "replace").strip()
    note(line)
    f = line.split()
    if f and f[0] == "QUIT":
        break
    if line.startswith("ENCV "):
        f = line.split()
        video, out = f[1], f[2]
        if enc_mode == "crash" or first_launch:
            # The crash-once mode: the first launch's first encode dies without
            # answering; the restart (statefile seen) answers.
            sys.stdout.flush()
            os._exit(1)
        if enc_mode == "mute":
            continue
        if enc_delay:
            import time

            time.sleep(enc_delay)
        if enc_mode == "refuse":
            emit("ERR")
            continue
        if enc_mode == "err":
            refuse("video", video)
            continue
        with open(out, "wb") as fh:
            fh.write(encv_bytes)
        emit(f"OK {encv_groups} {encv_nx} {encv_ny} {encv_ms} {encv_times}")
        continue
    if line.startswith("ENC "):
        # `ENC <img> <out>`: ONE pair per line (vision.py 554).
        f = line.split()
        img, out = f[1], f[2]
        if enc_mode == "crash" or first_launch:
            sys.stdout.flush()
            os._exit(1)
        if enc_mode == "mute":
            continue
        if enc_delay:
            import time

            time.sleep(enc_delay)
        if enc_mode == "refuse":
            emit("ERR")
            continue
        if enc_mode == "err":
            refuse("image", img)
            continue
        with open(out, "wb") as fh:
            fh.write(enc_bytes)
        emit(f"OK {enc_n} {enc_nx} {enc_ny} {enc_ms}")
        continue
    # Anything else: say so, so a stray line never hangs the adapter silently.
    if line:
        emit(f"ERR unknown {line[:20]}")
        continue

sys.stdout.flush()
os._exit(0)