#!/usr/bin/env python3
# Flowtilla MV1b slice 5: a vision-capable fake Basalt engine, for the ENC/ENCV
# pipe tests without a GPU. VERSION: flowtilla-mv1b-vision-v2.
#
# This is a SEPARATE script (the deliverable's option b): the verbatim
# conformance/fake-engine/fake_batch.py stays exactly as the Python reference
# wrote it, and this Flowtilla-written fake adds the vision protocol on top of
# the same stdin/stdout serve shape. tools/extract_fake_engine.sh preserves it
# across regeneration (it verifies this file and its VERSION marker, and never
# overwrites it).
#
# Protocol (additive; every line the real engine would answer is answered here):
#
#   start   -> `INFO engine=0.0.1[ batch_slots=N]` then `VIDEO <state>` then
#              `READY <ctx> stop` - the VIDEO line before READY is what the
#              adapter captures at the handshake (serve/engine/process.py:380).
#   ENC     -> `ENC <img> <out> [<img> <out> ...]` (process.py:905): one
#              `ENC OK <n> <nx> <ny> <ms>` line per image, in order, or a single
#              `ENC ERR <why>` aborting the batch (process.py:944-947).
#   ENCV    -> `ENCV <video> <out> [k=v ...]` (process.py:909): one
#              `ENC OK <groups> <nx> <ny> <ms> <time,...>` line, or `ENC ERR`.
#   VRAM    -> `VRAM [mib]` answered `VRAM expert_slots=2 vram_free_mib=<mib>`.
#   SLEEP   -> `VRAM expert_slots=0 vram_free_mib=900`.
#   WAKE    -> `VRAM expert_slots=8 vram_free_mib=100`.
#   STOP    -> noted; QUIT -> exit.
#
# The exact reply strings mirror the Python reference's own fakes:
#   test_server.py 1246:  "ENC OK 64 8 8 12", "ENC ERR cannot read the image /x"
#   test_video.py 185-191: "ENC ERR FFmpeg cannot open the video: ...",
#                          "ENC OK 3 3 2 12 0.29999999999999999,1.5,2.3999999999999999"
#   test_video.py 182:     "VIDEO on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62"
#
# Encode modes (--enc-mode, applied to ENC and ENCV alike):
#   ok       (default) write the deterministic out bytes, answer ENC OK.
#   err      answer `ENC ERR cannot read the <image|video> <path>` (no out file).
#   refuse   answer a bare `ENC ERR` (no why): the adapter reads "the engine refused it".
#   mute     never answer: the adapter's bound retires the engine (process.py:919-929).
#   timeout  sleep --enc-delay seconds, then answer ok - a late reply that lands
#            after the adapter already retired the engine.
#
# The out bytes are deterministic per kind (--enc-bytes / --encv-bytes) so a
# test can assert exactly what the engine wrote to each out path.
#
# Sleep modes (CC1 sleep slice B; the same shapes and flags as the LA4 R4
# stub, crates/flowtilla-engine/tests/basalt_la4/sleep_engine.sh, whose reply
# strings the engine's session task reads - process.py:783-865's VRAM/SLEEP/
# WAKE control commands):
#   --refuse-sleep  SLEEP answered `ERR no` - the engine's own refusal shape
#                   (sleep_engine.sh's SLEEP branch; the caller reads it as
#                   "the engine refused", not a transport failure).
#   --frozen        after a SLEEP it took, the driver-frozen engine: QUIT and
#                   a closed pipe change nothing and SIGTERM only logs "TERM"
#                   (it cannot run) - only a KILL ends it. The process then
#                   parks forever on purpose, so a test using it MUST kill it.
#                   As in sleep_engine.sh, the frozen flag touches ONLY the
#                   ending rungs: WAKE, `VRAM [mib]` and STOP still answer and
#                   act as usual while frozen (the stub's frozen branch sits on
#                   SLEEP/QUIT/SIGTERM alone).
#   --mute-sleep    a SLEEP it was asked is read and logged and NEVER answered
#                   - the control command with no answer, which the caller's
#                   timeout retires (process.py's control bound; the LA4 fe2
#                   fix run drops the future while it waits).
#   Every stdin line goes to --log as usual, so a test can assert what the
#   engine GOT, in order (sleep_engine.sh's --log shape).
import os
import signal
import sys
import threading
import time

args = sys.argv[1:]


def word(flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


slots = int(args[args.index("--max-running") + 1]) if "--max-running" in args else 0
fit = int(args[args.index("--fit") + 1]) if "--fit" in args else slots
ready_ctx = word("--ready", "4096")
video_state = word("--video", "on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62")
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
# Slice 6: the solo GEN/GENI/GENT run - the reply is --gen-tokens `T` lines and
# one `DONE` (the verbatim fake's shapes, fake_batch.py 236-247), so a media
# request's GENI - and a text request's GEN/GENT - can run end to end here.
gen_tokens = int(word("--gen-tokens", "2"))
# Fix 1 (MV1b part 2): the solo run answers after --run-delay seconds, so a
# test can keep one request's core live while a second one's pipeline reaches
# the pipe or its admission - the concurrency the solo queue must serialize.
run_delay = float(word("--run-delay", "0"))
info_text_prompt = "--text-prompt" in args
# CC1 sleep slice B: the sleep modes (sleep_engine.sh's flags, same shapes).
refuse_sleep = "--refuse-sleep" in args
frozen_flag = "--frozen" in args
mute_sleep = "--mute-sleep" in args
frozen = False

_out_lock = threading.Lock()
# Every stdin line the fake receives, in order (the wire a test asserts on - e.g.
# that every uncached image went in ONE `ENC ` line). Empty with no --log.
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


def refuse(word_kind, path):
    """The `ENC ERR` the engine answers for an unreadable source (test_video.py 188)."""
    emit(f"ENC ERR cannot read the {word_kind} {path}")


print(
    "INFO engine=0.0.1"
    + (" text_prompt=1" if info_text_prompt else "")
    + (f" batch_slots={fit}" if fit >= 2 else ""),
    flush=True,
)
print(f"VIDEO {video_state}", flush=True)
print(f"READY {ready_ctx} stop", flush=True)

stop = threading.Event()


def run_reply(n_ids):
    """The solo run's answer: `T <id>` per token, then the one `DONE` (the
    verbatim fake's shape, fake_batch.py 236-247, without its draft/window
    figures): `DONE <out> <n_ids> <prompt_ms> <decode_ms> stop 0 0 0`."""
    if run_delay:
        time.sleep(run_delay)
    out = 0
    for t in range(gen_tokens):
        emit(f"T {t}")
        out += 1
    emit(f"DONE {out} {n_ids} 5.0 0.0 stop 0 0 0")


while True:
    raw = sys.stdin.buffer.readline()
    if not raw:
        break
    line = raw.decode("utf-8", "replace").strip()
    note(line)
    f = line.split()
    if f and f[0] == "QUIT":
        if not frozen:
            break
        # a frozen engine cannot even see the QUIT rung close the pipe: the
        # line changes nothing and gets no answer (sleep_engine.sh).
        continue
    if line == "STOP":
        stop.set()
        continue
    if line == "STATS":
        continue
    if f and f[0] == "VRAM":
        mib = f[1] if len(f) > 1 else "0"
        emit(f"VRAM expert_slots=2 vram_free_mib={mib}")
        continue
    if f and f[0] == "SLEEP":
        if mute_sleep:
            # read, logged above, and never answered: the caller's SLEEP is a
            # control command with no answer, so its future can only be
            # abandoned (sleep_engine.sh's --mute-sleep).
            continue
        if frozen_flag and not refuse_sleep:
            frozen = True
            # a frozen engine cannot run a handler: SIGTERM only logs (the
            # signal's own write cannot be trusted to a dead process), and
            # only a KILL ends it (sleep_engine.sh's --frozen).
            signal.signal(
                signal.SIGTERM,
                lambda _s, _f: note("TERM"),
            )
        emit("ERR no" if refuse_sleep else "VRAM expert_slots=0 vram_free_mib=900")
        continue
    if f and f[0] == "WAKE":
        emit("VRAM expert_slots=8 vram_free_mib=100")
        continue
    if line.startswith("ENCV "):
        f = line.split()
        video, out = f[1], f[2]
        if enc_mode == "mute":
            continue
        if enc_mode == "timeout":
            time.sleep(enc_delay)
        if enc_mode == "refuse":
            emit("ENC ERR")
            continue
        if enc_mode == "err":
            refuse("video", video)
            continue
        with open(out, "wb") as fh:
            fh.write(encv_bytes)
        emit(f"ENC OK {encv_groups} {encv_nx} {encv_ny} {encv_ms} {encv_times}")
        continue
    if line.startswith("ENC "):
        # `ENC <img> <out> [<img> <out> ...]`: every pair in the one line.
        f = line.split()
        pairs = [(f[i], f[i + 1]) for i in range(1, len(f) - 1, 2)]
        if enc_mode == "mute":
            continue
        if enc_mode == "timeout":
            time.sleep(enc_delay)
        if enc_mode == "refuse":
            emit("ENC ERR")
            continue
        if enc_mode == "err":
            # The batch aborts at the first unreadable image (process.py:955).
            refuse("image", pairs[0][0] if pairs else "")
            continue
        for img, out in pairs:
            with open(out, "wb") as fh:
                fh.write(enc_bytes)
            emit(f"ENC OK {enc_n} {enc_nx} {enc_ny} {enc_ms}")
        continue
    if line.startswith("GENI ") or line.startswith("GEN "):
        # `GEN <max_new><keys> <ids>` / `GENI <max_new><keys> <embeddings> <ids>`
        # (process.py:2018-2029): the sampling keys ride the second field, and
        # the test requests carry none - the last field is always the ids.
        f = line.split()
        ids = f[-1]
        n_ids = len([x for x in ids.split(",") if x])
        run_reply(n_ids)
        continue
    if line.startswith("GENT "):
        # `GENT <max_new><keys>[ clip=1] <nbytes>[ plain=...][ cut=...]` then the
        # raw text on the next line (prompt.py:91-95): the body is `nbytes` raw
        # bytes, read as such (it may hold newlines), and the `DONE` counts the
        # body a byte per token - the byte tokenizer's figure. The pure-digit
        # fields, in order, are the cap and the byte count (every other field
        # carries a `=`: a sampling key, `clip`, `plain` or `cut`).
        f = line.split()
        nums = [x for x in f[1:] if x and all(c.isdigit() for c in x)]
        nbytes = int(nums[1])
        sys.stdin.buffer.read(nbytes)
        run_reply(nbytes)
        continue
    # Anything else (BGEN/...): this fake answers solo runs and encodes only;
    # say so the way the verbatim fake would, so a stray line never hangs the
    # adapter silently.
    if line:
        emit("ERR unknown " + line[:20])
        continue

# a frozen engine cannot even see the QUIT rung close the pipe: it waits for a
# KILL (sleep_engine.sh's tail). A test that started it with --frozen MUST kill
# it - parking here is the point.
while frozen:
    time.sleep(0.05)

sys.stdout.flush()
os._exit(0)