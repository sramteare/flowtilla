#!/usr/bin/env python3
"""The shadow's engine wrapper: the `--engine-bin` of both routers in the MVP
cutover shadow (docs/cutover/shadow.md §1, SH1; RC1a's tools/recorder/
engine_tee.py is the record-only tee this extends).

Three modes, by argv:

  * `--list-flags` (exactly): the real engine binary's flag list, relayed from
    a real binary the SHADOW_REAL_ENGINE environment variable names (the
    routers ask it once before a run; config.py:36-47, probe.rs:353-377).
  * `--gpu-plan` (anywhere in the argv): a plan BUILT from the fake-hardware
    state in the real answer's format, keyed by the exact argv. An argv with
    no rule in the state fails loudly (exit 3) and stops the run.
  * anything else (a serve run): the fake engine - conformance/fake-engine/
    fake_batch.py for Basalt models, or SHADOW_FAKE_ENGINE - is started with
    the same words, the wrapper relays stdin and stdout, copies every stdin
    byte to the engine-stream record, answers the engine commands the fake
    does not know (VRAM, SLEEP, WAKE, TRACE; ENC is refused: vision is out of
    G1), holds answers open for the driver, and exits with the fake's status.

Environment (all documented in README.md next to this file): SHADOW_HW_STATE,
SHADOW_REAL_ENGINE, SHADOW_FAKE_ENGINE, SHADOW_STREAM_FILE, SHADOW_CONTROL_SOCK.

The child's parent-death signal (PR_SET_PDEATHSIG, SIGKILL) is set in preexec,
so a SIGKILL of the wrapper - how both routers stop engines - takes the fake
with it. SIGTERM and SIGINT are forwarded. Python 3 standard library only.
"""
import ctypes
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import state

REPO_ROOT = HERE.parents[2]
DEFAULT_FAKE = REPO_ROOT / "conformance" / "fake-engine" / "fake_batch.py"

# Exit codes: setup failures, an argv with no --gpu-plan rule, a timeout.
EXIT_SETUP = 2
EXIT_NO_RULE = 3
EXIT_TIMEOUT = 124

# config.py:41 bounds the --list-flags run at 30 s.
LIST_FLAGS_S = 30

# The engine commands the fake does not know and the wrapper answers itself
# (process.py:31-38): VRAM/SLEEP/WAKE answer a `VRAM k=v ...` line, TRACE a
# `TRACE ...` line, and ENC/ENCV are refused (vision is out of G1, decision 3).
WRAPPED = frozenset(("VRAM", "SLEEP", "WAKE", "TRACE", "ENC", "ENCV"))

PR_SET_PDEATHSIG = 1


class PlanError(Exception):
    """A --gpu-plan rule the fake-hardware state cannot build a plan from."""


# --------------------------------------------------------------------------
# The fake-hardware state's scripted answers
# --------------------------------------------------------------------------

def _main_card(st):
    """The card the VRAM answer's free figure is read from: the first card the
    environment names (CUDA_VISIBLE_DEVICES), else the state's first card's
    smi number or token, else None."""
    cards = state.visible_cards()
    if cards:
        return cards[0]
    state_cards = st.get("cards")
    if isinstance(state_cards, list) and state_cards:
        first = state_cards[0]
        if isinstance(first, dict):
            return first.get("smi", first.get("token"))
    return None


def _entry_cards(st):
    """The cards an engine entry claims: the CUDA_VISIBLE_DEVICES words, or -
    when the environment names none, so the engine may run on any of them -
    every card of the state by its smi number or token. This keeps the entry's
    claim and the VRAM free math consistent (shadow.md §1: free = total -
    outside - registered)."""
    cards = state.visible_cards()
    if cards:
        return cards
    out = []
    for entry in st.get("cards", []):
        if isinstance(entry, dict):
            card = entry.get("smi", entry.get("token"))
            if card is not None:
                out.append(card)
    return out


def _vram_line(state_path, slots=None):
    """A `VRAM k=v ...` line from the state (process.py:855-862 reads the
    figures; service.py:620 prints them): the expert-cache slots the state
    scripts (or `slots` when given) and the free MiB the state works out -
    the scripted figure when it has one, else total - outside - registered."""
    try:
        st = state.read_state(state_path)
    except (OSError, ValueError):
        st = state.default_state()
    vram = st.get("vram")
    if not isinstance(vram, dict):
        vram = {}
    if slots is None:
        slots = vram.get("expert_slots", 0)
    free = vram.get("vram_free_mib")
    if not isinstance(free, int):
        card = _main_card(st)
        free = state.card_free_mib(st, card) if card is not None else 0
    return f"VRAM expert_slots={slots} vram_free_mib={free}"


def _do_sleep(state_path):
    """SLEEP: the engine gives its expert cache's VRAM back, so the entry the
    fake NVML lists for this engine claims nothing until WAKE."""
    pid = os.getpid()

    def mutate(entry, st):
        if entry is None:
            return
        if "before_mib" not in entry:
            entry["before_mib"] = entry.get("mib", 0)
        entry["mib"] = 0

    state.mutate_entry(state_path, pid, mutate)


def _do_wake(state_path):
    """WAKE: the expert cache is refilled, so the entry claims its MiB again
    (what SLEEP set aside, else what the state scripts)."""
    pid = os.getpid()

    def mutate(entry, st):
        if entry is None:
            return
        mib = entry.pop("before_mib", None)
        entry["mib"] = mib if isinstance(mib, int) else int(st.get("engine_claim_mib", 0) or 0)

    state.mutate_entry(state_path, pid, mutate)


def _trace_line(state_path):
    """A `TRACE path=<file>` or `TRACE ERR <why>` line from the state's
    scripted `trace` section; the refusal of an engine without --trace-ring
    when the state scripts nothing."""
    try:
        st = state.read_state(state_path)
    except (OSError, ValueError):
        st = {}
    trace = st.get("trace")
    if not isinstance(trace, dict):
        trace = {}
    path = trace.get("path")
    if isinstance(path, str) and path:
        return f"TRACE path={path}"
    why = trace.get("err")
    if isinstance(why, str) and why:
        return f"TRACE ERR {why}"
    return "TRACE ERR the flight recorder is off (the shadow's fake has no --trace-ring)"


def _enc_line():
    """ENC is not answered (vision is out of G1, decision 3): a refusal in the
    real wire's shape and a loud note on stderr, which lands in the engine log."""
    sys.stderr.write("engine_bin: ENC refused: vision is out of the shadow (G1); the wrapper does not answer it\n")
    sys.stderr.flush()
    return "ENC ERR vision is out of the shadow (G1): the wrapper does not answer ENC"


# --------------------------------------------------------------------------
# The holds: which request lines wait for the driver's release
# --------------------------------------------------------------------------

def _slot_of(words):
    return int(words[1]) if len(words) > 1 and words[1].isdigit() else None


class Gate:
    """The hold state of one engine (shadow.md §1: "holds an answer open").

    Batch mode (an INFO line with batch_slots >= 2): a slot's decode holds from
    its first TOKEN line (`BT`). The `BP` logprob lines and a continuing `BADM`
    (code 1 or 2) ride ahead of their `BT` and are buffered with it, so a
    token's BP+BT pair is forwarded - or released - atomically and no `BADM` or
    side line gets past before the first token. `BWAIT`, a done `BADM` (code 0,
    nothing follows) and `PMATCH` always pass. Solo mode: the `T` lines (and
    the `P` lines that ride with them) and `DONE` hold from the first `T` until
    the driver releases. A released slot runs on to its `BDONE` unheld, then
    the next request's first token line holds again. An `ERR` ends a solo run
    (its hold is dropped); a batch slot's hold is never cleared by an `ERR` the
    line cannot attribute to a slot, so one slot's error leaves the others
    held. The engine's death drops everything (the pump's `drop_all`).
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.mode = "solo"
        self.solo_held = False
        self.solo_buf = []
        self.slot_buf = {}        # slot -> [lines] buffered before/after its first BT
        self.slot_armed = set()   # slots whose first BT has been forwarded
        self.slot_released = set()

    def feed(self, line):
        """One stdout line (`\\n` included): the lines to forward now, in order
        ([] holds the line for a release). The caller holds `out_lock` across
        this and the writes of what comes back, so a held line and the lines
        after it never interleave with a release's flush."""
        text = line.decode("utf-8", "replace")
        with self.lock:
            if text.startswith("INFO "):
                for kv in text.split()[1:]:
                    key, _, value = kv.partition("=")
                    if key == "batch_slots":
                        self.mode = "batch" if value.isdigit() and int(value) >= 2 else "solo"
                return [line]
            if text.startswith("ERR"):
                # An ERR carries no slot, so it ends only a solo run; a batch
                # slot's held lines survive it (the errored request's own run
                # ends, the other slots stay held).
                self.solo_held = False
                self.solo_buf = []
                return [line]
            if self.mode == "batch":
                return self._feed_batch(line, text)
            return self._feed_solo(line, text)

    def _feed_batch(self, line, text):
        words = text.split()
        if not words:
            return [line]
        kind = words[0]
        if kind not in ("BT", "BP", "BDONE", "BADM"):
            return [line]
        slot = _slot_of(words)
        if slot is None:
            return [line]
        if kind == "BP":
            if slot in self.slot_released:
                return [line]
            self.slot_buf.setdefault(slot, []).append(line)
            return []                       # a BP never rides alone: it waits for its BT
        if kind == "BADM":
            code = words[2] if len(words) > 2 else ""
            if slot in self.slot_released:
                return [line]
            if code == "0":
                # A done continuation emits nothing; drop any prefix waiting
                # for a token that will never come.
                if slot not in self.slot_armed:
                    self.slot_buf.pop(slot, None)
                return [line]
            self.slot_buf.setdefault(slot, []).append(line)
            return []                       # continues: buffer until the first BT
        if kind == "BT":
            if slot in self.slot_released:
                return [line]
            if slot not in self.slot_armed:
                out = self.slot_buf.pop(slot, [])   # the BP group + BADM ...
                out.append(line)                    # ... ride ahead of the first token
                self.slot_armed.add(slot)
                return out
            self.slot_buf.setdefault(slot, []).append(line)
            return []
        # BDONE
        if slot in self.slot_released:
            self.slot_buf.pop(slot, None)
            self.slot_armed.discard(slot)
            self.slot_released.discard(slot)
            return [line]               # the released run's end: pass it, free the slot
        if slot in self.slot_armed:
            self.slot_buf.setdefault(slot, []).append(line)
            return []                   # hold the end until the driver releases
        out = self.slot_buf.pop(slot, [])           # ended with no token of its own
        out.append(line)
        return out

    def _feed_solo(self, line, text):
        if text.startswith("T "):
            if not self.solo_held:
                self.solo_held = True
                self.solo_buf = []
                return [line]
            self.solo_buf.append(line)
            return []
        if text.startswith("P ") or text.startswith("DONE"):
            if self.solo_held:
                self.solo_buf.append(line)
                return []
            return [line]
        return [line]

    def release_solo(self):
        """The solo hold's lines; the request runs on to its DONE unheld."""
        with self.lock:
            buf = self.solo_buf
            self.solo_buf = []
            self.solo_held = False
            return buf

    def release_slot(self, slot):
        """The lines held for a batch slot: a buffer with the BDONE in it is
        the request's end (the slot is free for the next request's first token
        line to hold again); without it the request runs on unheld to its
        BDONE. Before the slot's first BT nothing is held for release: a BP or
        continuing BADM that arrived ahead of its token stays in the prefix
        group and goes out with that token, never alone."""
        with self.lock:
            if slot not in self.slot_armed:
                return []
            buf = self.slot_buf.pop(slot, [])
            if slot not in self.slot_released:
                if any(l.startswith(b"BDONE ") for l in buf):
                    self.slot_armed.discard(slot)
                else:
                    self.slot_released.add(slot)
            return buf

    def drop_all(self):
        """Every held line dies (the engine died)."""
        with self.lock:
            self.solo_held = False
            self.solo_buf = []
            self.slot_buf.clear()
            self.slot_armed.clear()
            self.slot_released.clear()

    def status(self, child):
        with self.lock:
            held = self.slot_armed | self.slot_released
            pending = set(self.slot_buf) - held
            return {"mode": self.mode,
                    "solo_held": self.solo_held,
                    "solo_held_lines": len(self.solo_buf),
                    "slots": {str(s): len(self.slot_buf.get(s, [])) for s in sorted(held)},
                    "pending_slots": {str(s): len(self.slot_buf.get(s, [])) for s in sorted(pending)},
                    "released_slots": sorted(self.slot_released),
                    "child_pid": child.pid,
                    "child_alive": child.poll() is None,
                    "wrapper_pid": os.getpid()}


# --------------------------------------------------------------------------
# The router's stdin: command lines, raw prompt bodies, wrapped commands
# --------------------------------------------------------------------------

def _body_nbytes(words):
    """`PROMPT <nbytes> ...`: the body's byte count (fake_batch.py:64)."""
    return int(words[0]) if words and words[0].isdigit() else None


def _gent_nbytes(words):
    """`GENT <max_new><keys>[ clip=1] <nbytes> ...`: the body's byte count is
    the last bare number after the command word (the keys and the plain/cut
    words all carry an `=`); a lone number is the max_new of a malformed line,
    and no body is skipped."""
    bare = [w for w in words if w.isdigit()]
    return int(bare[-1]) if len(bare) >= 2 else None


class Splitter:
    """The router's stdin as command lines and raw prompt bodies: the wrapped
    commands are marked not to send (the wrapper answers them), and the bytes
    of a PROMPT or GENT body are passed on whole, never read as commands."""

    def __init__(self):
        self.buf = b""
        self.skip = 0

    def feed(self, chunk):
        """[(bytes, forward)] for everything the chunk completes."""
        self.buf += chunk
        out = []
        while True:
            if self.skip:
                take = self.buf[:self.skip]
                self.buf = self.buf[self.skip:]
                self.skip -= len(take)
                out.append((take, True))
                if self.skip:
                    break
                continue
            at = self.buf.find(b"\n")
            if at < 0:
                break
            line = self.buf[:at + 1]
            self.buf = self.buf[at + 1:]
            words = line.decode("utf-8", "replace").strip().split()
            word = words[0] if words else ""
            if word in WRAPPED:
                out.append((line, False))
                continue
            out.append((line, True))
            if word == "PROMPT":
                n = _body_nbytes(words[1:])
                if n is not None:
                    self.skip = n
            elif word == "GENT":
                n = _gent_nbytes(words[1:])
                if n is not None:
                    self.skip = n
        return out

    def flush(self):
        """The bytes left without their line's ending at EOF."""
        rest, self.buf = self.buf, b""
        return [(rest, True)] if rest else []


# --------------------------------------------------------------------------
# The pipes
# --------------------------------------------------------------------------

def _write_locked(out, data):
    """Write to the wrapper's stdout; the caller holds `out_lock`."""
    try:
        out.write(data)
        out.flush()
    except (BrokenPipeError, OSError):
        pass


def _write_out(out, out_lock, data):
    try:
        with out_lock:
            _write_locked(out, data)
    except (BrokenPipeError, OSError):
        pass


def _stdout_pump(child, gate, out, out_lock):
    """The fake's stdout to the router, line by line, through the Gate. The
    `out_lock` is held across a line's feed and its write, so a release's flush
    (which takes the same lock) never interleaves with, or reorders against,
    the lines arriving here."""
    fd = child.stdout.fileno()
    buf = b""
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line += b"\n"
                with out_lock:
                    for forward in gate.feed(line):
                        _write_locked(out, forward)
        if buf:
            with out_lock:
                _write_locked(out, buf)
    except (OSError, ValueError):
        pass
    finally:
        gate.drop_all()


def _stderr_pump(child, err):
    """The fake's stderr to the wrapper's own (the routers log it per engine)."""
    fd = child.stderr.fileno()
    try:
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            try:
                err.write(chunk)
                err.flush()
            except (BrokenPipeError, OSError):
                break
    except (OSError, ValueError):
        pass


def _record_available_stdin(record):
    """Append bytes already waiting on stdin to the record after the fake
    died. The wrapper's read loop stops when the child exits; a chunk sent
    just before that must still be in the engine stream, which the shadow
    comparison reads. Non-blocking so a live router (pipe still open) cannot
    hang the exit path."""
    try:
        os.set_blocking(0, False)
    except OSError:
        pass
    while True:
        try:
            chunk = os.read(0, 65536)
        except (BlockingIOError, InterruptedError):
            break
        except OSError:
            break
        if not chunk:
            break
        try:
            record.write(chunk)
            record.flush()
        except OSError:
            break


def _run_streams(child, record, answer):
    """The router's stdin to the record and (unwrapped) to the fake, until the
    router is done with it or the fake dies; the fake's exit code comes back."""
    splitter = Splitter()
    sel = selectors.DefaultSelector()
    sel.register(0, selectors.EVENT_READ)
    stdin_open = True
    try:
        while stdin_open and child.poll() is None:
            for _ in sel.select(timeout=0.1):
                chunk = os.read(0, 65536)
                if not chunk:
                    stdin_open = False
                    break
                record.write(chunk)
                record.flush()
                for seg, forward in splitter.feed(chunk):
                    if not forward:
                        answer(seg)
                        continue
                    try:
                        child.stdin.write(seg)
                        child.stdin.flush()
                    except (BrokenPipeError, OSError):
                        stdin_open = False
                        break
                if not stdin_open:
                    break
        _record_available_stdin(record)
        for seg, forward in splitter.flush():
            if not forward:
                continue
            try:
                child.stdin.write(seg)
                child.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        try:
            child.stdin.close()
        except OSError:
            pass
        return child.wait()
    finally:
        sel.close()


def _make_answerer(state_path, out, out_lock):
    """The answer to a wrapped command line: the wire line the real engine
    would send, built from the fake-hardware state."""

    def answer(seg):
        words = seg.decode("utf-8", "replace").strip().split()
        word = words[0] if words else ""
        if word == "VRAM":
            line = _vram_line(state_path)
        elif word == "SLEEP":
            _do_sleep(state_path)
            line = _vram_line(state_path, slots=0)
        elif word == "WAKE":
            _do_wake(state_path)
            line = _vram_line(state_path)
        elif word == "TRACE":
            line = _trace_line(state_path)
        else:
            line = _enc_line()
        _write_out(out, out_lock, line.encode("utf-8") + b"\n")

    return answer


# --------------------------------------------------------------------------
# The control socket: the driver's releases, status and death events
# --------------------------------------------------------------------------

SIGNALS = {"KILL": signal.SIGKILL, "TERM": signal.SIGTERM, "INT": signal.SIGINT}


def _signal_of(word):
    if word.upper() in SIGNALS:
        return SIGNALS[word.upper()]
    try:
        return signal.Signals(int(word))
    except ValueError:
        return None


def _control_cmd(cmd, gate, child, out, out_lock):
    """One control line: `(the reply, the action to run after it is sent)`.
    The reply goes first so a KILL's signal cannot end the wrapper - and the
    driver's read of the answer - before the driver has it."""
    words = cmd.split()
    if not words:
        return "ERR empty command", None
    head = words[0].upper()
    if head == "RELEASE":
        if len(words) == 1:
            if gate.mode == "batch":
                return "ERR RELEASE needs a slot in batch mode", None
            slot = None
        elif len(words) == 2 and words[1].isdigit():
            slot = int(words[1])
        else:
            return "ERR RELEASE takes no argument or one slot number", None

        def release(slot=slot):
            # The pop and the flush happen under one `out_lock`, so the held
            # lines write in order before any line the pump forwards next.
            with out_lock:
                lines = gate.release_solo() if slot is None else gate.release_slot(slot)
                for line in lines:
                    _write_locked(out, line)

        return "OK", release
    if head == "STATUS":
        return "OK " + json.dumps(gate.status(child)), None
    if head == "KILL":
        if len(words) == 1:
            sig = signal.SIGKILL
        elif len(words) == 2:
            sig = _signal_of(words[1])
            if sig is None:
                return "ERR KILL takes KILL, TERM, INT or a signal number", None
        else:
            return "ERR KILL takes KILL or KILL <signal>", None

        def kill(sig=sig):
            try:
                child.send_signal(sig)
            except (ProcessLookupError, OSError):
                pass

        return f"OK killing {sig.name}", kill
    return "ERR unknown control command", None


def _control_conn(conn, gate, child, out, out_lock):
    try:
        rf = conn.makefile("rb")
        while True:
            line = rf.readline()
            if not line:
                break
            reply, action = _control_cmd(line.decode("utf-8", "replace").strip(), gate, child, out, out_lock)
            conn.sendall(reply.encode("utf-8") + b"\n")
            if action is not None:
                action()
    except (OSError, ValueError):
        pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _control_listen(listener, gate, child, out, out_lock):
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        threading.Thread(target=_control_conn, args=(conn, gate, child, out, out_lock), daemon=True).start()


# --------------------------------------------------------------------------
# The probes
# --------------------------------------------------------------------------

def list_flags():
    """`--list-flags`: the real binary's answer, relayed whole (stdout, stderr
    and exit code), from the binary SHADOW_REAL_ENGINE names."""
    real = os.environ.get("SHADOW_REAL_ENGINE")
    if not real:
        sys.stderr.write("engine_bin: --list-flags needs the real engine binary: set SHADOW_REAL_ENGINE\n")
        return EXIT_SETUP
    try:
        run = subprocess.run([real, "--list-flags"], capture_output=True, timeout=LIST_FLAGS_S)
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"engine_bin: {real} did not answer --list-flags within {LIST_FLAGS_S} s\n")
        return EXIT_TIMEOUT
    except OSError as e:
        sys.stderr.write(f"engine_bin: cannot run the real engine {real}: {e}\n")
        return EXIT_SETUP
    out = sys.stdout.buffer
    out.write(run.stdout)
    out.flush()
    err = sys.stderr.buffer
    err.write(run.stderr)
    err.flush()
    return run.returncode


def _flag_value(words, flag):
    """flags.py:10-12: the word after the last `flag`; None when absent."""
    for i in range(len(words) - 1, -1, -1):
        if words[i] == flag:
            return words[i + 1] if i + 1 < len(words) else None
    return None


def _derive_cards(cards, argv):
    """The cards a plan chooses when its rule does not name them: the argv's
    `--gpu` value - `all` or nothing takes every card of the state, a list
    names cards by their smi number or token (the CUDA_VISIBLE_DEVICES
    spelling, as the README's state schema defines it), main first. A word that
    names no card is an error, not a guess at a card's index."""
    text = (_flag_value(argv, "--gpu") or "").strip()
    if text in ("", "all"):
        return list(range(len(cards)))
    chosen = []
    for word in text.split(","):
        word = word.strip()
        match = None
        if word.isdigit():
            n = int(word)
            match = next((c for c in cards if c.get("smi") == n), None)
        if match is None:
            match = next((c for c in cards if c.get("token") == word), None)
        if match is None:
            raise PlanError(f"--gpu names {word!r}, which the fake-hardware state has no card for")
        chosen.append(cards.index(match))
    return chosen


def _card_spelling(card):
    """A card in a plan's `devices`: its CUDA_VISIBLE_DEVICES spelling - the
    smi number, else its token - from the fake-hardware state, never from a
    recorded real answer."""
    smi = card.get("smi")
    if isinstance(smi, int) and smi >= 0:
        return str(smi)
    token = card.get("token")
    if isinstance(token, str) and token:
        return token
    return str(card.get("index", 0))


def build_plan(st, rule, argv):
    """The plan JSON the real engine answers `--gpu-plan` with, in the shape
    the routers read (vision.py:48-69, server.py:150-185 and :293-301; the
    tests/data/basalt_la2 fakes pin it): `devices` the CUDA_VISIBLE_DEVICES
    spelling, `cards` with their smi/token/visible, the mode and shares, the
    notes and the warning. The rule's `error` is the plan's own error."""
    if rule.get("error"):
        return {"error": rule["error"]}
    cards = st.get("cards", [])
    wanted = rule.get("cards")
    if wanted is None:
        wanted = _derive_cards(cards, argv)
    chosen = []
    for i in wanted:
        if not isinstance(i, int) or not 0 <= i < len(cards):
            raise PlanError(f"the --gpu-plan rule names card index {i}, but the state lists {len(cards)} cards")
        chosen.append(cards[i])
    plan = {"devices": ",".join(_card_spelling(c) for c in chosen),
            "cards": [{"smi": c.get("smi", -1), "token": c.get("token", ""), "visible": k}
                      for k, c in enumerate(chosen)],
            "mode": rule.get("mode", ""),
            "shares": rule.get("shares", ""),
            "notes": list(rule.get("notes", [])),
            "warning": rule.get("warning", ""),
            "error": rule.get("error", ""),
            "visible_count": len(cards)}
    if rule.get("spec") is not None:
        plan["spec"] = rule["spec"]
    return plan


def gpu_plan(argv):
    """`--gpu-plan`: the plan built from the fake-hardware state for the exact
    argv; an argv with no rule fails loudly (exit 3) and stops the run."""
    state_path = os.environ.get("SHADOW_HW_STATE")
    if not state_path:
        sys.stderr.write("engine_bin: --gpu-plan needs the fake-hardware state: set SHADOW_HW_STATE\n")
        return EXIT_SETUP
    try:
        st = state.read_state(state_path)
    except (OSError, ValueError) as e:
        sys.stderr.write(f"engine_bin: cannot read the fake-hardware state: {e}\n")
        return EXIT_SETUP
    rule = None
    for candidate in st.get("gpu_plan_rules", []):
        if isinstance(candidate, dict) and list(candidate.get("argv", [])) == list(argv):
            rule = candidate
            break
    if rule is None:
        sys.stderr.write("engine_bin: no --gpu-plan rule for argv: " + " ".join(argv) + "\n")
        return EXIT_NO_RULE
    if not rule.get("no_plan"):
        try:
            plan = build_plan(st, rule, argv)
        except PlanError as e:
            sys.stderr.write(f"engine_bin: {e}\n")
            return EXIT_SETUP
        out = sys.stdout.buffer
        out.write((json.dumps(plan) + "\n").encode("utf-8"))
        out.flush()
    stderr_text = rule.get("stderr")
    if isinstance(stderr_text, str) and stderr_text:
        sys.stderr.write(stderr_text if stderr_text.endswith("\n") else stderr_text + "\n")
    code = rule.get("code", 0)
    return code if isinstance(code, int) else EXIT_SETUP


# --------------------------------------------------------------------------
# The serve run
# --------------------------------------------------------------------------

def _parent_death():
    """preexec: PR_SET_PDEATHSIG = SIGKILL, so a SIGKILL of the wrapper - how
    both routers stop engines (shadow.md §1) - takes the fake with it. Best
    effort: a platform without prctl leaves the fake to its stdin's EOF."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                               ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except (OSError, AttributeError):
        pass


def _forwarder(child):
    def forward(signum, _frame):
        try:
            child.send_signal(signum)
        except (ProcessLookupError, OSError):
            pass
    return forward


def _quiet_unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def serve(argv):
    state_path = os.environ.get("SHADOW_HW_STATE") or ""
    stream_path = os.environ.get("SHADOW_STREAM_FILE") or ""
    sock_path = os.environ.get("SHADOW_CONTROL_SOCK") or ""
    missing = [name for name, value in (("SHADOW_HW_STATE", state_path),
                                        ("SHADOW_STREAM_FILE", stream_path),
                                        ("SHADOW_CONTROL_SOCK", sock_path)) if not value]
    if missing:
        sys.stderr.write("engine_bin: serving needs " + ", ".join(missing) + "\n")
        return EXIT_SETUP
    fake = os.environ.get("SHADOW_FAKE_ENGINE") or str(DEFAULT_FAKE)
    if not os.path.exists(fake):
        sys.stderr.write(f"engine_bin: the fake engine {fake} is not there\n")
        return EXIT_SETUP
    for path in (state_path, stream_path, sock_path):
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    try:
        # The record holds prompt bytes: mode 0600, as the recorder's records are.
        rec_fd = os.open(stream_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.fchmod(rec_fd, 0o600)
        record = os.fdopen(rec_fd, "ab")
    except OSError as e:
        sys.stderr.write(f"engine_bin: cannot open the engine-stream record {stream_path}: {e}\n")
        return EXIT_SETUP
    _quiet_unlink(sock_path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(sock_path)
        os.chmod(sock_path, 0o600)
        listener.listen(8)
    except OSError as e:
        sys.stderr.write(f"engine_bin: cannot bind the control socket {sock_path}: {e}\n")
        record.close()
        return EXIT_SETUP
    try:
        child = subprocess.Popen([sys.executable, fake, *argv],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 preexec_fn=_parent_death)
    except OSError as e:
        sys.stderr.write(f"engine_bin: cannot start the fake engine {fake}: {e}\n")
        listener.close()
        _quiet_unlink(sock_path)
        record.close()
        return EXIT_SETUP
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _forwarder(child))
    registered = False
    code = None
    try:
        try:
            st = state.read_state(state_path)
        except (OSError, ValueError) as e:
            sys.stderr.write(f"engine_bin: cannot read the fake-hardware state: {e}\n")
            child.kill()
            child.wait(timeout=20)
            return EXIT_SETUP
        entry = {"pid": os.getpid(), "child_pid": child.pid, "cards": _entry_cards(st),
                 "mib": int(st.get("engine_claim_mib", 0) or 0),
                 "argv": list(argv), "started": state.started_now()}
        try:
            state.register(state_path, entry)
            registered = True
        except OSError as e:
            sys.stderr.write(f"engine_bin: cannot register in the fake-hardware state: {e}\n")
            child.kill()
            child.wait(timeout=20)
            return EXIT_SETUP
        gate = Gate()
        out = sys.stdout.buffer
        out_lock = threading.Lock()
        pumps = [threading.Thread(target=_stdout_pump, args=(child, gate, out, out_lock), daemon=True),
                 threading.Thread(target=_stderr_pump, args=(child, sys.stderr.buffer), daemon=True)]
        ctl = threading.Thread(target=_control_listen, args=(listener, gate, child, out, out_lock), daemon=True)
        for t in pumps + [ctl]:
            t.start()
        code = _run_streams(child, record, _make_answerer(state_path, out, out_lock))
        for t in pumps:
            t.join(timeout=5)
    finally:
        if registered:
            try:
                state.unregister(state_path, os.getpid())
            except OSError:
                pass
        try:
            record.close()
        except OSError:
            pass
        listener.close()
        _quiet_unlink(sock_path)
    if code is None:
        return EXIT_SETUP
    return code if code >= 0 else 128 - code


def main():
    argv = sys.argv[1:]
    if argv == ["--list-flags"]:
        sys.exit(list_flags())
    if "--gpu-plan" in argv:
        sys.exit(gpu_plan(argv))
    sys.exit(serve(argv))


if __name__ == "__main__":
    main()