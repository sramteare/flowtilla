#!/usr/bin/env python3
"""The shadow's fake-hardware state file (docs/cutover/shadow.md §1, SH1).

One JSON document per router: the driver steps it (card totals, memory held by
outside processes, host RAM, the scripted engine commands' values, the
`--gpu-plan` rules), and each engine wrapper registers itself in it while it
serves and takes its entry out again when it exits. The fake NVML library, the
fake `nvidia-smi` and the driver read the same document (their slices come
after this one); the schema they all agree on is documented in README.md next
to this file.

Concurrency: every writer (the driver, every wrapper) takes the lock file
beside the state (`<state>.lock`, `flock` LOCK_EX) around its read-modify-write
and writes atomically (a temp file in the same directory, fsync, `os.replace`).
Readers read the document directly: `os.replace` leaves them either the old or
the new one, whole, so a reader never sees a half-written file and a writer
never loses an entry another writer added in between.

Python 3 standard library only.
"""
import fcntl
import json
import os
import tempfile
import time
from contextlib import contextmanager

SCHEMA_V = 1


def default_state():
    """The skeleton the state starts from (and the shape a missing file reads as)."""
    return {"v": SCHEMA_V, "cards": [], "outside": [], "engines": [],
            "engine_claim_mib": 0}


def read_state(path):
    """The state document at `path`; the default skeleton when the file is not
    there yet, ValueError when it is there and not a JSON object."""
    try:
        with open(path, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))
    except FileNotFoundError:
        return default_state()
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the fake-hardware state is not a JSON object")
    return data


@contextmanager
def state_lock(path):
    """The writer's lock: `flock` on `<path>.lock`, held for the block."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    lock_path = path + ".lock"
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def write_atomic(path, data):
    """Write `data` as JSON to `path` so a reader sees either the old or the
    new document, whole: a fresh temp file (mode 0600) in the same directory,
    fsync, replace. A failure removes the temp file, so a partial write never
    leaves a stale temp behind."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    payload = json.dumps(data, indent=1, sort_keys=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.tmp.",
                               dir=directory)
    try:
        os.fchmod(fd, 0o600)
        # fdopen owns the descriptor; clear fd so a later error cannot close
        # an fd number that was recycled for another file.
        with os.fdopen(fd, "wb") as out:
            fd = -1
            out.write(payload.encode("utf-8"))
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _alive(pid):
    """Best-effort liveness of a pid. A zombie counts as gone: it has already
    terminated (its VRAM is released, its entry is stale), it is merely not yet
    reaped, so `prune_dead` drops it. A pid we may not signal (PermissionError)
    or cannot read counts as there - better to keep a live entry than prune it
    on a failed read."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            state = f.read().rsplit(b")", 1)[1].split()[0]
    except (OSError, IndexError):
        return True
    return state != b"Z"


def prune_dead(state):
    """Drop engine entries whose wrapper pid is gone (a wrapper that was
    SIGKILLed never got to remove its own; this is the repair)."""
    kept = []
    for entry in state.get("engines", []):
        pid = entry.get("pid")
        if isinstance(pid, int) and not _alive(pid):
            continue
        kept.append(entry)
    state["engines"] = kept
    return state


def register(path, entry):
    """Add the wrapper's engine entry to the state at `path`, under the lock,
    pruning entries of wrappers that are gone. Returns the new document."""
    with state_lock(path):
        state = read_state(path)
        prune_dead(state)
        state.setdefault("engines", []).append(entry)
        write_atomic(path, state)
        return state


def unregister(path, pid):
    """Remove the engine entry of wrapper pid; a missing entry is not an
    error. Returns the new document."""
    with state_lock(path):
        state = read_state(path)
        state["engines"] = [e for e in state.get("engines", []) if e.get("pid") != pid]
        write_atomic(path, state)
        return state


def mutate_entry(path, pid, mutate):
    """Under the lock: read the state, hand it and the entry of wrapper pid to
    `mutate(entry, state)` (the entry may be absent), write the result. Returns
    the new document."""
    with state_lock(path):
        state = read_state(path)
        entry = next((e for e in state.get("engines", []) if e.get("pid") == pid), None)
        mutate(entry, state)
        write_atomic(path, state)
        return state


def find_card(state, card):
    """The state's card a CUDA_VISIBLE_DEVICES word names: by its `smi` number
    (what a digit word is, as nvidia-smi numbers cards) or by its `token`;
    None when no card matches. The `index` is a card's position, not a name,
    so it never resolves a word."""
    for entry in state.get("cards", []):
        if entry.get("smi") == card:
            return entry
    for entry in state.get("cards", []):
        if entry.get("token") == card:
            return entry
    return None


def card_free_mib(state, card):
    """Free MiB on the card a CUDA_VISIBLE_DEVICES word names: its total minus
    what the outside processes hold minus what the registered engines claim
    (shadow.md §1). 0 when the card is not in the state."""
    entry = find_card(state, card)
    if entry is None:
        return 0
    total = entry.get("total_mib", 0)
    held = 0
    for other in state.get("outside", []):
        if card in other.get("cards", []):
            held += other.get("mib", 0)
    for engine in state.get("engines", []):
        if card in engine.get("cards", []):
            held += engine.get("mib", 0)
    return total - held


def visible_cards(env=None):
    """The cards the environment names, as the routers' own reading has them
    (`serve/engine/vision.py` `gpu_list`): the CUDA_VISIBLE_DEVICES words, ints
    for digit words, strings for the rest; [] when it is unset or empty."""
    env = os.environ if env is None else env
    text = (env.get("CUDA_VISIBLE_DEVICES") or "").strip()
    if not text:
        return []
    out = []
    for word in text.split(","):
        word = word.strip()
        if not word:
            continue
        out.append(int(word) if word.isdigit() else word)
    return out


def started_now():
    """An ISO 8601 UTC stamp with milliseconds, as the recorder's records use."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + \
        f".{int(time.time() * 1000) % 1000:03d}Z"
