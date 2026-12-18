#!/usr/bin/env python3
"""The runtime helper the SH1 shadow driver uses to put the fake hardware on
the routers' paths (docs/cutover/shadow.md §1 "Fake hardware", SH1).

Three things make a router run over the fake-hardware state file instead of a
GPU, and this module is their one API:

* the fake NVML library (fake_nvml.c, compiled by build.py) and the fake
  nvidia-smi (fake_nvidia_smi.py), staged together in one scratch directory -
  :func:`build_fake_hardware` / :func:`locate_fake_hardware`;
* an environment that picks them up - :func:`router_env` puts the scratch
  directory first on LD_LIBRARY_PATH (the Python tries libnvidia-ml.so.1 then
  libnvidia-ml.so, Flowtilla's nvml-wrapper loads libnvidia-ml.so.1) and first
  on PATH (so `nvidia-smi` resolves to the fake), and sets SHADOW_HW_STATE;
* the fake host RAM - :func:`write_meminfo` writes a /proc/meminfo document
  from the state's `ram` object, and :func:`meminfo_bwrap` is the bwrap prefix
  that runs a command in a user and mount namespace with that document mounted
  read-only over /proc/meminfo, so the absolute path both routers read
  (serve/service.py `meminfo_mib`, the hw crate's procfs reader) gets the fake
  values. No root is needed; bwrap must be installed.

The engine wrapper registers its own entry in the state file; the fake NVML
library, the fake nvidia-smi and the driver read the same document. What is
deferred to the driver/wrapper slices: the scripted /proc/<pid>/status RSS
mounts (engine RSS) and the live stand-ins for the recording's card holders.

Python 3 standard library only.
"""
import importlib.util
import os
import shutil
import sys
import tempfile
from collections import namedtuple
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_sibling(name):
    """The sibling module `name.py` next to this file, loaded under a unique
    name: a plain `import build` could pick up the system's unrelated `build`
    package (or a stale sys.modules entry) instead of this slice's build.py."""
    module_name = f"shadow_fakehw_{name}"
    spec = importlib.util.spec_from_file_location(module_name, HERE / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {HERE / (name + '.py')}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


build: Any = _load_sibling("build")

#: the fields of a fake /proc/meminfo this module writes, in the order /proc
#: lists them: the three the routers and psutil read by name first, then the
#: conventional fields psutil's virtual_memory() parses. A field the state's
#: `ram` object does not name is written as 0 - the same figure an absent field
#: reads as - so the driver scripts only what it cares about.
MEMINFO_FIELDS = ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached",
                  "SwapCached", "Active", "Inactive", "SwapTotal", "SwapFree")
MEMINFO_REQUIRED = ("MemTotal", "MemFree", "MemAvailable")

#: what a staged fake-hardware directory holds: the directory, the compiled
#: libnvidia-ml.so.1, its libnvidia-ml.so alias and the executable nvidia-smi
FakeHardware = namedtuple("FakeHardware", ["dir", "nvml", "nvml_so", "smi"])


def build_fake_hardware(out_dir):
    """Stage the fake hardware in `out_dir` and return its :class:`FakeHardware`.

    Compiles fake_nvml.c into the directory (build.py; the system C compiler,
    no GPU) and copies fake_nvidia_smi.py in as an executable `nvidia-smi`.
    Raises build.BuildError, carrying the compiler's output, when the compile
    fails. The directory is the driver's scratch (logs/tmp/... - git-ignored,
    never /tmp); building again over a staged directory reuses the library when
    it is not older than the source.
    """
    built = build.build_fake_nvml(out_dir)
    smi = Path(out_dir) / "nvidia-smi"
    shutil.copyfile(HERE / "fake_nvidia_smi.py", smi)
    smi.chmod(0o755)
    return FakeHardware(Path(out_dir), built.lib_path, built.so_path, smi)


def locate_fake_hardware(out_dir):
    """The :class:`FakeHardware` already staged in `out_dir`, or None when the
    library, its alias or the nvidia-smi stand-in is not there."""
    built = build.locate_fake_nvml(out_dir)
    if built is None:
        return None
    smi = Path(out_dir) / "nvidia-smi"
    if not smi.is_file() or not os.access(smi, os.X_OK):
        return None
    return FakeHardware(Path(out_dir), built.lib_path, built.so_path, smi)


def _prepend(value, directory):
    """`directory` first on the path-valued `value`, the old entries kept."""
    if not value:
        return directory
    if value.split(os.pathsep)[0] == directory:
        return value
    return directory + os.pathsep + value


def router_env(fake, hw_state, base_env=None):
    """A copy of `base_env` (the process environment by default) that runs a
    router over the fake hardware: SHADOW_HW_STATE points at the state document
    `hw_state`, and the staged fake directory `fake` (a :class:`FakeHardware`
    or its directory) goes first on LD_LIBRARY_PATH and on PATH. Existing
    variables are kept - nothing is dropped - and the input mapping is not
    mutated."""
    env = dict(os.environ if base_env is None else base_env)
    fake_dir = os.fspath(fake.dir if isinstance(fake, FakeHardware) else Path(fake))
    env["SHADOW_HW_STATE"] = os.fspath(hw_state)
    env["LD_LIBRARY_PATH"] = _prepend(env.get("LD_LIBRARY_PATH"), fake_dir)
    env["PATH"] = _prepend(env.get("PATH"), fake_dir)
    return env


def _meminfo_payload(ram):
    missing = [field for field in MEMINFO_REQUIRED if not isinstance(ram, dict) or field not in ram]
    if missing:
        raise ValueError(f"the state's ram object is missing {', '.join(missing)}")
    lines = []
    written = set()
    for field in MEMINFO_FIELDS:
        value = ram.get(field, 0)
        lines.append(f"{field + ':':<16}{value:>10} kB")
        written.add(field)
    for field in sorted(k for k in ram if k not in written):
        lines.append(f"{field + ':':<16}{ram[field]:>10} kB")
    return "\n".join(lines) + "\n"


def write_meminfo(path, ram):
    """Write a fake /proc/meminfo document at `path` from the state's `ram`
    object and return the path.

    `ram` names fields in kB, as /proc/meminfo does: MemTotal, MemFree and
    MemAvailable are required (a ValueError names whichever is missing); the
    other conventional fields (MEMINFO_FIELDS, the ones psutil's
    virtual_memory() parses) are taken from `ram` when it names them and 0
    otherwise, and any further key `ram` carries is written too.

    The write is atomic and failure-safe, as the wrapper's state writes are:
    a unique temp file (tempfile.mkstemp, which never follows a preexisting
    symlink) in the same directory, written, fsynced, chmodded to the target's
    existing mode (0644 when there is none), then os.replace'd into place; a
    failure removes the temp file and leaves whatever was at `path` whole.
    """
    payload = _meminfo_payload(ram)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        mode = 0o644
    directory = str(path.parent)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=directory)
    try:
        os.fchmod(fd, mode)
        # fdopen owns the descriptor; clear fd so a later error cannot close
        # an fd number that was recycled for another file.
        with os.fdopen(fd, "wb") as out:
            fd = -1
            out.write(payload.encode("ascii"))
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
    return path


def meminfo_bwrap(command, meminfo_path, extra_args=None):
    """The command prefix that runs `command` in a user and mount namespace
    (bubblewrap, no root) in which `meminfo_path` is mounted read-only over
    /proc/meminfo, so the absolute /proc/meminfo read gets the fake values.

    The order matters and is verified here: the whole root is bound first
    (`--bind / /`), then the single file over the one path (`--ro-bind`), so
    the file bind lands on top of the procfs mount the root bind brought in.
    `extra_args` (bwrap options such as --die-with-parent) go before the `--`.
    Raises RuntimeError with a clear message when bwrap is not installed.
    """
    if shutil.which("bwrap") is None:
        raise RuntimeError(
            "bwrap (bubblewrap) is not installed: the shadow runs the routers in a "
            "user and mount namespace with the fake /proc/meminfo mounted over the "
            "real one - install bubblewrap, or run the driver on a host that has it")
    prefix = ["bwrap", "--bind", "/", "/",
              "--ro-bind", os.fspath(meminfo_path), "/proc/meminfo"]
    if extra_args:
        prefix.extend(str(arg) for arg in extra_args)
    return prefix + ["--"] + [str(part) for part in command]

def rewrite_meminfo(path, ram):
    """Rewrite the fake /proc/meminfo at `path` IN PLACE (same inode), so a
    running router whose mount namespace bind-mounts this file over
    /proc/meminfo sees the new values. `write_meminfo` replaces the file
    atomically and is the right initial write before the routers start; a
    bind mount keeps the old inode after a replace, so the scripted RAM-guard
    row uses this same-inode rewrite while the routers run."""
    payload = _meminfo_payload(ram).encode("ascii")
    path = Path(path)
    with open(path, "r+b") as out:
        out.seek(0)
        out.write(payload)
        out.truncate()
        out.flush()
        os.fsync(out.fileno())
    return path
