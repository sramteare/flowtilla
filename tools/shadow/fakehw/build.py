#!/usr/bin/env python3
"""Compile the SH1 fake NVML library (docs/cutover/shadow.md §1, SH1).

fake_nvml.c is the fake libnvidia-ml.so.1 both routers load (the Python tries
"libnvidia-ml.so.1" then "libnvidia-ml.so", Flowtilla's nvml-wrapper loads
"libnvidia-ml.so.1"); this helper compiles it with the system C compiler into a
caller-chosen scratch directory. No binary is committed - the tests and the
driver build it at run time - and no real GPU is needed, at build time or after.

Python 3 standard library only.
"""
import os
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "fake_nvml.c"
CUDA_SOURCE = HERE / "fake_cuda.c"
CC_TIMEOUT_S = 120
#: the marker beside a build: the exact compiler command that produced it. A
#: build is reused only while the marker matches, so a different compiler (or
#: different flags) invalidates it.
STAMP = ".fake-nvml.build"

#: what a successful build produced: the directory, the library itself and the
#: ".so" alias the Python's second load name picks up
Build = namedtuple("Build", ["lib_dir", "lib_path", "so_path"])


class BuildError(RuntimeError):
    """The compiler failed, or the source/library layout is wrong."""


def _compiler(cc):
    """The C compiler to run: the argument, else $SHADOW_FAKEHW_CC, else "cc"."""
    if cc:
        return cc
    return os.environ.get("SHADOW_FAKEHW_CC") or "cc"


def _alias_resolves(so_path, lib_path):
    """True when the ".so" alias is a symlink that still resolves to the
    library - a dangling or repointed alias is not a reuse."""
    try:
        return so_path.is_symlink() and so_path.resolve() == lib_path.resolve()
    except OSError:
        return False


def build_fake_nvml(out_dir, cc=None, force=False):
    """Compile fake_nvml.c into `out_dir` as libnvidia-ml.so.1 (plus a
    libnvidia-ml.so symlink), and return the :class:`Build`.

    An existing build is reused only while it is whole - the library present,
    the alias resolving to it, the library not older than the source, and the
    recorded compiler command (:data:`STAMP`) unchanged - unless `force`.
    Raises :class:`BuildError` carrying the compiler's output (warnings
    included) when the compile fails; the compiler is the system `cc` unless
    `cc` or $SHADOW_FAKEHW_CC say otherwise. No GPU is touched.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = out_dir / "libnvidia-ml.so.1"
    so_path = out_dir / "libnvidia-ml.so"
    cuda_path = out_dir / "libcuda.so.1"
    if not SOURCE.is_file():
        raise BuildError(f"{SOURCE} is not there")
    if not CUDA_SOURCE.is_file():
        raise BuildError(f"{CUDA_SOURCE} is not there")
    command = [_compiler(cc), "-std=c11", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra",
               "-o", str(lib_path), str(SOURCE)]
    cuda_command = [_compiler(cc), "-std=c11", "-O2", "-fPIC", "-shared", "-Wall", "-Wextra",
                    "-o", str(cuda_path), str(CUDA_SOURCE)]
    stamp_path = out_dir / STAMP
    stamp = repr(command) + "\n" + repr(cuda_command)
    if (not force and lib_path.is_file() and cuda_path.is_file()
            and _alias_resolves(so_path, lib_path)
            and lib_path.stat().st_mtime >= SOURCE.stat().st_mtime
            and cuda_path.stat().st_mtime >= CUDA_SOURCE.stat().st_mtime
            and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8") == stamp):
        return Build(out_dir, lib_path, so_path)
    for build_command in (command, cuda_command):
        try:
            proc = subprocess.run(build_command, capture_output=True, text=True,
                                  timeout=CC_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise BuildError(f"running the C compiler {build_command[0]!r} failed: {e}") from e
        if proc.returncode != 0:
            raise BuildError(f"{build_command[0]} exited {proc.returncode}:\n{proc.stderr.strip()}")
        if proc.stderr.strip():
            # the compiler's warnings stay visible even on a build that succeeded
            print(f"{build_command[0]} said:\n{proc.stderr.strip()}", file=sys.stderr)
    if so_path.is_symlink() or so_path.exists():
        so_path.unlink()
    os.symlink(lib_path.name, so_path)
    stamp_path.write_text(stamp, encoding="utf-8")
    return Build(out_dir, lib_path, so_path)


def locate_fake_nvml(out_dir):
    """The :class:`Build` already staged in `out_dir`, or None when the library
    and its alias are not both there (then :func:`build_fake_nvml` is the way).
    The alias must resolve to the library exactly as a rebuild requires: a
    dangling or repointed `.so` is not a reuse."""
    out_dir = Path(out_dir)
    lib_path = out_dir / "libnvidia-ml.so.1"
    so_path = out_dir / "libnvidia-ml.so"
    cuda_path = out_dir / "libcuda.so.1"
    if lib_path.is_file() and cuda_path.is_file() and _alias_resolves(so_path, lib_path):
        return Build(out_dir, lib_path, so_path)
    return None


def main(argv):
    """`python3 build.py <out_dir>`: build into the directory, print the paths."""
    if len(argv) != 2:
        print("usage: build.py <out_dir>", file=sys.stderr)
        return 2
    try:
        build = build_fake_nvml(argv[1])
    except BuildError as e:
        print(f"BUILD FAILED: {e}", file=sys.stderr)
        return 1
    print(build.lib_path)
    print(build.so_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))