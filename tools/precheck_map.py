#!/usr/bin/env python3
"""Map changed paths to the packages whose tests a lane must run.

The pure mapping behind tools/precheck.sh (lane D): instead of the whole
workspace, run fmt and clippy as today, then `cargo nextest run -E '<filter>'`
for the packages the diff actually touches, plus their doctests. This module
is the mapping alone (python3 stdlib only, like tools/owners_check.py); the
shell wrapper decides what to run with it.

The workspace facts come from `cargo metadata` of the repo itself: nine
packages in crates/<dir>/, each named flowtilla-<dir>, each with a lib. The
dependency graph (dev-deps included, self edges removed) drives the reverse
closure: a change in a package must re-test that package and everything that
depends on it, directly or not - exactly what nextest's `rdeps(<name>)`
expression selects (the golden tests check that against `cargo nextest list`,
the independent reference).

classify() rules, per path, in this order:
  1. a path outside crates/                    -> the whole run is "full";
  2. crates/<dir>/... with <dir> not a known
     crate dir                                 -> "full" (the graph cannot
     place the file);
  3. crates/<dir>/tests/<file>.rs (exactly one
     component after tests/)                   -> the package alone, plus
     every package whose sources name the file
     (includers_of: a line containing the file's
     basename in any .rs of its src/, tests/,
     benches/, examples/ or build.rs counts -
     #[path], include!, include_str!, a
     relative join(...) read);
  4. any other path under crates/<dir>/tests/  -> "full": these files are read
     across crates (the server's basalt_c2_chat_binary reads the engine's
     tests/data/basalt_le4/render_corpus.json and tests/basalt_la4/tee_engine.py);
  5. any other path under crates/<dir>/        -> the "rdeps" part for that
     package (src/**, Cargo.toml, build.rs, benches, README);
  6. a "package" or "rdeps" plan also selects
     every package of ALWAYS_PACKAGES that
     exists in the workspace - currently
     flowtilla-workspace-checks, whose tests
     scan every crate's sources and manifests
     and so depend on all of them without a
     dependency edge - unless an rdeps part
     already covers it.

Any "full" makes the whole run full: every package, every lib package gets
doctests, no filter. Otherwise packages = the reverse closure of the rdeps
packages union the package-only packages, and the filter joins the rdeps
parts and the package-only parts - a package already covered by an rdeps part
is not repeated as a package part.

usage:
  python3 tools/precheck_map.py --base REF [--repo DIR]
  python3 tools/precheck_map.py --paths PATH [PATH ...] [--repo DIR]
  python3 tools/precheck_map.py --nextest-count FILE
  python3 tools/precheck_map.py --doctest-count FILE

--base REF   the paths from `git diff --name-only --no-renames REF` plus the
             untracked files from `git ls-files --others --exclude-standard`;
             --no-renames because a rename lists both its old and new path, so
             the crate that lost the file is tested too.
--paths ...  the changed paths themselves, for tests and dry runs.
--repo DIR   the repository (default: the working directory).

Prints the classify dict as JSON on stdout. A git or cargo failure exits 2
with a message on stderr - never an empty plan.

The two count modes read a log file and print the total number of tests it
reports (run 2, the N>0 check tools/precheck.sh runs after every test step):

--nextest-count FILE   the sum over every `Summary [ ... ] N test(s) run` line
                       of a cargo nextest log: the human form
                       ("88 tests run"), the singular ("1 test run") and the
                       N/M form nextest prints on a failure ("1779/3707 tests
                       run" counts N=1779). Prints the number and exits 0 when
                       it is greater than 0; prints 0 and exits 3 when it is 0
                       (a run that selected nothing is never a pass).
--doctest-count FILE   the sum of the passed plus failed counts over the
                       `test result: ... N passed; M failed;` lines of a
                       `cargo test --doc` log (multi-binary logs have one line
                       per doc target). Prints the number, exits 0 always - a
                       doctest count of 0 is not a failure.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

CRATES = "crates/"

# The packages a "package" or "rdeps" plan always selects too (classify rule
# 6): flowtilla-workspace-checks' tests (layers, cycles, deps, externals,
# manifests, router_api, single_owner, machete_ignores) scan every crate's
# src/, tests/ and Cargo.toml, so they depend on all of them without a
# dependency edge - a pre-check that did not run them could print PASS on a
# change that breaks the gate.
ALWAYS_PACKAGES = ("flowtilla-workspace-checks",)

# The two log shapes the count modes parse (run 2): nextest's Summary line -
# "88 tests run", "1 test run" and the failure form "1779/3707 tests run"
# (the N of N/M is the count, the M is the selected total) - and cargo test
# --doc's per-target "test result:" line.
NEXTEST_SUMMARY = re.compile(r"Summary\s*\[[^\]]*\]\s+(\d+)(?:/\d+)?\s+tests?\s+run")
DOCTEST_RESULT = re.compile(r"test result:.*?(\d+) passed; (\d+) failed")


def nextest_count(text):
    """The total number of tests a nextest run reports: the sum of the N of
    every `Summary [ ... ] N test(s) run` line. No Summary line, or a total of
    0, gives 0."""
    return sum(int(m.group(1)) for m in NEXTEST_SUMMARY.finditer(text))


def doctest_count(text):
    """The sum of the passed plus failed counts over the `test result: ...
    N passed; M failed;` lines of a cargo test --doc log. 0 when there are
    none."""
    return sum(
        int(m.group(1)) + int(m.group(2)) for m in DOCTEST_RESULT.finditer(text)
    )


class PrecheckError(Exception):
    pass


def _run(cmd, repo):
    try:
        proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    except OSError as exc:
        raise PrecheckError(f"{' '.join(cmd)}: {exc}") from exc
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise PrecheckError(f"{' '.join(cmd)} exited {proc.returncode}: {detail}")
    return proc.stdout


def workspace_graph(repo="."):
    """(pkg_of_dir, deps, has_lib) of the workspace at `repo`.

    pkg_of_dir maps the crate DIRECTORY name (engine) to the package name;
    deps maps a package to the set of workspace packages it depends on (dev-
    deps included, self edges removed); has_lib maps a package to whether it
    has a lib target.
    """
    meta = json.loads(_run(["cargo", "metadata", "--format-version", "1"], repo))
    members = set(meta["workspace_members"])
    packages = [p for p in meta["packages"] if p["id"] in members]
    pkg_of_dir = {
        os.path.basename(os.path.dirname(p["manifest_path"])): p["name"]
        for p in packages
    }
    names = set(pkg_of_dir.values())
    deps = {}
    has_lib = {}
    for pkg in packages:
        name = pkg["name"]
        deps[name] = {
            d["name"]
            for d in pkg["dependencies"]
            if d["name"] in names and d["name"] != name
        }
        has_lib[name] = any("lib" in t["kind"] for t in pkg["targets"])
    return pkg_of_dir, deps, has_lib


def reverse_closure(deps, pkgs):
    """`pkgs` plus every package that depends on one of them, directly or not."""
    dependents = {}
    for pkg, direct in deps.items():
        for other in direct:
            dependents.setdefault(other, set()).add(pkg)
    seen = set(pkgs)
    stack = list(pkgs)
    while stack:
        pkg = stack.pop()
        for dependent in dependents.get(pkg, ()):
            if dependent not in seen:
                seen.add(dependent)
                stack.append(dependent)
    return seen


def includers_of(path, repo="."):
    """The crate dirs whose sources name `path`, other than its own crate.

    The default for classify rule 3. A plain text scan (stdlib only): every
    .rs file under crates/<other>/src/, tests/, benches/ and examples/ and
    each crates/<other>/build.rs counts when a line contains the file's
    basename - no `#[path`/`include!` requirement, so include_str!,
    include_bytes!, a relative join(...) read and any other mention count;
    target/ is never scanned. In this workspace a crate dir name equals its
    package name, so the dirs are the packages.
    """
    basename = os.path.basename(path)
    parts = path.split("/")
    own = parts[1] if len(parts) > 1 else ""
    found = set()
    root = os.path.join(repo, CRATES)
    if not os.path.isdir(root):
        return found
    for crate in sorted(os.listdir(root)):
        if crate == own:
            continue
        sources = []
        for section in ("src", "tests", "benches", "examples"):
            base = os.path.join(root, crate, section)
            for dirpath, dirnames, filenames in os.walk(base):
                if "target" in dirnames:
                    dirnames.remove("target")
                sources.extend(
                    os.path.join(dirpath, name)
                    for name in sorted(filenames)
                    if name.endswith(".rs")
                )
        build = os.path.join(root, crate, "build.rs")
        if os.path.isfile(build):
            sources.append(build)
        for full in sources:
            try:
                with open(full, "r", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if basename in line:
                            found.add(crate)
                            break
            except OSError:
                continue
    return found


def _full_plan(pkg_of_dir, has_lib):
    packages = sorted(set(pkg_of_dir.values()))
    return {
        "mode": "full",
        "packages": packages,
        "doc_packages": sorted(p for p in packages if has_lib.get(p)),
        "filter": None,
    }


def classify(paths, pkg_of_dir, deps, has_lib, includers=lambda path: set()):
    """Map changed paths to the pre-check plan.

    Returns {"mode", "packages", "doc_packages", "filter"}; `includers` is
    the rule-3 callback (a path -> set of packages), defaulting to none.
    """
    rdeps_pkgs = set()
    package_pkgs = set()
    full_reason = None
    for path in paths:
        if not path.startswith(CRATES):
            full_reason = full_reason or "outside crates/"
            continue
        dir_name, _, inner = path[len(CRATES):].partition("/")
        if dir_name not in pkg_of_dir:
            full_reason = full_reason or f"unknown crate dir {dir_name!r}"
            continue
        name = pkg_of_dir[dir_name]
        if inner.startswith("tests/"):
            tests_part = inner[len("tests/"):]
            if "/" not in tests_part and tests_part.endswith(".rs"):
                package_pkgs.add(name)
                for inc in includers(path):
                    if inc != name:
                        package_pkgs.add(inc)
                continue
            full_reason = full_reason or "shared tests/ payload"
            continue
        rdeps_pkgs.add(name)
    if full_reason is not None:
        return _full_plan(pkg_of_dir, has_lib)
    if not rdeps_pkgs and not package_pkgs:
        return {"mode": "none", "packages": [], "doc_packages": [], "filter": None}
    covered = reverse_closure(deps, rdeps_pkgs)
    # Rule 6: the always-selected packages join the package-only part unless
    # an rdeps part already covers one (its own crate changed).
    known = set(pkg_of_dir.values())
    for name in ALWAYS_PACKAGES:
        if name in known and name not in covered:
            package_pkgs.add(name)
    packages = sorted(covered | package_pkgs)
    rdeps_parts = sorted(f"rdeps({p})" for p in rdeps_pkgs)
    package_parts = sorted(f"package(={p})" for p in package_pkgs - covered)
    return {
        "mode": "rdeps" if rdeps_pkgs else "package",
        "packages": packages,
        "doc_packages": sorted(p for p in packages if has_lib.get(p)),
        "filter": " | ".join(rdeps_parts + package_parts),
    }


def _paths_from_base(base, repo):
    changed = _run(
        ["git", "diff", "--name-only", "--no-renames", base], repo
    ).splitlines()
    untracked = _run(
        ["git", "ls-files", "--others", "--exclude-standard"], repo
    ).splitlines()
    paths = [p for p in changed + untracked if p]
    return list(dict.fromkeys(paths))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Map changed paths to the packages whose tests must run."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base", help="diff against this revision")
    group.add_argument("--paths", nargs="+", help="the changed paths themselves")
    group.add_argument(
        "--nextest-count",
        metavar="FILE",
        help="print the test total of a nextest log; exit 3 when it is 0",
    )
    group.add_argument(
        "--doctest-count",
        metavar="FILE",
        help="print the passed+failed total of a cargo test --doc log",
    )
    parser.add_argument("--repo", default=".", help="the repository (default: .)")
    args = parser.parse_args(argv)
    if args.nextest_count is not None or args.doctest_count is not None:
        flag, which = (
            ("--nextest-count", args.nextest_count)
            if args.nextest_count is not None
            else ("--doctest-count", args.doctest_count)
        )
        try:
            with open(which, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as exc:
            if args.doctest_count is not None:
                # --doctest-count exits 0 always; an unreadable log counts 0.
                print(0)
                return 0
            print(f"precheck_map: {flag} {which}: {exc}", file=sys.stderr)
            return 2
        count = (
            nextest_count(text)
            if args.nextest_count is not None
            else doctest_count(text)
        )
        print(count)
        if args.nextest_count is not None and count == 0:
            return 3
        return 0
    try:
        if args.paths is not None:
            paths = list(dict.fromkeys(args.paths))
        else:
            paths = _paths_from_base(args.base, args.repo)
        pkg_of_dir, deps, has_lib = workspace_graph(args.repo)
        plan = classify(
            paths,
            pkg_of_dir,
            deps,
            has_lib,
            includers=lambda path: includers_of(path, repo=args.repo),
        )
    except PrecheckError as exc:
        print(f"precheck_map: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plan, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
