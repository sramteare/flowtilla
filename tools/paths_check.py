#!/usr/bin/env python3
"""Gate the tracked files of this repository against home-directory paths.

A public repository must not carry a path that only exists on one machine: a
checkout under a workspace root of the home dir (tilde, HOME or Path.home()
spellings), a tool under the home dir's .local, an absolute per-user home dir,
a call into the local run-guarded guard script under logs, or
the machine's own username. This gate reads every tracked file and fails on a
line that carries any of those.

It reads the tracked files with `git ls-files -z` (cwd = repo root) and skips
a file that contains a NUL byte in its first 8 KiB (binary). For every line it
reports one `path:line: <pattern name>: <the line, stripped, cut to 160>` hit
for each pattern the line matches. A hit is suppressed only by an ALLOW entry
below whose path and pattern name match exactly and whose substring is in the
line; the substring needs at least ALLOW_MIN (8) visible characters, where
whitespace anywhere in it does not count. An ALLOW entry with an empty or
whitespace-only substring is reported as an `empty-allow` hit, one with fewer
visible characters as a `short-allow` hit (it suppresses nothing), one that
suppresses nothing as a `stale-allow` hit, and a stderr note says how many
entries matched.

Patterns (module-level PATTERNS, plus the run-time username one):
  tilde-dev    the `dev` or `ws` workspace root under the home dir spelled with
               a tilde, followed by /, a quote, whitespace or the end of the line
  tilde-local  the .local dir under the home dir, spelled with a tilde
  home-dev     the same `dev`/`ws` workspace root spelled through $HOME, ${HOME}
               or "$HOME"
  home-py      the same `dev`/`ws` workspace root spelled through Path.home() or
               expanduser() in Python source
  home-path    a per-user home /home/<name>: <name> is [A-Za-z0-9._-]+, ends at
               /, a quote, whitespace, ) , , or the end of the line, and is NOT
               `u` or a GENERIC_USERNAMES entry (so /home/u/x and
               /home/runner/work stay allowed, a named user's home is not)
  users-path   the same per-user home rule applied to /Users/<name>
  run-guarded  the local guard script: run-guarded under the logs dir
  username     the machine's username as a whole word, read at RUN TIME from
               `id -un` (never stored anywhere); if `id -un` fails or prints
               nothing, a warning is printed and only this pattern is skipped.
               A username that is a generic account name (GENERIC_USERNAMES) or
               shorter than 3 characters is matched only as `~<name>`, with a
               note, because as a word or a path segment it is ordinary text.
               Limit: a username that is an ordinary word in this file's code
               (e.g. data, ice, path) must be listed in GENERIC_USERNAMES on
               that machine, or the gate fails on this file.
  home-path and users-path match anywhere in a line, whatever precedes the
  path (a URL, an API route, a flag): the rule fails closed, and a real false
  positive goes into ALLOW as a reviewed line entry.

usage:
  tools/paths_check.py            # the gate (what check.sh runs)
  tools/paths_check.py --self-test  # run the built-in fixtures and exit

Exit 0 with nothing on stdout when clean, 1 on a hit (a stale ALLOW entry
included), 2 on a git failure.
stdlib only.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_DEFAULT = Path(__file__).resolve().parent.parent

# Account names that are generic on containers and CI machines. A run-time
# username that is one of these (compared lower-cased) or shorter than 3
# characters is not a personal account, so the username pattern is skipped for
# it in scan_repo instead of matching ordinary text like "repo root". They are
# also the allowed placeholders of the per-user home patterns below: a
# /home/<name> or /Users/<name> hit is suppressed when <name> is `u` or one of
# these, so /home/runner/work and /home/u/ stay allowed.
GENERIC_USERNAMES = frozenset({
    "root", "runner", "user", "users", "admin", "build", "builder", "ci",
    "docker", "ubuntu", "debian", "vscode", "codespace", "node", "nobody",
    "dev", "test",
})

# The per-user home placeholders: `u` plus every GENERIC_USERNAMES entry,
# longest first so the alternation prefers the longest name.
_HP = "|".join(re.escape(p) for p in sorted({"u"} | GENERIC_USERNAMES, key=len, reverse=True))

# A per-user home <name> ends at /, a quote, whitespace, ) , , or the end of
# the line.
_HTERM = r"""[/"'\s),]"""

# (name, compiled regex). The sixth pattern, `username`, is built at run time
# from `id -un` and appended by scan_repo (see username_regex); it cannot live
# here because the username is never known at import time and never stored.
PATTERNS = [
    # (a) the `dev` and `ws` workspace roots under the home dir, every spelling
    ("tilde-dev", re.compile(r"""~/(?:dev|ws|src|projects)(?=[/"'\s]|$)""")),
    ("home-dev", re.compile(r"""(?:\$HOME|\$\{HOME\}|"\$HOME")/(?:dev|ws|src|projects)(?=[/"'\s]|$)""")),
    ("home-py", re.compile(
        r"""Path\.home\(\)\s*/\s*["'](?:dev|ws|src|projects)(?=[/"'\s]|$)|expanduser\(\s*["']~/(?:dev|ws|src|projects)(?=[/"'\s]|$)""")),
    # (b) the local tool directory
    ("tilde-local", re.compile(r"""~/\.local/""")),
    # (c) a per-user home /home/<name> or /Users/<name>: <name> is
    # [A-Za-z0-9._-]+, ends at /, a quote, whitespace, ) , , or the end of the
    # line, and is not `u` or a GENERIC_USERNAMES entry
    ("home-path", re.compile(
        rf"""/home/(?!(?:{_HP})(?:{_HTERM}|$))[A-Za-z0-9._-]+(?={_HTERM}|$)""")),
    ("users-path", re.compile(
        rf"""/Users/(?!(?:{_HP})(?:{_HTERM}|$))[A-Za-z0-9._-]+(?={_HTERM}|$)""")),
    # (d) the local guard script
    ("run-guarded", re.compile(r"logs/" r"run-guarded")),
]

# (path, pattern name, line substring, reason). A hit is allowed only when its
# file path and pattern name match an entry exactly AND the line contains the
# entry's non-empty substring: every entry is a reviewed false positive, scoped
# to its line. An entry with an empty substring is itself reported as an
# `empty-allow` hit (it would cover a whole file). An entry that suppresses no
# hit is stale and is reported as a `stale-allow` hit, so the list cannot rot.
# The username pattern is never allowlisted. The gate's own file needs no
# entry: it builds every fixture path from pieces (see _TL, _HM and the rest).
ALLOW: list[tuple[str, str, str, str]] = []

# An ALLOW substring needs at least this many visible characters, so an entry
# cannot be broad; a shorter one is reported as a `short-allow` hit.
ALLOW_MIN = 8


def _allow_ok(sub: str) -> bool:
    """True when an ALLOW substring has at least ALLOW_MIN visible characters:
    printable characters that are not whitespace (whitespace anywhere in it and
    control characters do not count)."""
    return sum(1 for ch in sub if ch.isprintable() and not ch.isspace()) >= ALLOW_MIN


def _allow_matches(allow, path: str, name: str, line: str) -> list[int]:
    """The indexes of every ALLOW entry that suppresses this hit (empty when none)."""
    return [
        i for i, (p, n, sub, _why) in enumerate(allow)
        if _allow_ok(sub) and p == path and n == name and sub in line
    ]

# Sentinel: "read the username from `id -un` at run time". The self-test injects
# a made-up username instead (scan_repo's `username` parameter); the real run
# always leaves this sentinel in place so `id -un` is what decides.
_RUNTIME = object()


def username_regex(username: str, generic: bool = False) -> re.Pattern:
    """The username pattern, case-insensitive: the username as a whole word,
    or for a generic account name only `~<name>` (ending at /, a quote,
    whitespace, `)`, `,` or the end of the line)."""
    u = re.escape(username)
    if generic:
        return re.compile(rf"""~{u}(?=[/"'\s),]|$)""", re.IGNORECASE)
    return re.compile(rf"\b{u}\b", re.IGNORECASE)


def runtime_username() -> str | None:
    """The machine username from `id -un`, or None when it fails/prints nothing.

    The username is read here, at run time, and is never written anywhere.
    """
    try:
        proc = subprocess.run(["id", "-un"], capture_output=True, text=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    name = proc.stdout.strip()
    return name or None


def file_pattern_names(text: str) -> set[str]:
    """The PATTERNS names whose regex matches at least one line of `text`.

    This is how the self-test keeps the gate's own ALLOW entries in step with
    what the file's own text would trip: scan the file's own lines with the
    scanner's patterns and report which names hit. The username pattern is not
    included: it is built at run time from `id -un` and must never be
    allowlisted.
    """
    names = set()
    for name, rx in PATTERNS:
        if any(rx.search(line) for line in text.splitlines()):
            names.add(name)
    return names


def git_ls_files(root: Path) -> list[bytes] | None:
    """Tracked paths (repo-root relative, raw bytes) via `git ls-files -z`.

    None when git fails (not a repo, or any git error): the caller exits 2.
    """
    try:
        proc = subprocess.run(["git", "ls-files", "-z"], cwd=str(root), capture_output=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return [p for p in proc.stdout.split(b"\x00") if p]


def scan_repo(root: Path, username= _RUNTIME, allow=None):
    """Scan the tracked files of the repo at `root`.

    Returns (hits, git_failed). Each hit is (path, lineno, name, line); an
    ALLOW entry with an empty substring is a hit (path, 0, "empty-allow",
    <description>), and a stale one (path, 0, "stale-allow", <description>).
    `username` defaults to the run-time sentinel (read from `id -un`); the
    self-test injects a made-up one. `allow` defaults to the module ALLOW.
    """
    if allow is None:
        allow = ALLOW
    paths = git_ls_files(root)
    if paths is None:
        return [], True
    if username is _RUNTIME:
        username = runtime_username()
        if not username:
            print(
                "warning: `id -un` failed or printed nothing; skipping the username pattern",
                file=sys.stderr,
            )
    pats = list(PATTERNS)
    if isinstance(username, str) and username:
        if username.lower() in GENERIC_USERNAMES or len(username) < 3:
            print(
                f"note: username {username} is a generic account name; "
                f"matching only ~{username}",
                file=sys.stderr,
            )
            pats.append(("username", username_regex(username, generic=True)))
        else:
            pats.append(("username", username_regex(username)))
    used: set[int] = set()
    hits = []
    for raw in paths:
        path = raw.decode("utf-8", "replace")
        try:
            data = (root / path).read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:8192]:
            continue
        text = data.decode("utf-8", "replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, rx in pats:
                if not rx.search(line):
                    continue
                idxs = _allow_matches(allow, path, name, line)
                if not idxs:
                    hits.append((path, lineno, name, line))
                else:
                    used.update(idxs)
    for i, (p, n, sub, _why) in enumerate(allow):
        if not sub.strip():
            hits.append((p, 0, "empty-allow", f"ALLOW entry ({n}) has an empty substring"))
        elif not _allow_ok(sub):
            hits.append((p, 0, "short-allow",
                         f"ALLOW entry ({n}, {sub!r}) is shorter than {ALLOW_MIN} visible characters"))
        elif i not in used:
            hits.append((p, 0, "stale-allow", f"ALLOW entry ({n}, {sub!r}) suppressed no hit"))
    return hits, False


def main(argv) -> int:
    if "--self-test" in argv:
        return self_test()
    root = Path.cwd()
    hits, git_failed = scan_repo(root)
    if git_failed:
        print("error: `git ls-files` failed (is this the root of a git repo?)", file=sys.stderr)
        return 2
    for path, lineno, name, line in hits:
        print(f"{path}:{lineno}: {name}: {line.strip()[:160]}")
    unmatched = sum(1 for h in hits if h[2] in ("stale-allow", "empty-allow", "short-allow"))
    print(f"note: {len(ALLOW) - unmatched} of {len(ALLOW)} ALLOW entries matched", file=sys.stderr)
    return 1 if hits else 0


# ------------------------------------------------------------- self-test ----

# Self-test fixture text is built from these pieces, so this file holds no
# literal that the gate's own rules match and needs no ALLOW entry of its own.
_TL = "~"
_HM = "/" + "home"
_US = "/" + "Users"
_HV = "$" + "HOME"
_RG = "logs/" + "run-guarded"
_PH = "Path." + "home()"
# Fixture user names are built from pieces too, so that on a machine whose
# account has one of these names the username rule does not hit this file.
_N_ALICE = "al" + "ice"
_N_ZED = "ze" + "d"
_N_DANA = "da" + "na"
_N_USERX = "user" + "x"
_N_TEST = "zz-test" + "-user"
_N_FAKE = "zz-fake" + "-user"
_N_GIT = "paths" + "-selftest"
# every user name the self-test uses, checked by the self-clean case
FIXTURE_NAMES = (_N_ALICE, _N_ZED, _N_DANA, "root", _N_USERX, _N_TEST, _N_FAKE, _N_GIT)


def _git_env() -> dict:
    """A copy of the environment with every GIT_* variable removed.

    The fixture commits must not be influenced by an inherited GIT_DIR /
    GIT_WORK_TREE / GIT_INDEX_FILE / ... that points at the real repo; without
    this, a `git commit` in a throwaway repo could write into the real one.
    """
    env = dict(os.environ)
    for key in [k for k in env if k.startswith("GIT_")]:
        del env[key]
    return env


def _git(repo: Path, *args) -> None:
    proc = subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, env=_git_env()
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "git " + " ".join(args) + " failed: "
            + proc.stderr.decode("utf-8", "replace").strip()[:200]
        )


def _id_un_subprocess_case(repo_default: Path, tmp: Path):
    """Prove the run-time username comes from `id -un`.

    Builds a throwaway repo with one tracked file holding the fake name, puts
    an executable `id` that prints that name for `-un` first on PATH (both
    under the throwaway tmp dir), and runs this script as a subprocess on that
    repo. Returns (returncode, combined output).
    """
    fakebin = tmp / "fakebin"
    fakebin.mkdir()
    idsh = fakebin / "id"
    idsh.write_text('#!/bin/sh\nif [ "$1" = "-un" ]; then echo ' + _N_FAKE + '; fi\n')
    idsh.chmod(0o755)
    repo2 = tmp / "repo2"
    repo2.mkdir()
    _git(repo2, "init", "-q")
    _git(repo2, "config", "user.name", _N_GIT)
    _git(repo2, "config", "user.email", _N_GIT + "@example.invalid")
    (repo2 / "who.txt").write_text(_N_FAKE + "\n")
    _git(repo2, "add", "-A")
    _git(repo2, "commit", "-q", "-m", "id-un fixture")
    script = repo_default / "tools" / "paths_check.py"
    env = _git_env()
    env["PATH"] = str(fakebin) + ":" + env.get("PATH", "")
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=str(repo2), capture_output=True, text=True, env=env
    )
    return proc.returncode, proc.stdout + proc.stderr


def self_test() -> int:
    logs_tmp = REPO_DEFAULT / "logs" / "tmp"
    logs_tmp.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=_N_GIT + "-", dir=str(logs_tmp)))
    failures: list[str] = []
    try:
        repo = tmp / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        _git(repo, "config", "user.name", _N_GIT)
        _git(repo, "config", "user.email", _N_GIT + "@example.invalid")
        files = {
            "hit_tilde_dev.txt": "alpha\nbeta\n" + _TL + "/dev/gamma\n",
            "hit_tilde_local.txt": "tool at " + _TL + "/.local/bin/foo\n",
            "hit_home_dev.txt": "export X=" + _HV + "/dev/x\n",
            "hit_home_path.txt": "path " + _HM + "/" + _N_ALICE + "/data\n",
            "hit_home_username.txt": "path " + _HM + "/" + _N_USERX + "/data\n",
            "hit_run_guarded.txt": "sh " + _RG + ".sh x\n",
            "hit_username.txt": "user " + _N_TEST + " logged in\n",
            # new spellings of the workspace roots and the per-user home
            "hit_home_py.txt": "p = " + _PH + ' / "dev/x"\n',
            "hit_home_dev_quoted.txt": 'export D="' + _HV + '"/ws/x\n',
            "hit_tilde_ws.txt": "work in " + _TL + "/ws/x\n",
            "hit_tilde_dev_eol.txt": "cd " + _TL + "/dev\n",
            "hit_home_path_eol.txt": "HOME=" + _HM + "/" + _N_ALICE + "\n",
            "hit_home_path_quote.txt": 'export D="' + _HM + "/" + _N_ALICE + '"\n',
            "hit_users_path.txt": "ls " + _US + "/" + _N_ALICE + "/x\n",
            "hit_username_caps.txt": "user " + _N_TEST.upper() + " logged in\n",
            "neg_home_u.txt": "path /home/u/data\n",
            "neg_home_user.txt": "path /home/user/data\n",
            "neg_cargo.txt": "cargo at ~/.cargo/registry\n",
            "neg_work.txt": "work in ~/work\n",
            "neg_home_cache.txt": "cache at $HOME/.cache/flowtilla\n",
            "neg_runner.txt": "path /home/runner/work/x\n",
            "neg_home_user_x.txt": "path /home/user/x\n",
            "hit_url_home.txt": "see https://example.com" + _HM + "/about\n",
            "allowed_api_home.txt": "route /api" + _HM + "/settings\nsee " + _HM + "/" + _N_ZED + "/x\n",
            "hit_note_home.txt": "see note://x" + _HM + "/" + _N_ALICE + "\n",
            "hit_flag_home.txt": "cc -I" + _HM + "/" + _N_ALICE + "/include\n",
            "hit_var_home.txt": "path /var" + _HM + "/" + _N_ALICE + "/x\n",
            "hit_export_home.txt": "path /export" + _HM + "/" + _N_ALICE + "/x\n",
            "hit_mnt_home.txt": "path /mnt" + _HM + "/" + _N_ALICE + "/x\n",
            "hit_url_port_home.txt": "see http://host:8080" + _HM + "/" + _N_ALICE + "\n",
            "hit_pathlist_home.txt": "PATH=/a:" + _HM + "/" + _N_ALICE + "/bin\n",
            "hit_file_url_home.txt": "open file://" + _HM + "/" + _N_ALICE + "/x\n",
            "hit_tilde_src.txt": "cd " + _TL + "/src/x\n",
            "hit_home_py_projects.txt": "p = " + _PH + " / 'projects/x'\n",
            "allow_one.txt": "see " + _TL + "/dev/xyz\n",
            "allow_other.txt": _TL + "/dev/y\n",
        }
        for name, content in files.items():
            (repo / name).write_text(content)
        (repo / "binary.bin").write_bytes(b"\x00\x00" + (_TL + "/dev/w\n").encode() + b"\x00" * 64)
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "self-test fixtures")
        (repo / "untracked.txt").write_text(_TL + "/dev/z\n")

        allow = [
            ("allow_one.txt", "tilde-dev", _TL + "/dev/xyz",
             "self-test: prove the allowlist suppresses a hit"),
            ("allowed_api_home.txt", "home-path", "/api" + _HM + "/settings",
             "self-test: a reviewed false positive, allowed by its line"),
        ]
        hits, git_failed = scan_repo(repo, username=_N_TEST, allow=allow)
        if git_failed:
            failures.append("case setup: `git ls-files` failed on the throwaway repo")

        hitset = {(p, n) for (p, _ln, n, _line) in hits}
        bypath: dict[str, list[tuple[int, str]]] = {}
        for (p, ln, n, _line) in hits:
            bypath.setdefault(p, []).append((ln, n))

        def check(cond, msg):
            if not cond:
                failures.append(msg)

        check(("hit_tilde_dev.txt", "tilde-dev") in hitset,
              "case tilde-dev: expected a tilde-dev hit in hit_tilde_dev.txt")
        check(("hit_tilde_local.txt", "tilde-local") in hitset,
              "case tilde-local: expected a tilde-local hit in hit_tilde_local.txt")
        check(("hit_home_dev.txt", "home-dev") in hitset,
              "case home-dev: expected a home-dev hit in hit_home_dev.txt")
        check(("hit_home_path.txt", "home-path") in hitset,
              "case home-path: expected a home-path hit in hit_home_path.txt")
        check(("hit_run_guarded.txt", "run-guarded") in hitset,
              "case run-guarded: expected a run-guarded hit in hit_run_guarded.txt")
        check(("hit_username.txt", "username") in hitset,
              "case username: expected a username hit in hit_username.txt (the injected test name)")
        # allowed home-path placeholders: the generic test homes /home/u/ and
        # /home/user/; any other name, even one starting with `user`, still hits
        check(not any(p == "neg_home_u.txt" for (p, _ln, _n, _line) in hits),
              "case home-path-u: /home/u/x must NOT hit (neg_home_u.txt was reported)")
        check(not any(p == "neg_home_user.txt" for (p, _ln, _n, _line) in hits),
              "case home-path-user: /home/user/x must NOT hit (neg_home_user.txt was reported)")
        check(("hit_home_username.txt", "home-path") in hitset,
              "case home-path-username: expected a home-path hit in hit_home_username.txt "
              "(a longer name under the home root is not the placeholder `user`; the lookahead must not "
              "swallow longer names)")
        check(not any(p == "untracked.txt" for (p, _ln, _n, _line) in hits),
              "case untracked: an untracked file with a hit must NOT be reported")
        check(not any(p == "binary.bin" for (p, _ln, _n, _line) in hits),
              "case binary: a binary file with a hit must NOT be reported")
        check(("allow_one.txt", "tilde-dev") not in hitset,
              "case allowlist: the allowlisted (allow_one.txt, tilde-dev) must NOT be reported")
        check(("allow_other.txt", "tilde-dev") in hitset,
              "case allowlist: the same pattern in another file (allow_other.txt) must be reported")
        ln_tilde = [ln for (ln, n) in bypath.get("hit_tilde_dev.txt", []) if n == "tilde-dev"]
        check(ln_tilde == [3],
              f"case line-number: expected the tilde-dev hit on line 3 of hit_tilde_dev.txt, got {ln_tilde}")

        # the new spellings of the workspace roots and the per-user home
        check(("hit_home_py.txt", "home-py") in hitset,
              "case home-py: expected a home-py hit in hit_home_py.txt (Path.home spelling)")
        check(("hit_home_dev_quoted.txt", "home-dev") in hitset,
              "case home-dev-quoted: expected a home-dev hit in hit_home_dev_quoted.txt "
              "(quoted HOME with the ws root)")
        check(("hit_tilde_ws.txt", "tilde-dev") in hitset,
              "case tilde-ws: expected a tilde-dev hit in hit_tilde_ws.txt (ws root)")
        check(("hit_tilde_dev_eol.txt", "tilde-dev") in hitset,
              "case tilde-dev-eol: expected a tilde-dev hit in hit_tilde_dev_eol.txt "
              "(dev at the end of the line)")
        check(("hit_home_path_eol.txt", "home-path") in hitset,
              "case home-path-eol: expected a home-path hit in hit_home_path_eol.txt "
              "(home at the end of the line)")
        check(("hit_home_path_quote.txt", "home-path") in hitset,
              "case home-path-quote: expected a home-path hit in hit_home_path_quote.txt "
              "(home inside quotes)")
        check(("hit_users_path.txt", "users-path") in hitset,
              "case users-path: expected a users-path hit in hit_users_path.txt")
        check(("hit_username_caps.txt", "username") in hitset,
              "case username-caps: expected a username hit in hit_username_caps.txt "
              "(the injected name in capitals, matched case-insensitively)")
        # fixtures that must NOT hit
        check(not any(p == "neg_cargo.txt" for (p, _ln, _n, _line) in hits),
              "case neg-cargo: a cargo registry under the home dir must NOT hit "
              "(neg_cargo.txt was reported)")
        check(not any(p == "neg_work.txt" for (p, _ln, _n, _line) in hits),
              "case neg-work: a work dir under the home dir must NOT hit (neg_work.txt was reported)")
        check(not any(p == "neg_home_cache.txt" for (p, _ln, _n, _line) in hits),
              "case neg-home-cache: a cache dir under HOME must NOT hit "
              "(neg_home_cache.txt was reported)")
        check(not any(p == "neg_runner.txt" for (p, _ln, _n, _line) in hits),
              "case neg-runner: a CI runner home must NOT hit (neg_runner.txt was reported)")
        check(not any(p == "neg_home_user_x.txt" for (p, _ln, _n, _line) in hits),
              "case neg-home-user-x: the user placeholder home must NOT hit "
              "(neg_home_user_x.txt was reported)")
        # no mid-path exemption: a /home/<name> in a URL is a hit; a reviewed
        # false positive is allowed only through an ALLOW line entry
        check(("hit_url_home.txt", "home-path") in hitset,
              "case url-home: expected a home-path hit in hit_url_home.txt (a URL path)")
        check(("hit_note_home.txt", "home-path") in hitset,
              "case note-home: expected a home-path hit in hit_note_home.txt (any scheme)")
        api_lines = sorted(ln for (p, ln, _n, _line) in hits if p == "allowed_api_home.txt")
        check(api_lines == [2],
              "case allow-line: the ALLOW line entry must suppress line 1 of "
              "allowed_api_home.txt and only that line (line 2 must still hit), "
              f"got hit lines {api_lines}")
        check(not any(n == "stale-allow" for (_p, _ln, n, _line) in hits),
              "case allow-used: every self-test ALLOW entry suppresses a hit, so none is stale")

        # a flag, a PATH-list colon and file:/// are hits
        check(("hit_flag_home.txt", "home-path") in hitset,
              "case flag-home: expected a home-path hit in hit_flag_home.txt (-I flag)")
        check(("hit_pathlist_home.txt", "home-path") in hitset,
              "case pathlist-home: expected a home-path hit in hit_pathlist_home.txt (PATH colon)")
        check(("hit_file_url_home.txt", "home-path") in hitset,
              "case file-url-home: expected a home-path hit in hit_file_url_home.txt (file:///)")
        # homes under other roots and a URL with a port are hits
        check(("hit_var_home.txt", "home-path") in hitset,
              "case var-home: expected a home-path hit in hit_var_home.txt (/var/home)")
        check(("hit_export_home.txt", "home-path") in hitset,
              "case export-home: expected a home-path hit in hit_export_home.txt (/export/home)")
        check(("hit_mnt_home.txt", "home-path") in hitset,
              "case mnt-home: expected a home-path hit in hit_mnt_home.txt (/mnt/home)")
        check(("hit_url_port_home.txt", "home-path") in hitset,
              "case url-port-home: expected a home-path hit in hit_url_port_home.txt")
        # the src and projects workspace roots
        check(("hit_tilde_src.txt", "tilde-dev") in hitset,
              "case tilde-src: expected a tilde-dev hit in hit_tilde_src.txt (src root)")
        check(("hit_home_py_projects.txt", "home-py") in hitset,
              "case home-py-projects: expected a home-py hit in hit_home_py_projects.txt")

        # the gate's own file trips no rule: its fixture paths are built from
        # pieces, so it needs no ALLOW entry and a real path added to it is caught
        own_path = REPO_DEFAULT / "tools" / "paths_check.py"
        own_names = file_pattern_names(own_path.read_text(encoding="utf-8"))
        check(not own_names,
              f"case self-clean: the gate's own file trips {sorted(own_names)}")
        # the username rule, run with every fixture name as the user, does not
        # hit the gate's own file either
        own_lines = own_path.read_text(encoding="utf-8").splitlines()
        for fname in FIXTURE_NAMES:
            generic = fname.lower() in GENERIC_USERNAMES or len(fname) < 3
            rx = username_regex(fname, generic=generic)
            bad = [i for i, ln in enumerate(own_lines, 1) if rx.search(ln)]
            check(not bad,
                  f"case self-clean-names: the username rule for a fixture name hits the "
                  f"gate's own file on lines {bad}")
        check(not any(n == "username" for (_p, n, _s, _j) in ALLOW),
              "case self-allowlist: the username pattern must never be allowlisted")

        # a generic account name (root) matches only as ~root: "repo root",
        # /root/x and /home/root/x are ordinary text; a plain name is matched as
        # a word, so that name under the home root is a hit
        (repo / "generic.txt").write_text("repo root\n/root/x\n/home/root/x\n")
        (repo / "tilde_root.txt").write_text("cd " + _TL + "root/x\n")
        (repo / "data_home.txt").write_text("path " + _HM + "/" + _N_DANA + "/x\n")
        _git(repo, "add", "generic.txt", "tilde_root.txt", "data_home.txt")
        _git(repo, "commit", "-q", "-m", "username fixtures")
        hits_root, _ = scan_repo(repo, username="root", allow=allow)
        check(not any(p == "generic.txt" and n == "username" for (p, _ln, n, _line) in hits_root),
              "case generic-username: a generic account name (root) must match only "
              "the tilde form, but generic.txt (repo root, /root/x, /home/root/x) was reported")
        check(("tilde_root.txt", "username") in {(p, n) for (p, _ln, n, _line) in hits_root},
              "case generic-tilde: expected a username hit for the tilde form in tilde_root.txt")
        hits_data, _ = scan_repo(repo, username=_N_DANA, allow=allow)
        check(("data_home.txt", "username") in {(p, n) for (p, _ln, n, _line) in hits_data},
              "case data-home: expected a username hit for a plain name under the home "
              "root")

        # an ALLOW entry with an empty substring is itself a hit
        empty_allow = allow + [("allow_other.txt", "tilde-dev", "", "self-test: empty"),
                               ("allow_other.txt", "home-path", "   ", "self-test: blank")]
        hits_empty, _ = scan_repo(repo, username=_N_TEST, allow=empty_allow)
        check(("allow_other.txt", "empty-allow") in {(p, n) for (p, _ln, n, _line) in hits_empty},
              "case allow-empty: an ALLOW entry with an empty substring must be reported "
              "as empty-allow")
        n_empty = sum(1 for (_p, _ln, n, _line) in hits_empty if n == "empty-allow")
        check(n_empty == 2,
              f"case allow-blank: a whitespace-only substring is empty too (expected 2 "
              f"empty-allow hits, got {n_empty})")
        # a substring shorter than ALLOW_MIN visible characters is a hit and
        # suppresses nothing
        short_allow = allow + [("allow_other.txt", "tilde-dev", "/dev/y", "self-test: short")]
        hits_short, _ = scan_repo(repo, username=_N_TEST, allow=short_allow)
        shortset = {(p, n) for (p, _ln, n, _line) in hits_short}
        check(("allow_other.txt", "short-allow") in shortset,
              "case allow-short: an ALLOW substring under ALLOW_MIN visible characters must "
              "be reported as short-allow")
        check(("allow_other.txt", "tilde-dev") in shortset,
              "case allow-short-match: a too-short ALLOW entry must not suppress its hit")
        # the ALLOW_MIN boundary: 7 visible characters is short, 8 is not, and
        # internal whitespace does not count
        (repo / "allow_edge.txt").write_text(
            "edge " + _TL + "/dev/abcdefgh\nws " + _TL + "/dev/abc defg\n")
        _git(repo, "add", "allow_edge.txt")
        _git(repo, "commit", "-q", "-m", "allow edge fixture")
        e7, _ = scan_repo(repo, username=_N_TEST, allow=allow + [
            ("allow_edge.txt", "tilde-dev", "abcdefg", "self-test: 7 visible")])
        e7set = {(p, ln, n) for (p, ln, n, _line) in e7}
        check(("allow_edge.txt", 0, "short-allow") in e7set,
              "case allow-min-7: an ALLOW substring of exactly 7 visible characters must "
              "be reported as short-allow")
        check(("allow_edge.txt", 1, "tilde-dev") in e7set,
              "case allow-min-7-hit: a short ALLOW entry suppresses nothing: the line it "
              "names must still be reported")
        e8, _ = scan_repo(repo, username=_N_TEST, allow=allow + [
            ("allow_edge.txt", "tilde-dev", "abcdefgh", "self-test: 8 visible")])
        e8set = {(p, ln, n) for (p, ln, n, _line) in e8}
        check(("allow_edge.txt", 0, "short-allow") not in e8set
              and ("allow_edge.txt", 1, "tilde-dev") not in e8set,
              "case allow-min-8: an ALLOW substring of exactly 8 visible characters must "
              "be usable and suppress its line")
        check(("allow_edge.txt", 2, "tilde-dev") in e8set,
              "case allow-min-8-other: the 8-character entry must not suppress line 2, "
              "which it does not name")
        ews, _ = scan_repo(repo, username=_N_TEST, allow=allow + [
            ("allow_edge.txt", "tilde-dev", "abc defg", "self-test: 7 visible, 8 long")])
        ewsset = {(p, ln, n) for (p, ln, n, _line) in ews}
        check(("allow_edge.txt", 0, "short-allow") in ewsset,
              "case allow-min-space: internal whitespace must not count as a visible "
              "character (abc defg is short-allow)")
        check(("allow_edge.txt", 2, "tilde-dev") in ewsset,
              "case allow-min-space-hit: a short ALLOW entry suppresses nothing: the line "
              "it names must still be reported")
        ectl, _ = scan_repo(repo, username=_N_TEST, allow=allow + [
            ("allow_edge.txt", "tilde-dev", "abcdefg\x07", "self-test: 7 printable + 1 control")])
        check(("allow_edge.txt", "short-allow") in {(p, n) for (p, _ln, n, _line) in ectl},
              "case allow-min-ctl: a control character must not count as a visible "
              "character")
        # two entries that both match one line are both used: neither is stale
        shadow_allow = allow + [("allow_one.txt", "tilde-dev", "see " + _TL + "/dev", "self-test: shadowed")]
        hits_shadow, _ = scan_repo(repo, username=_N_TEST, allow=shadow_allow)
        check(not any(n == "stale-allow" for (_p, _ln, n, _line) in hits_shadow),
              "case allow-shadow: a second entry matching the same line must count as "
              "used, not stale")

        # an ALLOW entry that suppresses nothing is reported as stale
        stale_allow = allow + [("allow_one.txt", "tilde-dev", "no such line", "self-test: stale")]
        hits_stale, _ = scan_repo(repo, username=_N_TEST, allow=stale_allow)
        check(("allow_one.txt", "stale-allow") in {(p, n) for (p, _ln, n, _line) in hits_stale},
              "case allow-stale: an ALLOW entry that suppresses no hit must be reported "
              "as stale-allow")

        rc, out = _id_un_subprocess_case(REPO_DEFAULT, tmp)
        check(rc == 1,
              f"case id-un: expected the script to exit 1 with a fake `id` on PATH, got {rc}")
        check("username" in out,
              f"case id-un: expected the output to name the username pattern, got: {out[:200]!r}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if failures:
        for f in failures:
            print(f"FAIL {f}")
        print(f"{len(failures)} self-test failure(s)")
        return 1
    print("self-test ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))