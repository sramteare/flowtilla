#!/usr/bin/env bash
# flowtilla router parity table (docs/plan.md §1a, task 15a).
#
# Builds docs/parity/router.csv: one row per Python router test in the union of
# the three reference trees' serve/tests, classified against the Rust port:
#
#   ported    a `Python:` doc comment in crates/*/tests or crates/*/src names it
#   adapted   the same, and that doc comment says "adapted"
#   deferred  a deferral note in a test file's module doc (or a `// Python:`
#             comment block) names it, with the task it waits for
#   missing   named nowhere
#
# Columns: tree(s),file,class,test,status,rust_test,note. Deterministic: every
# list is sorted with LC_ALL=C, the tree order is newest commit first (the plan:
# where two trees disagree the newest wins), and no timestamp goes into the csv.
#
# Rust-side forms handled (the shapes that exist in the repo today):
#
#   A ported/adapted reference is a `///` doc comment that contains "Python" and
#   a `tests/<file>.py::Class::test_x` reference. The file part may be written
#   any of:
#     /// Python: tests/test_x.py::Class::test_y
#     /// Python: `tests/test_x.py::Class::test_y`
#     /// Python: `serve/tests/test_x.py::Class::test_y` (`basalt-slots-live`)
#     /// Python: adapted: `tests/test_x.py::Class::test_y`
#   "adapted" may sit before the reference on the same line or on any following
#   line of the same doc comment, e.g. `/// (adapted: the message is what the
#   engine probe answers, phase 2 ...)`. One doc comment may name several tests,
#   and several Rust tests may name one Python test (the row names the first and
#   counts the rest as "+N"). When the reference's class is not the Python class
#   (the repo has `SleepControlTests` for Python's `SleepControl`, `Swaps` for
#   `Swap`, `Shapes` for `Placements`), the test is matched by name when that
#   name is unique in the Python file, and the note says "rust class X".
#
#   A deferral note is the part of a `//!` module doc or a `//` comment block
#   that says the tests are deferred ("deferred", "does not port", "not ported",
#   "unported"): from that line to the next `#` heading or the end of the block.
#   Names inside it appear as
#     //! ## Deferred, with the reason
#     //! - `Class::test_x` and `Class::test_y`: reason (task 5e)
#     //! Deferred to task 9b (the drain): `Class::test_x`, `::test_y` and
#     //! `OtherClass::test_z`                        (`::test_y` = the class
#     //!                                              named last)
#     //! - `serve/tests/test_x.py::Class::test_y`: reason   (full reference)
#     //! - `Class::test_a_b` and `..._c`: reason  (elided tail: the class's
#     //!     test whose name ends in `_c`)
#   names wrapped across doc lines after a trailing `_` are joined first, and a
#   name is matched against every tree row carrying that class and test.
#   Two plain-`//` forms: a block that pairs a `Python:` reference with the word
#   deferred,
#     // Python: tests/test_x.py::Startup::test_a_top_level_flag_a_model_refuses_is_left_out
#     // - deferred: the words the engine is asked with are built by the config
#     //   half and the Basalt adapter's probe (phase 2), not by the registry.
#   and a section that lists the names with a single dot between class and test,
#   under a heading naming the file and the task:
#     // test_loading.py's halves this task does not port
#     // The engine and HTTP halves, phase 2 (...):
#     // * `Loading.test_open_waits_for_the_load_and_fires_once`, ...
#   The row's note is the `task <id>` / `phase <n>` token of that name: the
#   nearest one after it (the reason follows the name), else the nearest one
#   before it inside the same bullet or paragraph (a "Deferred to task 9b:"
#   header), else the token of the section intro before the first name.
#
#   A dropped note is a doc line that gives the name and its reason itself:
#     /// Python dropped: `Class::test_x` - the reason it is not ported
#     /// Python dropped: tests/test_x.py::Class::test_y - the reason
#   The row's note is the reason after the " - " verbatim (a "," in it is
#   written ";" so the csv keeps its seven columns), not a task token picked
#   from a neighbouring bullet; the line is consumed where it stands, so the
#   REF scan cannot read its reference as a port.
#
#   Deliberately NOT treated as naming a test: `/// Python: <file> L12-20`
#   source-line references, class lists without a test name, prose `Python:`
#   lines, the "the RAM tests of this file belong to task 10b" pointers that name
#   a test ported in another Rust file, and inline `// Python:` notes inside a
#   body (an error-mapping table, not a port). A `///` reference that names no
#   Python test is listed in docs/parity/summary.md instead: either the Rust side
#   has a typo or that Python test is gone.
#
# usage: tools/parity.sh [--builds DIR] [--repo DIR] [--out DIR] [--trees "a b"]
#                        [--self-test]
#
#   --builds DIR   reference builds root, a directory of Basalt checkouts holding
#                  basalt-<tree>/serve/tests (required: this or $PARITY_BUILDS)
#   --repo DIR     the Rust workspace root (default the repo of this script)
#   --out DIR      where router.csv and summary.md go (default <repo>/docs/parity)
#   --trees "a b"  tree names under basalt-<name> (default the three §1a trees)
#   --self-test    build the fixture under logs/tmp/parity-fixture/, run the
#                  generator on it, diff against the expected csv; exit 1 on a
#                  difference
#
# Exit 0 with the table written. Missing reference files are a warning on stderr
# (a tree that does not have the file simply contributes nothing).
set -uo pipefail
export LC_ALL=C

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1

BUILDS="${PARITY_BUILDS:-}"
REPO="$ROOT"
OUT="$ROOT/docs/parity"
SELF_TEST=0
TAB="$(printf '\t')"

# The trees and the router test files of each (docs/plan.md §1a). test_server.py
# and test_parallel.py contribute only what the router port took (tasks 1 and 6):
# the classes SharingTheGpu and RestartWindow, and the session-header tests of
# ParallelService (the ones that read the session key off a header).
TREE_NAMES="card-choice ram-room slots-live"
PY_FILES="test_router.py test_parking.py test_sleep.py test_sleep_control.py test_startup.py test_loading.py test_restart_waiters.py test_fatal_recovery.py test_config.py test_shape_drop.py test_router_fuzz.py test_vram.py test_server.py test_parallel.py"
SERVER_CLASSES=";SharingTheGpu;RestartWindow;"
PARALLEL_TESTS=";test_the_same_session_lands_in_the_same_slot;test_a_per_request_id_is_not_a_session;test_the_session_headers_a_load_balancer_sends_all_count;test_opencode_and_custom_session_headers_take_precedence;test_x_session_conversations_1_pins_session_to_one_slot;test_overlapping_requests_of_one_session_spread_over_slots;test_two_agents_of_one_session_keep_their_slots_with_sequential_turns;test_two_agents_of_one_session_keep_their_own_slots;"

WORK="$(mktemp -d "$ROOT/logs/tmp/parity-work.XXXXXX")" || exit 1
# shellcheck disable=SC2064
trap "rm -rf '$WORK'" EXIT

while [ $# -gt 0 ]; do
  case "$1" in
    --builds) BUILDS="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --trees) TREE_NAMES="$2"; shift 2 ;;
    --self-test) SELF_TEST=1; shift ;;
    -h | --help)
      sed -n '/^# usage:/,/^set -uo/p' "$0" | sed 's/^# \{0,1\}//;$d'
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ "$SELF_TEST" = 0 ] && [ -z "$BUILDS" ]; then
  echo "error: set PARITY_BUILDS or pass --builds DIR" >&2
  exit 2
fi

# ------------------------------------------------------------------ trees ----

# Trees newest commit first (ties and a missing git repo keep the declared
# order, which is what the fixture gets). Called by generate(), because the
# self-test brings its own tree names.
order_trees() {
  : >"$WORK/tree_order"
  for t in $TREE_NAMES; do
    ts="$(git -C "$BUILDS/basalt-$t" log -1 --format=%ct 2>&1)"
    case "$ts" in '' | *[!0-9]*) ts=0 ;; esac
    printf '%s\t%s\n' "$ts" "$t" >>"$WORK/tree_order"
  done
  TREES="$(sort -s -t "$TAB" -k1,1nr "$WORK/tree_order" | cut -f2)"
}

# -------------------------------------------------------------- python side --

# emit_python <tree> <file> <path> <only_classes> <only_tests>
# one row per test: file, class, test, tree, body ('\n' and tabs escaped)
emit_python() {
  awk -v tree="$1" -v file="$2" -v only_classes="$4" -v only_tests="$5" '
    BEGIN { OFS = "\t" }
    function keep() {
      if (only_classes != "" && index(only_classes, ";" cls ";") == 0) return 0
      if (only_tests != "" && index(only_tests, ";" name ";") == 0) return 0
      return 1
    }
    function flush() {
      if (!inbody) return
      if (keep()) {
        b = body
        gsub(/\t/, " ", b); gsub(/\r/, "", b); gsub(/\n/, "\\n", b)
        print file, cls, name, tree, b
      }
      inbody = 0; body = ""
    }
    {
      if (inbody && ($0 ~ /^(class |def |@|[A-Za-z_])/ || $0 ~ /^    (async )?(def |class |@)/)) flush()
      if ($0 ~ /^class [A-Za-z_]/) { cls = $2; sub(/[(:].*/, "", cls); next }
      if ($0 ~ /^(def |@)/) { cls = ""; next }
      if ($0 ~ /^    (async )?def test_/) {
        name = $0
        sub(/^ +async +def +/, "", name); sub(/^ +def +/, "", name)
        split(name, a, /[^A-Za-z0-9_]/); name = a[1]
        inbody = 1; body = $0 "\n"; next
      }
      if (inbody) body = body $0 "\n"
    }
    END { flush() }
  ' "$3"
}

build_union() {
  : >"$WORK/union.tsv"
  for t in $TREES; do
    missing=""
    for f in $PY_FILES; do
      p="$BUILDS/basalt-$t/serve/tests/$f"
      if [ ! -f "$p" ]; then
        missing="$missing $f"
        continue
      fi
      oc=""
      ot=""
      [ "$f" = "test_server.py" ] && oc="$SERVER_CLASSES"
      [ "$f" = "test_parallel.py" ] && ot="$PARALLEL_TESTS"
      emit_python "$t" "$f" "$p" "$oc" "$ot" >>"$WORK/union.tsv"
    done
    [ -n "$missing" ] && echo "note: basalt-$t contributes nothing for:$missing" >&2
  done
  if [ ! -s "$WORK/union.tsv" ]; then
    echo "error: no python tests found under $BUILDS" >&2
    return 1
  fi
}

# ---------------------------------------------------------------- rust side --

# emit_rust: reads every crates/*/tests/*.rs and crates/*/src/**/*.rs and writes
#   REF <file> <class> <test> <status> <rust_test>
#   DEF <file> <class> <test> <kind> <task_note>
# records. kind is one of full | cls | suffix | dot. Comment blocks are read as
# `///` (a ported/adapted reference), `//!` (a module doc, may hold a deferral
# scope) and `//` (a deferral scope, or a `Python:` + `deferred` pair); a block
# ends at the first line that is not a comment of the same kind, except that
# `#[...]` attributes stay with the item below a `///` block.
emit_rust() {
  mapfile -t rs_files < <(find "$REPO/crates" -name '*.rs' \( -path '*/tests/*' -o -path '*/src/*' \) 2>&1 | sort)
  if [ "${#rs_files[@]}" -eq 0 ]; then
    echo "error: no .rs files under $REPO/crates" >&2
    return 1
  fi
  awk -v prefix="$REPO/" '
    BEGIN { FS = "\n"; OFS = "\t" }
    function relpath(  i) {
      i = index(FILENAME, prefix)
      return i ? substr(FILENAME, i + length(prefix)) : FILENAME
    }
    # a line ending in "_" continues the identifier on the next line
    function jn(buf, line) {
      if (buf == "") return line
      if (buf ~ /_$/) return buf line
      return buf " " line
    }
    function join_lines(a, n,  i, out) {
      out = ""
      for (i = 1; i <= n; i++) out = jn(out, a[i])
      return out
    }
    function strip_comment(l) { sub(/^ *\/\/\/?!?/, "", l); sub(/^ /, "", l); return l }
    function item_name(l,  n, a, i) {
      sub(/\{.*/, "", l); sub(/\(.*/, "", l); sub(/<.*/, "", l); sub(/:.*/, "", l)
      n = split(l, a, /[^A-Za-z0-9_]+/)
      for (i = n; i >= 1; i--)
        if (a[i] ~ /^[A-Za-z]/ && a[i] !~ /^(pub|async|unsafe|const|extern|fn|struct|enum|trait|impl|mod|type|static|mut|self|where|for|dyn|crate)$/) return a[i]
      return ""
    }
    # the "task <id>" / "phase <n>" token that belongs to position pos of text:
    # the nearest one at or after it (a deferral reason follows the name it
    # explains), else the nearest one before it inside the same bullet or
    # paragraph (a "Deferred to task 9b:" header names the list that follows),
    # else the token of the header line of the scope - the section intro that
    # says e.g. "the engine and HTTP halves, phase 2".
    function task_note(text, pos, head,  hard, tight, d, after, before) {
      hard = pos - 1200
      if (hard < 1) hard = 1
      tight = hard
      for (d = pos; d >= hard; d--)
        if (substr(text, d, 1) == "\036" && substr(text, d + 1, 1) ~ /[-*]/) { tight = d + 1; break }
      after = nearest_task(text, tight, pos, 1)
      if (after != "") return after
      before = nearest_task(text, tight, pos, 0)
      if (before != "") return before
      return head
    }
    # the first "task <id>" / "phase <n>" token of a line (its header token)
    function first_task(line,  s, tok) {
      s = line
      if (match(s, /tasks? +[0-9]+[a-z]*|phase +[0-9]+/)) {
        tok = substr(s, RSTART, RLENGTH)
        gsub(/ +/, " ", tok)
        return tok
      }
      return ""
    }
    # the nearest task token to pos within text[floor .. pos+400]; after=1 asks
    # for one at or after pos, after=0 for one before it (the nearest then)
    function nearest_task(text, floor, pos, after,  s, tok, d, used, at, best, bestd) {
      s = substr(text, floor, pos - floor + 400)
      gsub(/\036/, " ", s)
      best = ""
      bestd = 100000
      used = 0
      while (match(s, /tasks? +[0-9]+[a-z]*|phase +[0-9]+/)) {
        tok = substr(s, RSTART, RLENGTH)
        gsub(/ +/, " ", tok)
        at = floor + used + RSTART - 1
        d = at - pos
        if ((after && d >= 0) || (!after && d < 0))
          if ((d < 0 ? -d : d) < bestd) { best = tok; bestd = (d < 0 ? -d : d) }
        used = used + RSTART + RLENGTH - 1
        s = substr(s, RSTART + RLENGTH)
      }
      return best
    }
    # every full tests/<file>.py::Class::test_x reference in text
    function refs_out(text, out,  s, tok, p, n) {
      n = 0
      s = text
      while (match(s, /[A-Za-z0-9_.\/-]*\.py::[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+/)) {
        tok = substr(s, RSTART, RLENGTH)
        s = substr(s, RSTART + RLENGTH)
        sub(/.*\//, "", tok)
        split(tok, p, "::")
        out[++n] = p[1] "\036" p[2] "\036" p[3]
      }
      return n
    }
    # the names inside a deferral scope of a block: the scope runs from the first
    # line saying the tests are deferred to the next heading or rule line, and a
    # name is written `Class::test_x`, `::test_x` (the class named last),
    # `Class.test_x`, `serve/tests/test_x.py::Class::test_x` or `..._tail`.
    function scan_scope(a, n,  i, start, scope, s, tok, pos, consumed, note, p, cls, head) {
      start = 0
      for (i = 1; i <= n; i++)
        if (a[i] !~ /^ *[-_]+$/ && tolower(a[i]) ~ /deferred|does not port|not ported|unported/) { start = i; break }
      if (start == 0) return
      scope = ""
      for (i = start; i <= n; i++) {
        if (i > start && a[i] ~ /^ *#/) break
        scope = (scope == "") ? a[i] : scope "\036" a[i]
      }
      # what the scope says before it names anything ("the engine halves, phase
      # 2") is the header token for the names of the section
      head = ""
      if (match(scope, /[A-Za-z0-9_.\/-]*\.py::[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+|[A-Z][A-Za-z0-9_]*\.test_[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+|::test_[A-Za-z0-9_]+|\.\.\.[A-Za-z0-9_]+/))
        head = first_task(substr(scope, 1, RSTART - 1))
      lastcls = ""
      s = scope
      consumed = 0
      while (match(s, /[A-Za-z0-9_.\/-]*\.py::[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+|[A-Z][A-Za-z0-9_]*\.test_[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+|::test_[A-Za-z0-9_]+|\.\.\.[A-Za-z0-9_]+/)) {
        tok = substr(s, RSTART, RLENGTH)
        pos = consumed + RSTART
        consumed = pos + RLENGTH - 1
        s = substr(s, RSTART + RLENGTH)
        note = task_note(scope, pos, head)
        if (tok ~ /\.py::/) {
          sub(/.*\//, "", tok); split(tok, p, "::")
          print "DEF", p[1], p[2], p[3], "full", note
        } else if (tok ~ /^\.\.\./) {
          if (lastcls != "") print "DEF", "-", lastcls, substr(tok, 4), "suffix", note
        } else if (tok ~ /\.test_/) {
          split(tok, p, ".")
          lastcls = p[1]
          print "DEF", "-", p[1], p[2], "cls", note
        } else if (tok ~ /^::/) {
          if (lastcls != "") print "DEF", "-", lastcls, substr(tok, 3), "cls", note
        } else {
          cls = tok
          sub(/::test_.*/, "", cls)
          lastcls = cls
          sub(/^[^:]*::/, "", tok)
          print "DEF", "-", cls, tok, "cls", note
        }
      }
    }
    # the `Python dropped: <name> - <reason>` vocabulary: each such line names
    # tests (a `Class::test_x`, `Class.test_x` or `tests/x.py::Class::test_x`
    # reference, in backticks or bare) and carries the reason after the first
    # " - ". The DEF note is that reason verbatim ("," written ";" to keep the
    # csv seven-column), and the line is blanked here so the REF scan and the
    # scope scan cannot read the same name a second time.
    function drop_scan(a, n,  i, rest, names, reason, s, tok, p) {
      for (i = 1; i <= n; i++) {
        if (a[i] !~ /[Pp]ython +[Dd]ropped:/) continue
        rest = a[i]
        sub(/.*[Pp]ython +[Dd]ropped: */, "", rest)
        a[i] = ""
        names = rest
        reason = ""
        if (match(names, / +- +/)) {
          reason = substr(names, RSTART + RLENGTH)
          names = substr(names, 1, RSTART - 1)
          gsub(/,/, ";", reason)
        }
        s = names
        while (match(s, /[A-Za-z0-9_.\/-]*\.py::[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+|[A-Z][A-Za-z0-9_]*\.test_[A-Za-z0-9_]+|[A-Za-z_][A-Za-z0-9_]*::test_[A-Za-z0-9_]+/)) {
          tok = substr(s, RSTART, RLENGTH)
          s = substr(s, RSTART + RLENGTH)
          if (tok ~ /\.py::/) {
            sub(/.*\//, "", tok); split(tok, p, "::")
            print "DEF", p[1], p[2], p[3], "full", reason
          } else if (tok ~ /\.test_/) {
            split(tok, p, ".")
            print "DEF", "-", p[1], p[2], "cls", reason
          } else {
            p[1] = tok
            sub(/::test_.*/, "", p[1])
            sub(/^[^:]*::/, "", tok)
            print "DEF", "-", p[1], tok, "cls", reason
          }
        }
      }
    }
    function flush_block(  st, txt, out, n, i, p) {
      if (bn == 0) { btype = ""; return }
      drop_scan(bl, bn)
      if (btype == "doc") {
        txt = join_lines(bl, bn)
        if (txt ~ /Python/) {
          st = (txt ~ /[Aa]dapted/) ? "adapted" : "ported"
          n = refs_out(txt, out)
          for (i = 1; i <= n; i++) {
            split(out[i], p, "\036")
            print "REF", p[1], p[2], p[3], st, relpath() "::" rustname
          }
        }
      } else {
        txt = join_lines(bl, bn)
        if (btype == "plain" && txt ~ /Python/ && txt ~ /[Dd]eferred/) {
          n = refs_out(txt, out)
          for (i = 1; i <= n; i++) {
            split(out[i], p, "\036")
            print "DEF", p[1], p[2], p[3], "full", task_note(txt, 1, first_task(txt))
          }
        }
        scan_scope(bl, bn)
      }
      bn = 0
      btype = ""
      rustname = ""
    }
    {
      if (FNR == 1 && bn > 0) flush_block()   # a block at the end of a file
      line = $0
      kind = ""
      if (line ~ /^ *\/\/[!]/) kind = "mod"
      else if (line ~ /^ *\/\/\//) kind = "doc"
      else if (line ~ /^ *\/\//) kind = "plain"
      if (kind != "") {
        if (kind != btype) { flush_block(); btype = kind; bn = 0 }
        bl[++bn] = strip_comment(line)
        next
      }
      if (bn > 0) {
        if (btype == "doc" && line ~ /^ *#\[/) next
        rustname = (btype == "doc") ? item_name(line) : ""
        flush_block()
      }
    }
    END { flush_block() }
  ' "${rs_files[@]}"
}

# ------------------------------------------------------------------- join ----

# join_tables: the union rows, each classified by the Rust records. Prints
# tree(s), file, class, test, status, rust_test, note (tab separated), and the
# Rust references that name no Python test as rows starting with "EXTRA".
join_tables() {
  awk -F'\t' '
    BEGIN { OFS = "\t" }
    FNR == 1 { src++ }
    src == 1 {
      key = $1 SUBSEP $2 SUBSEP $3
      if (!(key in seen)) {
        seen[key] = 1
        keys[++n] = key
        tr[key] = $4
        fb[key] = $5
        byclass[$2 SUBSEP $3] = byclass[$2 SUBSEP $3] key "\037"
        byname[$1 SUBSEP $3] = byname[$1 SUBSEP $3] key "\037"
        nbname[$1 SUBSEP $3]++
      } else {
        tr[key] = tr[key] "|" $4
        if ($5 != fb[key]) diff[key] = 1
      }
      next
    }
    $1 == "REF" {
      key = $2 SUBSEP $3 SUBSEP $4
      if (!(key in seen)) {
        if (nbname[$2 SUBSEP $4] == 1) {
          key = byname[$2 SUBSEP $4]
          sub(/\037.*/, "", key)
          rclass[key] = $3
        } else {
          extra[++u] = "EXTRA\t" $2 "::" $3 "::" $4 "\t" $5 "\t" $6
          next
        }
      }
      if (status_of[key] == "") status_of[key] = $5
      else if (status_of[key] != $5) status_of[key] = "ported"
      if (!(key in rust)) { rust[key] = $6; more[key] = 0 }
      else if (index(rust[key], $6) == 0) {
        more[key]++
        if (rust[key] ~ /\/src\// && $6 ~ /\/tests\//) rust[key] = $6
      }
      next
    }
    $1 == "DEF" {
      if ($5 == "full") mark($2 SUBSEP $3 SUBSEP $4, $6)
      else if ($5 == "cls") {
        m = split(byclass[$3 SUBSEP $4], cl, "\037")
        for (i = 1; i <= m; i++) if (cl[i] != "") mark(cl[i], $6)
      } else if ($5 == "suffix") {
        for (i = 1; i <= n; i++) {
          split(keys[i], kp, SUBSEP)
          if (kp[2] == $3 && kp[3] ~ ($4 "$")) mark(keys[i], $6)
        }
      } else {
        print "error: unknown DEF kind: " $5 > "/dev/stderr"
        err = 1
      }
      next
    }
    function mark(key, note) {
      if (!(key in seen)) return
      deferred[key] = 1
      if (dnote[key] == "" && note != "") dnote[key] = note
    }
    END {
      for (i = 1; i <= u; i++) print extra[i]
      for (i = 1; i <= n; i++) {
        key = keys[i]
        split(key, kp, SUBSEP)
        if (status_of[key] != "") {
          status = status_of[key]
          rt = rust[key]
          if (more[key] > 0) rt = rt " +" more[key]
          note = ""
          if (status == "adapted") note = "adapted"
          if (key in rclass) note = note ((note == "") ? "" : "; ") "rust class " rclass[key]
        } else if (key in deferred) {
          status = "deferred"
          rt = "-"
          note = dnote[key]
        } else {
          status = "missing"
          rt = "-"
          note = ""
        }
        if (key in diff) note = note ((note == "") ? "" : "; ") "trees differ"
        if (note == "") note = "-"
        print tr[key], kp[1], kp[2], kp[3], status, rt, note
      }
      if (err) exit 1
    }
  ' "$WORK/union.tsv" "$WORK/rust.tsv"
}

# ------------------------------------------------------------------ output ----

summarize() {
  local heads="" t h d
  for t in $TREES; do
    h="$(git -C "$BUILDS/basalt-$t" rev-parse --short=9 HEAD 2>&1)"
    case "$h" in '' | *[!0-9a-f]*) h="(no git)" ;; esac
    heads="$heads\`basalt-$t\` $h; "
  done
  echo "# Router parity summary"
  echo
  echo "Generated by \`tools/parity.sh\`. The table is \`docs/parity/router.csv\`:"
  echo "one row per Python router test in the union of the three reference trees"
  echo "(docs/plan.md §1a), classified against the Rust port as ported, adapted,"
  echo "deferred or missing."
  echo
  echo "Reference trees, newest first (where two trees disagree the newest wins);"
  echo "a row whose \`tree(s)\` column lists two or three trees is one behaviour the"
  echo "trees share, and \`trees differ\` in its note means their bodies are not"
  echo "identical:"
  echo
  echo "$heads" | sed 's/; $//'
  echo
  echo "## Status counts"
  echo
  echo "| status | tests |"
  echo "| --- | --- |"
  awk -F, 'NR > 1 { c[$5]++; n++ }
    END {
      split("ported adapted deferred missing", o, " ")
      for (i = 1; i <= 4; i++) printf "| %s | %d |\n", o[i], c[o[i]]
      printf "| **total** | **%d** |\n", n
    }' "$OUT/router.csv"
  echo
  echo "## Per file"
  echo
  echo "| file | ported | adapted | deferred | missing | total |"
  echo "| --- | --- | --- | --- | --- | --- |"
  awk -F, 'NR > 1 { c[$2 "," $5]++; f[$2] = 1 }
    END {
      m = asorti(f, fs)
      for (i = 1; i <= m; i++) {
        p = fs[i]
        printf "| %s | %d | %d | %d | %d | %d |\n", p, c[p ",ported"], c[p ",adapted"],
          c[p ",deferred"], c[p ",missing"],
          c[p ",ported"] + c[p ",adapted"] + c[p ",deferred"] + c[p ",missing"]
      }
    }' "$OUT/router.csv"
  echo
  echo "## Deferred, by the task they wait for"
  echo
  echo "| waits for | tests |"
  echo "| --- | --- |"
  awk -F, 'NR > 1 && $5 == "deferred" {
      split($7, a, "; ")
      t = a[1]
      if (t == "-") t = "(no task named)"
      c[t]++
    }
    END { m = asorti(c, k); for (i = 1; i <= m; i++) printf "| %s | %d |\n", k[i], c[k[i]] }' "$OUT/router.csv"
  echo
  echo "## Rust references naming no Python test"
  echo
  if [ -s "$WORK/extra.tsv" ]; then
    echo "The Rust side names these and no Python test in the union carries that"
    echo "name: a typo in the doc comment, a renamed test, or a file outside the §1a"
    echo "union. Each needs a human (they are not rows of the table)."
    echo
    awk -F'\t' '{ print "- `" $2 "` (" $4 ")" }' "$WORK/extra.tsv" | sort -u
  else
    echo "none."
  fi
  echo
  echo "## Rows the trees disagree on"
  echo
  d="$(awk -F, 'NR > 1 && $7 ~ /trees differ/' "$OUT/router.csv" | wc -l | tr -d ' ')"
  echo "$d row(s) carry the same test with different bodies in the trees that have it."
  echo "The port follows the newest tree; re-check those rows when the trees move."
}

summarize_stdout() {
  echo "== parity table: $OUT/router.csv"
  awk -F, 'NR > 1 { c[$5]++; c2[$2 "," $5]++; f[$2] = 1; n++ }
    END {
      split("ported adapted deferred missing", o, " ")
      for (i = 1; i <= 4; i++) printf("  %-9s %d\n", o[i], c[o[i]])
      printf("  %-9s %d\n", "total", n)
      m = asorti(f, fs)
      for (i = 1; i <= m; i++) {
        printf("  %s", fs[i])
        for (j = 1; j <= 4; j++) printf(" %s %d", substr(o[j], 1, 4), c2[fs[i] "," o[j]])
        printf("\n")
      }
    }' "$OUT/router.csv"
  if [ -s "$WORK/extra.tsv" ]; then
    echo "  rust refs naming no python test: $(awk -F'\t' '{ print $2 }' "$WORK/extra.tsv" | sort -u | wc -l | tr -d ' ')"
  fi
}

generate() {
  mkdir -p "$OUT" || return 1
  order_trees || return 1
  build_union || return 1
  emit_rust >"$WORK/rust.tsv" || return 1
  join_tables >"$WORK/joined.tsv" || return 1
  awk -F'\t' '$1 == "EXTRA"' "$WORK/joined.tsv" >"$WORK/extra.tsv"
  awk -F'\t' '$1 != "EXTRA"' "$WORK/joined.tsv" |
    sort -t "$TAB" -k2,2 -k3,3 -k4,4 >"$WORK/rows.tsv" || return 1
  {
    echo "tree(s),file,class,test,status,rust_test,note"
    awk -F'\t' '{ print $1 "," $2 "," $3 "," $4 "," $5 "," $6 "," $7 }' "$WORK/rows.tsv"
  } >"$OUT/router.csv" || return 1
  summarize >"$OUT/summary.md" || return 1
  summarize_stdout
}

# ---------------------------------------------------------------- self-test --

# The fixture: two fake python test files in two fake trees (one body differs,
# one class and one test are out of scope) and two fake rust files carrying every
# documented doc-line form. The expected table is written next to it and diffed.
self_test() {
  local fx="$ROOT/logs/tmp/parity-fixture"
  rm -rf "$fx" || return 1
  mkdir -p "$fx/builds/basalt-alpha/serve/tests" "$fx/builds/basalt-beta/serve/tests" \
    "$fx/repo/crates/faket/tests" "$fx/repo/crates/faket/src" "$fx/out" || return 1

  cat >"$fx/builds/basalt-alpha/serve/tests/test_server.py" <<'PY'
class SharingTheGpu:
    def test_ported_plain(self):
        pass

    def test_ported_backticked(self):
        pass

    def test_adapted_inline(self):
        pass

    def test_adapted_following(self):
        pass

    def test_deferred_bullet(self):
        pass

    def test_deferred_colon_cont(self):
        pass

    def test_deferred_colon_cont_two(self):
        pass

    def test_deferred_elided(self):
        pass

    def test_deferred_elided_again(self):
        pass

    def test_dropped_reason(self):
        pass

    def test_missing(self):
        pass

class RestartWindow:
    def test_deferred_plain_comment(self):
        pass

    def test_dropped_full_ref(self):
        pass

class NotInScope:
    def test_excluded_by_class_filter(self):
        pass
PY
  {
    sed -n '1,3p' "$fx/builds/basalt-alpha/serve/tests/test_server.py"
    echo "        # the beta tree changed only this body"
    sed -n '4,$p' "$fx/builds/basalt-alpha/serve/tests/test_server.py"
  } >"$fx/builds/basalt-beta/serve/tests/test_server.py"

  cat >"$fx/builds/basalt-alpha/serve/tests/test_parallel.py" <<'PY'
class ParallelService:
    def test_the_same_session_lands_in_the_same_slot(self):
        pass

    def test_a_per_request_id_is_not_a_session(self):
        pass

    def test_x_session_conversations_1_pins_session_to_one_slot(self):
        pass

    def test_opencode_and_custom_session_headers_take_precedence(self):
        pass

    def test_the_engine_tokenizes_the_text_once_and_the_prompt_is_freed(self):
        pass

class SessionAffinity:
    def test_a_repeated_session_takes_its_own_slot(self):
        pass
PY
  cp "$fx/builds/basalt-alpha/serve/tests/test_parallel.py" \
    "$fx/builds/basalt-beta/serve/tests/test_parallel.py"

  cat >"$fx/repo/crates/faket/tests/alpha.rs" <<'RS'
//! The fake core tests: what is ported here and what waits for another task.
//!
//! Python: `serve/tests/test_server.py` classes `SharingTheGpu` and `RestartWindow`.
//!
//! ## Deferred, with the reason
//!
//! - `SharingTheGpu::test_deferred_bullet`: the drain that answers it is task
//!   5e's, so the core cannot reply yet.
//! - `SharingTheGpu::test_deferred_colon_cont` and `::test_deferred_colon_cont_two`:
//!   both need the failed batch, which is F1's (task 9b).
//! - `SharingTheGpu::test_deferred_elided` and `..._elided_again`: both need the
//!   failed batch, which is F1's again (task 9b).
//! - `serve/tests/test_parallel.py::ParallelService::test_x_session_conversations_1_pins_session_to_one_slot`:
//!   the pinning flag is the engine's (task 13).

/// Python: tests/test_server.py::SharingTheGpu::test_ported_plain
#[test]
fn plain_one() {}

/// Python: `serve/tests/test_server.py::SharingTheGpu::test_ported_backticked`
/// (`basalt-beta`).
#[test]
fn backticked_one() {}

/// Python: adapted: `tests/test_server.py::SharingTheGpu::test_adapted_inline`
#[tokio::test]
async fn adapted_inline_one() {}

/// Python: tests/test_server.py::SharingTheGpu::test_adapted_following
/// (adapted: the answer is what the core gives, phase 2).
#[test]
fn adapted_following_one() {}

/// Python dropped: `SharingTheGpu::test_dropped_reason` - the HTTP half belongs to the server, phase 2 owns it
#[test]
fn dropped_reason_item() {}

/// Python dropped: tests/test_server.py::RestartWindow::test_dropped_full_ref - supervision owns it (task 12b)
#[test]
fn dropped_full_ref_item() {}

/// Python: tests/test_server.py::SharingTheGpu::test_no_such_python_test
#[test]
fn a_ref_with_no_python_twin() {}
RS
  cat >"$fx/repo/crates/faket/src/lib.rs" <<'RS'
//! The fake server's HTTP surface: the session-header tests, with the exact
//! Python names on the `/// Python:` lines.

/// Python: tests/test_parallel.py::SessionHead::test_a_per_request_id_is_not_a_session
pub fn per_request_id() {}

// Python: tests/test_server.py::RestartWindow::test_deferred_plain_comment
// - deferred: the restart window is supervision's (task 12b).

/// Python: tests/test_parallel.py::ParallelService::test_the_same_session_lands_in_the_same_slot
pub fn session_slot() {}

// --------------------------------------------------------------------------------
// test_parallel.py's halves this task does not port
// --------------------------------------------------------------------------------
//
// The header list the service keeps, phase 3:
//
// * `ParallelService.test_opencode_and_custom_session_headers_take_precedence` -
//   the `--session-headers` setting of the service, not the affinity rule.
RS

  cat >"$fx/expected.csv" <<'CSV'
tree(s),file,class,test,status,rust_test,note
alpha|beta,test_parallel.py,ParallelService,test_a_per_request_id_is_not_a_session,ported,crates/faket/src/lib.rs::per_request_id,rust class SessionHead
alpha|beta,test_parallel.py,ParallelService,test_opencode_and_custom_session_headers_take_precedence,deferred,-,phase 3
alpha|beta,test_parallel.py,ParallelService,test_the_same_session_lands_in_the_same_slot,ported,crates/faket/src/lib.rs::session_slot,-
alpha|beta,test_parallel.py,ParallelService,test_x_session_conversations_1_pins_session_to_one_slot,deferred,-,task 13
alpha|beta,test_server.py,RestartWindow,test_deferred_plain_comment,deferred,-,task 12b
alpha|beta,test_server.py,RestartWindow,test_dropped_full_ref,deferred,-,supervision owns it (task 12b)
alpha|beta,test_server.py,SharingTheGpu,test_adapted_following,adapted,crates/faket/tests/alpha.rs::adapted_following_one,adapted
alpha|beta,test_server.py,SharingTheGpu,test_adapted_inline,adapted,crates/faket/tests/alpha.rs::adapted_inline_one,adapted
alpha|beta,test_server.py,SharingTheGpu,test_deferred_bullet,deferred,-,task 5e
alpha|beta,test_server.py,SharingTheGpu,test_deferred_colon_cont,deferred,-,task 9b
alpha|beta,test_server.py,SharingTheGpu,test_deferred_colon_cont_two,deferred,-,task 9b
alpha|beta,test_server.py,SharingTheGpu,test_deferred_elided,deferred,-,task 9b
alpha|beta,test_server.py,SharingTheGpu,test_deferred_elided_again,deferred,-,task 9b
alpha|beta,test_server.py,SharingTheGpu,test_dropped_reason,deferred,-,the HTTP half belongs to the server; phase 2 owns it
alpha|beta,test_server.py,SharingTheGpu,test_missing,missing,-,-
alpha|beta,test_server.py,SharingTheGpu,test_ported_backticked,ported,crates/faket/tests/alpha.rs::backticked_one,-
alpha|beta,test_server.py,SharingTheGpu,test_ported_plain,ported,crates/faket/tests/alpha.rs::plain_one,trees differ
CSV

  BUILDS="$fx/builds"
  REPO="$fx/repo"
  OUT="$fx/out"
  TREE_NAMES="alpha beta"
  generate || return 1
  if diff -u "$fx/expected.csv" "$fx/out/router.csv"; then
    echo "self-test: PASS ($(($(wc -l <"$fx/expected.csv") - 1)) fixture rows, all statuses and forms)"
    echo "  (rust refs naming no python test are expected here:"
    awk -F'\t' '{ print "   " $2 }' "$WORK/extra.tsv" 2>&1 | sort -u
    return 0
  fi
  echo "self-test: FAIL"
  return 1
}

if [ "$SELF_TEST" = 1 ]; then
  self_test
  exit $?
fi
generate
