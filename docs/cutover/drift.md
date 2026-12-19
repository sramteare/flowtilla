# MVP cutover: the drift log

Status: DL1, started 2026-12-10. Kept up to date until the switch (plan §10.1, F5).

The Python reference keeps moving: its `serve/` tree takes about ten commits a day, mostly APIs and dialects.
Flowtilla was ported against one pin, and the shadow (pass bar G1, [pass-bar.md](pass-bar.md)) compares Flowtilla
with the tree that serves live traffic at shadow time. This log names every reference commit since the pin that
touches the API layer, so that when the live tree moves, nothing it changed is found by surprise in the shadow.

## Scope and pins

- **Tracked paths** (plan §10.1): `serve/api/`, `serve/frontend.py`, `serve/models/`. Commits elsewhere in `serve/`
  that change what a client or an engine sees are noted in a second table; the rest of `serve/` (web UI, Windows
  process handling, telemetry history) is not tracked.
- **Pin**: basalt @ 0db0a4faa (`basalt-live-main`, plan §1a), the tree live today. It is upstream c8a5f320b plus the
  router work (card choice, shapes, RAM guard); none of those extra commits touches a tracked path.
- **Upstream base of the pin**: c8a5f320b (2026-12-06). Upstream commits are listed from there.
- **Checked to**: upstream 41f19c6da (2026-12-10). `tools/drift/` lists the commits after this one.

The tool, run against a checkout of the reference:

```
tools/drift/drift.py list  --ref-repo <reference> --from c8a5f320b --to <new commit> [--other]
tools/drift/drift.py check --ref-repo <reference> --from c8a5f320b --to <new commit> --log docs/cutover/drift.md
```

`list` prints the tracked commits as table rows to add (with `--other`, the other `serve/` commits, without those
only in `serve/tests/` or `serve/web/`); `check` exits 1 and names every tracked commit this log does not name.

## The rule

1. The shadow's reference is the live tree, not upstream main. A commit in this log changes nothing for the shadow
   until the live tree takes it, unless its decision is **port ahead** (below).
2. Before the shadow, and whenever the live tree moves to a new commit, the owner of this log:
   1. runs `tools/drift/` from the pin to the new live commit and adds a row below for every commit it lists;
   2. gives each row a decision: **port** (Flowtilla must do the same before the shadow once the live tree has it;
      it becomes a task row in the plan, owned by the lane that owns the files), **port ahead** (Flowtilla does it
      even though the live tree does not have it yet, because it fixes a bug clients hit; the shadow then shows a
      mismatch by design, which goes in the pass bar's register of allowed differences with this row's id), **no
      effect** (with the reason), or **later** (outside the MVP set; a row in `docs/followups.md`). A **port
      ahead** needs the user's word, and every row's decision is settled before G1 of the pass bar starts (the
      pass bar's register is frozen then);
   3. re-pins the goldens (below) once every **port** row is merged.
3. A **port ahead** row changes answers the goldens (made from the live tree) do not have, so the scenarios it
   changes are expected to fail the conformance comparison. Its port lists them by name, with the row id, as
   expected differences pinned by a test (the way the API corpora pin their `rust_differs` cases), and the
   comparison passes when those, and only those, differ. Re-pinning does not wait for port-ahead rows; when the live
   tree later takes the commit, the row becomes a plain **port**, the goldens re-pinned to it show the change, and
   the pins are removed.
4. A row is never deleted. When a port lands, the row gets the PR number.
5. When the live tree is rebuilt on a newer upstream, its own commits (the router work on top of upstream) come back
   as rebased copies. They are matched to the old ones by subject and diff and are not new rows; a local commit that
   changed in the rebase gets a row of its own.

### Re-pinning the goldens

Re-pinning means making every golden and corpus again from the new live tree, never editing one by hand. The tree is
a checkout of the new live commit with its own `.venv` (the generators and the conformance target run its Python).
How each kind finds the tree, and how it stamps the commit:

| kind | made by | gets the tree from | stamp |
| --- | --- | --- | --- |
| conformance goldens | `cargo run -p flowtilla-conformance -- record --target python --reference "<tree> @ <commit>"` | `BASALT_REF` (`conformance/targets.json`) | `_reference` in each `conformance/golden/python/*.json` |
| API corpora (LD1-LD4, LD8), template corpus, wire fixtures | `tools/ld*_fixtures.py`, `tools/template_corpus.py`, `tools/wire_fixtures.py` | `BASALT_REF` | per corpus header |
| engine and model corpora (wire goldens and transcripts, the LA7 shaping corpora, the Jinja and Qwen4-35B-A3B corpora) | the `gen_*.py` next to each corpus under `crates/*/tests/data/` | `--basalt <tree>` | a `basalt_commit` line or key |
| Python-format fixtures | `tools/pyfmt_fixtures.py` | none: it runs Python's own `repr`/`%g` | none |
| the LA4 engine stdin recordings | `crates/flowtilla-engine/tests/basalt_la4/record_python.py <tree>` | its argument | none |
| the fake engine | `tools/extract_fake_engine.sh` (from the tree's `FAKE_BATCH`) | `REF` | none |

Steps: re-make every row of the table above; add the commit as a stamp where a corpus has none; then the whole suite
and the conformance comparison run green on the new goldens, and the diff of the goldens is reviewed against the
drift rows: every changed golden is explained by a row, and every **port** row that changes an answer shows in a
golden.

Source citations in code (`basalt @ 0db0a4faa`, file and lines) keep the commit they were checked against. A citation
whose lines a drift row changed is updated in that row's port.

## Log: tracked paths

Newest first. "Area" is the Flowtilla part that mirrors the changed Python.

| id | commit | date | change (paths) | Flowtilla area | goldens | decision |
| --- | --- | --- | --- | --- | --- | --- |
| DR6 | 76078c1cd (#1795) | 2026-12-09 | a non-strict tool schema without `additionalProperties` is opened (`true`) before its grammar is built, so a model passing an undeclared parameter no longer loops on identical calls; tools are deep-copied in `grammar_spec` (`api/grammar.py`) | tool grammar (LC1, `api/openai` `grammar_spec`, where gdesc also works), and the grammar of the Anthropic and Responses routes that share it | the grammar in engine command streams for tool requests; the LD1/LD1b and LD3 corpora, the LD8 live expectations, the gdesc tests | **port ahead** candidate, for the user to decide before G1: it fixes a live bug class (tool-call loops); otherwise **port** when the live tree takes it |
| DR5 | 4094c68cb | 2026-12-08 | `reasoning.supported_efforts` listed highest first, `none` last (`models/__init__.py`) | `/v1/models` rows | 001-models | **port** with DR4: it changes the tiers' order in 001-models |
| DR4 | 91a79bff4 | 2026-12-07 | `/v1/models` rows gain `context_length` and `reasoning.supported_efforts`, derived from each dialect's effort logic (`models/__init__.py`, also `service.py`, `startup.py`) | `/v1/models` rows; each dialect's effort tiers (LA5 dialect, MF1, MF2) | 001-models | **port** when the live tree takes it: OpenAI-shaped clients read `context_length` |
| DR3 | 6d5289463 | 2026-12-08 | `Dialect.uses_template_source`: the "no chat template in pack" console line is printed for every dialect that reads a Jinja source, not only `qwen` (`models/*.py`, `server.py`) | start-up console line only | none | **no effect**: console lines are not carried (plan §5) and no tool reads them (plan §10.2) |
| DR2 | d2a53006a (#1772) | 2026-12-07 | Responses history: foreign compaction items (`compaction`, `context_compaction`) are skipped; a request with nothing readable left is refused (`api/responses.py`, also `handler.py`) | Responses request half (LD3) | LD3 corpus; a new 09x scenario (080-089 are taken) | **port** when the live tree takes it: Codex traffic is live and sends compaction items |
| DR1 | b9380ccae (#1630) | 2026-12-07 | chat completions usage gains `completion_tokens_details.reasoning_tokens` (`api/openai.py`) | OpenAI usage (LC1); needs `Usage.reasoning_tokens` (IR-2, plan §6) | the usage blocks of 010, 012, 013, 014 | **port** when the live tree takes it, after IR-2 |

## Log: other `serve/` commits a client or an engine can see

Not tracked paths, listed so the re-pin does not miss them. Same columns; "decision" is given when the live tree
moves. Ids number the rows in the order they were added (DX10 on came from the log's review), so they
do not follow the dates.

| id | commit | date | change | Flowtilla area |
| --- | --- | --- | --- | --- |
| DX17 | d744fcb16 | (engine) | a request with `cvec=0` runs without the control vector | Basalt wire keys (LA1) |
| DX16 | 0a6aa26bb | (engine) | the INFO banner carries the real `mtp_max` and `lookup` values | Basalt `Ready` facts and `/metrics` (LA4, LC2) |
| DX15 | 2967ef965 | 2026-12-08 | the prefill rate in `/metrics` drops to 0 during decode | JSON `/metrics` (LC2, TG1) |
| DX14 | 1b8ac6954 | 2026-12-08 | an unauthenticated `/api/monitor` GET is answered once, not twice | security gates (LC3); monitor is phase 4 |
| DX13 | 380e45736 | 2026-12-07 | a refused `/sleep` or `/wake` answers with `reason`, `ram_free_mib`, `state_mib`, `keep_mib` | `/sleep` and `/wake` routes (phase 1, router) |
| DX12 | 49b2c9f08 | 2026-12-07 | a failed wake says so once and reloads at once | router wake path (phase 1) |
| DX11 | 69fa5a204 | 2026-12-07 | a client disconnect cancels at once, without 500 ms polling, so the engine gets its cancel sooner | cancel path (LC1, LA4); engine command timing |
| DX10 | 51e6d49ae, 8aef98275 | 2026-12-07 | `/status` (not `/v1/status`) reports the live request and keeps the service rate while it reads | `/status` (TG1 decides whether it is in the tool gate) |
| DX9 | 72d43c17c (#1994) | 2026-12-09 | a request's thinking block runs at its own temperature | sampling in the engine request (P0a `Sampling`), Basalt wire keys (LA1) |
| DX8 | 8636be73d | 2026-12-08 | opt-in thinking code-block guard, `--thinking-max-codeblocks` | generation logic (LA7) |
| DX7 | 037047cb9 (#1967) | 2026-12-08 | ScriptGuard adaptive unlock, script table and per-request override | generation logic (LA7) |
| DX6 | 243c4ea56 | 2026-12-08 | admit eligible requests behind busy pinned sessions | router scheduling (phase 1) |
| DX5 | 651187983 | 2026-12-08 | held-prefix accounting kept on partial batch-window consumption | Basalt session core (LA3) |
| DX4 | 434428f1b (#1921) | 2026-12-08 | engine-owned image embeddings reused across requests | vision (MV1) |
| DX18 | 13a47dac9 (#1600) | 2026-12-07 | a `merges.txt` with CRLF line ends reads like one with LF | BPE tokenizer (LA5) |
| DX3 | 6b00bf090 | 2026-12-07 | a prompt the KV pool has no room for is a 400 with the pool's reason; the engine reports it on a new `ERR context_kv_room` line | Basalt wire and session (LA1, LA3) and error mapping (LC1, LD5, LD6) |
| DX2 | 8b30118e4 (#1009) | 2026-12-07 | `/v1/models` names each configured model's source | `/v1/models` rows, with DR4 |
| DX1 | e4c59959f | 2026-12-07 | `--health-loading`: `/health` answers 503 with the load while a model loads | `/health` (tool gate, TG1) |

Also seen in the same range, not listed one by one: web UI language and markup work, Windows process fixes, telemetry
history, load-progress lines for the n-gram table, image-preparation logging, decode window counts in request
timings (`timings` is masked by the normalizer), a config's relative paths, and the conversation cache's disk-tier
figures. The engine rows (DX16, DX17) come from outside `serve/` and are listed because the Basalt adapter reads
them. Each is either outside the MVP set (plan §5) or masked by
the pass bar's allowed differences; the tool lists them with the rest when it is run.
