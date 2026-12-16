# MVP cutover: the runbook

Status: READY FOR DRY RUN AND USER READ (RB1, 2026-12-16). The runbook is complete — every step names its
placeholders, and the rollback is the recorded transient-unit command with its readback checks (§2.2, §6.2, §7).
The dry run (§8) runs through the harness `tools/cutover/rb1_dryrun.py`, tested by
`tools/cutover/test_rb1_dryrun.py`. It becomes final once TG1 (the tool gate) has landed and the dry run has
passed on the Flowtilla commit the window will run, and then the user reads it. No real-GPU window has run:
nothing in this file is a window result, and the switch stays the user's decision (plan §10.5).

It is run in the real-GPU window of plan §10.3, against the pass bar ([pass-bar.md](pass-bar.md)). Nothing in
it switches traffic for good: the user decides the switch (plan §10.5).

This file is in a public repository, so it names no host, path, port, card or unit name. Every value marked
`<like this>` is filled in the window's GPU-QUEUE row (kept outside the repository) before the window, and the row is
the copy the window owner works from.

## 1. Roles

| role | who | does |
| --- | --- | --- |
| window owner | the GPU session that runs the GPU queue | books the window, runs every step below, and owns the rollback: on a trigger it rolls back at once, without asking |
| live-router owner | the session that owns the live Python router | provides the rollback command (§2.2), stops the Python at §4.1, and confirms it is back after a rollback |
| runbook owner | lane E | keeps this runbook, the pre-check scripts and the soak load; reads the results |
| the user | | accepts the pass bar before the shadow; decides the switch after the window |

## 2. Before the window

### 2.1 Gates that must already be green

- G1 of the pass bar (the decision shadow) passed, with its report merged.
- The tool gate (TG1) passes against Flowtilla on the fakes.
- The drift log ([drift.md](drift.md)) is checked to the live tree's commit; every **port** row is merged and the
  goldens are re-pinned to it.
- The dry run of this runbook (§8) passed on the Flowtilla commit that the window will run.

### 2.2 Recorded in the GPU-QUEUE row

Read from the running system on the day, never from memory or an older note. The live Python router runs as a
one-off `systemd-run --user` transient unit — not a unit file — so its properties are read from the unit itself
and from the running process, and the row records the commands and the readback checks, not values from memory.

- `<python-start>`: the exact command that starts the live Python router again, as its owner gives it:

  ```
  systemd-run --user --unit=<unit> --collect -p OOMPolicy=continue -p KillMode=mixed \
    -p TimeoutStopUSec=180 --working-directory=<tree> \
    /bin/sh -c "exec bin/basalt serve --config <config> >> <log> 2>&1"
  ```

  The row records `<unit>`, `<tree>` and its commit, the engine binary (`bin/basalt` under `<tree>`),
  `<config>`, `<log>`, and the environment: the unit carries no `Environment=` override, so the process
  inherits the user manager's environment — recorded as read back, never assumed. The readback checks, run on
  the day and compared with the row:

  1. `systemctl --user show <unit> -p ExecStart -p WorkingDirectory -p Environment -p ActiveState -p MainPID`:
     ExecStart is the recorded launch line, WorkingDirectory is `<tree>`, Environment is empty, ActiveState is
     active, MainPID is alive.
  2. The running process's `/proc/<MainPID>/cmdline` is `bin/basalt serve --config <config>` — the shell
     `exec`s into the server, so the command line is the server's, not the shell's — and
     `/proc/<MainPID>/environ` shows the inherited user-manager environment with no extra overrides.
  3. `git -C <tree> rev-parse HEAD` equals the recorded commit, and the process listens on `<port>`.

- `<python-stop>`: `systemctl --user stop <unit>`. Stopping the transient unit stops the router: `KillMode=mixed`
  ends the main process first and then the rest of the unit's group, and `--collect` reaps the unit once it is
  gone. Readback: `systemctl --user is-active <unit>` answers inactive (or no such unit), `/proc/<MainPID>` is
  gone, and `<port>` is free.

- `<flowtilla-start>`: the command that starts Flowtilla: its binary and commit, the same config file, the same
  port `<port>`, its own state paths (§2.3), launched as its own transient unit `<ft-unit>` so it can be stopped
  as one — the same `systemd-run --user --collect` shape as `<python-start>`, with the same three properties
  (`OOMPolicy=continue`, `KillMode=mixed`, `TimeoutStopUSec=180`) and the Flowtilla command after them. The
  readback checks are `<python-start>`'s three, on `<ft-unit>`: ExecStart, WorkingDirectory and Environment from
  `systemctl --user show`, the running process's `/proc/<pid>/cmdline`, and the binary's tree commit.

- `<floor>`: the RAM floor of the live config, in MiB.
- `<cards>`: the cards the live config uses.
- the soak load's counts per kind, for the test plan of §5.1: the row fixes them from the recording (pass bar
  §3).

### 2.3 Shared state

- Flowtilla runs with its own paths for every state file the Python also writes (RAM needs, totals, the
  conversation-cache directories), so a rollback finds the Python's files exactly as it left them. The paths are
  in `<flowtilla-start>`. In particular each Basalt model gets its own conversation-cache directory (a sibling
  of the Python's, never the Python's own): the engine's store deletes block files it does not know, so two engines
  on one directory destroy each other's cache. This holds for every run of Flowtilla while a Python router could
  also run: the canary, the shadow and this window.
- GPU-queue runners that restore servers on their exit (a `trap` that starts the Python router) are frozen for the
  window: no other GPU-queue row runs, and every runner that could fire is listed in the row as checked.

### 2.4 Freeze

From the start of the window to its end: no other GPU-queue job, no change to the live config, no engine build into
the tree the Python runs from. Sessions that use the live port are told when it goes down and when it is back.

## 3. Pre-checks (at the start of the window, Python still live)

Each prints PASS or FAIL; any FAIL ends the window before anything is stopped.

1. **Same models, same placements.** Both parsers read the live config to the same models, the same engines and the
   same placements: the Python's config check and Flowtilla's config check print their model list and placements,
   and the two lists are equal.
2. **Security enforced by Flowtilla.** Against Flowtilla started on a free loopback port over the fakes with the
   live config: a request with no key and with a wrong key is refused; a Host not allowed is refused; a CORS
   preflight from a refused origin gets no allow header; a body over the payload cap is refused.
3. **No stray children.** Flowtilla on the fakes, started and stopped once: no process of its tree is left.
4. **Baselines.** Free GPU memory per card in `<cards>`, `MemAvailable`, and the Python's `/v1/models`, `/slots` and
   `/v1/cards`, saved to the window's log for the comparison at the end. The same step asserts the cards carry no
   stray compute work: every compute process on a card in `<cards>` belongs to the live Python's tree; a stranger
   is a FAIL that ends the window before anything is stopped.
5. **The perf set for the Python, first bracket.** The Python's first three runs of the pass bar's perf set (§2.1
   of the pass bar).

## 4. Switch in

1. The live-router owner runs `<python-stop>` (`systemctl --user stop <unit>`; the readback of §2.2: the unit
   inactive, the pid tree gone, `<port>` free). The window owner waits until the Python's pid tree is gone, and
   every card in `<cards>` shows no compute process and its free memory back at the baseline less what other,
   non-router processes hold. Bound: 120 s; past it, the window owner runs `<python-start>` and ends the window.
2. The window owner runs `<flowtilla-start>` and waits for `/health` to answer 200 with `service` as the tools
   expect. Bound: the longest model load of the live config times two, written in the row.
3. TG1 against the live port: `llm-stats` and `llm-serve` read the same fields as from the Python (pass bar G2).

## 5. In the window

1. The pass bar's G2 checks (§2.2 of the pass bar): one request per cell, a card hold and its release, the RAM
   sampler running. They must pass before the soak.
2. The soak (pass bar G3): 60 minutes of the test plan's load (§5.1), TG1 at its start and at its end, the RAM
   sampler every 5 s, the error budget watched by the window owner.
3. Flowtilla's perf runs (pass bar §2.1): per model, one discarded warm-up run, then three runs, with `/slots`
   checked empty of other requests before each. Then the teardown (§7) and the Python's after bracket.

### 5.1 The test plan: what the soak sends

The pass bar (§3) puts the list here: every request kind the soak may send, and which of them are expected to
fail. The recording fixes the counts per kind in the GPU-QUEUE row before the window; the kinds themselves are
the complete set below, and the soak sends nothing outside it.

| kind | where it comes from | expected to fail |
| --- | --- | --- |
| OpenAI `/v1/chat/completions`, streamed and not | the recording, replayed at its recorded pace | none |
| OpenAI `/v1/completions`, streamed and not | the recording, replayed at its recorded pace | none |
| Anthropic `/v1/messages` and `/v1/messages/count_tokens` | the recording, replayed at its recorded pace | none |
| Responses `/v1/responses` | the recording, replayed at its recorded pace | none |
| the soak's fixed set: 20 streamed chat requests at concurrency 2 | the runbook's own set, every 10 minutes, never perf-set requests | none |

- **Expected failures: none.** A recorded request the Python itself answered 5xx (kept per pass bar §1.1) is
  listed in the row with its kind and count as an expected failure; every other 5xx is a budget breach and a
  rollback trigger (§6.1).
- **Left out by the pass bar (§3):** recorded admin and router calls — `/v1/load`, `/v1/unload`, `/load`,
  `/unload`, `/models/load`, `/models/unload`, `/sleep`, `/wake`, `POST` and `DELETE` on `/v1/cards` — never
  enter the soak load: G2's checks and the scripted rows cover them, and replaying them against live engines
  would reload models at random.
- The perf set (pass bar §2.1) is never part of the soak load.

## 6. Rollback

### 6.1 Triggers

Any one ends the window at once and starts the teardown (§7); the window owner acts without asking:

- a 5xx to a request the test plan does not expect to fail;
- a stream cut without its terminator;
- a card hold still shown 10 s after its release answered (a stuck hold);
- `MemAvailable` under `<floor>` in any sample;
- a tool gate (TG1) check failing;
- an engine restart the test load did not cause;
- Flowtilla not answering `/health` for 30 s;
- any other row of the pass bar's error budget breached.

### 6.2 The rollback command

The rollback is: teardown (§7), then `<python-start>` — the recorded `systemd-run` launch line, with its readback
checks of §2.2 — then the checks of §7 step 3. Nothing in the Python tree changes during the window (plan
§10.3), so the Python comes back exactly as it was.

## 7. Teardown (at the end of the window, or on a trigger)

1. **In-flight streams.** Stop sending new load. Streams in flight get 120 s to finish; then they are cut and
   counted.
2. **Flowtilla ends its engines.** Stop Flowtilla's unit (`systemctl --user stop <ft-unit>`; the readback: the
   unit inactive). It ends its engines itself (its stop order); the window
   owner waits until Flowtilla's pid tree is gone, every card in `<cards>` has no compute process and its free
   memory is back at the baseline of §3.4, and `MemAvailable` is back within 5% of its baseline. Bound: 120 s; past
   it, the leftover processes of Flowtilla's tree are killed by pid (never by name pattern) and that is reported as
   a failure.
3. **The Python comes back.** `<python-start>`; then `/health`, `/v1/models` equal to the baseline, one chat
   request per model, and `llm-stats` reading it. The live-router owner confirms. If the window reached §5.2, the
   Python's second bracket of three perf-set runs follows (pass bar §2.1). The window owner announces that
   the port is back and unfreezes the runners.

A runner script that runs these steps puts §7 in a `trap` on EXIT, INT and TERM and is launched detached (its own
session, no terminal), so the Python comes back even if the session that started it stops.

## 8. The dry run (before the window, on the fakes)

The runbook's spine — the switch, the forced rollback and the Python's return — run end to end on one host with
no GPU work. The dry run is run through the harness, on the commit under test: from the repository root of the
Flowtilla commit the window will run,

```
python3 tools/cutover/rb1_dryrun.py --flowtilla target/release/flowtilla --soak-secs 300
```

`--flowtilla` names the release build (default `target/release/flowtilla`); the log records the binary and the
commit, so the dry run is run again whenever the commit moves. `--json` prints the same steps as one
machine-readable document; `--state-dir` moves the scratch off the default (under the repository's ignored
`logs/`). The harness builds nothing, touches no card, and prints no request body and no key. A SIGINT or
SIGTERM ends it through the same cleanup and exits non-zero.

- the "live" Python is the reference server in mock mode on a free loopback port (`--basalt-ref <tree>`, or the
  environment's `BASALT_REF`), run on the tree's own venv python and started and stopped by the harness;
  without it, the harness's own stdlib stand-in serves the same routes (`/health`, `/v1/models`, `/v1/status`,
  `/v1/cards`, `/slots`, chat completions), and the log says which of the two ran — the stand-in is the dry
  run's default and is fine for it;
- Flowtilla runs over a stdlib fake `openai_child` engine the harness writes into its scratch state dir, on the
  same port after the Python stops; no model file, no GPU;
- the harness's pre-checks (no stray process under it, the port free after the Python stops, the baseline
  `/v1/models` captured), the switch in, a chat, the short soak (`--soak-secs`; 300 s above is the dry run's
  five minutes), one rollback forced by a planted trigger (the fake engine answering 500), the teardown and the
  Python's return run as written: Flowtilla's pid tree gone and no listener, the Python back on the same port,
  `/health` answering, `/v1/models` equal to the baseline, one chat 2xx;
- every step prints PASS or FAIL with its seconds.

The dry run passes when every step printed PASS, the forced rollback brought the Python back with its baseline
`/v1/models`, and no process, port or file of Flowtilla was left. Its log (step, result, duration) goes in the
window's GPU-QUEUE row; the steps' durations set the bounds above where they are written as "the row".

What the harness does not carry stays with the window and is not claimed here: §3.1's comparison against the
live config, §3.2's security checks and TG1, §3.4's GPU figures, the pass bar's perf sets and the error
budget's RAM and card rows. The dry run proves the runbook's shape — the switch, the forced rollback and the
Python's return — on the fakes; it is not a window result.

## 9. After the window

The window owner writes the results (pass or fail per gate, the error budget's counts, the perf figures, the
dry-run and window logs) to the row, and lane E adds the summary to the shadow report: counts and figures only, no
request bodies. The user decides the switch from that.