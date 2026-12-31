# Engine upgrade: promote one model, watch, roll back

Promote one model at a time, one config key at a time. Keep the old
binary in place until the new one has run clean.

## Before

1. EU1 delta report: run `tools/engine_delta` between the current and
   candidate engine and read the report.

   ```
   python3 tools/engine_delta/engine_delta.py \
     --tree <basalt checkout> --old <current rev> --new <candidate rev> \
     --served <dialects we serve> --out <report file>
   ```

   The must-port list (new wire protocol words, moved dialects) must be
   empty or ported before the promotion.
2. EU4 canary PASS on the candidate engine. See
   [`tools/canary/UPGRADE.md`](../../tools/canary/UPGRADE.md):

   ```
   python3 tools/canary/upgrade_canary.py \
     --card <card> --router <router url> --flowtilla <flowtilla binary> \
     --current-engine <current engine binary> \
     --candidate-engine <candidate engine binary> \
     --pack <model pack> --alias <alias> --out <report dir>
   ```

   Do not promote on a FAIL or a SKIP of a check the model relies on.

## Promote one model

1. Copy the new binary alongside the old one. Do not move or delete the
   old binary yet.
2. In the model's live config entry, set the one key:

   ```json
   "engine-bin": "<new engine binary>"
   ```

   That is the whole promotion (EU3, per-model `engine-bin`). Nothing
   else in the config changes.
3. Restart the router.

The EU8 flag probe runs `--list-flags` against the new binary at start
and decides its argv per binary, so no flag list is hand-edited. For a
`0.7.2` -> `0.10.0` move the argv changes are: `--grammar on` is added
when the binary lists `--grammar`; `--more-samplers on` is added when
the model sets more samplers and the binary lists `--more-samplers`;
with `--debug`, `--gap-warnings` and `--trace-ring` are added. A flag
the binary does not list is not sent, and the start says so.

## Watch

Immediately after the restart, watch the promoted model:

```
tools/canary/rollback_alert.sh <router url> <model> <questions file> 1800
```

or, without the alert hook, `python3 tools/canary/rollback_signal.py
--url <router url> --model <model> --watch 10 --timeout 1800`.

Both exit the same way: 1 = a signal (roll back), 2 = the router could
not be read or stopped answering (treat as a failed promotion: check
`systemctl --user status <unit>` and the unit's failure alert, then
roll back), 0 = clean up to the timeout.

`GET /v1/rollback_signals` (also a top-level key of `GET /metrics`)
answers `{"rollback_signals": [...]}`. Two reasons:

- `boot_failed`: the model did not start (the `detail` carries the
  start error). A `boot_failed` row stays while the model retries or
  another replica is up, and clears when a load succeeds; a router
  restart starts with no rows (so after a rollback restart, `[]` plus
  an answering model is the all-clear).
  One case never reaches the signal: the first model in the config is
  loaded at start unless `lazy` is set, and if that load fails the
  server exits with code 1 about 2 s later. Under a systemd unit that
  is a crash/restart loop caught by the unit's own failure alert, and
  the watcher exits 2 (the router stopped answering after good reads).
  So promoting the first model is watched through the unit's state as
  well (`systemctl --user status <unit>`, the unit's failure alert),
  and its rollback is the same one step. Every other model's failed
  start keeps the server up and shows as `boot_failed`.
- `not_understood`: the engine sent lines the router does not
  understand - `detail` counts `malformed` (a known word that did not
  read) and `unknown_word` (a protocol-shaped word the router does not
  know). That is the shape of an engine change that was not ported.

The counters reset with the router restart, so any `not_understood`
seen after a promotion is new: it came from the new binary. Also spot
check that the model answers a request.

## Roll back in one step

Put the entry's `"engine-bin"` back to the old binary (or remove the
key, and the model takes the router's `--engine-bin` fallback), then
restart the router. Confirm `GET /v1/rollback_signals` answers
`{"rollback_signals": []}` and the model answers a request. Never
delete the old binary until the new one has run clean for 24 h.

## Version gate

The engine's version (its `INFO engine=` word, else BUILD.json) picks a
wire profile from the verified ranges in
`crates/flowtilla-engine/src/basalt/wire_profile.rs`: `v07` for versions
below 0.10.0, `v010` for 0.10.x, `v011` for 0.11.x and 0.12.x (the v010
rules; 0.11.0 and later also print a `WAIT` heartbeat, which the reader
must know before such an engine is promoted). A binary newer than every
range (today: 0.13.0 or later) is refused at start: the model does not load and the
router reports `boot_failed` with the gate's message. To run such a
binary anyway, set `"allow-unverified-engine": true` on that one model
only, and only after EU1 and EU4 say the move is safe; it then runs on the
newest profile, marked `unverified`. A binary that reports no version at
all runs on the newest profile with a warning (`fallback`). `/metrics`
shows each model's `wire_profile` - check it after a promotion: the
protocol you expect, `fallback: false`.

On `v07` a PMATCH `:turn` word is malformed (0.7 engines never send it);
`ERR context_kv_room` is accepted on every profile (the live 0.7.2 fork
sends it).

## Wire tap and replay

To capture a transcript of a candidate engine, set `wire-tap` to a
directory on that one model's entry (or under `"engine"` to turn the
tap on for every Basalt model in the file) and restart the router:

```json
"wire-tap": "/path/to/tap"
```

Every engine process of the model then writes
`<dir>/<alias>/<generation>.wire`: one record per line, `# flowtilla
wire tap v1` header first, `> <line>` for stdin writes (a raw prompt
body as `>raw <n>` plus a base64 line), `< <line>` for stdout lines.
The tap is off by default, costs an `Option` check when off, and a
directory it cannot make disables it with one warning - never a
failed request. The `QUIT` the stop ladder writes through
`Supervised::write_quit` is recorded as `> QUIT` at the stop ladder
(the owner's ending path), so a normal unload's transcript ends with
it.

Capture only on a spare card, only with synthetic prompts (the
capture holds real prompts in clear text), and never on the live
router: live traffic is real user conversations. Commit a transcript
under `crates/flowtilla-engine/tests/data/wire/<version>/` only when
its prompts are synthetic and it contains no host paths.

The replay runs with:

```
cargo nextest run -p flowtilla-engine -E 'test(wire) | test(tap)'
```

It replays every committed transcript through the wire reader under
the profile its `INFO engine=` version picks, and fails on any line
the reader does not understand. The fake-engine transcript is
regenerated by the tap itself in
`crates/flowtilla-engine/tests/basalt_wire_tap.rs` and compared with
the committed file; `EU10_GENERATE_CORPUS=1` rewrites that file.

## Rehearsal

`crates/flowtilla-server/tests/eu5_rehearsal.rs` rehearses this
runbook against the real router binary with fake engines: a baseline
that answers, a promotion refused by the version gate, a rollback that
answers again, and a promotion speaking an unknown protocol word.
Run it with:

```
cargo nextest run -p flowtilla-server --test eu5_rehearsal
```
