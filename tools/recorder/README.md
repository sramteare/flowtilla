# tools/recorder: recording, replay and engine transcripts (RC1a)

The MVP cutover's shadow (docs/cutover/shadow.md) and its pass bar (docs/cutover/pass-bar.md) need real traffic.
Nothing records the live router's traffic, and the reference router is not changed (plan §10.3), so recording is an
opt-in proxy in front of the serving port. These tools are Python 3 standard library only.

| tool | does |
| --- | --- |
| `recorder.py proxy` | an opt-in HTTP proxy: forwards every request to the upstream unchanged and writes one record per request |
| `recorder.py expire` | applies the retention rules to a store and exits |
| `replay.py` | sends recorded requests again to a target, with client-side timing per chunk (the perf gate and the soak) |
| `transcribe.py` | replays records through the reference's Python service over `fake_batch.py` and writes the engine command stream of each request |

Flowtilla's own in-server recorder (RC1b) writes the same record format.

## Privacy and retention

Recordings hold prompts and code. They never go into git, and the repository is public.

- The store directory must be outside every git checkout and worktree: `recorder.py` refuses (exit 2) a store whose
  real path, or any parent of it, holds a `.git` entry. There is no default store path.
- The store is mode 0700 and every record file 0600 (opened without following symlinks).
- Files are per UTC day (`YYYY-MM-DD.jsonl`). `--retain-days` (default 14) deletes older day files; `--max-bytes`
  (default 10 GiB) deletes the oldest day files until the store is under the cap, never today's. Both run at start and
  hourly; `recorder.py expire` runs them once. If today's file alone passes the cap, recording stops for the day and
  forwarding goes on.
- `--record-cap` (default 64 MiB) bounds what is recorded of one request or answer; past it the record says
  `"truncated": true` and forwarding goes on whole.
- The values of `authorization`, `proxy-authorization`, `x-api-key`, `api-key`, `cookie` and `set-cookie` are
  recorded as `"<redacted>"`; the proxy forwards the real values.
- Transcripts (`transcribe.py --out`) follow the same rule: refused inside a git checkout.
- Replay results (`replay.py --out`) follow the same rule: refused inside a git checkout or worktree, written mode
  0600, and a symlink at the path is refused rather than followed.
- The shadow report carries counts only (pass bar §1.4).

## Opting a client in

Opting a client in is the user's action: point a client's provider at the proxy's address instead of the serving
port. These tools never change a client's configuration.

```
python3 tools/recorder/recorder.py proxy --listen 127.0.0.1:<free port> --upstream http://127.0.0.1:<serving port> --store <dir outside git>
```

The proxy prints `listening on HOST:PORT` once it serves. It is transparent: headers, authentication and `Host` go
through untouched (hop-by-hop headers aside), and streamed answers are passed on piece by piece as they arrive.
An upstream that fails before answering gets the client a 502 (`--upstream-timeout`, default 600 s: a 504); a client
that disconnects is recorded as such.

## The record format (v1)

One JSON object per line in `<store>/YYYY-MM-DD.jsonl` (the UTC date of the request's start), written when the answer
ends (so a file is in end order, not start order):

| key | value |
| --- | --- |
| `v` | `1` |
| `id` | a random hex id |
| `start` | ISO 8601 UTC with milliseconds, ending `Z` |
| `method`, `path` | the request line; `path` includes the query |
| `req_headers` | `[[name, value], ...]` as received, in order, redacted as above |
| `req_body`, `req_body_b64` | the body as text, or base64 with `req_body_b64: true` when it is not UTF-8 |
| `status` | the status sent to the client (502 or 504 when the proxy answered itself) |
| `resp_headers` | `[[name, value], ...]` as sent, redacted |
| `chunks`, `chunks_b64` | `[[t_ms, piece], ...]`: each piece written to the client, `t_ms` since the request was received; text, or every piece base64 with `chunks_b64: true` when any piece is not UTF-8 on its own |
| `end_ms` | when the answer ended, ms since the request was received |
| `error` | `null`, `"client disconnected"`, or `"upstream: ..."` |
| `truncated` | `true` when `--record-cap` cut the record |

## Replay

```
python3 tools/recorder/replay.py --target http://127.0.0.1:<port> --out <results.jsonl> --store <dir> --date YYYY-MM-DD [options]
```

- `--pace recorded` (default): requests start at their recorded offsets, in start order, never early; `--pace asap`
  with `--concurrency N`.
- `--skip-admin`: leaves out `/v1/load`, `/v1/unload`, `/load`, `/unload`, `/models/load`, `/models/unload`, `/sleep`,
  `/wake` and `POST`/`DELETE` on `/v1/cards` (the soak's rule, pass bar §3).
- `--nonce`: one run id per run, put at the start of the first system text of each OpenAI, Anthropic and Responses
  request, so no prefix cache can hit across runs (pass bar §2.1); each result says whether it was placed.
- `--include-usage`, `--model NAME`, `--timeout S` (bounds the whole request).
- Redacted headers are not sent. `FLOWTILLA_REPLAY_KEY`, if set, is sent as `Authorization: Bearer <key>` and is
  scrubbed from every output.
- A record whose client disconnected is replayed the same way: cut at the recorded byte count.
- With no option that changes it, a body is sent byte-equal to the record.

Results, one JSON line per record: `id`, `path`, `status`, `skipped`, `run`, `nonce`, `t_send_ms`,
`t_first_byte_ms`, `t_end_ms`, `bytes`, `body` (`body_b64`), `chunks` (`[[t_ms, piece], ...]` since the send,
`chunks_b64`), `cut`, `error`. The pass bar's TTFT is the time of the first chunk carrying content or reasoning.

## Engine transcripts

`transcribe.py` gives, for each recorded request, the commands the reference's Python service writes to its engine:
it runs the service in-process over `conformance/fake-engine/fake_batch.py` (through `engine_tee.py`, which records
the engine's stdin) and replays the records one at a time. Run it with the reference checkout's interpreter;
`BASALT_REF` names the checkout and has no default:

```
BASALT_REF=<checkout> $BASALT_REF/.venv/bin/python -I tools/recorder/transcribe.py --records <file.jsonl> --out <transcripts.jsonl>
```

Transcripts, one JSON line per record: `v`, `id`, `path`, `status`, `engine_stdin` (`engine_stdin_b64`), `skipped`
(`"no engine"` for requests that reach no engine), `error`.

## Tests

```
python3 -m unittest discover -s tools/recorder -p 'test_recorder.py'
python3 -m unittest discover -s tools/recorder -p 'test_replay.py'
BASALT_REF=<checkout> python3 -m unittest discover -s tools/recorder -p 'test_transcribe.py'
```

The transcript tests need the reference checkout and are skipped, with a visible reason, without `BASALT_REF`.
