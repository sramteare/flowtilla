# `tests/data/openai_child` — payload fixtures for the scripted engine fake

Fixtures for `crates/flowtilla-engine/tests/fake_openai/`: one canned HTTP
response per file, replayed by the scripted fake (`tests/fake_openai/fake.rs`)
so the generic OpenAI-compatible child adapter can be tested without a GPU.
Every payload below is **unverified**: it was transcribed from engine docs and
engine code, not recorded off a live server. When a GPU window records the real
payloads, the recorded files replace these and drop their `# unverified:` line
(one recorded file per endpoint, same names).

## File format

One response per file. Header lines first, then one blank line, then the body
bytes exactly as sent, to EOF:

```text
# unverified: from docs/code
# source: <file:line or URL>
status: <code>
header: <Name>: <value>          (zero or more)
                                 <- blank line
<body bytes, to EOF>
```

- The first line is exactly `# unverified: from docs/code` and the second
  starts with `# source: ` until a recorded payload replaces the file.
- `.resp` files carry a whole response; `.sse` files use the same format with
  `header: Content-Type: text/event-stream` and the body is the event stream
  as it goes on the wire: each `data: ...` event followed by a blank line.

## Files

| file | source |
| --- | --- |
| `llama_server/health_loading.resp` | llama.cpp `tools/server/README.md`, `/health` while loading |
| `llama_server/health_ok.resp` | llama.cpp `tools/server/README.md`, `/health` loaded |
| `llama_server/slots.resp` | llama.cpp `tools/server/server-context.cpp`, `server_slot::to_json` |
| `llama_server/slots_disabled.resp` | llama.cpp `tools/server/README.md`, `/slots` with slots disabled |
| `llama_server/metrics.resp` | llama.cpp `tools/server/README.md`, `/metrics`, the `llamacpp:` set |
| `llama_server/models.resp` | llama.cpp `tools/server/README.md`, `/v1/models` |
| `llama_server/chat_stream_ok.sse` | llama.cpp `tools/server/README.md`, `/v1/chat/completions` stream incl. the `timings` usage chunk |
| `llama_server/chat_stream_error_mid.sse` | llama.cpp `tools/server/README.md`, an error event on the stream, no `[DONE]` |
| `vllm/health_ok.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html>, `/health` |
| `vllm/health_dead.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html>, `/health` |
| `vllm/metrics.resp` | <https://docs.vllm.ai/en/latest/design/metrics.html>, the `vllm:` set |
| `vllm/models.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html>, `/v1/models` |
| `vllm/is_sleeping.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html>, `/is_sleeping` with `--enable-sleep-mode` |
| `vllm/chat_stream_ok.sse` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html>, `/v1/chat/completions` stream |
| `vllm/chat_stream_error_mid.sse` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html>, error event then `[DONE]` |
| `sglang/health_starting.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:776` |
| `sglang/health_ok.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:790` |
| `sglang/ready_ok.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:755` |
| `sglang/ready_not.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:757` |
| `sglang/metrics.resp` | sglang `python/sglang/srt/observability/metrics_collector.py:385,391,409,425,1985,1990` |
| `sglang/server_info.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:895`, `python/sglang/srt/entrypoints/server_utils.py:204` |
| `sglang/chat_stream_ok.sse` | sglang `python/sglang/srt/entrypoints/openai/serving_chat.py:2887` |
| `sglang/chat_stream_error_mid.sse` | sglang `python/sglang/srt/entrypoints/openai/serving_base.py:218` then `serving_chat.py:2887` |

Field *values* (ids, token counts, timings) are plausible inventions; field
*sets* and shapes follow the cited sources.
