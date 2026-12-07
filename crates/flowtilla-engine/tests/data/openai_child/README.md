# `tests/data/openai_child` — payload fixtures for the scripted engine fake

Fixtures for `crates/flowtilla-engine/tests/fake_openai/`: one canned HTTP
response per file, replayed by the scripted fake (`tests/fake_openai/fake.rs`)
so the generic OpenAI-compatible child adapter can be tested without a GPU.
Every payload below is **unverified**: it was transcribed from engine docs and
engine code, not recorded off a live server. When a GPU window records the real
payloads, the recorded files replace these and drop their `# unverified:` line
(one recorded file per endpoint, same names).

Sources read this round: llama.cpp `~/dev/engines/llama.cpp` @ `b1b770d90`
(`tools/server/*.cpp`), SGLang `~/dev/ref/sglang` @ `30fd0df`. No vLLM source is
on this machine, so vLLM fixtures were not checked against source (see "Not
checked").

## File format

One response per file. Header lines first, then one blank line, then the body
bytes exactly as sent: **the body is the bytes to EOF — a JSON fixture has no
final newline** (llama.cpp `safe_json_to_str`, SGLang `ORJSONResponse` and vLLM
`JSONResponse` send none), a Prometheus-text body (`/metrics`) ends with the
single newline that closes its last sample line, an empty-body response
(`/health`, `/ready`) has no body at all, and a `.sse` body ends with the blank
line that terminates its last event.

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
- All llama.cpp JSON is compact (`safe_json_to_str` = `nlohmann::ordered_json`
  `dump_safe(-1)`): no spaces, no newlines, object keys in **insertion order**
  (ordered_json, not sorted). SGLang `/metrics` and `/health` use FastAPI/uvicorn
  defaults; SGLang chat chunks are pydantic `model_dump_json` (compact) while the
  streaming error uses Python `json.dumps` (default `, `/`: ` spacing).

## Files

| file | source (commit) | facts pinned |
| --- | --- | --- |
| `llama_server/health_loading.resp` | llama.cpp `tools/server/server-http.cpp:401-411` (b1b770d90), `middleware_server_state` | 503 while not ready; body key order is `message, type, code` (literal json, NOT `format_error_response`'s `code,message,type`); `Content-Type: application/json; charset=utf-8`; no final newline |
| `llama_server/health_ok.resp` | llama.cpp `tools/server/server-context.cpp:5778-5790` `get_health` -> `res->ok` (`server-context.cpp:5321-5324`) (b1b770d90) | body `{"status":"ok"}` compact; default content type `application/json; charset=utf-8` (`server-http.h` `server_http_res`); no final newline |
| `llama_server/slots.resp` | llama.cpp `tools/server/server-context.cpp:811-845` `server_slot::to_json`; `server-task.cpp:95-145` `task_params::to_json` (b1b770d90) | slot 0 has a task: `id,n_ctx,speculative,is_processing,id_task,n_prompt_tokens,n_prompt_tokens_processed,n_prompt_tokens_cache,params,next_token,prompt,generated` (non-metrics mode keeps `prompt`+`generated`); slot 1 never had a task: only `id,n_ctx,speculative,is_processing`; compact array; relation `n_prompt_tokens_processed <= n_prompt_tokens` and `n_prompt_tokens_cache <= n_prompt_tokens_processed` |
| `llama_server/slots_disabled.resp` | llama.cpp `tools/server/server-context.cpp:5853-5857` + `server-common.cpp:97-139` `format_error_response` (b1b770d90) | 501 (`ERROR_TYPE_NOT_SUPPORTED`); message verbatim ``This server does not support slots endpoint. Start it with `--slots` ``; body `{"error":{"code","message","type"}}`; no final newline |
| `llama_server/metrics.resp` | llama.cpp `tools/server/server-task.cpp:1568-1662` `to_metrics` (b1b770d90) | `llamacpp:` prefix; HELP/TYPE/order exactly as printed (counters then gauges); includes `prompt_tokens_cached_total` and `n_tokens_max`; `spec_decode_*` counters are printed **unconditionally** (they are in the `counters` vector) — `spec_decode_num_accepted_tokens_per_pos_total` is the only one gated on non-empty data and is omitted here; `prompt_tokens_seconds`/`predicted_tokens_seconds` are **throughput in tok/s** (not seconds/token); `n_decode_total` counts `llama_decode()` calls so `n_decode_total < tokens_predicted_total` here; `n_busy_slots_per_decode ~= tokens_predicted_total / n_decode_total`; `prompt_tokens_seconds ~= prompt_tokens_total / prompt_seconds_total` and `predicted_tokens_seconds ~= tokens_predicted_total / tokens_predicted_seconds_total`; `Content-Type: text/plain; version=0.0.4`; body ends with one newline |
| `llama_server/models.resp` | llama.cpp `tools/server/server-context.cpp:6454` `get_models`; `server-models.cpp:1971-1974` `res_ok` (b1b770d90) | OpenAI model-list shape; default content type `application/json; charset=utf-8`; no final newline |
| `llama_server/chat_stream_ok.sse` | llama.cpp `tools/server/server-context.cpp:5495-5606` (`format_oai_sse`, `server-common.cpp:1827`); `[DONE]` at `:5548` (b1b770d90) | OAI chunk stream: content chunks, a stop chunk (`finish_reason:"stop"`, `usage:null`), a usage/timings chunk, then `data: [DONE]`; self-test pins first event `data: {"id":"chatcmpl-1"` and last `data: [DONE]` |
| `llama_server/chat_stream_error_mid.sse` | llama.cpp `tools/server/server-context.cpp:5582-5586` + `server-common.cpp:1827` `format_oai_sse(json{{"error",res_json}})` (b1b770d90) | mid-stream error event is `data: {"error":{"code","message","type"}}` compact; the loop returns immediately after it, so **no `[DONE]` follows** |
| `llama_server/chat_stream_ping.sse` | llama.cpp `tools/server/server-context.cpp:5568-5572` (b1b770d90) | keep-alive ping is the SSE comment line `:` terminated by a blank line (`:\n\n`); order: content chunk, ping, content chunk, stop chunk, `data: [DONE]` |
| `llama_server/chat_first_error.resp` | llama.cpp `tools/server/server-context.cpp:5483-5485` first-result `res->error` (b1b770d90) | an error on the **first** result is a plain HTTP error response, NOT SSE; HTTP status = the error `code` (500 for `server_error`); body `{"error":{"code","message","type"}}`; no final newline |
| `vllm/health_ok.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html> | 200 when loaded, empty body (**not checked against source** — see below) |
| `vllm/health_dead.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html> | 503 while not loaded, empty body (**not checked**) |
| `vllm/metrics.resp` | <https://docs.vllm.ai/en/latest/design/metrics.html> | `vllm:` set with `model_name` label; body ends with one newline (**not checked**) |
| `vllm/models.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html> | OpenAI model list; no final newline (**not checked**) |
| `vllm/is_sleeping.resp` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html> | `{"is_sleeping":false}` with `--enable-sleep-mode`; no final newline (**not checked**) |
| `vllm/chat_stream_ok.sse` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html> | OAI chunk stream then `[DONE]` (**not checked**) |
| `vllm/chat_stream_error_mid.sse` | <https://docs.vllm.ai/en/latest/serving/online_serving/index.html> | content, error event, then `[DONE]` (**not checked**; self-test pins the shape) |
| `sglang/health_starting.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:776-777` (30fd0df) | `ServerStatus.Starting` -> 503, empty body |
| `sglang/health_ok.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:762-826` (30fd0df) | default path runs a **one-token generation** (`max_new_tokens:1`) because `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` defaults True (`environ.py:413`); 200 after a detokenizer response arrives, so **at least ~1 s** (`asyncio.sleep(1)` per loop); empty body |
| `sglang/health_unhealthy.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:820-840` (30fd0df) | the one-token probe got no response within `HEALTH_CHECK_TIMEOUT = 20` (`http_server.py:243`) -> `ServerStatus.UnHealthy` -> 503, empty body |
| `sglang/health_exiting.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:772-774` (30fd0df) | `gracefully_exit` during shutdown -> 503, empty body |
| `sglang/ready_ok.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:755-759` `ready()` (30fd0df) | `is_ready()` -> 200, empty body |
| `sglang/ready_not.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:755-759` `ready()` (30fd0df) | not `is_ready()` -> 503, empty body |
| `sglang/metrics.resp` | sglang `python/sglang/srt/entrypoints/server_utils.py:61-65` `MultiProcessCollector` (30fd0df); labels `metrics_collector.py:1467-1473` (scheduler) and `:1936-1941` (tokenizer); metrics `:384-428` gauges, `:1984-1993` counters | every sample carries a label set: scheduler gauges carry `model_name,engine_type,tp_rank,pp_rank,moe_ep_rank`; tokenizer counters carry `model_name,engine_type` plus their `is_streaming` label; HELP text is `Multiprocess metric`; a counter's `# TYPE`/`# HELP` name drops `_total` (`sglang:prompt_tokens`) while its sample keeps `_total` (`sglang:prompt_tokens_total`); `Content-Type: text/plain; version=0.0.4; charset=utf-8`; body ends with one newline |
| `sglang/server_info.resp` | sglang `python/sglang/srt/entrypoints/http_server.py:895`, `python/sglang/srt/entrypoints/server_utils.py:204` (30fd0df) | body unchanged this round except stripping the final newline (item 6); source not re-verified |
| `sglang/chat_stream_ok.sse` | sglang `python/sglang/srt/entrypoints/openai/serving_chat.py:3836-3855` content, `:2826-2864` usage chunk, `:2887` `[DONE]` (30fd0df) | **every** content/stop chunk carries `"usage":null` (pydantic `model_dump_json`); the optional final usage chunk (with `stream_options.include_usage`) carries the real usage object; then `data: [DONE]` |
| `sglang/chat_stream_error_mid.sse` | sglang `python/sglang/srt/entrypoints/openai/serving_base.py:218-232` `create_streaming_error_response` then `serving_chat.py:2880-2881`, `:2887` (30fd0df) | content chunks carry `"usage":null`; error event is `json.dumps` so it keeps `, `/`: ` spacing; **`data: [DONE]` does follow** the error event (unlike llama.cpp) |

## Values vs. shapes

Field *values* (ids, token counts, timings, model names) are plausible
inventions; field *sets*, key order, spacing and status codes follow the cited
sources. The numbers in `llama_server/metrics.resp` and `sglang/metrics.resp` are
mutually consistent as stated in the facts column.

## Not checked

- **vLLM fixtures were not checked against source** — there is no vLLM source
  tree on this machine. The only change made to vLLM files this round was
  stripping the final newline from JSON bodies (`is_sleeping`, `models`), which
  item 6 requires regardless. Everything else (metric names, `/health` codes,
  chunk shape, error body) is still doc-only.
- Newer vLLM may **drop the `"object"` key from error bodies** and **add an
  `engine` label to `/metrics`** samples. Neither was verifiable here — re-check
  both against a live vLLM in a GPU window.
- SGLang `/metrics` relies on `prometheus_client`'s multiprocess rendering. The
  HELP text `Multiprocess metric`, the counter `TYPE`/`HELP`-without-`_total`
  rendering, and label ordering within samples follow the stated
  `prometheus_client` behaviour; `prometheus_client` is not installed here, so
  the exact HELP string and sample label order were **not independently
  executed**. The order of metric families in the body is likewise not pinned
  (multiprocess aggregation order is not verified).
- `llama_server/chat_stream_ok.sse` chunk/usage/timings field *sets* were
  transcribed earlier and re-checked only for the `[DONE]`/content-chunk facts
  the self-test pins, not re-derived field-by-field from source this round.
