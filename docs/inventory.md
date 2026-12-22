# Feature inventory: the Python Basalt server (`serve/`)

The reference for Flowtilla, an engine-agnostic Rust router and API server. Read-only survey, taken 2026-12-06.

Trees surveyed (local Basalt checkouts):

- **slots-live**: `basalt-slots-live/serve/` at `ccf8e80fb`, the live router tree. It is the baseline: every `file:line` below is in this tree unless a row says otherwise.
- **card-choice**: `basalt-card-choice/serve/` at `9cf54085b` (router plan step 5). It has a newer card-hold state machine and drops refused shape placements. It has no `--outside-mib` flag.
- **ram-room**: `basalt-ram-room/serve/` at `612bd0dd3` (plan step 2). It has the RAM guard and saved RAM needs. It predates shapes, `/v1/cards` and `--outside-mib`.

Rows marked **[card-choice]** or **[ram-room]** exist only in that tree, at its own line numbers.

Since the plan review of 2026-12-07 the plan's reference pin is **basalt-live-main** at `0db0a4faa` (plan §1a): the live
tree on :8000, which has card choice and shapes and the RAM room and guard on top of `ccf8e80fb`. This survey was not
redone against it. Drift known so far: `--max-running` defaults to 1 there (43d6991cc), and `/health` answers a
`service` field (row below). Re-check the rows a task uses against the pin.

Scope is exactly one of (the two `beyond` tags only in §11):

- **core**: needed for any engine (routing, API, config, scheduling).
- **basalt**: only meaningful for the Basalt engine (its stdin protocol, pack format, CUDA checkpoint sleep, expert caches, DSpark, engine flags).
- **ui/ops**: web UI, monitor, logs, telemetry, console lines.
- **beyond** / **beyond/engine**: not in the Python; plan §5 phase 6 (beyond parity). `beyond/engine` needs an engine
  change that lands in the engine's own repository first (plan §1).

---

## 1. HTTP routes

`request_path` (handler.py:111) strips the query and trailing `/`, and maps the `/v1/v1` aliases. GET dispatch is at handler.py:464 and POST dispatch at handler.py:618.

| item | where | what it does | scope |
|---|---|---|---|
| `OPTIONS *` | handler.py:411 | CORS preflight: 204, no key check, CORS headers only for `/v1/*` and a listed origin | core |
| `GET /` | handler.py:551 | stats page `web/index.html` | ui/ops |
| `GET /web/<file>` | handler.py:480 | static assets (css/js/png/svg) from `serve/web`, no subdirs | ui/ops |
| `GET /fonts/<file>.woff2` | handler.py:466 | bundled fonts | ui/ops |
| `GET /api-monitor` | `serve/handler.py::Handler.do_GET` | shell `index.html` (in v0.10.0 there is no separate `monitor.html`; one shell serves both `/` and `/api-monitor`), no key needed (inert without data) | ui/ops |
| `GET /api/monitor[?id=]` | handler.py:505 | monitor records of every model, or one request by id (404 if unknown) | ui/ops |
| `POST /api/monitor/clear` | handler.py:630 | clear the monitor rings (own-page, JSON, control body) | ui/ops |
| `GET /metrics[?model=&format=]` | handler.py:514 | JSON metrics of the shown or named model; Prometheus text when Accept/`format` asks (`wants_prometheus`) | ui/ops |
| `GET /api/logs?after=&limit=` | handler.py:542, 1014 | log ring lines after an id (first call 300 lines, max 500) | ui/ops |
| `GET /api/logs/stream` | handler.py:545 | SSE log tail (`stream_logs`) | ui/ops |
| `GET /api/state/stream` | handler.py:548 | SSE UI state frames (`util/ui_state.py`, at most 8 clients) | ui/ops |
| `GET /health`, `/api/health` | handler.py:558 | `status`, `max_context`, `model`, `images`, `api_key`, `loaded`, `loading`, `percent`, `swap`; 503 + Retry-After while registering. Also `service: "basalt"` (handler.py:561, 567 in basalt-live-main; missed by this survey): `llm-stats` picks its parser from it (plan §10, tool gate) | core |
| `GET /status` | handler.py:568 | the shown model's live status dict (busy, elapsed, tok/s); needs the key | core |
| `GET /v1/status` | handler.py:599 | `Service.v1_status()` (service.py:1247) + `models`, `swap`, `startup` | core |
| `GET /v1/models`, `/models` | handler.py:585 | every configured model; both `data` (OpenAI) and `models` (newer Codex) keys | core |
| `GET /v1/models/{id}`, `/models/{id}` | handler.py:590, 1053 | one row, or OpenAI's `model_not_found` 404 | core |
| `GET /props[?model=]` | handler.py:593, 928 | llama.cpp props: `default_generation_settings` (n_ctx, params), `total_slots`, `model_alias`, `chat_template`, `modalities`, `models_autoload`, `is_sleeping`, `chat_template_caps`, `model_path`, `build_info`, `basalt.capabilities` | core |
| `GET /slots[?model=]` | handler.py:596, 879 | llama.cpp slot rows; with co-resident, every loaded resident and replica tagged `resident`, `cards`, `gpu_mode` | core |
| `GET /v1/cards` | handler.py:604 | `router.card_state()`: per card `free_mib`, `reserved_by`, `residents` | core |
| `POST /v1/cards` | handler.py:761, router.py:843 | `{"reserve":[..],"holder":..,"pid"?}` or `{"release":[..]}`: 200 ok, 202 pending, 409 stuck/held | core |
| `POST /v1/cards` extra statuses **[card-choice]** | handler.py:772 | adds `held_pid`, `failed`, `released` (409), `reserved_by` in the refusal, release by `holder` | core |
| `GET /api/extra/version` | handler.py:583 | KoboldCpp version probe (`{"result":"KoboldCpp","version":"1.122.1-basalt-raw"}`) | core |
| `POST /v1/chat/completions` | handler.py:807, 1070 | OpenAI Chat Completions, SSE or JSON | core |
| `POST /v1/completions` | handler.py:809, 1360 | OpenAI legacy completions: raw prompt, `suffix` infill, `echo` | core |
| `POST /v1/messages` | handler.py:818, 1570 | Anthropic Messages, SSE events or JSON | core |
| `POST /v1/messages/count_tokens` | handler.py:820, 1563 | Anthropic token count (renders and tokenizes, no run) | core |
| `/v1/v1/messages`, `/v1/v1/messages/count_tokens` | handler.py:99 | aliases for clients whose base URL already ends in `/v1` | core |
| `POST /v1/responses` | handler.py:805, 1119 | OpenAI Responses, stateless | core |
| `POST /v1/responses/{id}...` | handler.py:666 | 404 `not_found`: nothing stored (covers retrieve and `/cancel`) | core |
| `POST /api/v1/generate` | handler.py:811, 1462 | KoboldCpp sync generate | core |
| `POST /api/extra/generate/stream` | handler.py:811, 1462 | KoboldCpp SSE generate (`token` events, then the final `text`) | core |
| `POST /api/extra/tokencount` | handler.py:813 | KoboldCpp token count of `prompt` | core |
| `POST /tokenize` | handler.py:822, 1534 | llama.cpp: `content` (+`parse_special`) -> `tokens` | core |
| `POST /detokenize` | handler.py:824, 1544 | llama.cpp: `tokens` -> `content` | core |
| `POST /apply-template` | handler.py:826, 1555 | llama.cpp: render the chat template for `messages`/`tools`/effort; no generation | core |
| `POST /load` | handler.py:640 | load the shown model ahead of a request (takes a turn) | core |
| `POST /unload` | handler.py:632 | unload the shown model between requests; 409 when busy | core |
| `POST /v1/load`, `/models/load` | handler.py:670 | load a named model (`{"model"}`): waits its turn, places it, loads; returns `v1_status` | core |
| `POST /v1/unload`, `/models/unload` | handler.py:670 | unload a named model (or evict its parked copy); 409 `model_busy` when busy | core |
| `POST /sleep`, `/wake` | handler.py:658, router.py:698 | external owner takes or returns the GPU (empty JSON body): 200 asleep/awake, 409 busy, 501 unsupported, 503 | basalt |
| `POST /v1/vram` | handler.py:751, router.py:826 | resize the engine's VRAM reserve (`reserve_mib`, null = the start value): 200, or 202 pending | basalt |
| `POST /v1/trace` | handler.py:774, router.py:839 | flight-recorder dump (`--trace-ring`): 200 path, 504 timeout, 409 | basalt |
| `POST /v1/answer_now` | handler.py:742, live.py:43 | end a running request's thinking now (`request_id`, or the session) | core |
| `POST /api/pricing` | handler.py:702 | set the 4 `cost_*_per_million` prices of the shown model; returns totals with cost | ui/ops |
| `POST /api/totals-reset` | handler.py:728 | move the totals file to `.prev.json` and start the counts again | ui/ops |
| GET on a POST-only path | handler.py:50, 607 | 405 with `Allow: POST` (connectivity probes) | core |
| unimplemented OpenAI families | handler.py:58, 1063 | `/v1/assistants`, `audio`, `batches`, `chatkit`, `containers`, `conversations`, `embeddings`, `evals`, `files`, `fine-tunes`, `fine_tuning`, `images`, `moderations`, `organization`, `realtime`, `skills`, `threads`, `uploads`, `vector_stores`, `videos`, `webhooks`: 501 `unsupported_endpoint` | core |
| unknown `/v1/*` POST | handler.py:832 | OpenAI-shaped 404 `unknown_url` | core |
| unknown model | handler.py:1040 | 404 in the called API's shape (Anthropic `not_found_error`, else `model_not_found`) | core |
| single-model fallback | handler.py:791 | with one model, any non-empty unknown name is served by it; the reply names the served model | core |
| `X-Request-Id` header | handler.py:193 | every chat response carries its request id (exposed through CORS) | core |
| HTTP server | handler.py:1620 | ThreadingHTTPServer, HTTP/1.0 (SSE ends on close), backlog 256, Nagle off, IPv6 bind, Windows exclusive bind | core |

## 2. CLI flags (config.py `build_parser`, config.py:723)

No flags are added outside `build_parser`. Unknown `--flag[=v]` words pass to the engine as typed (config.py:63).

| item | where | what it does (default) | scope |
|---|---|---|---|
| `--mock-engine` | config.py:726 | scripted engine, no GPU or model (off) | core |
| `--script TEXT` (append) | config.py:763 | mock engine answers, in turn (a greeting) | core |
| `--tokenizer DIR` | config.py:773 | mock engine tokenizer (`pack/full/tokenizer`, else bytes) | core |
| `--model FILE` | config.py:728 | `.basalt` pack: engine, tokenizer, sampling, vision come from it (none) | basalt |
| `--engine-bin` | config.py:729 | hidden, set by `basalt serve` | basalt |
| `--alias NAME` | config.py:730 | model name the API reports (the name in the file) | core |
| `--max-running N` | config.py:731 | concurrent requests 1..64, passed as the engine flag (the model's most) | core |
| `--kv-pool / --no-kv-pool` | config.py:736 | slots share one growing KV pool vs fixed KV per slot (on) | basalt |
| `--config FILE` | config.py:740 | JSON config v2 (none) | core |
| `--vision off\|dynamic\|cpu\|GPU` | config.py:745 | image input mode; a GPU number runs the encoder sidecar there (off) | basalt |
| `--image-url-host HOST[:PORT]` (append) | config.py:749 | http(s) image hosts allowed for remote clients ([]) | core |
| `--image-dir DIR` (append) | config.py:753 | file dirs allowed for remote clients ([]) | core |
| `--image-remote-only` | config.py:756 | treat local requests as remote too (off) | core |
| `--host` | config.py:760 | bind address (127.0.0.1) | core |
| `--port` | config.py:766 | TCP port (8080) | core |
| `--gpu` | config.py:767 | cards: `0`, `0,1` (first is main), `all` (GPU 0) | core |
| `--gpu-mode peer\|split\|tensor\|pool` | config.py:769 | how cards cooperate; `pool` = one replica per card (none) | core (peer/split/tensor are basalt semantics) |
| `--gpu-share 3,1` | config.py:771 | relative card shares (by mode) | basalt |
| `--open` | config.py:775 | open the page when ready (off) | ui/ops |
| `--fit-max-tokens` | config.py:776 | clamp max_tokens to the room left instead of a 400 (off) | core |
| `--grammar / --no-grammar` | config.py:778 | grammar-enforce tool calls and JSON formats (on) | core |
| `--more-samplers on\|off` | config.py:781 | allow tfs/typical/top_a/xtc/dynatemp/smoothing (off, CLI only) | core |
| `--gbnf-grammar on\|off` | config.py:784 | allow request `grammar` / `grammar_schema` (off, CLI only) | core |
| `--api-key` | config.py:788 | require a key (""; CLI only) | core |
| `--api-key-file FILE` | config.py:791 | key from the first line of a file ("") | core |
| `--allowed-host NAME` (append) | config.py:794 | extra Host names; `*` turns the check off ([]) | core |
| `--cors-origin ORIGIN` (append) | config.py:796 | web origins allowed on `/v1/*`; `*` allowed ([]) | core |
| `--session-headers NAMES` | config.py:798 | headers put first in the session-id lookup ("") | core |
| `--max-payload-mib` | config.py:800 | request body limit, 413 above (256) | core |
| `--debug` | config.py:802 | per-request lines, raw model text, engine gap warnings and trace ring (off) | ui/ops |
| `--request-lines` | config.py:804 | echo each request's DONE summary on stdout (off) | ui/ops |
| `--lazy` | config.py:806 | start unloaded, load on the first request; drops a sidecar encoder (off) | core |
| `--idle-unload S` | config.py:807 | unload after S idle seconds (none) | core |
| `--model-cache-mib MIB` | config.py:809 | park switched-away models in RAM up to MIB, LRU (0 = off; Linux) | basalt (CUDA checkpoint) |
| `--co-resident` | config.py:813 | a model whose cards are free loads beside the loaded ones (off) | core |
| `--outside-mib MIB` | config.py:816 | a foreign process holding more than MIB on a card takes that card (4096; 0 = off) | core |
| `--idle-sleep S` | config.py:820 | sleep (VRAM freed, RAM kept) after S idle (none; Linux) | basalt |
| sampling defaults `--temperature --top-p --top-k --min-p --presence-penalty --frequency-penalty --repetition-penalty --penalty-last-n --seed --tfs --typical --top-a --xtc-threshold --xtc-probability --dynatemp-min --dynatemp-max --dynatemp-exponent --smoothing-factor --smoothing-curve` | config.py:824-845 | defaults for requests that omit the field, over the model file's (none) | core |
| `--min-free-vram-mib` | config.py:846 | load an unloaded model only with this much free VRAM, else 503 (none) | core |
| `--reasoning-effort none..max` | config.py:848 | default effort (template decides) | core |
| `--reasoning-budget-tokens N` | config.py:851 | default thinking budget (none) | core |
| `--thinking-loop-tokens N` | config.py:855 | end thinking when one token repeats N times (256; 0 = never) | core |
| `--force-call-on-reopen` | config.py:858 | block-thinking models: force a call when a second thinking block opens (off) | core |
| `--video-max-tokens N` | config.py:862 | one video's token budget, 64..262144 (the model's, else 12288) | core |
| `--answer-room auto\|N` | config.py:867 | output tokens kept for closing the thinking and the answer (auto) | core |
| `--totals-file PATH\|none` | config.py:871 | persistent token counts (`<config>.totals[.model].json`) | ui/ops |
| `--totals-reset` | config.py:875 | reset the totals at start (off) | ui/ops |
| `--cost-in / --cost-out` | config.py:877, 879 | USD per million in/out (0) | ui/ops |
| `--cost-cache-write / --cost-cache-hit` | config.py:881, 883 | USD per million new or reused input (= cost-in) | ui/ops |
| engine pass-through flags | config.py:63, 450 | validated against `<engine> --list-flags` (config.py:36): `--max-context`, `--conversation-cache-mib`, `--conversation-cache-disk-mib`, `--conversation-cache-dir`, `--vram-reserve-mib`, `--ram-reserve-mib`, `--pool-workers`, `--gap-warnings`, `--trace-ring`, `--trace-gap-ms`, `--control-vector-layer-range a b`, ... | basalt |
| flags the server adds to the engine | config.py:54, server.py:404 | `--grammar on`, `--more-samplers on`, `--kv-pool off`, `--max-running N`, and with `--debug` `--gap-warnings` + `--trace-ring` | basalt |

## 3. JSON config keys (`--config`, version 2)

| item | where | what it does | scope |
|---|---|---|---|
| `version` | config.py:21, 250 | must be 2 (missing = 2); a v1 file is refused with a migration hint (`tools/migrations/config_v1_to_v2.py`) | core |
| top-level keys | config.py:271 | only `version`, `server`, `engine`, `models` | core |
| `server` {...} | config.py:296 | server options without dashes; a model option or an engine flag here is refused | core |
| `engine` {...} | config.py:307 | MODEL_OPTIONS shared by every model, plus engine flags (true = switch, false = off, list = several values); a flag a model lacks is skipped for that model (`a.skipped`) | core (engine flags: basalt) |
| `models` [ {...} ] | config.py:318 | at least one entry; each needs `model` | core |
| entry `model` | config.py:321 | model file path, relative to the config file | core |
| entry `alias` | config.py:24 | API name; two entries with the same alias are refused (server.py:483) | core |
| ENTRY_OPTIONS | config.py:24 | `model`, `alias` (entry only, not under `engine`) | core |
| MODEL_OPTIONS | config.py:25 | `gpu`, `gpu-mode`, `gpu-share`, `vision`, `max-running`, `kv-pool`, `idle-sleep`, `idle-unload`, `min-free-vram-mib`, `fit-max-tokens`, `grammar`, `reasoning-effort`, `reasoning-budget-tokens`, `thinking-loop-tokens`, `answer-room`, `temperature`, `top-p`, `top-k`, `min-p`, `presence-penalty`, `frequency-penalty`, `repetition-penalty`, `penalty-last-n`, `seed`, `video-max-tokens` | core |
| entry engine flags | config.py:332 | any other key: the entry's own engine flags; one the engine lacks stops that model | basalt |
| entry `placements` [ {...} ] | config.py:204, 329 | cards in order of preference; each item may give only PLACEMENT_OPTIONS; needs `co-resident`; no `gpu`/`gpu-mode`/`gpu-share` beside it (entry, `engine` or CLI) | core |
| PLACEMENT_OPTIONS | config.py:30 | `gpu`, `gpu-mode`, `gpu-share`, `vision` | core |
| placement shapes `gpu: "any"` / `"all"` | config.py:31, 180 | `any` = one placement per card (router picks); `all` = every card (needs `gpu-mode: split` over 2+); no `gpu-share` or vision GPU with a shape | core |
| `gpu-mode: pool` in a placement | config.py:204 | refused: a placement loads one set of cards | core |
| placement groups | config.py:115, 393 | a shape's expanded placements share a group; round-robin within the group | core |
| shape drop **[card-choice]** | config.py:206, server.py:316 | a shape placement the engine refuses is dropped with a warning; the entry stays while one passes (`from_shape`) | core |
| `gpu`/`gpu-share` as a list | config.py:142 | `[0,1]` written as `0,1` | core |
| path keys | config.py:22 | `model`, `tokenizer`, `image-dir` are relative to the config file | core |
| refused: any `api-key*` key | config.py:291 | in any section | core |
| refused: `engine-bin` | config.py:299 | set by `basalt serve` | basalt |
| refused: `--model`/`--alias` with `--config` | config.py:357 | on the command line | core |
| precedence | config.py:350-410 | command line > model entry > `engine` > defaults; repeatable CLI options replace the file's | core |
| ENGINE_VALUE_FORMS | config.py:80 | multi-value engine flags (`control-vector-layer-range`: [start, end]) | basalt |
| conversation folder clash | server.py:483 | two models may not share `conversation-cache-dir` | basalt |
| totals file clash | server.py:712 | two models may not share a totals file | ui/ops |
| model-file sampling defaults | config.py:599, engine/modelfile.py:20 | GGUF `general.sampling.*` -> request defaults; `experimental_speed_projection` bool | basalt (GGUF keys are generic) |
| `chat_protocol` / `arch` from the pack | models/__init__.py:8, engine/modelfile.py:111 | picks the dialect | basalt |
| `anthropic_thinking: on_request` | service.py:254 | knob in Service (`anthropic_think_unasked`), not wired to config in this tree | core |

## 4. Request features per API

### 4a. Shared by every generation API

| item | where | what it does | scope |
|---|---|---|---|
| `model` | handler.py:785 | routes by alias, file name or served names (router.py:523); optional on raw/tokenizer routes | core |
| `stream` | handler.py:1087 etc. | SSE; keep-alive comments while queued (10 s) and in quiet stretches | core |
| sampling keys | config.py:522 | `temperature`, `top_p`, `min_p`, `top_k`, presence, frequency and repetition penalties, `penalty_last_n` (<=4096), `seed`; checked, 400 before streaming | core |
| horde samplers | config.py:547 | `tfs`, `typical`, `top_a`, `xtc_threshold`, `xtc_probability`, `dynatemp_min/max/exponent`, `smoothing_factor/curve`; need `--more-samplers on` | core |
| refused samplers | config.py:577 | `mirostat` > 0, non-default `samplers_order`; `rep_pen_slope` warned and ignored | core |
| greedy drops default penalties | service.py:64, 343 | temperature 0 takes no default penalty | core |
| `relaxed_drafting` | config.py:574, engine/process.py:1023 | false or 0..1: looser speculative acceptance | basalt |
| `experimental_speed_projection` | engine/process.py:1038 | projection on or off per request | basalt |
| `stop` / `stop_sequences` | util/text.py:79 | stop strings (OpenAI max count; Anthropic list); cut from the answer, not across tools or thinking | core |
| `grammar` (GBNF) / `grammar_schema` | handler.py:1288 | the request's own grammar on any API (`--gbnf-grammar on`); not with tools | core |
| `reasoning_budget_tokens` / `thinking_budget_tokens` / `reasoning_budget` / `thinking.budget_tokens` | service.py:320 | thinking budget; at the budget a wrap-up closes the thinking | core |
| answer room | service.py:355-397 | output kept for closing the thinking and the answer (`--answer-room`) | core |
| thinking-loop guard | service.py:1978 | one token repeated N times in the thinking ends it | core |
| `session_id` field / session headers | handler.py:172-184 | `x-opencode-session-id`, `x-opencode-session`, `x-llm-flow-id`, `x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id` (+ `--session-headers` first), then body `session_id` | core |
| `x-session-conversations: 1` | handler.py:186 | pin the session to its own slot | core |
| `x-client-request-id` | handler.py:199 | client id for answer-now lookups | core |
| max tokens 0 / -1 / null | handler.py:121 | the rest of the context | core |
| context overflow | prompt.py:16-30, service.py:1547 | 400 `context_length_exceeded`-style; `--fit-max-tokens` shortens instead | core |
| images | frontend.py:94, engine/image_source.py | parts `image_url`/`input_image`/`image`: data:, http(s) or local paths (local clients only), 32 MiB, EXIF orientation | core (encoding: basalt) |
| video | frontend.py:95-96 | parts `video_url`/`input_video`/`video` with `fps`, `max_frames`; FFmpeg; 1 GiB | core (encoding: basalt) |
| documents | api/documents.py | Anthropic `document`, Chat `file`, Responses `input_file`: PDF text (page images for scans), docx/pptx/xlsx, plain text; 64 MiB, 600 pages, cached | core |
| literal control tags in text | frontend.py:247-545 | `<think>`, vision and tool tags in user text kept as text (private-use marks) | core |
| late system messages | frontend.py:548 | a system message after the first turn becomes a user turn | core |
| stable tool order | frontend.py:574 | tool list order kept stable across turns for prefix caching | core |
| tool results order | frontend.py:631 | tool results reordered to match the calls | core |
| answer-now registration | handler.py:199 | each request is registered under its id for `/v1/answer_now` | core |

### 4b. OpenAI Chat Completions (`_openai`, handler.py:1070; `openai_to_messages`, frontend.py:669)

| item | where | what it does | scope |
|---|---|---|---|
| `messages` | frontend.py:672 | roles; `developer` -> system; `tool_call_id`; assistant `reasoning_content`; `tool_calls` (string or object arguments) | core |
| `tools` (function) | frontend.py:707 | the function definitions | core |
| `tool_choice` | frontend.py:970, 997 | auto/none/required/named (also flat and `namespace` forms); forced by writing the call opening | core |
| `response_format` | api/structured.py:5 | text / json_object / json_schema (name, schema with an object root, strict, local `$ref` only); grammar-enforced | core |
| `strict: true` | api/grammar.py:19 | forces the grammar even with `--no-grammar` | core |
| `n` | api/openai.py:26 | only 1 | core |
| `stream_options.include_usage` | api/openai.py:34 | a final usage chunk | core |
| `return_progress` | api/openai.py:17, 88 | streams `prompt_progress` chunks while the prompt is read (llama.cpp) | core |
| `logprobs`, `top_logprobs` (0..20) | api/logprobs.py:18 | per-token logprobs for content, reasoning and tool calls | core |
| `logit_bias` | api/logit_bias.py:11 | {token: -100..100}; a batch engine needs the `slot_bias` capability | core |
| `max_completion_tokens` / `max_tokens` | handler.py:1080 | output cap | core |
| `reasoning_effort`, `reasoning.effort`, `reasoning.enabled`, `enable_thinking` | frontend.py:709-735 | thinking level or off; levels none/minimal/low/medium/high/xhigh/max or 1-100 | core |
| `chat_template_kwargs` (`reasoning_effort`, `enable_thinking`, `thinking`, `preserve_reasoning`) | frontend.py:714 | llama.cpp/vLLM style template switches | core |
| `reasoning_budget` (llama.cpp) | frontend.py:129 | 0 = off, -1 = max, N = budget | core |
| output | api/openai.py:58-163 | `reasoning_content` deltas, streamed `tool_calls`, `finish_reason` stop/length/tool_calls, `usage` with `cached_tokens`, llama.cpp `timings` | core |

### 4c. OpenAI completions (`_completions`, handler.py:1360)

| item | where | what it does | scope |
|---|---|---|---|
| `prompt` (string or a list of one) | handler.py:1367 | raw text, no template | core |
| `suffix`, `echo` | handler.py:1377 | infill and echo of prompt/suffix | core |
| `stop`, `n`, sampling, `grammar*`, `logit_bias` | handler.py:1381-1390 | as shared; `stop_reason` in the choice | core |

### 4d. Anthropic Messages (`_anthropic`, handler.py:1570; `anthropic_to_messages`, frontend.py:765)

| item | where | what it does | scope |
|---|---|---|---|
| `system` (string or blocks) | frontend.py:769 | system turn; Claude Code billing stamp pinned for cache stability (frontend.py:741) | core |
| content blocks | frontend.py:789 | `text`, image, video, `document`, `thinking`, `tool_use`, `tool_result` | core |
| `tools` (`input_schema`) | frontend.py:812 | function tools | core |
| `tool_choice` auto/any/none/tool | frontend.py:970 | forced calls | core |
| `thinking` {type, budget_tokens} | frontend.py:816 | off, or a level from the budget; unasked = template default | core |
| `output_config.effort` | frontend.py:817 | thinking level | core |
| `output_config.format` / `output_format` | api/structured.py:42 | JSON schema structured output | core |
| `stop_sequences`, `max_tokens`, sampling, `logprobs` | handler.py:1573-1587 | as shared (logprobs is a Basalt extra) | core |
| `count_tokens` | handler.py:1563 | `input_tokens` | core |
| output | api/anthropic.py:13 | `thinking` blocks (empty `signature`), `text`, `tool_use`, `stop_reason`, `stop_sequence`, usage; `event: error` mid-stream | core |

### 4e. OpenAI Responses (api/responses.py, handler.py:1119-1286)

| item | where | what it does | scope |
|---|---|---|---|
| `input`, `instructions` | api/responses.py:160 | items to messages; leading instructions/developer merged into one system | core |
| refused: `previous_response_id`, `conversation`, `background`, `prompt` | api/responses.py:366 | stateless (400 `unsupported_parameter`); `store: true` is accepted | core |
| `tools` function/namespace/custom | api/responses.py:274 | hosted tools dropped with a one-time warning (handler.py:1244) | core |
| `tool_choice`, `parallel_tool_calls` (echoed) | api/responses.py:426 | as Chat | core |
| `text.format` | api/responses.py:343 | structured output | core |
| `reasoning.effort` | api/responses.py:398 | thinking level | core |
| `max_output_tokens` | api/responses.py:381 | a positive cap | core |
| `include`: `reasoning.encrypted_content`, `message.output_text.logprobs`; `top_logprobs` | api/responses.py:388 | opaque reasoning round-trip; logprobs | core |
| reasoning input | api/responses.py:109 | `reasoning_text` or our `encrypted_content` back in input | core |
| `metadata`, `temperature`, `top_p` | api/responses.py | echoed or used | core |
| errors | api/responses.py:46 | Responses error body; `response.failed` after the stream starts | core |

### 4f. KoboldCpp and llama.cpp raw

| item | where | what it does | scope |
|---|---|---|---|
| `prompt`, `max_length` | handler.py:1469 | raw generate | core |
| `rep_pen`, `rep_pen_range` (0 = window max), `sampler_seed`, `dynatemp_range` | handler.py:1338 | Kobold names mapped | core |
| `stop_sequence`, `trim_stop` | handler.py:1476 | stops, and whether the stop text is kept | core |
| `sampler_order` / `samplers_order` | handler.py:1352 | only the default order | core |
| `/tokenize` `parse_special`; `/detokenize` `tokens` | handler.py:1534 | tokenizer access | core |

## 5. Model families / dialects (`serve/models/`)

`dialect_for` (models/__init__.py:84) picks the dialect by pack architecture and chat protocol. The `Dialect` base class (models/__init__.py:18) holds the stop texts, reasoning close and wrap-up, image and video pads, effort mapping, `forced_opening`, `caps` and the literal tags.

All rows are basalt scope. The Flowtilla equivalent is chat templates and parsers per model family, which is core work, but these Python implementations are tied to Basalt packs.

| item | where | what it provides | scope |
|---|---|---|---|
| Qwen (3.5 / Flash-Next / dense) | models/qwen.py:10 | Jinja template; `<think>` reasoning; `<tool_call><function=N><parameter=P>` calls; `<\|vision_start\|><\|image_pad\|>`, `<\|video_pad\|>` with timestamps; effort as a trailing system turn; grammar bans thinking when off | basalt |
| Qwen4-35B-A3B | models/qwen4.py:43, qwen4_encoding.py | Python encoder (vendored, no Jinja); compact `<think>`; `<tool_call>`; strict literals (text never becomes control tokens); video budget 12288; picked by `tokenizer.chat_protocol=qwen4` or its pre-tokenizer | basalt |
| DeepSeek-V4.1 | models/deepseek41.py:237, deepseek41_encoding.py | vendored Python encoder; `<think>`; DSML `<｜DSML｜ calls>/invoke/parameter` calls; numeric effort 1-100; in-engine vision; a forced call ends the reply | basalt |
| Gemma 4 | models/gemma4.py:388 | Jinja via its own renderer; `<\|channel>thought ... <channel\|>` reasoning; `<\|tool_call>call:NAME{k:v}<tool_call\|>` with `<\|"\|>` strings; thinking switch, no levels; `<\|image\|>`; in-engine vision | basalt |
| ERNIE 5.5 Flash | models/ernie55.py:356 | Python renderer (Baidu encoding); `<ernie:think>`; `<ernie:tool_call><invoke><parameter>` XML; `parallel_tool_calls`; a forced call ends the reply | basalt |
| GLM-5.3-Flash (glm5next) | models/glm5next.py:218 | Jinja; `<think>`; `<tool_call>NAME<arg_key>..<arg_value>..` calls; role tokens; stops `<\|endoftext\|>`, `<\|user\|>`, `<\|observation\|>`; image and video pads | basalt |
| Hy4-flash | models/hy4flash.py:251 | Jinja with a token suffix read from the template; `<think>`; `<tool_calls><tool_call>NAME<arg_key>..`; `no_think` effort; hy_image/hy_video tags; in-engine vision | basalt |
| Inkling 2 | models/inkling2.py:604 | Jinja; reply in blocks (`<\|message_model\|>`, `<\|content_thinking\|>`, `<\|content_text\|>`, `<\|content_invoke_tool_json\|>`); thinks in blocks; minimal and none effort; thinking ban after a forced close; in-engine vision | basalt |
| mock / no arch | models/__init__.py:107 | plain Qwen template (`serve/chat_template.jinja`) | core |
| generic output parser | frontend.py:846-1405 | `<tool_call>` parsing, typed parameter decode against the schema, hold-back of partial tags, quoted-tag handling | core |
| `chat_template_caps` | models/*.py caps | llama.cpp `/props` capability flags per dialect | core |

## 6. Router and lifecycle

| item | where | what it does | scope |
|---|---|---|---|
| one-at-a-time swap router | router.py:1-14, 1117 | queue head decides the next model; swap when running turns finish; a loaded model takes its whole queued batch; a failed load fails only that batch | core |
| turn admission (no co-resident) | router.py:615 | the current model goes at once only when nothing waits | core |
| co-resident | router.py:605, 1076 | residents serve at once unless a queued non-resident model shares a card | core |
| load beside | router.py:1091 | the first queued model that shares no card loads without draining | core |
| swap / drain | router.py:1201 | park or end the old models (`swap_out`), then start or wake the new one; swap console lines | core |
| placements and picking | router.py:332, 405 | first group with a free candidate; most free VRAM in 8 GiB steps; ties by round-robin; else the least-loaded candidate, whose residents drain | core |
| placement hold-until-loaded | router.py:332, 421 | the chosen placement stands until load, failure or unload; the console says why it was chosen | core |
| round-robin pointer | router.py:324, 435 | moves past a placement only after it loaded | core |
| card holds (reservations) | router.py:145, 843-988 | `CardHold` stand-in model; reserve drains conflicting residents and parked copies; pid-bound holds reaped when the pid exits (50 ms beat); release, including partial release | core |
| hold state machine **[card-choice]** | card-choice router.py:51 | booked -> draining -> resident -> released/reaped/failed; all-or-nothing reserve; release by holder; pid checks; worker backoff on repeated errors | core |
| outside processes | router.py:244-296 | NVML per-card processes not started by the router, over `--outside-mib`, make that card unusable | core |
| nowhere to load | router.py:993 | instant `GpuBusy` naming every held card instead of waiting | core |
| pools (`gpu-mode pool`) | server.py:149-185, router.py:1035 | one single-GPU replica per card; own log, conversation dir and CUDA view per replica | core |
| replica affinity | router.py:1035 | session key (blake2b, LRU 1024) else prompt-prefix match (16 prefixes, 4 KiB each), unless the preferred replica has 2+ more in flight than the least busy | core |
| pool metrics merge | router.py:579 | per-replica rows; summed tok/s and queue | ui/ops |
| model registry / lazy start | startup.py:51, server.py:667 | listen first; models register in the background; requests wait up to 60 s then 503 Retry-After 5 | core |
| preload first model | server.py:772 | the first entry loads at start unless `--lazy` | core |
| `--lazy` | server.py:399, 772 | start unloaded | core |
| restart on death | service.py:461-520 | a dead engine is restarted by the next request (2 tries on a swap); death note logged | core |
| min-free-VRAM wait | service.py:493 | wait up to 15 s for free VRAM, else 503 naming the holders | core |
| `before_load` hook | service.py:481 | shell command before a load (attribute only, not wired to config) | core |
| idle unload | service.py:942, 977 | timer thread unloads after `idle_unload_s` | core |
| idle sleep | service.py:824, 922 | checkpoint the engine's GPU state to RAM; the next request wakes it; RAM margin check | basalt |
| external sleep/wake | router.py:698 | `/sleep` hands the GPU to an outside owner; all turns refused until `/wake` | basalt |
| model cache (parking) | router.py:1275, parking.py:11 | switched-away models parked asleep in RAM up to a budget, LRU eviction; wake instead of load | basalt |
| RAM floor guard | router.py:1361, server.py:521 | every 2 s, end the LRU parked model when available RAM < max(`ram-reserve-mib`) + 1 GiB | basalt (the floor idea is core) |
| RAM guard before loads **[ram-room]** | ram-room router.py:1077 | end parked models until a weights load's RAM need fits; else `RamShort` (503, retry later) | core |
| measured RAM needs **[ram-room]** | ram-room router.py:94-220, server.py:619 | per (pack, size, cards, flag hash) the most RAM measured, saved in `ram-needs.json`; the first load only logs an estimate (pack minus card VRAM) | core |
| RAM floor with the cache off **[ram-room]** | ram-room server.py:506, 754 | the floor applies to every load | core |
| VRAM reserve | service.py:528-656 | `POST /v1/vram`; queued while a request runs; reapplied after restart | basalt |
| answer now | live.py:41 | close the thinking at the next clean point; states queued/prompt/thinking/answering/finished; 1024 finished ids kept | core |
| sessions -> slots | engine/process.py:1932 | slot choice: own slot whose conversation the prompt continues, unowned, shared head, LRU; `pin_session` | core (match source: basalt PMATCH) |
| FCFS slot admission | engine/slots.py | no request passes an older one | core |
| KV pool preemption | service.py:1088, 1238 | preempted slots wait in RAM; shown in slots and the scheduler | basalt |
| client disconnect | handler.py:368 | poll the socket every 0.5 s; cancel the run; a queued client gives up its turn | core |
| queue keep-alive | handler.py:332, service.py:69 | SSE `: keep-alive` every 10 s while queued | core |
| body timeout | handler.py:96 | 60 s per read, then 408 | core |
| shutdown | server.py:800, router.py:671 | SIGTERM acts like Ctrl+C; waiting requests fail; engines get QUIT; a second Ctrl+C kills | core |
| lifeline | engine/lifeline.py | the engine dies with the server (PDEATHSIG / job object) | core |
| engine protocol | engine/process.py:1-40 | stdin/stdout GEN/GENT/BGEN/SGEN, PMATCH, VRAM, TRACE, ENC, QUIT | basalt |
| engine flag probe and gpu plan | config.py:36, server.py:238 | `--list-flags`, `--gpu-plan`, all models checked in parallel | basalt |
| mock engine | engine/mock.py | scripted engine for tests and clients | core |

## 7. Caches

| item | where | what it does | scope |
|---|---|---|---|
| conversation cache (RAM) | engine flag `--conversation-cache-mib`; `CONV` lines (engine/process.py:9, 90) | the engine parks idle conversations' KV; parked/bytes/evictions/refused counts | basalt |
| conversation cache (disk) | `--conversation-cache-disk-mib`, `--conversation-cache-dir` | spill to disk; spilled at QUIT on a swap | basalt |
| per-replica / per-model dirs | server.py:167, 483 | pool replicas get `dir/gpu-N`; models may not share a dir | core |
| model parking | parking.py, router.py:1275 | whole engines asleep in RAM (see 6) | basalt |
| prefix reuse in slots | engine/process.py:1867-1982 | held prompts and PMATCH: a slot whose idle conversation the prompt continues is reused; `cached_tokens`/`reused` reported | core (mechanism basalt) |
| pool prefix affinity | router.py:50, 1035 | route to the replica holding the prefix | core |
| prompt stability helpers | frontend.py:574, 741 | stable tool order, pinned billing stamp, merged instructions: keep the cached prefix | core |
| document parse cache | api/documents.py:30 | 32 entries keyed by bytes | core |
| tokenizer / template lazies | server.py:388, 434 | built on first use | core |

## 8. Telemetry

### 8a. `/metrics` JSON (Service.metrics, service.py:1153; Router.metrics, router.py:579)

| item | where | what it does | scope |
|---|---|---|---|
| `engine` | service.py:1189 | model, max_context, the engine INFO words, `spill`, `expert_total` | ui/ops |
| `live` | service.py:1179 | `state` (loading/reading/generating/unloaded/asleep/idle), `load` {kind, percent, gib}, `queued`, `slots` {total, active, queue_depth}, `queue`, `prompt_tokens`, `generated`, `elapsed_s`, `tok_s`, `phase`, `prefill_tok_s_mean` | ui/ops |
| `requests` | service.py:2263 | the last 12: id, path, slot, time, duration_s, finish, prompt_tokens, reused, output_tokens, prompt_ms, decode_tok_s, hit_rate, pcie_share, ssd_share, drafts offered/accepted, ttft_s, draft_len | ui/ops |
| `best` | service.py:1222 | best decode (256+ output tokens) and prefill (4096+ read tokens) per engine generation | ui/ops |
| `totals` | service.py:1162, totals.py:122 | since, requests, prompt, reused, written, prompt_ms, decode_ms, the 4 prices, `cost_usd` | ui/ops |
| `experts_map`, `gaps` | engine/console.py | XMAP expert homes; XGAP decode gaps | basalt |
| `conversation` | service.py:1206 | CONV figures | basalt |
| `hardware`, `hardware_static`, `history` | util/telemetry.py | per GPU util/mem/temp/power/PCIe/throttle, CPU, RAM, disk read; 60 s series | ui/ops |
| `slots` (optional) | service.py:1052 | slot rows: id, n_ctx, state (idle/preempted/...), api, model, tok_s, generated, max_tokens, accept_pos, hit | ui/ops |
| router additions | router.py:579-603 | `models`, `swap` {from, to, phase, elapsed_s, waiting}, `startup`, `replicas`, router queue rows | ui/ops |
| `/v1/models` row | service.py:109, router.py:550 | status loaded/loading/unloaded/failed (error)/starting, `asleep`, `meta.n_ctx`, modalities, `parked_mib` | core |

### 8b. Prometheus (prometheus.py, text 0.0.4, label `model_name`)

| item | where | what it does | scope |
|---|---|---|---|
| `basalt_requests_running`, `basalt_requests_waiting` | prometheus.py:186 | gauges | core |
| `basalt_prompt_tokens_total`, `basalt_generation_tokens_total`, `basalt_prefix_cache_hit_tokens_total`, `basalt_prefix_cache_query_tokens_total` | prometheus.py:192 | counters | core |
| `basalt_requests_finished_total{finished_reason}` | prometheus.py:199 | counter | core |
| `basalt_draft_tokens_total`, `basalt_draft_tokens_accepted_total` | prometheus.py:202 | speculative counters | core |
| `basalt_time_to_first_token_seconds`, `basalt_request_duration_seconds`, `basalt_time_per_output_token_seconds` | prometheus.py:208 | histograms | core |
| `basalt_model_state{state}` | prometheus.py:215 | one-hot state | core |
| `basalt_decode_tokens_per_second`, `basalt_prefill_tokens_per_second`, `basalt_max_context_tokens` | prometheus.py:217 | gauges | core |
| `basalt_prompt_seconds_total`, `basalt_decode_seconds_total` | prometheus.py:223 | counters | core |
| `basalt_experts_spilled`, `basalt_experts` | prometheus.py:231 | expert spill gauges | basalt |
| `basalt_conversation_parking_refused_total` | prometheus.py:239 | conversation cache refusals | basalt |
| `basalt_decode_gaps_over_bar_total{cause}`, `basalt_decode_gap_last_ms{slot}`, `basalt_decode_gap_max_ms`, `basalt_engine_decode_busy_seconds_total`, `basalt_engine_decode_tokens_total` | prometheus.py:245 | decode-gap diagnostics | basalt |
| `basalt_gpu_memory_used_bytes`, `basalt_gpu_memory_total_bytes`, `basalt_gpu_utilization_ratio`, `basalt_gpu_temperature_celsius`, `basalt_gpu_power_watts` {gpu,name} | prometheus.py:271 | hardware | ui/ops |
| `basalt_ram_used_bytes`, `basalt_ram_total_bytes` | prometheus.py:282 | host RAM | ui/ops |
| extra in card-choice and ram-room: `basalt_experts_spilled_bytes`, `basalt_expert_lookups_total{tier}`, `basalt_draft_position_offered_total{position}`, `basalt_draft_position_accepted_total{position}`, `basalt_conversation_cache_parked`, `basalt_conversation_cache_bytes`, `basalt_conversation_cache_evictions_total`, `basalt_conversation_cache_restores_total`, `basalt_conversation_cache_restored_tokens_total`, `basalt_conversation_cache_restore_seconds_total`, `basalt_gpu_expert_slots`, `basalt_gpu_memory_part_bytes{part}`, `basalt_ram_part_bytes{part}` **[card-choice, ram-room]** | card-choice prometheus.py:228-356 | per-tier and per-part breakdowns; `Router.prom_snapshot` sums them over pool replicas | basalt |

### 8c. Totals, monitor, logs, console

| item | where | what it does | scope |
|---|---|---|---|
| persistent totals | totals.py:21-106 | JSON per model next to the config; reset moves it to `.prev.json` | ui/ops |
| pricing | totals.py:108 | cache-write and cache-hit split; prices from the CLI win over saved ones | ui/ops |
| request monitor | monitor.py:82 | last 100 requests per model: input, output, reasoning, raw response, tools offered and called (128 KiB per field) | ui/ops |
| log ring | util/logbuf.py:19 | 2000 lines, server and engine sources (`srv`/`eng`), ANSI stripped; engine log file tailed | ui/ops |
| log levels | util/loglevel.py | level from writer markers (`basalt <area>: warning:`, `[server] error:`) | ui/ops |
| engine log rotation | engine/process.py:590 | 10 MiB | ui/ops |
| startup tags | util/console.py:10 | `[server] <label> text`: legend, ready, network, hosts, cors, images, engine, slots, weights, video, parking, totals, warning, kv, placed, disk, model, loaded, starting, ram, auto | ui/ops |
| per-request done line | service.py:2614 | `[server] sN done  pp=T/Cc Xs Rt/s  tg=N Rt/s acc=% dl=  ttft=  end=  hit= pcie= ssd=` | ui/ops |
| live line | service.py:1607 | `[server] live \| sN tg=n/max r t/s \| ... \| total N t/s` | ui/ops |
| `--request-lines` | engine/process.py:759 | `[server] request prompt N cached N output N prompt_read X ms total X ms prefill X tok/s decode X tok/s` (parsed by supervisors) | ui/ops |
| router lines | router.py:432, 1217-1272, 1306-1325 | `X on cards [..] (placement i of n, why)`, `swap A -> B (N waiting)`, `loading X beside ...`, `swap: X ready/woke in S s`, `parked/unparked/not parked ...`, `card N released: holder ...` | ui/ops |
| engine relays | engine/process.py:103-150 | INFO facts, auto-flag relays, load bars (engine/progress.py) | basalt |

## 9. Web UI (`serve/web/`)

| item | where | what it does | scope |
|---|---|---|---|
| stats page | web/index.html, app.js | hero (speed, where the experts live), model list with Load/Unload/state (Asleep, parked), swap and loading states, startup check progress; tabs: Requests, Slots, Hardware, Logs (`app.js:282`); totals and pricing dialog; API-key Connect; live through `/api/state/stream` | ui/ops |
| logs pane | web/logs.js, index.html | All / Warnings filter, jump to latest, ticker (key L) | ui/ops |
| request monitor | web/index.html (shell, serves `/api-monitor` in v0.10.0), monitor.js | request list with filter; input, output, reasoning, tool calls, raw response per request; Clear all; API key field | ui/ops |
| UI state publisher | util/ui_state.py:7 | one bounded frame publisher; redraws on router or registry changes | ui/ops |
| actions used | app.js:659, 701, 745 | `v1/load`, `v1/unload`, `api/pricing`, `api/totals-reset`, `health` | ui/ops |

## 10. Security

| item | where | what it does | scope |
|---|---|---|---|
| API key | handler.py:453, security.py:26-60 | Bearer or `x-api-key`, constant-time compare; empty key refused; key from a file; never in a config file | core |
| routes needing the key | handler.py:464-620 | all POSTs, `/v1/models`, `/metrics`, `/status`, `/props`, `/slots`, `/v1/status`, `/v1/cards`, logs, state, monitor data; public: `/`, `/web`, `/fonts`, `/api-monitor`, `/health`, `/api/extra/version`, OPTIONS | core |
| Host check (DNS rebinding) | handler.py:204, security.py:130-158 | without a key only loopback, bind and `--allowed-host` names; 403 | core |
| foreign page check | handler.py:301, security.py:159 | without a key, a `/v1` or tokenizer POST with a foreign Origin is 403, and must be JSON (415) | core |
| own-page control routes | handler.py:71, 997 | load/unload/sleep/wake/pricing/totals/vram/cards/trace/monitor-clear need JSON and a same-host or trusted Origin | core |
| CORS | handler.py:389 | only `/v1/*`; listed or `*` origins; echoes requested headers (validated); max-age 600; exposes `X-Request-Id` | core |
| payload limits | handler.py:279, 46 | `--max-payload-mib` (256), control bodies 64 KiB, chunked bodies parsed with limits and trailers capped | core |
| image and document sources | engine/image_source.py, security.py:201 | local clients: any path or URL; remote clients: `data:` plus `--image-url-host` (public addresses only) and `--image-dir`; forwarding headers, Origin, Host or Sec-Fetch-Site make a request remote; `--image-remote-only` | core |
| media limits | engine/image_source.py:30, api/documents.py:30 | image 32 MiB, video 1 GiB, 60 s read; document 64 MiB, 600 pages, Office zip-bomb limits | core |
| exposure warnings | server.py:612-639 | bind beyond loopback without a key, `cors *` without a key, Host check off | ui/ops |
| log hygiene | handler.py:136 | untrusted ids stripped and length-capped before printing | core |

## 11. Beyond parity (plan §5 phase 6)

Not in the Python; carried so the phase has a list. The router steps are the old router plan's steps 6-8, summarized
in plan §5 phase 6 and in the table below.

| item | where | what it does | scope |
| --- | --- | --- | --- |
| cold-start split | router plan step 6 | a cold start split across free cards | beyond |
| grow/shrink without reload | router plan step 7 | add or drop cards of a loaded model in place; the KV of the conversations on a card moves or is dropped in a stated order (the cache rule) | beyond |
| non-LLM GPU job kind | router plan step 8 | GPU work that is not an LLM, placed by the same card choice | beyond  - slice 1 done: placed holds (`--placed-holds`, `POST /v1/cards {"place": ...}`); slice 2a done: embeddings services (`--services`, `"kind": "embeddings"`, `POST /v1/embeddings`), beyond parity; slice 2b done: speech-to-text services (`"kind": "asr"`, `POST /v1/audio/transcriptions`, `--audio-max-mib`) |
| streaming handoff without re-encoding | engine change (Basalt PR) | hand a stream between engines without re-encoding the prompt | beyond/engine |
| zero-copy prompt and result transfer | engine change + low-level module | shared-memory or zero-copy transfer on the wire | beyond/engine |
| versioned wire handshake | engine change (Basalt PR) | engine and router agree on a wire version before use | beyond/engine |
| conversation-cache export/import | engine change (Basalt PR) | move a model's conversations with it | beyond/engine |
| engine-reported fit and slot state | engine change (Basalt PR) | the engine says what fits and its slot state instead of the router estimating | beyond/engine |

## Router-related tests (`def test_` counts)

| file | slots-live | card-choice | ram-room |
|---|---|---|---|
| test_router.py | 184 | 217 | 111 |
| test_router_fuzz.py | - | 2 | - |
| test_shape_drop.py | - | 4 | - |
| test_parking.py | 25 | 25 | 46 |
| test_startup.py | 24 | 23 | 23 |
| test_loading.py | 13 | 14 | 13 |
| test_lifecycle.py | 10 | 10 | 10 |
| test_sleep.py | 9 | 9 | 9 |
| test_sleep_control.py | 13 | 13 | 13 |
| test_restart_waiters.py | 11 | 11 | 11 |
| test_stopping.py | 4 | 4 | 4 |
| test_answer_now.py | 11 | 11 | 11 |
| test_queue_keepalive.py | 4 | 4 | 4 |
| test_concurrency.py | 20 | 20 | 20 |
| test_parallel.py | 77 | 77 | 77 |
| test_vram.py | 5 | 5 | 5 |
| test_vram_queue.py | 9 | 9 | 9 |
| test_config.py | 84 | 84 | 70 |
| test_model_name.py | 10 | 10 | 10 |
| test_prometheus.py | 15 | 19 | 19 |
| test_console_figures.py | 12 | 13 | 13 |
| test_console_page.py | 15 | 15 | 15 |
| test_start_lines.py | 3 | 3 | 3 |
| test_sse_streams.py | 9 | 9 | 9 |
| whole suite (all files) | 2028 in 111 files | 2072 in 113 | 1966 in 111 |
