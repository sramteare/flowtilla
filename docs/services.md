# Router-started services (P6.10, beyond parity)

Python (Basalt v0.10.0) answers 501 for `/v1/embeddings`. Flowtilla can start an embeddings server itself and proxy
the route to it: slice 2a (embeddings) and slice 2b (speech-to-text through whisper.cpp's `whisper-server`).

- Turn it on with `"services": true` and `"co-resident": true` in `"server"` (the router refuses `--services`
  without `--co-resident`). Add `"card-share": true` and a `"vram-budget-mib"` on each model to let a service sit
  beside an LLM on one card when the budgets fit.
- A service is a model entry with `"kind": "embeddings"` or `"asr"` on the `openai_child` backend with an inline profile (a
  model entry may now name a built-in `openai_child` profile:
  `llama_server`, `vllm`, `sglang`, `maya`).
- Placement: a free card, a budget fit beside an LLM, or cards whose models are all idle (those are ended). A busy
  LLM is never evicted or held back for a service; a request that finds no card waits until its queue deadline,
  then fails.
- `POST /v1/embeddings {"model": "embed", "input": ...}` is forwarded to the service unchanged (its `model` set to
  the name the child serves); without `"model"`, a server with one service uses it. Chat routes refuse a service's
  name (400).

The example below is `docs/examples/embeddings-service.json`, which a test loads and books:
```json
{
  "version": 2,
  "engine": {"engine-bin": "/opt/basalt/bin/basalt"},
  "server": {"services": true, "co-resident": true, "card-share": true},
  "profiles": [
    {
      "name": "llama_embed",
      "argv": ["llama-server", "--model", "{model_path}", "--port", "{port}", "--alias", "{alias}",
               "--host", "127.0.0.1", "--embedding", "--pooling", "mean", "--no-webui"],
      "env": [["CUDA_DEVICE_ORDER", "PCI_BUS_ID"], ["CUDA_VISIBLE_DEVICES", "{cards}"]],
      "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
      "stop": "signals",
      "caps": {"tools": false, "grammar": false, "logprobs": false, "vision": false,
               "prompt_cache": false, "multi_card": "one"},
      "card_index": "nvml"
    }
  ],
  "models": [
    {"alias": "chat", "model": "/srv/models/chat.basalt", "backend": "basalt", "gpu": 1,
     "vram-budget-mib": 48000},
    {"alias": "embed", "model": "/srv/models/bge-m3-q8_0.gguf", "backend": "openai_child",
     "profile": "llama_embed", "kind": "embeddings", "gpu": 1, "vram-budget-mib": 4000, "idle-unload": 600}
  ]
}
```

## Speech-to-text (slice 2b)

- A model entry with `"kind": "asr"` is a service like an embeddings one (same placement and turn rules).
- `POST /v1/audio/transcriptions` takes an OpenAI-style multipart/form-data body (`file`, `model`, and
  `response_format`, `language`, `prompt`, `temperature` as the child reads them). The `model` field picks the
  asr service (with none, a server with one asr service uses it); the body and its Content-Type, boundary
  included, are forwarded to the child byte for byte, and the child's status, Content-Type and body come back
  unchanged. A chat or embeddings model name is a 400; an unknown name a 404. Other `/v1/audio` paths
  (translations, speech) still answer 501.
- The upload cap is `"audio-max-mib"` in `"server"` (default 100): a larger body is a 413.
- Profile keys: `"service_path"` is the child's route (default `/v1/embeddings` for embeddings, `/inference` for
  asr; whisper-server serves `/inference` unless started with `--inference-path`), and `"service_timeout_s"`
  (1 to 86400, default 600) bounds one forwarded request in place of the engine's stall bound, for both kinds.
- Not checked against a real whisper-server binary (none was built for this change): its `GET /health` answers
  (503 while loading, 200 when ready) and the Content-Type of each `response_format` come from its source, not a
  run. Both are profile settings or passed through, so a difference is a config change.

The example below is `docs/examples/asr-service.json`, which a test loads and books:
```json
{
  "version": 2,
  "engine": {"engine-bin": "/opt/basalt/bin/basalt"},
  "server": {"services": true, "co-resident": true, "card-share": true},
  "profiles": [
    {
      "name": "whisper",
      "argv": ["whisper-server", "-m", "{model_path}", "--host", "127.0.0.1", "--port", "{port}"],
      "env": [["CUDA_DEVICE_ORDER", "PCI_BUS_ID"], ["CUDA_VISIBLE_DEVICES", "{cards}"]],
      "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
      "stop": "signals",
      "caps": {"tools": false, "grammar": false, "logprobs": false, "vision": false,
               "prompt_cache": false, "multi_card": "one"},
      "card_index": "nvml",
      "service_path": "/inference",
      "service_timeout_s": 600
    }
  ],
  "models": [
    {"alias": "chat", "model": "/srv/models/chat.basalt", "backend": "basalt", "gpu": 1,
     "vram-budget-mib": 48000},
    {"alias": "asr", "model": "/srv/models/ggml-large-v3-turbo.bin", "backend": "openai_child",
     "profile": "whisper", "kind": "asr", "gpu": 1, "vram-budget-mib": 3000, "idle-unload": 600}
  ]
}
```
