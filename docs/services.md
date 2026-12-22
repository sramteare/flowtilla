# Router-started services (P6.10, beyond parity)

Python (Basalt v0.10.0) answers 501 for `/v1/embeddings`. Flowtilla can start an embeddings server itself and proxy
the route to it: slice 2a (embeddings; speech-to-text follows as slice 2b).

- Turn it on with `"services": true` and `"co-resident": true` in `"server"` (the router refuses `--services`
  without `--co-resident`). Add `"card-share": true` and a `"vram-budget-mib"` on each model to let a service sit
  beside an LLM on one card when the budgets fit.
- A service is a model entry with `"kind": "embeddings"` on the `openai_child` backend with an inline profile (a
  config cannot name a built-in profile yet: a follow-up).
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
