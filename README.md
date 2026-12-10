# Flowtilla

Flowtilla is an engine-agnostic, multi-GPU inference router and API server. It places models of any inference engine
on GPUs (Basalt, llama.cpp's `llama-server`, vLLM, SGLang and others), schedules requests across them, lets other GPU
work hold cards, guards host RAM before every load, and serves the OpenAI, Anthropic and Responses APIs in front of
them. The name is flow + flotilla: requests flowing across a fleet of GPUs.

Status: phase 1 (the router core) is complete on the integration branch; phase 2 (the engine adapters and the OpenAI
API) is in progress. The plan is [docs/plan.md](docs/plan.md); the design notes are [docs/design.md](docs/design.md).
The first code is a port of the router of Basalt's Python front end, with its tests, behaviour for behaviour.

Source: https://github.com/sramteare/flowtilla. License: MIT (see [LICENSE](LICENSE)). Parts are derived from Basalt's `serve/` (MIT); see [NOTICE](NOTICE).

## Running the tests

`tools/check.sh fast` runs the format, lint, dependency and test steps; [docs/checks.md](docs/checks.md) lists every
step and the tools it needs (a missing tool fails its step with the install command, never a silent skip).

Two programs outside Rust are test dependencies, and a test that needs one fails with an install hint when it is
missing, never skips:

- `socat`: the `openai_child` start-up and boot tests launch a `socat` forwarder as a stand-in engine child
  (`apt install socat` or `dnf install socat`).
- `python3` (standard library only): the conformance harness's tests run a small fake server as their target
  (`apt install python3` or `dnf install python3`).
