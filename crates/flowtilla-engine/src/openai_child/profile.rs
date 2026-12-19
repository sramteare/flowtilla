//! The built-in engine profiles as data, and the pure rendering of their
//! `argv`/`env` templates (`docs/design.md` §5.6, `docs/plan.md` §6 LB1).
//!
//! Data, not logic: the four profiles are the JSON files in
//! `crates/flowtilla-engine/profiles/`, embedded with `include_str!` and parsed
//! with [`flowtilla_config::profile::parse_profiles`] — the one parser, no
//! second one here. Rendering replaces every placeholder occurrence in the
//! words with its [`LaunchSpec`] value; it never branches on the engine.
//! Unknown placeholders cannot reach [`render_argv`]/[`render_env`]: P0b
//! refuses every `{...}` that is not one of
//! [`flowtilla_config::profile::PLACEHOLDERS`] at parse time
//! (`flowtilla-config`'s `profile.rs` `check_placeholders`), and a word with a
//! `{` that closes nothing is plain text there and stays plain text here.
//!
//! [`LaunchSpec::cards`] arrive in [`LaunchSpec::card_index`]'s own numbering
//! (NVML, the order nvidia-smi numbers) and render as they are. The three CUDA
//! profiles carry `CUDA_DEVICE_ORDER=PCI_BUS_ID` in their `env` before
//! `CUDA_VISIBLE_DEVICES`: CUDA's default enumeration is fastest-first, so
//! without it the CUDA ordinal need not equal the NVML index and the router's
//! card numbers would address other cards; with `PCI_BUS_ID` CUDA enumerates
//! in PCI-bus order — the NVML enumeration nvidia-smi numbers — so the NVML
//! numbers stay correct as rendered and nothing maps them. `card_index` stays
//! `"nvml"`. Maya needs none of this: its `--gpus` takes nvidia-smi numbers by
//! itself (`maya.py:1467` "GPU numbers as nvidia-smi numbers them").
//!
//! [`LaunchSpec::flags`] is NOT rendered or appended: those words are the
//! router's model-entry words — `--alias`, `--gpu`, `--gpu-share`,
//! `--max-running`, `--temperature` — copied verbatim from the config entry in
//! `flowtilla-config`'s `schema.rs:751` (`flags: entry.argv.clone()`, admitted
//! as entry/model options at `:843-845`). No engine knows them: `vllm serve`
//! exits "unrecognized arguments: --alias", `llama-server` exits on
//! `--max-running`. The model's own engine words ride in
//! [`LaunchSpec::engine_words`] and `render_argv` appends them unrendered after
//! the rendered template, so the model's word wins where a flag repeats
//! (llama.cpp keeps the last occurrence of a repeated flag —
//! `common/arg.cpp:827-841`, see [`render_argv`]).
//!
//! Two launch facts are refused rather than rendered wrong: no cards where
//! `{cards}`/`{n_cards}` appears (an empty `CUDA_VISIBLE_DEVICES` hides every
//! GPU and `--tensor-parallel-size 0`/`--tp-size 0` are refused — see
//! [`NO_CARDS`]), and `{shares}` given with a count other than the cards'.
//! `{shares}` with none given renders every card an equal share `1` (see
//! [`render_shares`]).
//!
//! Every engine line below was read from the engine's source:
//! llama.cpp @ `b1b770d90`, vLLM 0.33.0 (the installed `vllm` package; paths
//! are relative to it), `SGLang` @ `30fd0df`, Maya (cited as `maya.py` /
//! `serve/server.py`). The endpoint statuses match the fixture facts of
//! `tests/data/openai_child/README.md` — vLLM's loading status excepted: that
//! fixture's "503 while not loaded" is doc-only and unverified (its own README
//! says so), and the installed 0.33 source answers 503 only for a dead engine
//! (see the `vllm` section), so its `loading_status` is empty.
//!
//! # `llama_server` (every word: `tools/server/README.md`; routes: `tools/server/server.cpp`)
//! - `llama-server`: the binary name the README's own examples use, e.g. README.md:466.
//! - `--model` README.md:100; `--port` README.md:195; `--alias` README.md:191;
//!   `--host` README.md:194 (its default is 127.0.0.1; written explicitly).
//! - `--slots` README.md:229; `--metrics` README.md:227; `--no-webui` README.md:212.
//! - `--tensor-split {shares}` README.md:87, parsed at `common/arg.cpp:2815-2837`:
//!   a comma list of per-GPU fractions; devices the list does not reach are
//!   filled `0.0f` (`arg.cpp:2831-2833`), so EVERY launched card needs its own
//!   word — hence `{shares}` with none given renders one `1` per card (see
//!   [`render_shares`]), and the empty value (`""` splits into zero tokens at
//!   `arg.cpp:2821-2823`: no GPU gets any layer) is never rendered.
//! - `/health` `server.cpp:173`: 503 while loading (`server-http.cpp:395-411`),
//!   200 ready (`server-context.cpp:5778-5780`). `/slots` `server.cpp:218`
//!   (501 without `--slots`: `server-context.cpp:5856`); `/metrics`
//!   `server.cpp:176`, Prometheus text, only with `--metrics` (README.md:1232).
//! - no sleep: this tree serves no sleep endpoint (`server.cpp` routes, grepped).
//! - stop `signals`: SIGTERM handler `tools/server/server.cpp:341`; no SIGQUIT
//!   handler was found in `tools/server` (the §5.6 example's
//!   `quit_then_signals` is illustrative — not verified for the real server).
//! - caps: tools README.md:247 (chat parses tool calls), grammar README.md:153,
//!   logprobs README.md:624 (`top_logprobs`), vision **false** — vision needs
//!   `--mmproj` (README.md:180) and no placeholder carries a projector path
//!   (`LaunchSpec::vision` is a mode, not a path), so this profile can render
//!   no `--mmproj` and must not claim vision; prompt cache
//!   `n_prompt_tokens_cache` in `/slots`
//!   (`server-context.cpp:811-845` via the fixture README), multi-card is the
//!   per-GPU layer split of `--tensor-split`.
//!
//! # `vllm` (paths relative to the installed `vllm/` package)
//! - `vllm serve <model>`: positional `model_tag`,
//!   `entrypoints/common/cli_args.py:438-443`; `--host`/`--port` from the
//!   `FrontendArgs` `host`/`port` fields (`cli_args.py:289-294`) through the
//!   auto-flag loop `cli_args.py:282-284`.
//! - `--served-model-name` `engine/arg_utils.py:1031`;
//!   `--tensor-parallel-size` `arg_utils.py:1209` (a cardless launch is
//!   refused at `{n_cards}`, so never `0`); `--enable-sleep-mode`
//!   `arg_utils.py:1047`; `--enable-prompt-tokens-details` — the
//!   `FrontendArgs` field `enable_prompt_tokens_details`
//!   `entrypoints/common/cli_args.py:156-157` through the same auto-flag loop
//!   `cli_args.py:282-284` — puts the cached tokens into
//!   `usage.prompt_tokens_details` (`entrypoints/openai/completion/serving.py:508-509`).
//! - `/health` `entrypoints/serve/instrumentator/health.py:22-33`: 200; its
//!   503 answers ONLY a dead engine (`EngineDeadError`, `:32-33`) — while the
//!   engine loads the server does not listen yet (the app goes live only
//!   after the engine client answers,
//!   `entrypoints/launchers/api_server/entry.py:130-142`), so a loading probe
//!   sees a refused connection, never a 503: `loading_status` is empty and a
//!   503 means the engine died. `/metrics` `instrumentator/metrics.py:66-77`
//!   (Prometheus).
//! - `/sleep` `/wake_up` `entrypoints/serve/dev/sleep/api_router.py:26,44`:
//!   these dev routes are registered ONLY with `VLLM_SERVER_DEV_MODE`
//!   (`entrypoints/launchers/api_server/routers.py:46-49`) and that env is
//!   False by default (`envs.py:171`, read as `"0"` at `:1468`) — hence the
//!   profile's env `VLLM_SERVER_DEV_MODE=1`. Sleep also needs
//!   `--enable-sleep-mode`; level 1 keeps the weights in CPU RAM (offloaded,
//!   restorable in-process; level 2 discards them):
//!   `device_allocator/sleep_mode_backend.py:56-58`, implemented at `:127-137`.
//!   A bare `POST /sleep` sleeps at `level=1` in `mode="abort"` — the defaults
//!   at `api_router.py:29-30` (`PauseMode = Literal["abort", "wait", "keep"]`,
//!   `v1/engine/__init__.py:33`) — and `abort` aborts in-flight requests, so
//!   the profile's `sleep_path` pins the query `/sleep?level=1&mode=wait`:
//!   `wait` finishes the in-flight requests first (parking is not guaranteed
//!   idle-only — integrator decision).
//! - caps: tools **false**: `"auto"` tool choice is refused unless
//!   `--enable-auto-tool-choice` AND a model-specific `--tool-call-parser` are
//!   set (`renderers/online_renderer.py:273-280`), and no placeholder renders
//!   a per-model parser; grammar `--structured-outputs-config`
//!   `arg_utils.py:1903`, logprobs `chat_completion/protocol.py:106`, vision
//!   `--limit-mm-per-prompt` `arg_utils.py:1500`, prompt cache
//!   `--enable-prefix-caching` `arg_utils.py:1402`, multi-card
//!   `--tensor-parallel-size`.
//!
//! # `sglang` (paths relative to `python/sglang/`)
//! - `python3 -m sglang.launch_server`: `launch_server.py` is the module.
//!   `argv[0]` is `python3` because the schema has no cwd and no interpreter
//!   path: the `python3` found on PATH must be the interpreter sglang is
//!   installed into — the docs launch exactly `python3 -m sglang.launch_server`
//!   (`SGLang` `docs/docs/get-started/install.mdx:239`).
//! - flags come from the `ServerArgs` dataclass through the auto-naming rule
//!   `--<field-with-dashes>` (`srt/arg_groups/arg_utils.py:293`):
//!   `--model-path` `srt/arg_groups/fields/model.py:50`, `--host`/`--port`
//!   `fields/serving.py:65-66`, `--served-model-name` `fields/serving.py:164`,
//!   `--tp-size` `fields/parallel.py:49-55` — this tree has no `--tp` alias
//!   (grepped), so `--tp-size` is the flag — `--enable-metrics`
//!   `fields/observability.py:72`, `--enable-cache-report` `fields/serving.py:192`
//!   ("Return number of cached tokens in `usage.prompt_tokens_details` for
//!   each openai request").
//! - `--tool-call-parser auto`: the `tool_call_parser` field itself is
//!   `no_cli` (`fields/serving.py:223`); the CLI flag is added explicitly with
//!   `choices=["auto"] + tool_call_parser_choices` (`srt/server_args.py:404-412`),
//!   so **`auto` is accepted** (`:408`) — the parser is detected from the
//!   model's chat template, which is why `caps.tools` stays `true` here, unlike
//!   vLLM's.
//! - `/health` `srt/entrypoints/http_server.py:762`: 503 while Starting
//!   (`:776-777`) and during shutdown (`:772-774`), 200 ready; a `--tp-size 1`
//!   launch is the default (parallel.py:49-55 `= 1`). `/metrics` only with
//!   `--enable-metrics` (`http_server.py:338`), mounted Prometheus text
//!   (`srt/entrypoints/server_utils.py:65`).
//! - caps: tools/grammar `srt/entrypoints/openai/serving_chat.py:111-144`
//!   (structural tags held in grammars), prompt cache is `SGLang`'s radix cache.
//! - no slots endpoint, no sleep endpoint in this tree: both `None`/absent.
//!   caps logprobs/vision: not line-verified this round — **unverified**.
//!
//! # `maya` (gap: a config file, not flags; and no installed binary)
//! - `maya --gpus {cards} --config <file> --host <h> --port <p>` is how a
//!   model starts (`maya.py:8317` `--config`, `:8284` `--port`, `:8285`
//!   `--host`; the launch at llm-serve (inference-engines @ f13840d, bin/llm-serve 1477-1481)). `argv[0]`
//!   is `maya`, not `python maya.py`: Maya runs from its checkout with its
//!   venv's python and the profile schema has no cwd, so `maya` must be a
//!   launcher named `maya` on PATH that runs the checkout's venv python on
//!   `maya.py` (e.g. a one-line wrapper:
//!   `exec <maya>/venv/bin/python <maya>/maya.py "$@"`).
//!   `--config` takes the installed
//!   JSON config file, not weights: at start the setup flags `--model`
//!   (`maya.py:8208`) are ignored (`maya.py:8319-8323`) and the model and its
//!   `model_name` live inside the config (`serve/server.py:7279`, `:3210`).
//!   **Gap: Maya has no launch flag for a model path and no `--alias` flag at
//!   all** (grepped), so `{model_path}` here renders into `--config` and must
//!   hold the config file's path, and `{alias}` must not appear in this
//!   profile's words.
//! - `--gpus {cards}` (`maya.py:8259-8260` "split the model's layers across
//!   these GPUs"): a start of an installed config applies it — "only the
//!   start's own apply: --port, --host, --api-key, --gpus"
//!   (`maya.py:8317-8322`) — and the start forwards the cards to the server
//!   (`maya.py:5299-5300`). The numbers are nvidia-smi numbers
//!   (`maya.py:1463-1467`: "--gpus takes GPU numbers as nvidia-smi numbers
//!   them"), the NVML numbering — so `{cards}` renders in directly and
//!   `card_index` stays `"nvml"`; Maya needs no `CUDA_DEVICE_ORDER` word.
//!   **Known (not changed now, integrator followup):** Maya's profile sets no
//!   `CUDA_VISIBLE_DEVICES`, so the child inherits the ROUTER's own — and
//!   because Maya's `--gpus` counts in NVML numbers while an inherited
//!   `CUDA_VISIBLE_DEVICES` would renumber the visible set, a
//!   `CUDA_VISIBLE_DEVICES` set on the router narrows Maya's view under its
//!   `--gpus`. The other profiles are immune: they write
//!   `CUDA_VISIBLE_DEVICES` themselves (the CUDA numbering), which overrides
//!   the inherited one.
//! - `/health` `serve/server.py:6178-6187`: **answers 200 also while
//!   reloading and while unloaded** — `"status": "reloading"` and
//!   `"unloaded": true` ride inside the 200 body (`:6178-6180`, `:6186`) —
//!   so a 200 is no readiness proof: **readiness unverified**, and
//!   `loading_status` is empty (no code ever means loading; before the server
//!   listens there is only a refused connection).
//! - `/slots` `serve/server.py:6272-6283`: the `id`/`n_ctx`/`is_processing`
//!   subset of the llama-server shape — **unverified** beyond those fields
//!   (no `n_past`). `/metrics/prometheus` `serve/server.py:6146-6151`.
//! - caps: tools `serve/server.py:5038` (`tool_calls`), logprobs `:582`+`:216`
//!   (`top_logprobs` up to `TOP_LOGPROBS_MAX`), vision `/health`'s `images`
//!   `:6184`; grammar and `prompt_cache`: nothing found — `false`. Multi-card is
//!   the `--gpus` layer split (`maya.py:8259-8260`) — pipeline — and a launch
//!   word after all (`maya.py:8317-8322`), so the profile carries
//!   `--gpus {cards}`.

use flowtilla_config::profile::{parse_profiles, EngineProfile, PLACEHOLDERS};
use serde_json::Value;

use crate::backend::LaunchSpec;

const LLAMA_SERVER: &str = include_str!("../../profiles/llama_server.json");
const VLLM: &str = include_str!("../../profiles/vllm.json");
const SGLANG: &str = include_str!("../../profiles/sglang.json");
const MAYA: &str = include_str!("../../profiles/maya.json");

/// The four built-ins: the JSON file's stem and its text, in `builtins()` order.
const BUILTINS: [(&str, &str); 4] = [
    ("llama_server", LLAMA_SERVER),
    ("vllm", VLLM),
    ("sglang", SGLANG),
    ("maya", MAYA),
];

/// One built-in file wrapped as the list [`parse_profiles`] takes, parsed to
/// the profile it holds. A file that fails to parse is a bug the tests catch;
/// at run time it is only `None`.
fn parse_one(name: &str, text: &str) -> Option<EngineProfile> {
    let value: Value = serde_json::from_str(text).ok()?;
    parse_profiles(&format!("builtins.{name}"), &Value::Array(vec![value]))
        .ok()?
        .remove(name)
}

/// The built-in profile a name gives, `None` when no built-in carries it or a
/// built-in file does not parse (a bug: the tests prove all four parse).
#[must_use]
pub fn builtin(name: &str) -> Option<EngineProfile> {
    BUILTINS
        .iter()
        .find(|(stem, _)| *stem == name)
        .and_then(|(stem, text)| parse_one(stem, text))
}

/// All four built-in profiles, in `BUILTINS` order; one that fails to parse is
/// skipped, never a panic.
#[must_use]
pub fn builtins() -> Vec<EngineProfile> {
    BUILTINS
        .iter()
        .filter_map(|(stem, text)| parse_one(stem, text))
        .collect()
}

/// The profile's `argv` template filled from the spec, then [`LaunchSpec::engine_words`]
/// appended: what to exec.
///
/// [`LaunchSpec::engine_words`] — the model's own engine words, shared words
/// then the entry's own (the Python `serve/config.py:350-390` order, see the
/// field's doc) — go on the command line **last and verbatim**:
/// never rendered (they carry no placeholders — the router fills the template,
/// the model entry gives engine words as they are), after the profile's words
/// so that a repeated flag resolves to the model's word. Checked against
/// llama.cpp @ `b1b770d90`:
/// `common_params_parse_ex` walks `argv` left to right once
/// (`common/arg.cpp:827`) and every occurrence of a flag runs that option's
/// handler against the same `params`, so the last occurrence wins — its own
/// deprecation warning says so: `arg.cpp:841` "argument '%s' specified multiple
/// times ... (only last value will be used)". The model's own words therefore
/// override the profile's defaults (a model entry's `--ctx-size` beats a
/// profile's). An *unknown* word is still refused outright
/// (`arg.cpp:833-835` "invalid argument"), so these must be real engine words.
///
/// [`LaunchSpec::flags`] is NOT appended. Those words are the router's
/// model-entry words from the config schema (`--alias`, `--gpu`, `--gpu-share`,
/// `--max-running`, `--temperature`: `flowtilla-config`'s `schema.rs:751`,
/// `:840-843`), not engine words — every engine rejects them at its own arg
/// parser (`vllm serve` exits "unrecognized arguments: --alias";
/// `llama-server` exits on `--max-running`). They stay off the child's command
/// line; the model's own engine words are `engine_words`, the field above.
///
/// # Errors
/// When the profile uses `{port}` or `{alias}` and the spec has none yet — the
/// router assigns both before launching — or when it uses `{cards}`/`{n_cards}`
/// while the spec has none, or `{shares}` with a count that disagrees with the
/// cards. See [`placeholder`].
pub fn render_argv(profile: &EngineProfile, spec: &LaunchSpec) -> Result<Vec<String>, String> {
    let mut argv = Vec::with_capacity(profile.argv.len() + spec.engine_words.len());
    for word in &profile.argv {
        argv.push(render_word(word, spec)?);
    }
    argv.extend(spec.engine_words.iter().cloned());
    Ok(argv)
}

/// The launch's working directory as the profile names it, `None` when the
/// profile writes none — then the child inherits the router's cwd. For the
/// spawner (`docs/plan.md` §6 P1/LB4).
///
/// No rendering here and none needed: a profile's `cwd` takes no placeholders —
/// P0b refuses a `{...}` span in it (`flowtilla-config`'s `profile.rs`
/// `cwd_at`), so the string is the path as written.
#[must_use]
pub fn launch_cwd(profile: &EngineProfile) -> Option<std::path::PathBuf> {
    profile.cwd.as_deref().map(std::path::PathBuf::from)
}

/// The profile's `env` template filled from the spec, pairs in order.
///
/// # Errors
/// As [`render_argv`].
pub fn render_env(profile: &EngineProfile, spec: &LaunchSpec) -> Result<Vec<(String, String)>, String> {
    profile
        .env
        .iter()
        .map(|(name, value)| Ok((render_word(name, spec)?, render_word(value, spec)?)))
        .collect()
}

/// One template word: every `{placeholder}` occurrence replaced, several per
/// word, the text around them kept. A `{` that closes nothing stays text, as
/// in P0b's `check_placeholders`.
fn render_word(word: &str, spec: &LaunchSpec) -> Result<String, String> {
    let mut out = String::with_capacity(word.len());
    let mut rest = word;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let Some(close) = after.find('}') else {
            out.push_str(&rest[open..]);
            return Ok(out);
        };
        out.push_str(&placeholder(&after[..close], spec)?);
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// If CUDA's `CUDA_VISIBLE_DEVICES` is set to the empty list it hides EVERY
/// GPU (unlike leaving the variable unset, which means all of them), and
/// `--tensor-parallel-size 0` / `--tp-size 0` are refused, so rendering a
/// cardless launch is always wrong; the router assigns cards before rendering.
const NO_CARDS: &str = "no cards: the router assigns the launch's cards before it renders";

/// `{shares}`: one share per card. None given renders every card an equal
/// share (`"1"` each) — llama.cpp's `--tensor-split` has no usable reading of
/// the empty value (`common/arg.cpp:2821-2833`: `""` splits into zero tokens
/// and leaves every device at the `0.0f` fill, and any non-number throws from
/// the `std::stof` at `:2831`). Shares given with a count other than the
/// cards' is an upstream bug, refused with both counts named rather than
/// silently truncated or padded; with no cards at all there is nothing to
/// split and the list renders empty — such a launch is refused at
/// `{cards}`/`{n_cards}` anyway.
fn render_shares(spec: &LaunchSpec) -> Result<String, String> {
    if spec.shares.is_empty() {
        Ok(join_comma(spec.cards.iter().map(|_| "1".to_string())))
    } else if spec.shares.len() != spec.cards.len() {
        Err(format!(
            "{{shares}}: {} shares for {} cards: the router gives one share per card, or none",
            spec.shares.len(),
            spec.cards.len()
        ))
    } else {
        Ok(join_comma(spec.shares.iter().map(f64::to_string)))
    }
}

/// A placeholder's value from the spec. Unreachable for a name outside
/// [`PLACEHOLDERS`]: P0b refused it at parse; the error is the belt.
///
/// Two launch facts are refused rather than rendered wrong: no cards for
/// `{cards}`/`{n_cards}` (see [`NO_CARDS`]), and `{shares}` with a count other
/// than the cards' (see [`render_shares`]).
fn placeholder(name: &str, spec: &LaunchSpec) -> Result<String, String> {
    let known = || {
        let words = PLACEHOLDERS
            .iter()
            .map(|name| format!("{{{name}}}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{{{{{name}}}}}: not one of {words}")
    };
    match name {
        "model_path" => Ok(spec.model_path.clone()),
        "port" => spec
            .port
            .map(|port| port.to_string())
            .ok_or_else(|| "{port}: the launch has no port yet; the router assigns it before launching".to_string()),
        "alias" => spec
            .alias
            .clone()
            .ok_or_else(|| "{alias}: the launch has no alias yet; the router assigns it before launching".to_string()),
        "cards" | "n_cards" if spec.cards.is_empty() => Err(NO_CARDS.to_string()),
        "cards" => Ok(join_comma(spec.cards.iter().map(u32::to_string))),
        "free_vram_mib" => Ok(join_comma(spec.free_vram_mib.iter().map(u64::to_string))),
        "n_cards" => Ok(spec.cards.len().to_string()),
        "shares" => render_shares(spec),
        _ => Err(known()),
    }
}

/// A comma-separated list, the `{cards}`-style join.
fn join_comma(parts: impl Iterator<Item = String>) -> String {
    parts.collect::<Vec<_>>().join(",")
}
