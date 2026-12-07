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
//! [`LaunchSpec::cards`] arrive in [`LaunchSpec::card_index`]'s own numbering:
//! rendering substitutes them as they are. Mapping NVML order to CUDA order is
//! the launcher's job (LB4), not this module's.
//!
//! Every engine line below was read from the source on this machine:
//! llama.cpp `~/dev/engines/llama.cpp` @ `b1b770d90`, vLLM 0.33.0 installed at
//! `~/dev/engines/vllm-env/lib/python3.13/site-packages/vllm` (no git tree;
//! `~/dev/engines/vllm` holds only `requirements.lock`), `SGLang`
//! `~/dev/ref/sglang` @ `30fd0df`, Maya `~/dev/maya-src` (cited as `maya.py` /
//! `serve/server.py`). The endpoint statuses match the fixture facts of
//! `tests/data/openai_child/README.md`.
//!
//! # `llama_server` (every word: `tools/server/README.md`; routes: `tools/server/server.cpp`)
//! - `llama-server`: the binary name the README's own examples use, e.g. README.md:466.
//! - `--model` README.md:100; `--port` README.md:195; `--alias` README.md:191;
//!   `--host` README.md:194 (its default is 127.0.0.1; written explicitly).
//! - `--slots` README.md:229; `--metrics` README.md:227; `--no-webui` README.md:212.
//! - `--tensor-split {shares}` README.md:87, parsed at `common/arg.cpp:2815-2837`:
//!   a comma list of per-GPU fractions; a one-card launch's single `1` is what
//!   the parser fills the remaining device slots with anyway (`arg.cpp:2831-2833`).
//! - `/health` `server.cpp:173`: 503 while loading (`server-http.cpp:395-411`),
//!   200 ready (`server-context.cpp:5778-5780`). `/slots` `server.cpp:218`
//!   (501 without `--slots`: `server-context.cpp:5856`); `/metrics`
//!   `server.cpp:176`, Prometheus text, only with `--metrics` (README.md:1232).
//! - no sleep: this tree serves no sleep endpoint (`server.cpp` routes, grepped).
//! - stop `signals`: SIGTERM handler `tools/server/server.cpp:341`; no SIGQUIT
//!   handler was found in `tools/server` (the §5.6 example's
//!   `quit_then_signals` is illustrative — not verified for the real server).
//! - caps: tools README.md:247 (chat parses tool calls), grammar README.md:153,
//!   logprobs README.md:624 (`top_logprobs`), vision `--mmproj` README.md:180,
//!   prompt cache `n_prompt_tokens_cache` in `/slots`
//!   (`server-context.cpp:811-845` via the fixture README), multi-card is the
//!   per-GPU layer split of `--tensor-split`.
//!
//! # `vllm` (paths relative to the installed `vllm/` package)
//! - `vllm serve <model>`: positional `model_tag`,
//!   `entrypoints/common/cli_args.py:438-443`; `--host`/`--port` from the
//!   `FrontendArgs` `host`/`port` fields (`cli_args.py:289-294`) through the
//!   auto-flag loop `cli_args.py:282-284`.
//! - `--served-model-name` `engine/arg_utils.py:1031`;
//!   `--tensor-parallel-size` `arg_utils.py:1209` (default 1: a one-card
//!   launch renders `1`); `--enable-sleep-mode` `arg_utils.py:1047`.
//! - `/health` `entrypoints/serve/instrumentator/health.py:21-31`: 200, 503 on
//!   a dead engine. `/metrics` `instrumentator/metrics.py:66-77` (Prometheus).
//! - `/sleep` `/wake_up` `entrypoints/serve/dev/sleep/api_router.py:26,44`,
//!   attached at `entrypoints/serve/__init__.py:63-65`; needs `--enable-sleep-mode`.
//! - caps: tools `entrypoints/openai/chat_completion/serving.py:758`, grammar
//!   `--structured-outputs-config` `arg_utils.py:1903`, logprobs
//!   `chat_completion/protocol.py:106`, vision `--limit-mm-per-prompt`
//!   `arg_utils.py:1500`, prompt cache `--enable-prefix-caching`
//!   `arg_utils.py:1402`, multi-card `--tensor-parallel-size`.
//!
//! # `sglang` (paths relative to `python/sglang/`)
//! - `python -m sglang.launch_server`: `launch_server.py` is the module.
//! - flags come from the `ServerArgs` dataclass through the auto-naming rule
//!   `--<field-with-dashes>` (`srt/arg_groups/arg_utils.py:293`):
//!   `--model-path` `srt/arg_groups/fields/model.py:50`, `--host`/`--port`
//!   `fields/serving.py:65-66`, `--served-model-name` `fields/serving.py:164`,
//!   `--tp-size` `fields/parallel.py:49-55` — this tree has no `--tp` alias
//!   (grepped), so `--tp-size` is the flag — `--enable-metrics`
//!   `fields/observability.py:72`.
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
//! # `maya` (gap: a config file, not flags)
//! - `maya.py --config <file> --host <h> --port <p>` is how a model starts
//!   (`maya.py:8317` `--config`, `:8284` `--port`, `:8285` `--host`; the launch
//!   at `~/.local/bin/llm-serve:1477-1481`). `--config` takes the installed
//!   JSON config file, not weights: at start the setup flags `--model`
//!   (`maya.py:8208`) are ignored (`maya.py:8319-8323`) and the model and its
//!   `model_name` live inside the config (`serve/server.py:7279`, `:3210`).
//!   **Gap: Maya has no launch flag for a model path and no `--alias` flag at
//!   all** (grepped), so `{model_path}` here renders into `--config` and must
//!   hold the config file's path, and `{alias}` must not appear in this
//!   profile's words.
//! - `/health` `serve/server.py:6170`: 200 once the server listens (`:6180`);
//!   **unverified** what it answers while the engine loads (before the server
//!   listens there is only a refused connection), so `loading_status` is empty.
//! - `/slots` `serve/server.py:6272-6283`: the `id`/`n_ctx`/`is_processing`
//!   subset of the llama-server shape — **unverified** beyond those fields
//!   (no `n_past`). `/metrics/prometheus` `serve/server.py:6146-6151`.
//! - caps: tools `serve/server.py:5038` (`tool_calls`), logprobs `:582`+`:216`
//!   (`top_logprobs` up to `TOP_LOGPROBS_MAX`), vision `/health`'s `images`
//!   `:6184`; grammar and `prompt_cache`: nothing found — `false`. Multi-card is
//!   the `--gpus` layer split (`maya.py:8259`) — pipeline, and a setup/config
//!   setting, not a launch flag, so this profile carries no multi-card word.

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

/// The profile's `argv` template filled from the spec, [`LaunchSpec::flags`]
/// appended last unrendered: what to exec.
///
/// # Errors
/// When the profile uses `{port}` or `{alias}` and the spec has none yet — the
/// router assigns both before launching.
pub fn render_argv(profile: &EngineProfile, spec: &LaunchSpec) -> Result<Vec<String>, String> {
    let mut argv = Vec::with_capacity(profile.argv.len() + spec.flags.len());
    for word in &profile.argv {
        argv.push(render_word(word, spec)?);
    }
    argv.extend(spec.flags.iter().cloned());
    Ok(argv)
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

/// A placeholder's value from the spec. Unreachable for a name outside
/// [`PLACEHOLDERS`]: P0b refused it at parse; the error is the belt.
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
        "cards" => Ok(join_comma(spec.cards.iter().map(u32::to_string))),
        "free_vram_mib" => Ok(join_comma(spec.free_vram_mib.iter().map(u64::to_string))),
        "n_cards" => Ok(spec.cards.len().to_string()),
        "shares" => Ok(join_comma(spec.shares.iter().map(f64::to_string))),
        _ => Err(known()),
    }
}

/// A comma-separated list, the `{cards}`-style join.
fn join_comma(parts: impl Iterator<Item = String>) -> String {
    parts.collect::<Vec<_>>().join(",")
}
