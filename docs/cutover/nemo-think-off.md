# NemoChonk with thinking off: why replies still carry reasoning

Status: 2026-12-31. Decision: **keep Python's behaviour**. No production change; a test pins it, and the doc
comment on `mistral5::engines::basalt::shape_dialect` records why. Counts only; every prompt is synthetic.

## Symptom

NemoChonk (Mistral 5 Nano) returns a short reasoning block when thinking is off, through either
`reasoning_effort: "none"` or `chat_template_kwargs: {"enable_thinking": false}`. This happens on Basalt 0.10.0 and 0.12.0
alike (`eu-0120-nemo-ds.md`), and the answers are right.

## Cause: Python's design, ported as is

- **The template.** The release has no thinking switch. `Mistral5Template.render_spans` renders thinking off as
  `[MODEL_SETTINGS]{"reasoning_effort": "low"}`, the lowest level the release knows. `none` reaches it as thinking off.
  Python's render corpus records `enable_thinking_false` and `effort_low` as the same prompt, and Rust matches.
- **The dialect.** Python's `Mistral5.none_effort = True` makes `ServicePrompt.thinking_on` return True on thinking off
  (when no call is forced). So the block is not banned, and the parser returns it as reasoning. The docstring explains
  why: banning the block on such a template changed the reply (Python #980, seen on Inkling 2). Basalt 0.12.0's Python
  is unchanged.
- **Rust** copies both. The thinking-off grammar guard (#431) does not fire for Mistral 5, for two reasons. Thinking
  stays on, and even with thinking off the guard needs `thinks_in_blocks` or `grammar_bans_thinking` (with a grammar of
  the request's own), and Mistral 5 sets neither, in Python or in Rust. `logit_bias` is refused under continuous
  batching, as in Python.

A live probe, one short arithmetic question at temperature 0, gave the same reply for thinking off (both switches)
and effort `low`: 51 reasoning characters and 17 completion tokens, against 77 and 27 at the default `high`.

## The fix we tried, and the A/B that rejected it

The attempt diverged from Python for Mistral 5 only. It set `none_effort` to false and added a dialect flag (both are
needed: the guard has no flag that fits Mistral 5), so a thinking-off chat request got the guard's text grammar with
`"think": false`. Basalt's Mistral 5 reply form names `[THINK]`, so the engine bans that token.

The A/B ran the checkpoint 25 router (arm A) against the fix (arm B). Both arms used the live NemoChonk entry,
copied whole, on one held card, at temperature 0. Every tool turn ran both streaming and non-streaming, and thinking
off alternated between the two switches.

| check | A: Python's behaviour | B: `[THINK]` banned |
|---|---|---|
| tool turns passed (auto, forced named, required, multi-turn) | 62 / 62 | 58 / 62 |
| call turns: valid name / JSON args / required args, finish `tool_calls` | 50 / 50 | 50 / 50 |
| answer-only turns with tools offered (no call wanted) | 4 / 4 | 0 / 4: an unwanted call (2), a run to the length cap (2) |
| multi-turn: answer after a tool result | 8 / 8 | 8 / 8 |
| plain chat, thinking off: text answer, `stop`, no think tag in it | 20 / 20 | 4 / 20 |
| replies with `[THINK]` spelled as text in the content | 0 | 16 |
| reasoning characters, all thinking-off rows | 12,338 | 0 |
| thinking-on control rows (16) | identical in both arms | |

With the special token banned, the model writes `[THINK]` out as ordinary text tokens and puts its reasoning into
the answer. The guard bans only the special token, not that spelling. The reasoning still exists, now mixed into
the content, which is worse than a separate reasoning field. That matches Python's #980 finding. The rule set
before the A/B was "diverge only if the A/B shows no damage", so the change was dropped.

## What stays pinned

- `mistral5_render.rs::thinking_off_renders_as_effort_low`: Python's corpus rows for thinking off, and Rust's render
  of thinking off, are all the effort `low` prompt. Effort `none` reaches the render as thinking off through the API
  layer's `reasoning_spec`, which its own tests pin.
- `mistral5_dialect.rs::spec_matches_the_golden` already holds Rust's `none_effort` to Python's `true`.

A client that needs no reasoning text from NemoChonk should ignore `reasoning_content`. Another way to stop the block
would need the engine to ban the spelled-out tag as well, and that would need its own A/B.
