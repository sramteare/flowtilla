# Mutation testing (a): the surviving mutants and why each stays

Mutants task (a) re-ran `cargo mutants` over the code changed since the first `phase1-close` cut and either killed
every survivor with a test or listed it here with its reason. Each section is one round, as recorded when it ran;
`file:line:col` positions refer to the tree that round ran on, so later edits can shift them.
The TIMEOUT list is split in `docs/mutants-timeouts-split.md`.


## Round m1: `crates/flowtilla-api/src/openai/request.rs`

Ran on a26c616.

The capped re-check (`cargo mutants` over that file, tests from flowtilla-api and flowtilla-server;
277 mutants: 266 caught, 8 unviable, 3 missed, no timeout) leaves exactly these
three MISSED. Every one of the round's 173 survivors is now killed
by `crates/flowtilla-api/tests/mutants_request.rs`, except the three below.

### Equivalent

crates/flowtilla-api/src/openai/request.rs:1667:24: replace && with || in effort_kind -- the digit branch only changes the result when `key.parse::<i64>()` succeeds, and that needs a non-empty key; the single input the mutant adds (entering the branch on the vacuously all-digit empty key - a whitespace-only effort string) fails to parse, so original and mutant both fall through to the same unknown-effort refusal.

crates/flowtilla-api/src/openai/request.rs:1714:10: replace < with <= in llama_budget -- `n == 0` already returned at line 1711, so at line 1714 `n` is never 0 and `n <= 0` selects the same set as `n < 0`.

crates/flowtilla-api/src/openai/request.rs:1490:8: delete ! in with_defaults -- not equivalent, listed here because no test in this crate can tell it apart: the mutant drops `defaults.sampling.extra` when the request names no extra, but no value of `SamplingValue` can be constructed from flowtilla-api's tests (flowtilla-config is not a dependency of the crate, the type is not re-exported by flowtilla-engine or flowtilla-router, and it carries no `From` or `Deserialize` impl), and `sampling_of` never sets `request.extra` - the difference is observable only from a crate that can name `flowtilla_config::sampling::SamplingValue` (flowtilla-server, once LC5 passes the config's sampling defaults through `ChatDefaults`); kill it there.

### Bugs

- `number` (crates/flowtilla-api/src/openai/request.rs:1418-1430) refuses a JSON
  number above `i64::MAX` that Python's `_num` (serve/config.py 511-516, an
  arbitrary-precision int) accepts. Failing scenario: `{"temperature":
  18446744073709551615}` (2^64-1) - Python checks `_num(v) and v >= 0`, which an
  int always passes, and sends the temperature as a float; this port answers the
  400 `temperature: expected a number >= 0 (0 = greedy), not
  18446744073709551615`, because the guard `n.is_i64() || n.is_f64()` excludes a
  `u64` above `i64::MAX` and the value falls to the `None` arm. `whole`
  (1435-1442) drops the same numbers, so `{"seed": 18446744073709551615}` -
  inside Python's `-2^63 <= v < 2^64` for `seed` (SAMPLING_KEYS, serve/config.py)
  - is refused too; `max_new_of` (56-61) handles a number over `i64` explicitly,
  so the guard looks like an oversight, not a choice. The mutant
  `1420:29: replace match guard n.is_i64() || n.is_f64() with true` is killed by
  `a_temperature_beyond_i64_is_refused` in the new test file, which pins the
  current refusal; the source is not fixed here (this round changed tests only) - the test and this
  row name the gap, and the test must change with any fix.
### Equivalent after the request parity fixes (re-checked on 06aca00)

The three above now sit at 1545:8 (`with_defaults`), 1773:24 (`effort_kind`) and 1820:10 (`llama_budget`). The parity fixes added three more equivalents:

crates/flowtilla-api/src/openai/request.rs:1465:29: replace match guard n.is_i64() || n.is_u64() || n.is_f64() with true in number -- serde_json 1.0.157's `Number` is one of three variants (`src/number.rs` 29-33: `PosInt(u64)`, `NegInt(i64)`, `Float(f64)`) and each makes one of the three predicates true - `PosInt` by `is_u64` (96), `NegInt` by `is_i64` (81), `Float` by `is_f64` (113) - so the guard holds for every `Value::Number` and the mutant changes nothing but leaving the fall-through arm's `Value::Number(_)` unreachable; it compiled and every test passed. `arbitrary_precision`, the one feature that would store a number as text and could make all three false (`1e400` parses to an infinite `f64`), is enabled by no manifest here (`cargo tree -e features -i serde_json`: default, std, alloc, preserve_order only), so no fourth representation exists to reach.

crates/flowtilla-api/src/openai/request.rs:1874:18: replace > with >= in budget_tokens -- the two conditions differ only at the boundary `whole == 0`, and there both answer `Some(0)`: the mutant takes the `if` arm, whose `u32::try_from(0i64)` is `Ok(0)` so `unwrap_or(u32::MAX)` yields 0 - the very value the original's fall-through `return Ok(Some(0))` gives - while `whole > 0` and `whole < 0` pick the same arm in both. No input tells them apart, so no test can. The boundary is asserted anyway by `thinking_budgets_are_read` in `crates/flowtilla-api/tests/mutants_request.rs` (`reasoning_budget_tokens: 0` gives `Some(0)`; Python's `reasoning_budget` ends `return value if value > 0 else None`, serve/service.py 366, and the `Some(0)` is the explicit opt-out `ReasoningSpec::budget_tokens` documents, which does not fall back to the server's default).

crates/flowtilla-api/src/openai/request.rs:1889:37: replace > with >= in budget_tokens -- the same boundary in Anthropic's `thinking.budget_tokens` arm: at `whole == 0` the mutant's `>=` arm computes `u32::try_from(0).unwrap_or(u32::MAX)` = 0, the `else` arm's own 0, so both give `Some(0)`, and `whole > 0` and `whole < 0` pick the same arm in both. Asserted by `thinking_budgets_are_read`'s `thinking.budget_tokens: 0` giving `Some(0)`.

## Round m2a: `crates/flowtilla-models/src/parse.rs` (part 1 of its survivors)

Ran on the phase1 tip (4bf4209) from the first phase1-close cut. Of the part's 55 survivors, 43 are killed by `crates/flowtilla-models/tests/mutants_parse_a.rs`, and no bug was found. The other 12 are equivalent:

### Equivalent

crates/flowtilla-models/src/parse.rs:173:27: replace match guard `f <= t` with `true` in slice_between -- with the guard gone the arm still calls `text.get(f..t)`, and `str::get` on a `Range` returns `None` whenever `start > end` (verified: `"abc".get(5..2) == None`), so `map_or("", ..)` yields `""` exactly as the guard's `_ => ""` arm did; the two agree for every `from`/`to`.

crates/flowtilla-models/src/parse.rs:290:39: replace `<` with `<=` in closes_again -- the two differ only when `at == opens`, i.e. the first `</parameter` and the first `<tool_call` start at the same byte; they cannot, since the two literals already differ at index 1 (`/` vs `t`), so `at <= opens` and `at < opens` select the same iterations for every `rest`.

crates/flowtilla-models/src/parse.rs:341:19: replace `<` with `<=` in param_end_info -- `gt` is `find_char_from(after, '>', 0)` inside the arm guarded by `after.starts_with(PARAM_START)`, so `after[0]` is `<` and the first `>` is never at index 0; `gt` is `-1` or `>= 1`, for which `gt <= 0` and `gt < 0` pick the same branch.

crates/flowtilla-models/src/parse.rs:381:25: replace `<` with `<=` in param_end_info -- `fallback` is only ever set to an `at` in the `else` of `quoted <= closed`, so `quoted >= 1` and at least one whole `_QUOTED_OPEN` match lies inside `text[..at]`; the shortest such match (`<function=` + one name char + `>` + `<parameter=`) is 23 bytes, so `at >= 23` and `fallback` is never `0`, where `<=` would differ from `<`.

crates/flowtilla-models/src/parse.rs:422:11: replace `<` with `<=` in call_end -- `gt` is the first `>` at or after `pos`, where `text[pos..]` starts with `<function=` (no `>` in it), so `gt` is `-1` or `>= pos + 10 >= 10`, never `0`.

crates/flowtilla-models/src/parse.rs:422:11: replace `<` with `==` in call_end -- differs only for `gt == -1` (no `>` anywhere after the tag start, hence no `</tool_call>` either): the mutant sets `pos = 0`, the loop's `s` starts with `<function=`, which takes the last `else` arm `find_from(text, CALL_END, pos)` = -1, the same -1 the original returns.

crates/flowtilla-models/src/parse.rs:432:19: replace `<` with `<=` in call_end -- `gt` is the first `>` at or after `pos`, where `text[pos..]` starts with `<parameter=`, so `gt` is `-1` or `>= pos + 11 >= 23`, never `0`. (The `==` mutant at the same spot loops forever on a `final` body ending in an unclosed second `<parameter=` tag and is caught as a timeout by `call_end_of_parameter_tags_whole_empty_and_unfinished`.)

crates/flowtilla-models/src/parse.rs:442:45: replace `+` with `-` in call_end -- at `pos` stands `</function>`; with `rest` read from `pos - 11` its stripped `s` starts with the 11 bytes before the `</function>` and never with `</tool_call>` nor is a prefix of it (it contains `</function>`), so the mutant always takes `find_from(text, CALL_END, pos)`, which is the same value: the start of the `</tool_call>` right after `</function>` and whitespace when the original returns that, and -1 when the original's `s` is a (possibly empty) prefix of `</tool_call>`, since the text then holds no whole `</tool_call>` after `pos`.

crates/flowtilla-models/src/parse.rs:451:32: replace `||` with `&&` in call_end -- every `s` the original sends to this `return -1` (empty, or a prefix of `<parameter=` or `</function>`) is the whole stripped rest of the text and so holds no `</tool_call>`; the mutant sends some of them to the final `else`, whose `find_from(text, CALL_END, pos)` is then also -1.

crates/flowtilla-models/src/parse.rs:451:62: replace `||` with `&&` in call_end -- same as 451:32: the arms it reroutes reach `find_from(text, CALL_END, pos)` on a rest holding no `</tool_call>`, which is -1 like the original's `return -1`.

crates/flowtilla-models/src/parse.rs:777:20: replace match guard `tool.is_object() && truthy(p)` with `true` in tool_properties -- `Value::get("parameters")` is `None` for a non-object `tool`, so only a falsy `p` changes arm: `null`/`false`/`0`/`""`/`[]` are not objects and return `{}` through `!params.is_object()`, and `{}` is the same empty object the default arm uses; either way `{}`, as Python's `or {}` gives. (The 2026-12-08 re-check marked it caught only because the timing test `test_stream_tools_event_by_event_parity_and_linear_scaling` failed at 23:59:23 during another lane's CPU burn; its `&&`->`||` twin 777:37 is MISSED.)

crates/flowtilla-models/src/parse.rs:777:37: replace `&&` with `||` in tool_properties -- `Value::get("parameters")` is `Some` only when `tool` is an object, so `tool.is_object()` is always true in this arm and both guards are `true`: the arm is taken exactly when the original takes it.

## Round m2b: `crates/flowtilla-models/src/parse.rs` (part 2 of its survivors)

Ran on the phase1 tip (4bf4209) from the first phase1-close cut. Of the part's 51 survivors, 36 are killed by `crates/flowtilla-models/tests/mutants_parse_b.rs`, and no bug was found. The other 15 are equivalent:

### Equivalent

crates/flowtilla-models/src/parse.rs:881:35: replace + with * in parse_tool_call -- rest becomes ">" + rest; a "<parameter=" match cannot start at the '>' or inside that prefix, and the first slice `rest[rel + PARAM_START.len()..]` consumes the prefix, so every later offset and value is unchanged.

crates/flowtilla-models/src/parse.rs:881:35: replace + with - in parse_tool_call -- rest becomes "C>" + rest (C = last char of the name); a match cannot start at position 0 or 1 (position 1 is '>' which != 'p' of "<parameter="), and the first slice consumes the prefix, so behaviour is identical.

crates/flowtilla-models/src/parse.rs:908:19: delete - in parse_tool_call -- the guard is dead: param_end returns a negative value or the start of a whole "</parameter" match inside rest + "\n</tool_call>", and the appended suffix (newline + "</tool_call>") can never host such a match (its only '<' is followed by "/tool", not "/para"), so end >= ilen(rest) never holds and `end = -1` never runs.

crates/flowtilla-models/src/parse.rs:969:24: replace || with && in hold_back -- with empty text the code still returns 0 via `chars().next_back()` = None, and with empty tags via `prefixes.get` = None on the empty bucket map, so both operators only pick which early return fires and every input still yields 0.

crates/flowtilla-models/src/parse.rs:1111:17: replace < with <= in JsonPrefix::feed -- with i == n the body still runs once, but text[n..] is empty so chars().next() is None and the loop breaks with no side effect; i never exceeds n otherwise, so the wider condition changes nothing.

crates/flowtilla-models/src/parse.rs:1111:21: replace && with || in JsonPrefix::feed -- for i < n the body's End|Bad match arm breaks immediately and for i == n the empty slice breaks; i > n is only reachable via read_structure's usize::MAX empty-stack guard, which is dead because after_value sets End whenever the stack is empty, so state After implies a non-empty stack.

crates/flowtilla-models/src/parse.rs:1187:24: replace + with * in JsonPrefix::read_unicode -- at = i*cw stalls the scan on the 4th hex digit, but the state is String and the next read_string re-scans from that digit (a hex digit is never a quote/backslash) to the same quote/backslash and marks the same safe; key strings mark on neither path, so the final pos/safe/closer/state are identical.

crates/flowtilla-models/src/parse.rs:1301:15: replace += with *= in json_word_ok -- k *= 1 leaves k at the first digit, but the while loop right after recounts every leading digit from there, so k ends at the same offset for every word (the Some(b'0') arm and the sign skip are untouched by this mutation).

crates/flowtilla-models/src/parse.rs:1958:62: replace - with + in OutputParser::set_buf -- param.tail is only ever consumed as tail + delta tested with contains(PARAM_END): a 13-byte window adds bytes that are either part of a whole tag already in the window (which sets has_end and gates that path off) or older history, and any split-tag occurrence starts within the last 10 bytes of the window, which a window of >= 11 bytes keeps, so detection is identical.

crates/flowtilla-models/src/parse.rs:1958:62: replace - with / in OutputParser::set_buf -- PARAM_END.len() / 1 is 12: same argument as the + mutant, a 12-byte tail detects exactly the same occurrences as the 11-byte one.

crates/flowtilla-models/src/parse.rs:2081:72: replace - with + in OutputParser::scan_between -- same as parse.rs:1958:62: a 13-byte param.tail detects exactly the same tail + delta occurrences as the 11-byte one (whole tags in the window gate the path via has_end; split tags start within the last 10 bytes).

crates/flowtilla-models/src/parse.rs:2081:72: replace - with / in OutputParser::scan_between -- same as parse.rs:1958:62 for the 12-byte window: identical detection set.

crates/flowtilla-models/src/parse.rs:2085:26: replace += with *= in OutputParser::scan_between -- this branch sets ss = Done unconditionally, and every reader of scan.sp (the scan dispatch, rest(), start_str_value, sync_param_window) is gated on ss != Done or runs before reset_scan zeroes sp, so the rewritten sp is never read before it is discarded.

crates/flowtilla-models/src/parse.rs:2085:26: replace += with -= in OutputParser::scan_between -- same as the * mutant: sp >= 11 here so -= cannot underflow, and the value is never read after this branch sets ss = Done.

crates/flowtilla-models/src/parse.rs:2101:12: delete ! in OutputParser::scan_str -- whenever view && !has_end the window holds no whole PARAM_END (feed_track's view path re-checks tail + delta on every delta and the Str entry syncs the flag), so the partial branch and the fall-through hold path emit the same text and set the same fields for both final_ values; the one residual difference (wait_tags left true on a final feed) needs a -2 candidate tag behind sp, unreachable because sp only advances past tag-free windows.

## Round m2c: `crates/flowtilla-models/src/parse.rs` (part 3 of its survivors)

Ran on 866c236.

Each line: `parse.rs:<line>:<col>: <mutation> -- <reason>`. The file/line/col
match `crates/flowtilla-models/src/parse.rs` at that commit. Only this round's
survivors are listed; other parse.rs lines belong to the earlier parts.

### Equivalent

parse.rs:2087:21: replace > with >= in OutputParser::scan_str -- when safe==0 the guarded block is a no-op (push_args drops the empty escape and `sp += safe` adds 0), so `> 0` and `>= 0` behave identically.
parse.rs:2093:91: replace - with + in OutputParser::scan_str -- byte_tail window 13 vs 11: `param.tail` is consumed only by `contains(PARAM_END)` after `+delta`; an 11-byte carry suffices (a close spanning feeds needs at most PARAM_END.len()-1 = 11 prior bytes; the 12th byte arrives in the new delta), so has_end/wait_tags are unchanged.
parse.rs:2093:91: replace - with / in OutputParser::scan_str -- byte_tail window 12 vs 11: same suffix argument as 2093:+, the `param.tail` string is never emitted.
parse.rs:2138:17: replace > with >= in OutputParser::scan_str -- second (undecided-hold) block; at safe==0 the guarded body is a no-op (empty escape, sp+=0), so `>= 0` cannot emit anything the `> 0` guard skips.
parse.rs:2147:58: replace - with + in OutputParser::scan_str -- byte_tail window 13 vs 11: same `param.tail`-suffix argument; only contains(PARAM_END) reads it.
parse.rs:2147:58: replace - with / in OutputParser::scan_str -- byte_tail window 12 vs 11: same suffix argument; tail string never emitted.
parse.rs:2148:26: delete ! in OutputParser::scan_str -- the new `scan.view` is only observable through the next feed's `scan_str`, which is reached only via the stream-tools fast path or `!view`; at the point this line runs `has_end` (its negand) equals `PARAM_END in buf[sp..]`, and both flag values funnel to the same full-scan close decision.
parse.rs:2164:54: replace || with && in OutputParser::scan_raw -- `scan_raw` runs only when `final_ || has_end`, and `has_end` equals `PARAM_END in rest` (set in scan_between / set_buf / feed_track raw branch), so `has_end == rest.contains(PARAM_END)` and the operators agree.
parse.rs:2176:16: delete ! in OutputParser::scan_raw -- this branch runs only when `end < 0`, and `end < 0` with `final_` is only produced at true end-of-stream where finish discards `param.tail/has_end/wait_tags`; the update the mutant gates is never re-read.
parse.rs:2177:27: delete - in OutputParser::scan_raw -- `param_end_info` returns -2 or -1 for a non-close, never +1, so `end == -1` (the has_end reset) and the mutant's `end == 1` are both unreachable for +1 and agree on the reachable values.
parse.rs:2180:71: replace - with + in OutputParser::scan_raw -- byte_tail window 13 vs 11 for `param.tail`: only contains(PARAM_END) reads it; an 11-byte carry is detection-equivalent.
parse.rs:2180:71: replace - with / in OutputParser::scan_raw -- byte_tail window 12 vs 11: same suffix argument.
parse.rs:2183:71: replace - with + in OutputParser::scan_raw -- byte_tail window 13 vs 11: same suffix argument (wait_tags branch).
parse.rs:2183:71: replace - with / in OutputParser::scan_raw -- byte_tail window 12 vs 11: same suffix argument.
parse.rs:2241:58: replace - with + in OutputParser::sync_param_window -- byte_tail window 13 vs 11 for `param.tail`: contains(PARAM_END) only; detection-equivalent.
parse.rs:2241:58: replace - with / in OutputParser::sync_param_window -- byte_tail window 12 vs 11: same suffix argument.
parse.rs:2441:78: replace - with + in OutputParser::feed_track -- byte_tail window 13 vs 11 for `param.tail`: contains(PARAM_END) only; detection-equivalent.
parse.rs:2441:78: replace - with / in OutputParser::feed_track -- byte_tail window 12 vs 11: same suffix argument.
parse.rs:2452:82: replace - with + in OutputParser::feed_track -- byte_tail window 13 vs 11 for `param.tail`: contains(PARAM_END) only; detection-equivalent.
parse.rs:2452:82: replace - with / in OutputParser::feed_track -- byte_tail window 12 vs 11: same suffix argument.
parse.rs:2464:78: replace - with + in OutputParser::feed_track -- byte_tail window 13 vs 11 for `param.tail`: contains(PARAM_END) only; detection-equivalent.
parse.rs:2464:78: replace - with / in OutputParser::feed_track -- byte_tail window 12 vs 11: same suffix argument.
parse.rs:2496:58: replace < with <= in OutputParser::feed_reasoning -- `c` is the byte index of `call_open`, `i` of `think_close`; the two tags differ, so no byte index is both, `c == i` is impossible, and `c < i` equals `c <= i`. Holds for the default tags only: `ParserConfig.think_close`/`call_open` are public, and if one is a prefix of the other `c == i` is reachable (follow-up, not killed here).
parse.rs:2681:14: replace < with <= in OutputParser::feed_call -- `call_end` returns -1 or a byte offset >= 0, never 0 on the "not found" side and 0 means a found close, which takes the complete-call path where `call.check` is reset by `complete_call`/`reset_scan`; the only new trigger (`i == 0`) sets a flag that is overwritten before any read.
parse.rs:2767:44: replace && with || in OutputParser::finish -- the guard is `state == Call && scan.stream_tools`; `self.scall` is only Some while streaming, i.e. `stream_tools` is true whenever `state == Call` has a live streamed call, so if `state == Call` the `stream_tools` negand is already true and `||` adds no new entry; without `state == Call` the `self.scall.clone()` path cannot have a call.
parse.rs:2841:15: replace += with -= in byte_tail -- `byte_tail` stores only the ASCII close-tag tails read back via `contains(PARAM_END)`; a split char snapped forward (original) or backward (mutant) changes only non-ASCII bytes around an ASCII tag, never the tag bytes, so detection is unchanged (the `*=` variant, also reachable, is caught).
parse.rs:2955:14: replace < with <= in py_float -- the `x < 0.0` guard is inside `if x.is_infinite()`; every value reaching `py_float` comes from `serde_json::from_str`, which rejects `Infinity`/`NaN`, so the infinite branch is dead and the operator never runs.
parse.rs:2955:14: replace < with == in py_float -- same dead `is_infinite` branch; the sign test never executes.
parse.rs:2955:14: replace < with > in py_float -- same dead `is_infinite` branch; the sign test never executes.
parse.rs:2300:44: replace || with && in OutputParser::quoted_think_end -- `c == ' ' && c == '\t'` matches no character, so `trim_matches` is a no-op and the guard's first conjunct reduces to `!line.is_empty()`; the guard can only be entered when the odd-quote conjunct is true, which requires a quote in `line`, hence `line` is non-empty and contains non-whitespace, so the original `!line.trim_matches(|c| c == ' ' || c == '\t').is_empty()` is true too -- the compound guard has the same value either way.
parse.rs:2363:59: delete - in OutputParser::call_end -- `call_end` is reached only under the `self.call.has_end && (final_ || self.call.check)` guard, and `call.has_end` is set true exactly when `call_close` is in the buffer, so `self.buf.find(call_close)` always succeeds and the `map_or` default (the mutated value) is never returned.
parse.rs:2454:46: replace && with || in OutputParser::feed_track -- the mutant is `view || (ss == Str && !has_end)`: it admits the Str tracking whenever `view` is set, in any scan state; that branch only sets `param.has_end` from a PARAM_END in the carried tail, and outside `Str`/`Raw` `param.has_end` is never read and is overwritten when either state is entered (`sync_param_window`, the Raw entry); the `param.tail` it also rewrites is reset whenever `wait_tags` is set or a Str/Raw scan ends.
parse.rs:2454:75: replace && with || in OutputParser::feed_track -- the mutant is `(view && ss == Str) || !has_end`: it admits the tracking whenever `!has_end`, in any state; as for 2454:46 it can only set `param.has_end` on a real PARAM_END in the tail, and, as for 2454:46, a stray `has_end`/`tail` outside the tracked state is never read before it is re-derived, so streaming is unchanged.
parse.rs:2681:18: replace && with || in OutputParser::feed_call -- on the `i >= 0` side the `call.check = false` the mutant adds is overwritten by `complete_call`/`reset_scan` before any guard reads it; on the `i < 0` side with `final_` the state is Call only under a structural `call_end == -1` that coexists with `call.has_end`, and the parser is then committed to flushing the unterminated call as text, where `call.check` is not consulted again.

### Bugs

(Fixed in 253d080, PR #9.) `py_float` wrote the exponential mantissa with a doubled dot. `parse.rs:2981`
gates the write as `if !rest.is_empty() { write!(out, ".{rest}") }`, but `rest`
is the mantissa after its first digit and already carries the dot, so a value
with a fractional mantissa prints `2..5e-07` instead of Python's `2.5e-07`.

- Failing scenario: a raw (number) parameter with the text `2.5e-7` streams as
  `{"p":2..5e-07}` (expected `{"p":2.5e-07}`). This does not affect any
  survivor's kill: `2981`'s mutant is caught by the single-digit `1e-7` case
  (`1.e-07` vs `1e-07`), so no test pins the doubled-dot output.

## Round m3: flowtilla-models (Qwen4-35B-A3B encoding and related)

Ran on a26c616.

One line per survivor of this round that changes no
observable behaviour for any input. Every other survivor is killed by a test in
`crates/flowtilla-families/tests/mutants_models.rs`.

crates/flowtilla-models/src/byte_tok.rs:99:17: replace < with <= in ByteTokenizer::encode -- at i == text.len() the extra iteration matches no special (all are non-empty) and `chars().next()` is None, so it breaks, and i never exceeds len, so the loop ends identically
crates/flowtilla-models/src/jinja.rs:106:9: replace <impl std::fmt::Display for RequestMarker>::fmt -> std::fmt::Result with Ok(Default::default()) -- RequestMarker is private and never formatted: minijinja's Error Display prints only kind+detail, map_render_error reads detail(), and has_request_marker finds the marker by downcast_ref, so this fmt is unreachable
crates/flowtilla-models/src/jinja.rs:557:27: replace < with <= in py_json_number -- the guard is `f.is_infinite()`, so f is ±inf and never 0.0, where `<` and `<=` could differ
crates/flowtilla-models/src/pyfmt.rs:219:13: replace < with <= in push_py_escape -- the branches differ only at code == 0x100, which py_repr_numeric_escape never selects, so push_py_escape never receives it
crates/flowtilla-models/src/pyfmt.rs:221:20: replace < with <= in push_py_escape -- the largest code in py_repr_numeric_escape's set is 0x3000 < 0x10000, so both branches agree on every input that reaches the function
crates/flowtilla-families/src/qwen4/encoding.rs:366:26: replace < with <= in Qwen4Encoder::normalize_messages -- at i == last_user the message is the last user's, so `role_is(m, "assistant")` is false and the extra iteration clears nothing
crates/flowtilla-families/src/qwen4/encoding.rs:416:33: replace && with || in Qwen4Encoder::encode -- the effort-instruction block above always inserts a system message at index 0 (reasoning_effort is always one of SUPPORTED_REASONING_EFFORTS), so here msgs is never empty and msgs[0] is always system: both operators take the same branch for every input
crates/flowtilla-families/src/qwen4/encoding.rs:478:30: replace + with * in Qwen4Encoder::tool_call_id_index -- position feeds only reorder_tool_results' sort key `(pos, off)`, and shifting every position by the same -1 preserves the order; pos is discarded after sorting
crates/flowtilla-families/src/qwen4/encoding.rs:499:40: delete ! in Qwen4Encoder::tool_call_id_index -- the filtered name is only written to the "tool"/"name" keys of tool messages (reorder_tool_results), and no render path reads those keys (render_tool reads only content), so no output changes

### Bugs

None: every survivor is either killed by a new test in `tests/mutants_models.rs`
or shown equivalent above.

## Round m4: flowtilla-server and flowtilla-router

Ran on 2002168.

### Equivalent

(none)

### Not equivalent, not reachable from tests/ (follow-up)

An earlier pass listed these three as equivalent because the private, still-unwired `security::api_key_from_file` (dead code until the start-up wiring calls it) has no public door. Unreachable is not equivalent. Each mutant changes the answer for a plain key file, and a unit test in security.rs's own `#[cfg(test)]` module (where its other tests live, see crates/flowtilla-server/tests/rv_lc3.rs:11) kills it. That edits a src file, so it is outside this test-files-only branch; left as a follow-up for the integrator.

crates/flowtilla-server/src/security.rs:72:30: replace && with || in api_key_from_file -- a file holding `k` with no trailing newline: the original answers Ok("k"), the mutant takes `!ends_with('\n')` alone and answers the "longer than" Err.
crates/flowtilla-server/src/security.rs:72:8: delete ! in api_key_from_file -- a first line of exactly KEY_LINE_MAX bytes ending in its newline: the original answers Ok, the mutant answers the "longer than" Err.
crates/flowtilla-server/src/security.rs:72:44: replace >= with < in api_key_from_file -- the same `k` file without a newline: the original answers Ok("k"), the mutant (len 1 < KEY_LINE_MAX) answers the Err.

### Not equivalent, killable only with a forced branch choice (follow-up)

crates/flowtilla-server/src/routes/chat.rs:1262:42: replace > with >= in Reading::stalled -- An earlier claim (a frame is queued at least every 10 s, so `sent > pulled` whenever 60 s pass) does not hold at the stall check. Reachable state: every frame pulled (`sent == pulled`), then the driver task does not run for >= 60 s (process stopped or VM paused; tokio's Instant counts that time; or a paused-clock test's `advance(61 s)`), then the `select!` takes an empty delta (`write_delta` writes no frame for it) and the loop comes back to the check. The original streams on; the mutant cuts a client that has read everything. A paused-clock test with a fake engine that sends an empty delta could kill it, but the keep-alive timer is ready at the same instant and `select!` picks at random, so the test needs a forced branch order. Left as a follow-up.

### Bugs

None confirmed. Two possible ones from the review, checked separately (no source change in this round):

- registry.rs:152 `on_process_exited` drops the WHOLE pid tree when one process of it exits under no turn, so a sidecar's death takes the live main pid out of `Core::pids` too. `Core::pids` is the router's own processes (R1.2), so the card choice may then count the still-running engine's memory as an outside job's. Scenario: resident replica with tree [4243 main, 4244 sidecar], no turn; 4244 exits; 4243 still serves but is no longer in the books. The m4 test no longer pins either answer.
- registry.rs:152 ignores the report's generation (`_generation`), while placements.rs:259 checks it. Scenario: a ProcessExited naming an older generation, whose pid the current tree also holds (pid reuse), takes the current engine's tree out of the books. Rare (needs pid reuse); unconfirmed.

## Status of the m4 follow-ups

- `security.rs:72` ×3: killed by three unit tests in `security.rs`'s own test module (a separate fix PR).
- `routes/chat.rs:1262` (`>` to `>=` in `Reading::stalled`): not equivalent, but a test needs a forced `select!`
  branch order; a known gap of the phase-1 pull request.
- The two possible `registry.rs` bugs were checked twice, the second time independently: the whole-tree drop is
  unreachable (only a tree's leader pid is ever reported), and the ignored generation needs pid reuse in a
  millisecond window. Both are LOW hardening follow-ups (match `tree.first()`, check the generation as
  `placements.rs` does).
