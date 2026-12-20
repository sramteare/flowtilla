# Mutation testing (a): the TIMEOUT list split

Source: `logs/mutants-a/lists/timeouts.txt` (57 lines, 56 distinct mutants; the
co_resident line is listed twice), from the capped cargo-mutants runs on the
code changed since `phase1-close` (outputs in `logs/mutants-a/<crate>/mutants.out`,
per-mutant logs under `log/`). Tree: phase1 @ 2002168.

**A TIMEOUT counts as caught:** `.config/nextest.toml` sets
`slow-timeout = { period = "30s", terminate-after = 4 }`, so under the gate a
test that hangs is terminated and reported as a failure after about 120 s.

| Class | Meaning | Count |
|---|---|---|
| A | caught anyway: at least one test FAILS under the mutant (another test also hangs) | 15 |
| B | real hang: no test fails, the run only ends at the bound | 41 |
| C | slow-test artefact: the mutant terminates, just slowly | 0 |

## A: caught anyway

| Mutant | Function | Mutation | A test that fails |
|---|---|---|---|
| `flowtilla-models/src/byte_tok.rs:126:19` | `ByteTokenizer::encode` | binary op -> `-=` | `cuts_are_accepted_and_change_nothing` |
| `flowtilla-models/src/parse.rs:1093:9` | `JsonPrefix::after_value` | replace JsonPrefix::after_value body with () | `json_prefix_strings_with_escapes` |
| `flowtilla-models/src/parse.rs:1246:22` | `JsonPrefix::read_structure` | binary op -> `*` | `json_prefix_nested_object` |
| `flowtilla-models/src/parse.rs:1279:11` | `JsonPrefix::read_structure` | binary op -> `-` | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:135:5` | `off` | replace off body with 0 | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:135:5` | `off` | replace off body with 1 | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:148:5` | `find_from` | replace find_from body with 0 | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:148:5` | `find_from` | replace find_from body with 1 | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:151:35` | `find_from` | binary op -> `*` | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:1975:16` | `OutputParser::scan` | delete ! | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:2197:22` | `OutputParser::scan_raw` | binary op -> `-=` | `test_stream_tools_event_by_event_parity_and_linear_scaling` |
| `flowtilla-models/src/parse.rs:2406:21` | `OutputParser::feed` | binary op -> `!=` | `set_buf_maps_sp_by_characters` |
| `flowtilla-models/src/parse.rs:335:14` | `param_end_info` | binary op -> `<` | `set_buf_maps_sp_by_characters` |
| `flowtilla-server/src/security.rs:63:5` | `api_key_from_file` | replace api_key_from_file body with Ok(String::new()) | `security::tests::test_a_key_file_gives_its_first_line` |
| `flowtilla-server/src/security.rs:63:5` | `api_key_from_file` | replace api_key_from_file body with Ok("xyzzy".into()) | `security::tests::test_a_key_file_gives_its_first_line` |

## B: real hangs

| Mutant | Function | Mutation | Test that hangs |
|---|---|---|---|
| `flowtilla-models/src/byte_tok.rs:118:16` | `ByteTokenizer::encode` | delete ! | `cuts_are_accepted_and_change_nothing` |
| `flowtilla-models/src/parse.rs:1128:27` | `JsonPrefix::feed` | binary op -> `*` | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1144:9` | `JsonPrefix::read_string` | replace JsonPrefix::read_string body with 0 | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1144:9` | `JsonPrefix::read_string` | replace JsonPrefix::read_string body with 1 | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1145:14` | `JsonPrefix::read_string` | binary op -> `>=` | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1166:9` | `JsonPrefix::read_escape` | replace JsonPrefix::read_escape body with 0 | `json_prefix_strings_with_escapes` |
| `flowtilla-models/src/parse.rs:1166:9` | `JsonPrefix::read_escape` | replace JsonPrefix::read_escape body with 1 | `json_prefix_strings_with_escapes` |
| `flowtilla-models/src/parse.rs:1181:11` | `JsonPrefix::read_escape` | binary op -> `-` | `json_prefix_strings_with_escapes` |
| `flowtilla-models/src/parse.rs:1186:9` | `JsonPrefix::read_unicode` | replace JsonPrefix::read_unicode body with 0 | `json_prefix_strings_with_escapes` |
| `flowtilla-models/src/parse.rs:1186:9` | `JsonPrefix::read_unicode` | replace JsonPrefix::read_unicode body with 1 | `json_prefix_strings_with_escapes` |
| `flowtilla-models/src/parse.rs:1205:9` | `JsonPrefix::read_word` | replace JsonPrefix::read_word body with 0 | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1205:9` | `JsonPrefix::read_word` | replace JsonPrefix::read_word body with 1 | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1209:14` | `JsonPrefix::read_word` | binary op -> `==` | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1209:14` | `JsonPrefix::read_word` | binary op -> `>` | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1223:9` | `JsonPrefix::read_structure` | replace JsonPrefix::read_structure body with 0 | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1223:9` | `JsonPrefix::read_structure` | replace JsonPrefix::read_structure body with 1 | `json_prefix_ended_and_bad` |
| `flowtilla-models/src/parse.rs:1303:19` | `json_word_ok` | binary op -> `*=` | `json_prefix_numbers` |
| `flowtilla-models/src/parse.rs:1312:15` | `json_word_ok` | binary op -> `*=` | `json_prefix_numbers` |
| `flowtilla-models/src/parse.rs:1325:15` | `json_word_ok` | binary op -> `*=` | `json_prefix_numbers` |
| `flowtilla-models/src/parse.rs:151:17` | `find_from` | delete `-` (the `-1` miss value) | `parser_corpus` |
| `flowtilla-models/src/parse.rs:1984:9` | `OutputParser::scan_name` | replace OutputParser::scan_name body with true | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2018:9` | `OutputParser::scan_between` | replace OutputParser::scan_between body with true | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2023:26` | `OutputParser::scan_between` | binary op -> `*=` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2077:9` | `OutputParser::scan_str` | replace OutputParser::scan_str body with true | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2155:9` | `OutputParser::scan_raw` | replace OutputParser::scan_raw body with true | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2374:9` | `OutputParser::open_call` | replace OutputParser::open_call body with () | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2603:19` | `OutputParser::feed_content` | binary op -> `/=` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:2841:15` | `byte_tail` | binary op -> `*=` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:290:14` | `closes_again` | binary op -> `<` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:290:19` | `closes_again` | binary op -> `||` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:294:44` | `closes_again` | binary op -> `-` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:294:44` | `closes_again` | binary op -> `*` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:322:14` | `count_before` | binary op -> `*=` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:322:19` | `count_before` | binary op -> `-` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:385:44` | `param_end_info` | binary op -> `-` | `parser_corpus` |
| `flowtilla-models/src/parse.rs:385:44` | `param_end_info` | binary op -> `*` | `parser_corpus` |
| `crates/flowtilla-families/src/qwen4/dialect.rs:39:5` | `mark` | replace mark body with None | `parser_corpus` |
| `crates/flowtilla-families/src/qwen4/encoding.rs:520:16` | `Qwen4Encoder::reorder_tool_results` | delete ! | `encoding_corpus_segments_and_spans` |
| `crates/flowtilla-families/src/qwen4/encoding.rs:529:21` | `Qwen4Encoder::reorder_tool_results` | binary op -> `==` | `encoding_corpus_segments_and_spans` |
| `crates/flowtilla-families/src/qwen4/encoding.rs:529:21` | `Qwen4Encoder::reorder_tool_results` | binary op -> `>` | `encoding_corpus_segments_and_spans` |
| `flowtilla-router/src/schedule.rs:1279:5` | `co_resident` | replace co_resident body with true | `a_holder_that_exits_is_reaped_and_the_waiting_turn_proceeds` |

### B: loop cause by group (code reading; three confirmed by probe)

- **JsonPrefix readers** (`read_string`, `read_escape`, `read_unicode`, `read_word`, `read_structure` -> 0 or 1; `feed` 1128 `+`->`*`; `read_string` 1145 `>=`; `read_escape` 1181 `-`; `read_word` 1209): each returns the next index for `JsonPrefix::feed`'s loop. A body of 0 or 1 leaves the state unchanged at a fixed index; 1128 makes the whitespace step `i * cw` with `cw == 1`, so `i` stays put at any value; 1181 swaps between Escape and String at `i - 1` and `i`; 1209 (`<`->`==`/`>`) ends the word but leaves the state Word, so the next call returns `j == i`. In every case `feed` spins.
- **`json_word_ok`** (1303, 1312, 1325 `+=`->`*=`): each `k += 1` sits inside a digit `while` where `k >= 1`, so `k *= 1` never moves the cursor and the `while` spins.
- **Tag search** (`find_from` 151:17 delete `-`, so a miss returns 1 instead of -1 and the `at` loops in `closes_again`/`param_end_info` restart at 1 forever; `closes_again` 290:14, 290:19, 294:44; `count_before` 322:14, 322:19; `param_end_info` 385:44): each loop re-searches from `at + 1` or a counter step. A wrong sign, operator or guard either keeps the search on the same `at` or keeps a "found" condition true, so the `while` never ends. (`count_before` 322:19 `+`->`-` can instead panic on subtract overflow in a debug build when the needle sits near the start; it hangs when the first match is at `i >= len`, as in the corpus run.)
- **Output scan states** (`scan_name`, `scan_between`, `scan_str`, `scan_raw` -> true): `scan`'s loop continues while a state step reports progress; a step that always reports progress without moving `scan.sp` re-runs forever.
- **`scan_between`** 2023 `+=`->`*=`: the whitespace-skip `while let` inside `scan_between` does `sp *= 1` for ASCII whitespace, so `sp` never moves, at any value.
- **`open_call` -> ()**: hangs `OutputParser::feed`'s loop, not `scan`'s: the state stays Content and the buffer is never cut, so `feed_content` finds the same opener every pass.
- **`feed_content`** 2603 `-=`->`/=`: the trailing-newline trim `while j > 0 && buf[j-1] == b'\n' { j /= 1 }` never decreases `j`. It runs only with `trim_newlines` (the default config; Qwen4 sets it false), which corpus sessions use.
- **`byte_tail`** 2841 `+=`->`*=`: the snap to a char boundary does `start *= 1`, so a start inside a multibyte character never moves.
- **`qwen4_dialect::mark` -> None**: `mark` only builds `Qwen4Parser::new`'s config (dialect.rs:130-132); with None, `think_close`, `call_open` and `call_close` are all `""`. An empty tag matches at the current position with length 0, so `feed_content` opens a "call" at once, `open_call` cuts 0 bytes, and that repeats forever.
- **`Qwen4Encoder::reorder_tool_results`** 520:16 (delete `!`), 529:21 (`<`->`==`, `>`): a tool message reaches the collect loop with a guard that never admits it (or a non-tool one skips the `i += 1`), so the outer `while i < n` never advances `i`.
- **`ByteTokenizer::encode`** 118:16 (delete `!`): an unmatched character no longer takes the branch that advances `i`, so the encode loop spins.
- **Liveness hang (actor), on its own:** `flowtilla-router/src/schedule.rs:1279:5` `co_resident -> true`. In `co_resident`, `true` means "decide again" and `false` the wait (doc comment; caller at schedule.rs:1225-1229). With `true` always, `schedule()` hits `continue`, re-admits the same head and spins synchronously inside the actor. The actor never handles the holder's exit, so the test's reply never comes. The test is `#[tokio::test(start_paused = true)]` on a current-thread runtime, so the spin blocks the only thread.

### The three probes (300 s bound)

Script `logs/tmp/hangprobe.sh` in the mut-mto worktree. Each probe plants one mutant with `sed`, builds, runs one test as `timeout -s KILL 300 cargo test -q -p <crate> --test <file> -- --exact <test>` under `systemd-run --user -p MemoryMax=12G -p MemorySwapMax=0` and `choom -n 1000`, then restores the file (`git status` clean afterwards). Results in `logs/tmp/hangprobe.out`, per-run logs `logs/tmp/run-<name>.log`.

| Probe | Mutant | Test | Baseline | Mutant |
|---|---|---|---|---|
| p2603 | `parse.rs:2603:19` `j /= 1` | `qwen4_output_parser::parser_corpus` | 0 s, pass | killed at 300 s |
| e520 | `encoding.rs:520:16` delete `!` | `qwen4_encoding::encoding_corpus_segments_and_spans` | 0 s, pass | killed at 300 s |
| co1279 | `schedule.rs:1279:5` `co_resident -> true` | `actor_pid::a_holder_that_exits_is_reaped_and_the_waiting_turn_proceeds` | 0 s, pass | killed at 300 s |

## Result

No new tests: A is caught by failing asserts, and B by nextest's terminate-after. (a)-timeouts is closed.

## Follow-up (LOW)

- Actor-level liveness test with an explicit deadline, so a grant that never comes fails in seconds rather than 120 s (`co_resident -> true` above). The deadline must be enforced outside the runtime thread (e.g. the actor run on a spawned OS thread joined with a wall-clock bound): a `tokio::time::timeout` inside the current-thread, paused-clock test cannot fire while `schedule()` spins.
