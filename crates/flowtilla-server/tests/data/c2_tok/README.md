# c2_tok

A copy of `../lc5b_tok` (the same `vocab.json` - the same 262 entries - the same
`token_type.json` and `tokenizer.json`, `pre: qwen4`) whose `merges.txt` carries NO
usable merge, for `tests/basalt_c2_chat_binary.rs`.

Why: `lc5b_tok`'s one merge is `a b`, and its result `ab` has no `vocab.json` entry,
so `Bpe::encode_plain` raises `TokenOutsideVocab("ab")` on any rendered prompt holding
that pair - the session's background encode of the prompt then fails, and the cases
whose render holds "ab" answer 500 instead of Python's 200. Python's real tokenizer has
no such hole, so the fixture must not either.

`lc5b_tok` itself is left as it is: `flowtilla-engine`'s `le1b_r2` `reply_golden`
relies on that refusal.

The one line `merges.txt` holds is `<|im_end|> <|im_end|>`, which is no merge that can
ever fire: `Bpe` parses every line as a pair of vocabulary entries (`bpe.rs`
`from_parts` - a line that is not two space-separated vocabulary entries is
`MergeNotPair`/`MergeUnknownToken`, so the file can be neither empty nor carry a
trailing newline), while the pre-tokenizer produces pieces and the BPE loop splits each
piece into single characters before it ever looks a pair up, so a rank keyed on a
multi-character token can never match.
Nothing merges; every piece encodes to its characters, and all 256 byte spellings are
vocabulary entries. The file ends without a newline, as `lc5b_tok`'s does: a trailing
newline is a second, empty line, and `MergeNotPair` refuses it.