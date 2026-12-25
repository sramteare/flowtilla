#![allow(clippy::unwrap_used, clippy::expect_used)]
//! The `"joyai-llm"` pre-tokenizer's split, always-run: [`Bpe::split`] against
//! Python's `_split` on the three `JOYAI_PATTERNS` regexes applied IN TURN
//! (basalt @ 0db0a4faa tools/tokenizer.py:47-53,79,237-254), with
//! `ignore_merges` OFF (tools/tokenizer.py:82-84,124 - `"joyai-llm"` is not in
//! `IGNORE_MERGES`, so a piece that is a vocabulary entry still merges).
//!
//! The pack parity - the real DeepSeek-V4.1 vocabulary through `encode`, ids
//! and the corpus's recorded `pieces` - lives in `tests/deepseek41_tokenizer.rs`
//! and runs only with `FLOWTILLA_DEEPSEEK41_PACK`; this file pins the split
//! itself, the pre's acceptance and the refusals, so it runs with or without
//! the pack. The mechanism of the IN-TURN loop (gaps, tails, empty matches) is
//! pinned with synthetic patterns in the `bpe::tests` module of
//! `src/bpe.rs`.
//!
//! Every expected piece list and id list below came from running Python's own
//! `Tokenizer._split` / `Tokenizer.encode` on these texts (the generator
//! command; the pieces were never hand-written). BASALT is a basalt checkout
//! at 0db0a4faa:
//!
//! ```text
//! $BASALT/.venv/bin/python - "$BASALT" <<'PY'
//! import sys
//! sys.path.insert(0, sys.argv[1] + "/tools")
//! import tokenizer
//! joyai = tokenizer.Tokenizer(["a"], [], pre="joyai-llm")
//! qwen35 = tokenizer.Tokenizer(["a"], [], pre="qwen35")
//! TEXTS = [
//!     "1234567", "7", "123", "1234", "12345",
//!     "価は1234567円！Hello, 世界…",
//!     "日本語ひらがなカタカナabc1234567HELLO, ！あア",
//!     "世界你好", "abc123def", "a\u0001\u0001b", "abc\u0001\u0001", "",
//!     "a\n\n\nb", "  leading and trailing  ", "e\u0301\u0301 combining",
//!     "\u0000\u0001\u007f control", "\u00a0non-breaking\u00a0space",
//!     "\u2028\u2029", "😀🚀🇺🇸",
//!     "wait... what?! (really) [yes] {ok} -- done", "don't stopbelievin' it",
//!     "a \t b \n c", "x" * 5000, "Hello, world! 123",
//! ]
//! for text in TEXTS:
//!     print(repr(text), joyai._split(text))   # tools/tokenizer.py:237-254
//! print("qwen35:", qwen35._split("Hello, world! 123"))
//! print("qwen35:", qwen35._split("価は1234567円！Hello, 世界…"))
//! # the encode wiring: the 256 byte-alphabet chars + "123" at id 256, no merges
//! btu = tokenizer.bytes_to_unicode()
//! tok = tokenizer.Tokenizer([btu[b] for b in range(256)] + ["123"], [], pre="joyai-llm")
//! print("encode:", tok.encode("123"), tok.encode("1234567"), tok.encode("a1b"))
//! PY
//! ```

use flowtilla_models::bpe::{Bpe, BpeError};
use serde_json::Value;

/// The 256 byte-alphabet chars at ids 0..255 (id = byte) plus `"123"` at id
/// 256, the one merge `b c` and no special tokens: the shape
/// `qwen4_tokenizer.rs` and `deepseek41_tokenizer.rs` use. `"123"` is what
/// pins `ignore_merges` OFF in `encode_routes_the_pieces_through_the_merges`:
/// the piece `"123"` IS a vocabulary entry, and `encode` must still merge it
/// to its characters.
fn tiny_parts() -> (String, String, String) {
    let mut tokens: Vec<String> = flowtilla_models::bpe::bytes_to_unicode()
        .iter()
        .map(ToString::to_string)
        .collect();
    tokens.push("123".to_string());
    let mut vocab = serde_json::Map::new();
    for (id, token) in tokens.iter().enumerate() {
        vocab.insert(token.clone(), Value::from(id));
    }
    let types = vec![1i64; tokens.len()];
    (
        serde_json::to_string(&vocab).unwrap(),
        "b c".to_string(),
        serde_json::to_string(&types).unwrap(),
    )
}

fn bpe(pre: &str) -> Bpe {
    let (vocab, merges, types) = tiny_parts();
    Bpe::from_parts(&vocab, &merges, &types, pre).unwrap()
}

/// The pieces [`Bpe::split`] returns for `text` under `pre`, as owned strings.
fn pieces_of(pre: &str, text: &str) -> Vec<String> {
    bpe(pre).split(text).unwrap().into_iter().map(String::from).collect()
}

#[test]
fn digit_runs_split_into_groups_of_up_to_three() {
    // \p{N}{1,3}: the run of 7 the task names, and the runs of 1, 3, 4 and 5
    // digits the corpus also carries. A run of 4 is "123" then "4" - the
    // quantifier is greedy but bounded at three.
    assert_eq!(pieces_of("joyai-llm", "1234567"), ["123", "456", "7"]);
    assert_eq!(pieces_of("joyai-llm", "7"), ["7"]);
    assert_eq!(pieces_of("joyai-llm", "123"), ["123"]);
    assert_eq!(pieces_of("joyai-llm", "1234"), ["123", "4"]);
    assert_eq!(pieces_of("joyai-llm", "12345"), ["123", "45"]);
}

#[test]
fn mixed_cjk_kana_latin_and_punctuation() {
    // Regex 1 pulls the digit runs, regex 2 the CJK/hiragana/katakana runs,
    // regex 3 the letters, punctuation and whitespace - in that order, each
    // splitting only what the previous left. Note "円" alone (regex 2) next to
    // "！" alone (regex 3), and " ！" as one piece (regex 3's prefix + run).
    assert_eq!(
        pieces_of("joyai-llm", "価は1234567円！Hello, 世界…"),
        ["価は", "123", "456", "7", "円", "！", "Hello", ",", " ", "世界", "…"]
    );
    assert_eq!(
        pieces_of("joyai-llm", "日本語ひらがなカタカナabc1234567HELLO, ！あア"),
        [
            "日本語ひらがなカタカナ",
            "abc",
            "123",
            "456",
            "7",
            "HELLO",
            ",",
            " ！",
            "あア"
        ]
    );
}

#[test]
fn a_text_regex_one_does_not_match_stays_whole() {
    // No digit anywhere: \p{N}{1,3} matches nothing, so regex 2 receives the
    // whole text and matches the CJK run; regex 3 leaves it as its tail.
    // Python: ['世界你好'].
    assert_eq!(pieces_of("joyai-llm", "世界你好"), ["世界你好"]);
}

#[test]
fn a_text_regex_two_does_not_match_keeps_regex_ones_pieces() {
    // No CJK/kana: regex 2 leaves both pieces of regex 1 alone, and regex 3
    // matches "abc" and "def", leaving "123" as the tail. Python:
    // ['abc', '123', 'def'].
    assert_eq!(pieces_of("joyai-llm", "abc123def"), ["abc", "123", "def"]);
}

#[test]
fn gaps_between_matches_stay_pieces() {
    // "a\u{1}\u{1}b": regex 3 matches "a" and "\u{1}b" (its optional prefix
    // class admits U+0001), so the middle U+0001 is a GAP - kept as its own
    // piece, not dropped and not glued to a neighbour. Python: ['a', '\x01',
    // '\x01b'].
    assert_eq!(pieces_of("joyai-llm", "a\u{1}\u{1}b"), ["a", "\u{1}", "\u{1}b"]);
}

#[test]
fn the_tail_after_the_last_match_stays_a_piece() {
    // "abc\u{1}\u{1}": regex 3 matches "abc" and then nothing - the control
    // run at the end is the TAIL, kept as a piece. Python: ['abc',
    // '\x01\x01'].
    assert_eq!(pieces_of("joyai-llm", "abc\u{1}\u{1}"), ["abc", "\u{1}\u{1}"]);
}

#[test]
fn empty_text_is_no_pieces() {
    // pieces = [text] = [""], and no regex matches nor tails an empty piece,
    // so the list empties. Python: [].
    assert_eq!(pieces_of("joyai-llm", ""), Vec::<String>::new());
}

#[test]
fn whitespace_and_newlines() {
    // Regex 3's \s alternatives: a newline run is one piece, leading and
    // trailing spaces keep their own pieces, and a space before a word joins
    // it (" b"). Python: ['a', '\n\n\n', 'b']; [' ', ' leading', ' and',
    // ' trailing', '  ']; ['a', ' \t', ' b', ' \n', ' c'].
    assert_eq!(pieces_of("joyai-llm", "a\n\n\nb"), ["a", "\n\n\n", "b"]);
    assert_eq!(
        pieces_of("joyai-llm", "  leading and trailing  "),
        [" ", " leading", " and", " trailing", "  "]
    );
    assert_eq!(pieces_of("joyai-llm", "a \t b \n c"), ["a", " \t", " b", " \n", " c"]);
}

#[test]
fn combining_marks_attach_to_their_base_letter() {
    // "e" + two U+0301 is ONE piece: regex 3's letter class is
    // [\p{L}\p{M}]+, marks included (the qwen35 pattern's rule, kept here).
    // Python: ['e\u0301\u0301', ' combining'].
    assert_eq!(
        pieces_of("joyai-llm", "e\u{301}\u{301} combining"),
        ["e\u{301}\u{301}", " combining"]
    );
}

#[test]
fn control_runs_nbsp_and_line_separators() {
    // A control run no regex matches stays one GAP piece; U+00A0 is admitted
    // by regex 3's optional prefix class ([^\r\n\p{L}\p{P}\p{S}]? - it is
    // neither \r\n nor L/P/S), so it joins the word after it instead of
    // matching as \s; U+2028/U+2029 are \s in the Python's regex, so
    // \s+(?!\S) takes both as one piece. Python: ['\x00\x01\x7f', ' control'];
    // ['\xa0non', '-breaking', '\xa0space']; ['\u2028\u2029'].
    assert_eq!(
        pieces_of("joyai-llm", "\u{0}\u{1}\u{7f} control"),
        ["\u{0}\u{1}\u{7f}", " control"]
    );
    assert_eq!(
        pieces_of("joyai-llm", "\u{a0}non-breaking\u{a0}space"),
        ["\u{a0}non", "-breaking", "\u{a0}space"]
    );
    assert_eq!(pieces_of("joyai-llm", "\u{2028}\u{2029}"), ["\u{2028}\u{2029}"]);
}

#[test]
fn emoji_are_one_piece() {
    // Emoji are \p{So}: regex 3's ` ?[\p{P}\p{S}]+` takes the whole run,
    // flag included. Python: ['😀🚀🇺🇸'].
    assert_eq!(pieces_of("joyai-llm", "😀🚀🇺🇸"), ["😀🚀🇺🇸"]);
}

#[test]
fn punctuation_runs_and_apostrophes() {
    // Regex 3's first alternative is the ASCII punctuation class followed by
    // [A-Za-z]+ - so "'t" is one piece and a bare "'" another; a punctuation
    // run with a leading space keeps the space (" ("). Python: ['wait',
    // '...', ' what', '?!', ' (', 'really', ')', ' [', 'yes', ']', ' {',
    // 'ok', '}', ' --', ' done']; ['don', "'t", ' stopbelievin', "'", ' it'].
    assert_eq!(
        pieces_of("joyai-llm", "wait... what?! (really) [yes] {ok} -- done"),
        ["wait", "...", " what", "?!", " (", "really", ")", " [", "yes", "]", " {", "ok", "}", " --", " done"]
    );
    assert_eq!(
        pieces_of("joyai-llm", "don't stopbelievin' it"),
        ["don", "'t", " stopbelievin", "'", " it"]
    );
}

#[test]
fn a_long_word_is_one_piece() {
    // 5000 letters: regex 3's [\p{L}\p{M}]+ takes them all - one piece, no
    // split at any length. Python: ['x' * 5000].
    let long = "x".repeat(5000);
    assert_eq!(pieces_of("joyai-llm", &long), [long.as_str()]);
}

#[test]
fn the_qwen_pres_keep_the_single_pattern_split() {
    // The one-pattern path is unchanged (qwen4 / qwen35, the QWEN35_PATTERN
    // findall): "123" splits one digit at a time there - the contrast with
    // joyai-llm's "123" above - and "！Hello" is one qwen35 piece (its
    // optional-prefix letter class) where joyai-llm keeps "！" alone.
    // Python (qwen35): ['Hello', ',', ' world', '!', ' ', '1', '2', '3'];
    // ['価は', '1', '2', '3', '4', '5', '6', '7', '円', '！Hello', ',', ' 世界', '…'].
    for pre in ["qwen35", "qwen4"] {
        assert_eq!(
            pieces_of(pre, "Hello, world! 123"),
            ["Hello", ",", " world", "!", " ", "1", "2", "3"],
            "pre {pre:?}"
        );
        assert_eq!(
            pieces_of(pre, "価は1234567円！Hello, 世界…"),
            ["価は", "1", "2", "3", "4", "5", "6", "7", "円", "！Hello", ",", " 世界", "…"],
            "pre {pre:?}"
        );
    }
}

#[test]
fn encode_routes_the_pieces_through_the_merges_not_the_whole_vocab() {
    // `ignore_merges` is OFF for "joyai-llm" (it is not in IGNORE_MERGES,
    // tools/tokenizer.py:82-84,124): "123" is vocabulary entry 256, yet the
    // piece "123" still goes through the (empty) merges to its characters
    // [49, 50, 51] - with ignore_merges on it would be the single token 256.
    // The pieces come from the split: "1234567" -> ['123', '456', '7'] and
    // "a1b" -> ['a', '1', 'b']. Python: [49, 50, 51]; [49, 50, 51, 52, 53,
    // 54, 55]; [97, 49, 98].
    let bpe = bpe("joyai-llm");
    assert_eq!(bpe.encode("123", false, &[], &[]).unwrap(), [49, 50, 51]);
    assert_eq!(
        bpe.encode("1234567", false, &[], &[]).unwrap(),
        [49, 50, 51, 52, 53, 54, 55]
    );
    assert_eq!(bpe.encode("a1b", false, &[], &[]).unwrap(), [97, 49, 98]);
}

#[test]
fn every_other_pre_is_still_refused() {
    // "hy_v4" shares JOYAI_PATTERNS (tools/tokenizer.py:55,91,97) and is ported
    // (tests/hy4flash_split.rs); "gemma3" is unported and is refused with
    // UnsupportedPre, not encoded as if it were a ported pre.
    let (vocab, merges, types) = tiny_parts();
    assert_eq!(
        Bpe::from_parts(&vocab, &merges, &types, "gemma3").unwrap_err(),
        BpeError::UnsupportedPre("gemma3".to_string()),
        "pre \"gemma3\" must be refused"
    );
    // "gemma4" is ported (the SentencePiece path); these byte-level parts have no <0xNN> tokens, so it is refused for that.
    assert_eq!(
        Bpe::from_parts(&vocab, &merges, &types, "gemma4").unwrap_err(),
        BpeError::NoByteFallback(0)
    );
    // The ported pres build on the same parts.
    for pre in ["qwen4", "qwen35", "joyai-llm", "hy_v4"] {
        assert!(Bpe::from_parts(&vocab, &merges, &types, pre).is_ok(), "pre {pre:?}");
    }
}
