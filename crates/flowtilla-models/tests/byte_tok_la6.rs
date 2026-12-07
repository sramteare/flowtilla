#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Ported prototype tests for `flowtilla_models::byte_tok` against the Python
//! reference `serve/util/text.py:10-40`. `plain` spans and `cuts` are UTF-8
//! byte offsets here; the Python takes code-point indices, so spans over
//! non-ASCII text are converted in the comments. Expected values marked
//! "Python:" were produced by running
//! `/home/ripper/dev/basalt-builds/basalt-live-main/.venv/bin/python -I -c 'import sys; sys.path.insert(0, "/home/ripper/dev/basalt-builds/basalt-live-main"); from serve.util.text import ByteTokenizer; ...'`

use flowtilla_models::byte_tok::{ByteTokError, ByteTokenizer, SPECIALS};

fn enc(text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32> {
    ByteTokenizer::new().encode(text, parse_special, plain, cuts).unwrap()
}

#[test]
fn specials_list_matches_reference() {
    assert_eq!(
        SPECIALS,
        [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
            "<|video_pad|>",
        ]
    );
}

#[test]
fn encode_plain_bytes_and_no_parse() {
    assert_eq!(enc("hi", false, &[], &[]), vec![104, 105]);
    assert_eq!(enc("hi", true, &[], &[]), vec![104, 105]);
    assert_eq!(enc("", true, &[], &[]), Vec::<u32>::new());
    // parse_special false: the special stays literal bytes
    assert_eq!(
        enc("<|im_start|>", false, &[], &[]),
        vec![60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62]
    );
}

#[test]
fn encode_specials() {
    assert_eq!(
        enc("<|im_start|>user\nhi<|im_end|>", true, &[], &[]),
        vec![256, 117, 115, 101, 114, 10, 104, 105, 257]
    );
    assert_eq!(enc("<|video_pad|><|vision_end|>", true, &[], &[]), vec![262, 261]);
}

#[test]
fn encode_plain_spans_are_byte_offsets() {
    // "café" is 5 code points but 6 bytes; the special starts at byte 5.
    assert_eq!(
        enc("café<|image_pad|>x", true, &[], &[]),
        vec![99, 97, 102, 195, 169, 260, 120]
    );
    // The byte span (5, 16) is the Python's code-point span (4, 15): it
    // covers only the special.
    // Python: encode("café<|image_pad|>x", True, ((4, 15),)) ->
    //   [99, 97, 102, 195, 169, 60, 124, 105, 109, 97, 103, 101, 95, 112, 97, 100, 124, 62, 120]
    assert_eq!(
        enc("café<|image_pad|>x", true, &[(5, 16)], &[]),
        vec![99, 97, 102, 195, 169, 60, 124, 105, 109, 97, 103, 101, 95, 112, 97, 100, 124, 62, 120]
    );
    // 你好 are 3-byte code points: the special starts at byte 6, the byte
    // span (6, 17) is the Python's code-point span (2, 12).
    // Python: encode("你好<|video_pad|>!", True, ((2, 12),)) ->
    //   [228, 189, 160, 229, 165, 189, 60, 124, 118, 105, 100, 101, 111, 95, 112, 97, 100, 124, 62, 33]
    assert_eq!(
        enc("你好<|video_pad|>!", true, &[(6, 17)], &[]),
        vec![228, 189, 160, 229, 165, 189, 60, 124, 118, 105, 100, 101, 111, 95, 112, 97, 100, 124, 62, 33]
    );
    // The byte span (0, 6) covers only 你好, so the special parses.
    assert_eq!(
        enc("你好<|video_pad|>!", true, &[(0, 6)], &[]),
        vec![228, 189, 160, 229, 165, 189, 262, 33]
    );
    assert_eq!(
        enc("日本語テキスト<|endoftext|>", true, &[], &[]),
        vec![
            230, 151, 165, 230, 156, 172, 232, 170, 158, 227, 131, 134, 227, 130, 173, 227, 130, 185, 227, 131, 136,
            258
        ]
    );
    // only the byte offset where the special *starts* is tested against the spans
    assert_eq!(
        enc("a<|image_pad|>b", true, &[(1, 12)], &[]),
        vec![97, 60, 124, 105, 109, 97, 103, 101, 95, 112, 97, 100, 124, 62, 98]
    );
    assert_eq!(enc("a<|im_end|>b", true, &[(2, 5)], &[]), vec![97, 257, 98]);
    assert_eq!(enc("<|im_end|>a<|im_end|>", true, &[(1, 10)], &[]), vec![257, 97, 257]);
    assert_eq!(
        enc("xxx<|vision_start|>y", true, &[(3, 16)], &[]),
        vec![120, 120, 120, 60, 124, 118, 105, 115, 105, 111, 110, 95, 115, 116, 97, 114, 116, 124, 62, 121]
    );
    assert_eq!(
        enc("<|im_start|><|im_start|>", true, &[(0, 12)], &[]),
        vec![60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62, 256]
    );
    // a span that starts inside a special does not stop it; an empty span never does
    assert_eq!(
        enc("<|endoftext|>x", true, &[(0, 1)], &[]),
        vec![60, 124, 101, 110, 100, 111, 102, 116, 101, 120, 116, 124, 62, 120]
    );
    assert_eq!(enc("z", true, &[(0, 0)], &[]), vec![122]);
}

#[test]
fn encode_multibyte_plain_span_after_multibyte_char() {
    // "aé<|im_end|>b<|im_end|>c": a is byte 0, é bytes 1-2, the first special
    // bytes 3..13. The byte span (3, 5) is the Python's code-point span
    // (2, 4): it covers the first special's start but not the second's.
    // Python: encode("aé<|im_end|>b<|im_end|>c", True, ((2, 4),)) ->
    //   [97, 195, 169, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 98, 257, 99]
    let ids = enc("aé<|im_end|>b<|im_end|>c", true, &[(3, 5)], &[]);
    assert_eq!(
        ids,
        vec![97, 195, 169, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 98, 257, 99]
    );
}

#[test]
fn plain_span_over_special_after_multibyte_char() {
    // a is byte 0, é bytes 1-2, the special bytes 3..13. The byte span
    // (3, 13) is the Python's code-point span (2, 12): the special stays
    // literal.
    // Python: encode("aé<|im_end|>c", True, ((2, 12),)) ->
    //   [97, 195, 169, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 99]
    assert_eq!(
        enc("aé<|im_end|>c", true, &[(3, 13)], &[]),
        vec![97, 195, 169, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 99]
    );
}

#[test]
fn cuts_are_accepted_and_change_nothing() {
    // One id per byte: a cut changes nothing (text.py:22). The cut at 8 and
    // the cut at 11 sit inside the special (bytes 2..12) and change nothing.
    // Python: encode("hi<|im_end|>", True, (), (2, 8, 11)) -> [104, 105, 257]
    assert_eq!(enc("hi<|im_end|>", true, &[], &[2, 8, 11]), vec![104, 105, 257]);
    // cuts on every char boundary of "café" (bytes: c, a, f, é=3-4, end 5)
    assert_eq!(enc("café", true, &[], &[0, 1, 2, 3, 5]), enc("café", true, &[], &[]));
}

#[test]
fn bad_offset_cut_mid_char_and_past_end() {
    let tk = ByteTokenizer::new();
    // é is bytes [195, 169]: a cut at 1 is inside the character.
    assert_eq!(tk.encode("é", true, &[], &[1]), Err(ByteTokError::BadOffset(1)));
    // A cut past the end (text "hi" is 2 bytes).
    assert_eq!(tk.encode("hi", true, &[], &[3]), Err(ByteTokError::BadOffset(3)));
    // The same refusals for plain endpoints.
    assert_eq!(tk.encode("é", true, &[(0, 1)], &[]), Err(ByteTokError::BadOffset(1)));
    assert_eq!(tk.encode("hi", true, &[(0, 3)], &[]), Err(ByteTokError::BadOffset(3)));
}

#[test]
fn decode_replaces_invalid_utf8_like_python() {
    let tk = ByteTokenizer::new();
    assert_eq!(tk.decode(&[]).unwrap(), "");
    // b"\xff\xfe" -> two U+FFFD
    assert_eq!(tk.decode(&[255, 254]).unwrap(), "\u{fffd}\u{fffd}");
    assert_eq!(
        tk.decode(&[255]).unwrap().chars().count(),
        1,
        "b\"\\xff\" is one U+FFFD"
    );
    // truncated 3-byte sequence: one U+FFFD
    assert_eq!(tk.decode(&[228, 184]).unwrap(), "\u{fffd}");
    // truncated 4-byte sequence: one U+FFFD
    assert_eq!(tk.decode(&[240, 159, 152]).unwrap(), "\u{fffd}");
    assert_eq!(tk.decode(&[195]).unwrap(), "\u{fffd}");
    // surrogate encoded in 3 bytes: three U+FFFD
    assert_eq!(tk.decode(&[237, 160, 128]).unwrap(), "\u{fffd}\u{fffd}\u{fffd}");
    // overlong 3-byte: three U+FFFD
    assert_eq!(tk.decode(&[224, 128, 128]).unwrap(), "\u{fffd}\u{fffd}\u{fffd}");
    assert_eq!(tk.decode(&[192, 128]).unwrap(), "\u{fffd}\u{fffd}");
    // 0xf5 is not a valid lead byte: four U+FFFD
    assert_eq!(
        tk.decode(&[245, 128, 128, 128]).unwrap(),
        "\u{fffd}\u{fffd}\u{fffd}\u{fffd}"
    );
    assert_eq!(tk.decode(&[65, 255, 66]).unwrap(), "A\u{fffd}B");
    // valid sequences survive
    assert_eq!(tk.decode(&[228, 184, 128]).unwrap(), "一");
    assert_eq!(tk.decode(&[226, 130, 172]).unwrap(), "€");
}

#[test]
fn decode_lone_continuation_byte_is_replacement_char() {
    // Python: decode([169]) -> '\ufffd'
    //         decode([169, 128, 65]) -> '\ufffd\ufffdA'
    //         decode([228, 184, 128, 228, 184]) -> '一\ufffd'
    let tk = ByteTokenizer::new();
    assert_eq!(tk.decode(&[169]).unwrap(), "\u{fffd}");
    assert_eq!(tk.decode(&[169, 128, 65]).unwrap(), "\u{fffd}\u{fffd}A");
    assert_eq!(tk.decode(&[228, 184, 128, 228, 184]).unwrap(), "一\u{fffd}");
}

#[test]
fn decode_refuses_id_at_or_above_the_special_range_end() {
    // Python: decode([263]) -> IndexError: list index out of range
    let tk = ByteTokenizer::new();
    assert_eq!(tk.decode(&[263]), Err(ByteTokError::IdOutOfRange(263)));
    assert_eq!(tk.decode(&[262]).unwrap(), "<|video_pad|>");
}

#[test]
fn decode_specials_and_mix() {
    let tk = ByteTokenizer::new();
    assert_eq!(
        tk.decode(&[256, 262, 257, 261, 260, 258]).unwrap(),
        "<|im_start|><|video_pad|><|im_end|><|vision_end|><|image_pad|><|endoftext|>"
    );
    assert_eq!(
        tk.decode(&[104, 262, 105, 255, 195, 169]).unwrap(),
        "h<|video_pad|>i\u{fffd}é"
    );
}

#[test]
fn control_tokens_are_all_the_specials() {
    // Python: control_tokens == ['<|im_start|>', '<|im_end|>', '<|endoftext|>',
    //   '<|vision_start|>', '<|image_pad|>', '<|vision_end|>', '<|video_pad|>']
    // ALWAYS is empty, so the property lists every special, in order.
    let tk = ByteTokenizer::new();
    assert_eq!(tk.control_tokens(), SPECIALS.to_vec());
}

#[test]
fn roundtrip_encode_decode() {
    let tk = ByteTokenizer::new();
    for text in [
        "hello",
        "你好 café",
        "<|im_start|>system\nhi<|im_end|>",
        "plain <|image_pad|> text",
    ] {
        let ids = tk.encode(text, true, &[], &[]).unwrap();
        assert_eq!(tk.decode(&ids).unwrap(), text);
    }
}
