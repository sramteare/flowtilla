//! Expected values below were produced by running the Python reference:
//! `python3 -I -c '... sys.path.insert(0, "${BASALT_REF}"); from serve.util.text import ByteTokenizer ...'`

use basalt_models::byte_tokenizer::{ByteTokenizer, SPECIALS};

fn enc(text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
    ByteTokenizer::new().encode(text, parse_special, plain)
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
    assert_eq!(enc("hi", false, &[]), vec![104, 105]);
    assert_eq!(enc("hi", true, &[]), vec![104, 105]);
    assert_eq!(enc("", true, &[]), Vec::<u32>::new());
    // parse_special false: the special stays literal bytes
    assert_eq!(
        enc("<|im_start|>", false, &[]),
        vec![60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62]
    );
}

#[test]
fn encode_specials() {
    assert_eq!(
        enc("<|im_start|>user\nhi<|im_end|>", true, &[]),
        vec![256, 117, 115, 101, 114, 10, 104, 105, 257]
    );
    assert_eq!(
        enc("<|video_pad|><|vision_end|>", true, &[]),
        vec![262, 261]
    );
}

#[test]
fn encode_plain_spans_are_code_points_not_bytes() {
    // "café" is 5 code points but 6 bytes: the span (4, 15) covers only the special.
    assert_eq!(
        enc("café<|image_pad|>x", true, &[]),
        vec![99, 97, 102, 195, 169, 260, 120]
    );
    assert_eq!(
        enc("café<|image_pad|>x", true, &[(4, 15)]),
        vec![
            99, 97, 102, 195, 169, 60, 124, 105, 109, 97, 103, 101, 95, 112, 97, 100, 124, 62, 120
        ]
    );
    // 你好 are 3-byte code points: span (2, 12) in code points covers the special exactly.
    assert_eq!(
        enc("你好<|video_pad|>!", true, &[(2, 12)]),
        vec![
            228, 189, 160, 229, 165, 189, 60, 124, 118, 105, 100, 101, 111, 95, 112, 97, 100, 124,
            62, 33
        ]
    );
    assert_eq!(
        enc("你好<|video_pad|>!", true, &[(0, 2)]),
        vec![228, 189, 160, 229, 165, 189, 262, 33]
    );
    assert_eq!(
        enc("日本語テキスト<|endoftext|>", true, &[]),
        vec![
            230, 151, 165, 230, 156, 172, 232, 170, 158, 227, 131, 134, 227, 130, 173, 227, 130,
            185, 227, 131, 136, 258
        ]
    );
    // only the position where the special *starts* is tested against the spans
    assert_eq!(enc("a<|image_pad|>b", true, &[(1, 12)]), vec![
        97, 60, 124, 105, 109, 97, 103, 101, 95, 112, 97, 100, 124, 62, 98
    ]);
    assert_eq!(enc("a<|im_end|>b", true, &[(2, 5)]), vec![97, 257, 98]);
    assert_eq!(enc("<|im_end|>a<|im_end|>", true, &[(1, 10)]), vec![257, 97, 257]);
    assert_eq!(
        enc("xxx<|vision_start|>y", true, &[(3, 16)]),
        vec![
            120, 120, 120, 60, 124, 118, 105, 115, 105, 111, 110, 95, 115, 116, 97, 114, 116, 124,
            62, 121
        ]
    );
    assert_eq!(
        enc("<|im_start|><|im_start|>", true, &[(0, 12)]),
        vec![60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62, 256]
    );
    // a span that starts inside a special does not stop it; an empty span never does
    assert_eq!(enc("<|endoftext|>x", true, &[(0, 1)]), vec![
        60, 124, 101, 110, 100, 111, 102, 116, 101, 120, 116, 124, 62, 120
    ]);
    assert_eq!(enc("z", true, &[(0, 0)]), vec![122]);
}

#[test]
fn encode_multibyte_plain_span_after_multibyte_char() {
    // "aé" -> code points a, é; the span (2, 4) starts at the second <|im_end|> (code point index 2? no:
    // a=0, é=1, <= at 2 .. so span (2,4) covers the first special's first two characters only).
    let ids = enc("aé<|im_end|>b<|im_end|>c", true, &[(2, 4)]);
    assert_eq!(
        ids,
        vec![97, 195, 169, 60, 124, 105, 109, 95, 101, 110, 100, 124, 62, 98, 257, 99]
    );
}

#[test]
fn decode_replaces_invalid_utf8_like_python() {
    let tk = ByteTokenizer::new();
    assert_eq!(tk.decode(&[]), "");
    // b"\xff\xfe" -> two U+FFFD
    assert_eq!(tk.decode(&[255, 254]), "\u{fffd}\u{fffd}");
    assert_eq!(
        tk.decode(&[255]).chars().count(),
        1,
        "b\"\\xff\" is one U+FFFD"
    );
    // truncated 3-byte sequence: one U+FFFD
    assert_eq!(tk.decode(&[228, 184]), "\u{fffd}");
    // truncated 4-byte sequence: one U+FFFD
    assert_eq!(tk.decode(&[240, 159, 152]), "\u{fffd}");
    assert_eq!(tk.decode(&[195]), "\u{fffd}");
    // surrogate encoded in 3 bytes: three U+FFFD
    assert_eq!(tk.decode(&[237, 160, 128]), "\u{fffd}\u{fffd}\u{fffd}");
    // overlong 3-byte: three U+FFFD
    assert_eq!(tk.decode(&[224, 128, 128]), "\u{fffd}\u{fffd}\u{fffd}");
    assert_eq!(tk.decode(&[192, 128]), "\u{fffd}\u{fffd}");
    // 0xf5 is not a valid lead byte: four U+FFFD
    assert_eq!(tk.decode(&[245, 128, 128, 128]), "\u{fffd}\u{fffd}\u{fffd}\u{fffd}");
    assert_eq!(tk.decode(&[65, 255, 66]), "A\u{fffd}B");
    // valid sequences survive
    assert_eq!(tk.decode(&[228, 184, 128]), "一");
    assert_eq!(tk.decode(&[226, 130, 172]), "€");
}

#[test]
fn decode_specials_and_mix() {
    let tk = ByteTokenizer::new();
    assert_eq!(
        tk.decode(&[256, 262, 257, 261, 260, 258]),
        "<|im_start|><|video_pad|><|im_end|><|vision_end|><|image_pad|><|endoftext|>"
    );
    assert_eq!(tk.decode(&[104, 262, 105, 255, 195, 169]), "h<|video_pad|>i\u{fffd}é");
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
        assert_eq!(tk.decode(&tk.encode(text, true, &[])), text);
    }
}