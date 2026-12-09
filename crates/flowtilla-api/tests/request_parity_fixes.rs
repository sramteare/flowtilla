//! The `OpenAI` request-parity fixes of `crates/flowtilla-api/src/openai/request.rs`,
//! each one a Python behaviour the translation refused or reworded - F13, F14 and
//! F15 of `docs/followups.md`, and the three MEDIUMs the review of them found -
//! driven through the public translation the route calls (`request::chat_request`),
//! the only seam an integration test has:
//!
//! * a `logit_bias` key of ASCII digits is its token whatever its leading zeros
//!   (`serve/api/logit_bias.py` 20-22 `normalize`: `[0-9]+` then `int(key)`), a
//!   run `u64` cannot hold answers the out-of-vocabulary text Python's unbounded
//!   `int` reaches (23-24), and an empty key, a sign, a space or a non-digit
//!   stays refused;
//! * the `mirostat` refusal is Python's one text, with no ", not {value}" tail,
//!   and a `mirostat` that is not a number is not checked at all
//!   (`serve/config.py` 585-587 `checked_sampling`: `_num(m) and m > 0`);
//! * a JSON integer past `i64::MAX` is the number Python's `_num` reads it as
//!   (`serve/config.py` 511-516), so `temperature` takes `18446744073709551615`;
//!   `seed` cannot - the engine's field is an `i64` and is sent what it holds -
//!   so it refuses with that range rather than clamping, and a key whose own
//!   range excludes the value still refuses with its own message.
//!
//! Python: basalt @ 0db0a4faa, `serve/`.

use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_engine::generate::GenRequest;
use serde_json::{json, Map, Value};

/// The one `mirostat` refusal, byte for byte Python's (basalt @ 0db0a4faa,
/// `serve/config.py` 585-587): `checked_sampling` raises this one text for
/// every `mirostat` above zero, so it names no value.
const MIROSTAT_REFUSAL: &str = "mirostat: not supported (its state spans the reply, which the \
     speculative windows cannot follow); use top_k/top_p/min_p or the horde list filters";

/// `18446744073709551615`, the largest JSON integer `serde_json` holds as a
/// `u64` and no `i64`: Python's `_num`/`_whole` take it, and so does the
/// translation - except for `seed`, whose engine field cannot carry it.
const ABOVE_I64: u64 = u64::MAX;

/// The body as the fields map the translation reads; a body that is not an
/// object is no body at all.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the body must be a JSON object")
    }
}

/// The translation of a body that must translate.
fn translates(body: Value) -> GenRequest {
    match chat_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(request) => request,
        Err(message) => panic!("the body must translate, refused with: {message}"),
    }
}

/// The translation's refusal of a body that must not translate.
fn refuses(body: Value) -> String {
    match chat_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(request) => panic!("the body must be refused, it translated to: {request:?}"),
        Err(message) => message,
    }
}

// ---- logit_bias: the key is its digits, leading zeros included -------------------------------------------------

/// Python: `serve/api/logit_bias.py` 20-22 `normalize` (basalt @ 0db0a4faa):
/// `re.fullmatch(r"[0-9]+", str(key))` and then `int(key)`, so a leading zero is
/// a zero and `"007"` is token 7, `"0007"` the same and `"0"` token 0. The port
/// asked the key to round-trip (`token.to_string() == *key`) and refused every
/// one of them.
#[test]
fn a_logit_bias_key_of_digits_is_its_token_whatever_the_leading_zeros() {
    assert_eq!(
        translates(json!({"logit_bias": {"007": 1.0}})).sampling.logit_bias,
        vec![(7, 1.0)]
    );
    assert_eq!(
        translates(json!({"logit_bias": {"0007": -2.5}})).sampling.logit_bias,
        vec![(7, -2.5)]
    );
    assert_eq!(
        translates(json!({"logit_bias": {"0": 0.0}})).sampling.logit_bias,
        vec![(0, 0.0)]
    );
}

/// Python: the same `normalize`'s first refusal (basalt @ 0db0a4faa,
/// `serve/api/logit_bias.py` 20-22): a key that is not a run of ASCII digits is
/// named as it stands, in Python's `repr` quotes. The fix keeps every one of
/// these refused - an empty key, both signs, a space and a non-digit.
#[test]
fn a_logit_bias_key_that_is_not_a_run_of_digits_is_refused() {
    for key in ["", "+7", " 7", "7a", "-1"] {
        assert_eq!(
            refuses(json!({"logit_bias": {key: 1.0}})),
            format!("logit_bias: '{key}' is not a token id (a non-negative whole number)")
        );
    }
}

/// Python: `serve/api/logit_bias.py` 20-24 (basalt @ 0db0a4faa): `[0-9]+` matches
/// a run of any length and `int(key)` takes it, so a key past `u64` is still an
/// id and the bound at 23 (`token > 2**31 - 1`) answers its out-of-vocabulary
/// text with the value's own digits. The port's `u64` parse failed on the run and
/// answered "is not a token id" instead.
#[test]
fn a_logit_bias_key_past_u64_answers_the_out_of_vocabulary_text() {
    assert_eq!(
        refuses(json!({"logit_bias": {"99999999999999999999": 1.0}})),
        "logit_bias: token id 99999999999999999999 is outside the model's vocabulary"
    );
    // `int()` prints the value, so the leading zeros are gone from the text too.
    assert_eq!(
        refuses(json!({"logit_bias": {"00099999999999999999999": 1.0}})),
        "logit_bias: token id 99999999999999999999 is outside the model's vocabulary"
    );
}

// ---- mirostat: one text, naming no value -----------------------------------------------------------------------

/// Python: `serve/config.py` 585-587 `checked_sampling` (basalt @ 0db0a4faa):
/// the refusal is one string for every `mirostat` above zero and carries no
/// ", not {value}" tail. The port appended the value's `repr`, so its 400 said
/// more than Python's.
#[test]
fn a_mirostat_above_zero_is_refused_with_pythons_one_text() {
    assert_eq!(refuses(json!({"mirostat": 1})), MIROSTAT_REFUSAL);
    // Python's `m > 0` leaves zero alone, so a zero is not a refusal.
    translates(json!({"mirostat": 0}));
}

/// Python: the same raise for a float (basalt @ 0db0a4faa, `serve/config.py`
/// 585-587): `2.0` is above zero like `1` is, and the text names no value, so
/// both answers are the one string.
#[test]
fn a_float_mirostat_above_zero_is_refused_with_the_same_text() {
    assert_eq!(refuses(json!({"mirostat": 2.0})), MIROSTAT_REFUSAL);
}

/// Python: `serve/config.py` 585-587 `checked_sampling` (basalt @ 0db0a4faa)
/// reads `m is not None and _num(m) and m > 0`, so a `mirostat` that is not a
/// number is not checked at all and the request goes through as Python lets it:
/// a string, a bool, a list and an object. The port read every value as a number
/// and refused the ones that are not.
#[test]
fn a_mirostat_that_is_not_a_number_is_ignored() {
    for mirostat in [json!("2"), json!(true), json!([1]), json!({"m": 1})] {
        let request = translates(json!({"mirostat": mirostat, "temperature": 0.3}));
        assert_eq!(request.sampling.temperature, Some(0.3), "{mirostat}");
    }
}

// ---- numbers past i64::MAX: Python's ints are unbounded --------------------------------------------------------

/// Python: `serve/config.py` 511-516 `_num` (basalt @ 0db0a4faa) is true for any
/// `int`, and `18446744073709551615` is one, so `temperature` takes it as the
/// float `float(v)` reads of it. The port's guard was `is_i64() || is_f64()`,
/// which a `serde_json` `u64` above `i64::MAX` is neither, so it refused the
/// value Python accepts.
#[test]
fn a_temperature_above_i64_max_is_a_number() {
    let request = translates(json!({"temperature": ABOVE_I64}));
    // `float(18446744073709551615)` is 2**64: the int rounds up to the power of
    // two, in Python as in the `f64` here.
    assert_eq!(request.sampling.temperature, Some(1.844_674_407_370_955_2e19));
}

/// Python: `serve/config.py` 540's seed range `-2**63 <= v < 2**64` (basalt @
/// 0db0a4faa) takes `2**64 - 1` and its int is unbounded, but the engine's seed
/// field is an `i64` and it is sent what that field holds. Clamping
/// `18446744073709551615` to `i64::MAX` would send a different seed than the
/// request named and get a different reply, so `seed` refuses with the range the
/// field carries - and a seed the field can hold still goes through.
#[test]
fn a_seed_above_i64_max_is_refused_not_clamped() {
    assert_eq!(
        refuses(json!({"seed": ABOVE_I64})),
        "seed: expected an integer from -2**63 to 2**63-1 (the engine's seed is a signed 64-bit \
         integer), not 18446744073709551615"
    );
    // The low end of Python's range is the field's own, and is taken.
    let request = translates(json!({"seed": i64::MIN}));
    assert_eq!(request.sampling.seed, Some(i64::MIN));
}

/// Python: `serve/config.py` 530-551 `SAMPLING_KEYS` (basalt @ 0db0a4faa) keeps
/// each key's own range, and `checked_sampling` names the first one out of it:
/// `penalty_last_n` is `0..4096` and `min_p` is `0 <= v <= 1`, so both refuse
/// `18446744073709551615` with their own text however wide the number reading
/// got.
#[test]
fn a_key_whose_range_excludes_the_big_number_still_refuses_it() {
    assert_eq!(
        refuses(json!({"penalty_last_n": ABOVE_I64})),
        "penalty_last_n: expected an integer 0..4096 (the engine's penalty window), not 18446744073709551615"
    );
    assert_eq!(
        refuses(json!({"min_p": ABOVE_I64})),
        "min_p: expected 0 <= min_p <= 1, not 18446744073709551615"
    );
}
