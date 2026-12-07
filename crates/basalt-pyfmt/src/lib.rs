fn split_sci(s: &str) -> (String, i32) {
    let (mant, exp) = match s.split_once('e') {
        Some(pair) => pair,
        None => (s, "0"),
    };
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let exp: i32 = exp.parse().unwrap_or(0);
    (digits, exp)
}

fn round_trips(digits: &str, exp: i32, x: f64) -> bool {
    if digits.is_empty() {
        return false;
    }
    let mut s = String::with_capacity(digits.len() + 8);
    s.push_str(&digits[..1]);
    if digits.len() > 1 {
        s.push('.');
        s.push_str(&digits[1..]);
    }
    s.push('e');
    s.push_str(&exp.to_string());
    match s.parse::<f64>() {
        Ok(v) => v.to_bits() == x.to_bits(),
        Err(_) => false,
    }
}

fn shortest(x: f64) -> (String, i32) {
    let (digits, exp) = split_sci(&format!("{:e}", x));
    if round_trips(&digits, exp, x) {
        return (digits, exp);
    }
    let mut last = (String::from("0"), 0);
    for p in 0..=17usize {
        let (d, e) = split_sci(&format!("{:.*e}", p, x));
        if round_trips(&d, e, x) {
            return (d, e);
        }
        last = (d, e);
    }
    last
}

fn zeros(n: usize) -> String {
    "0".repeat(n)
}

fn sci(digits: &str, exp: i32) -> String {
    let mut s = String::new();
    s.push_str(&digits[..1]);
    if digits.len() > 1 {
        s.push('.');
        s.push_str(&digits[1..]);
    }
    s.push('e');
    if exp < 0 {
        s.push('-');
    } else {
        s.push('+');
    }
    let mag = exp.unsigned_abs().to_string();
    if mag.len() < 2 {
        s.push('0');
    }
    s.push_str(&mag);
    s
}

fn positional(digits: &str, exp: i32, force_point: bool) -> String {
    let mut s = String::new();
    if exp >= 0 {
        let int_len = (exp + 1) as usize;
        if digits.len() <= int_len {
            s.push_str(digits);
            s.push_str(&zeros(int_len - digits.len()));
            if force_point {
                s.push_str(".0");
            }
        } else {
            s.push_str(&digits[..int_len]);
            s.push('.');
            s.push_str(&digits[int_len..]);
        }
    } else {
        s.push_str("0.");
        s.push_str(&zeros((-exp - 1) as usize));
        s.push_str(digits);
    }
    s
}

fn special(x: f64) -> Option<&'static str> {
    if x.is_nan() {
        Some("nan")
    } else if x.is_infinite() {
        if x < 0.0 {
            Some("-inf")
        } else {
            Some("inf")
        }
    } else {
        None
    }
}

/// Python 3 `repr(float(x))`.
pub fn repr(x: f64) -> String {
    if let Some(s) = special(x) {
        return s.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let (digits, exp) = shortest(x.abs());
    let mut s = String::new();
    if x.is_sign_negative() {
        s.push('-');
    }
    if exp < -4 || exp >= 16 {
        s.push_str(&sci(&digits, exp));
    } else {
        s.push_str(&positional(&digits, exp, true));
    }
    s
}

/// Python 3 `format(x, "g")`.
pub fn g(x: f64) -> String {
    if let Some(s) = special(x) {
        return s.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let (mut digits, exp) = split_sci(&format!("{:.5e}", x.abs()));
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    let mut s = String::new();
    if x.is_sign_negative() {
        s.push('-');
    }
    if exp < -4 || exp >= 6 {
        s.push_str(&sci(&digits, exp));
    } else {
        s.push_str(&positional(&digits, exp, false));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specials() {
        assert_eq!(repr(f64::NAN), "nan");
        assert_eq!(repr(f64::INFINITY), "inf");
        assert_eq!(repr(f64::NEG_INFINITY), "-inf");
        assert_eq!(repr(-0.0), "-0.0");
        assert_eq!(repr(0.0), "0.0");
        assert_eq!(g(f64::NAN), "nan");
        assert_eq!(g(f64::INFINITY), "inf");
        assert_eq!(g(f64::NEG_INFINITY), "-inf");
        assert_eq!(g(-0.0), "-0");
        assert_eq!(g(0.0), "0");
    }

    #[test]
    fn layout_switches() {
        assert_eq!(repr(0.0001), "0.0001");
        assert_eq!(repr(1e-5), "1e-05");
        assert_eq!(repr(1e15), "1000000000000000.0");
        assert_eq!(repr(1e16), "1e+16");
        assert_eq!(g(100000.0), "100000");
        assert_eq!(g(1e6), "1e+06");
        assert_eq!(g(1.23457e-5), "1.23457e-05");
    }
}
