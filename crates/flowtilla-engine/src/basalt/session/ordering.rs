//! The pool-scan helper the board steps share.

/// The FIRST index `better(candidate, current)` holds for, in pool order — Python's
/// `max(..., key=...)` keeps the first maximal element.
pub(crate) fn first_max(pool: &[usize], mut better: impl FnMut(usize, usize) -> bool) -> usize {
    let mut best = pool[0];
    for &c in &pool[1..] {
        if better(c, best) {
            best = c;
        }
    }
    best
}
