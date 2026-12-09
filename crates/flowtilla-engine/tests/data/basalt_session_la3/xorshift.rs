//! The seeded xorshift (no new dependency) shared by the LA3 property tests: run 2's
//! `basalt_session_la3_solo.rs` and run 6d's `basalt_session_la3_batch_prop.rs` include it
//! with `#[path]`, like `support.rs` is part of `basalt_session_la3_batch.rs`.

/// A seeded xorshift (no new dependency).
pub struct XorShift(pub u64);

impl XorShift {
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn flip(&mut self) -> bool {
        self.below(2) == 0
    }
}
