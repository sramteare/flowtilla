//! The model cache's books: an LRU of parked replicas against one budget.
//!
//! Ported from `serve/tests/test_parking.py::Books` (the ram-room tree; the
//! card-choice tree has the same class with the same eight tests, only at
//! different line numbers). The keys here are `&str` as in the Python; the
//! cache is generic over the key and the core keys by `ReplicaId`.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_router::park::ModelCache;

/// Python: tests/test_parking.py::Books::test_a_budget_below_one_mib_is_refused
#[test]
fn a_budget_below_one_mib_is_refused() {
    let err = ModelCache::<&str>::new(0).expect_err("a budget of 0 must be refused");
    assert_eq!(err, "the model cache budget must be at least 1 MiB");
}

/// Python: tests/test_parking.py::Books::test_what_fits_evicts_nothing
#[test]
fn what_fits_evicts_nothing() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    c.add("a", 400);
    assert_eq!(c.eviction_for(600), Some(vec![]));
    assert_eq!(c.total_mib(), 400);
}

/// Python: tests/test_parking.py::Books::test_the_least_recently_used_goes_first_and_only_as_many_as_needed
#[test]
fn the_least_recently_used_goes_first_and_only_as_many_as_needed() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    for (k, mib) in [("a", 300), ("b", 300), ("c", 300)] {
        c.add(k, mib);
    }
    assert_eq!(c.eviction_for(200), Some(vec!["a"]));
    assert_eq!(c.eviction_for(500), Some(vec!["a", "b"]));
    assert_eq!(c.eviction_for(1000), Some(vec!["a", "b", "c"]));
}

/// Python: tests/test_parking.py::Books::test_parking_again_makes_it_the_most_recent
#[test]
fn parking_again_makes_it_the_most_recent() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    c.add("a", 300);
    c.add("b", 300);
    c.add("a", 350);
    assert_eq!(c.keys(), vec![&"b", &"a"]);
    assert_eq!(c.total_mib(), 650);
}

/// Python: tests/test_parking.py::Books::test_more_than_the_budget_never_fits
#[test]
fn more_than_the_budget_never_fits() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    c.add("a", 100);
    assert_eq!(c.eviction_for(1001), None);
    assert_eq!(c.eviction_for(1000), Some(vec!["a"]));
}

/// Python: tests/test_parking.py::Books::test_taking_a_model_returns_what_it_held
#[test]
fn taking_a_model_returns_what_it_held() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    c.add("a", 300);
    assert_eq!(c.take(&"a"), Some(300));
    assert!(!c.contains(&"a"));
    assert_eq!(c.total_mib(), 0);
}

/// Python: tests/test_parking.py::Books::test_over_budget_names_the_oldest_until_it_fits
#[test]
fn over_budget_names_the_oldest_until_it_fits() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    for (k, mib) in [("a", 500), ("b", 500), ("c", 500)] {
        c.add(k, mib);
    }
    assert_eq!(c.over_budget(), vec!["a"]);
    c.add("d", 900);
    assert_eq!(c.over_budget(), vec!["a", "b", "c"]);
}

/// Python: tests/test_parking.py::Books::test_low_ram_names_the_oldest_only_when_it_is_low_and_known
#[test]
fn low_ram_names_the_oldest_only_when_it_is_low_and_known() {
    let mut c = ModelCache::new(1000).expect("1000 is a legal budget");
    assert_eq!(c.short_of_ram(Some(10), 100), None); // nothing parked
    c.add("a", 300);
    c.add("b", 300);
    assert_eq!(c.short_of_ram(Some(99), 100), Some("a"));
    assert_eq!(c.short_of_ram(Some(100), 100), None);
    assert_eq!(c.short_of_ram(None, 100), None); // unreadable: nothing is guessed
}

/// Python: adapted: the Python keys by model object; the core keys by
/// `ReplicaId`, so the same books must work for that key type too.
#[test]
fn the_books_are_generic_over_the_key() {
    use flowtilla_router::core::types::ReplicaId;
    let mut c = ModelCache::<ReplicaId>::new(1000).expect("1000 is a legal budget");
    c.add(ReplicaId(7), 400);
    c.add(ReplicaId(9), 400);
    assert_eq!(c.held_mib(&ReplicaId(7)), Some(400));
    assert_eq!(c.eviction_for(300), Some(vec![ReplicaId(7)]));
    assert_eq!(c.len(), 2);
}
