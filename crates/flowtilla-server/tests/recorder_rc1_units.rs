//! The RC1b recorder's unit-level rules through its public API: the UTC clock
//! and date arithmetic, the text-or-base64 and redaction helpers, the record
//! shape, and the store's refusal, mode and retention rules.
//!
//! These moved out of the recorder source modules so the library's production
//! files carry no test-only lint suppressions; the same tests run here over the
//! public types.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

mod clock {
    use flowtilla_server::recorder::clock::{
        civil_from_days, day_name, days_from_civil, days_in_month, http_date, is_leap, iso_ms, parse_day,
        parse_day_file, utc_from_secs,
    };

    /// The epoch itself is day 0, 1970-01-01T00:00:00.000Z.
    #[test]
    fn the_epoch_is_day_zero() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(iso_ms(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(day_name(0), "1970-01-01");
    }

    /// A known modern date round-trips: 2026-12-17 (the day this work landed).
    #[test]
    fn a_known_date_round_trips() {
        let days = days_from_civil(2026, 12, 17);
        assert_eq!(civil_from_days(days), (2026, 12, 17));
        // 2026-12-17T00:00:00Z is `days` whole days after the epoch.
        let secs = u64::try_from(days).expect("a modern date is positive") * 86_400;
        let (year, month, day, hour, minute, second) = utc_from_secs(secs);
        assert_eq!((year, month, day), (2026, 12, 17));
        assert_eq!((hour, minute, second), (0, 0, 0));
    }

    /// The civil algorithms agree with each other across a spread of dates,
    /// including a leap day and a century non-leap.
    #[test]
    fn civil_round_trips_across_the_calendar() {
        for (year, month, day) in [
            (1970, 1, 1),
            (1999, 12, 31),
            (2000, 2, 29),
            (2024, 2, 29),
            (1900, 3, 1),
            (2100, 3, 1),
            (2026, 12, 17),
        ] {
            assert_eq!(civil_from_days(days_from_civil(year, month, day)), (year, month, day));
        }
        assert!(is_leap(2000) && is_leap(2024) && !is_leap(1900) && !is_leap(2100));
        assert_eq!(days_in_month(2024, 2), 29);
        assert_eq!(days_in_month(2023, 2), 28);
    }

    /// `parse_day` takes exactly the date shape and rejects a non-date, as
    /// `DATE_RE` plus `datetime.date`'s `ValueError` skip does.
    #[test]
    fn parse_day_takes_only_real_dates() {
        assert_eq!(parse_day("2026-12-17"), Some((2026, 12, 17)));
        assert_eq!(parse_day("2024-02-29"), Some((2024, 2, 29)));
        assert_eq!(parse_day("2023-02-29"), None);
        assert_eq!(parse_day("2026-13-01"), None);
        assert_eq!(parse_day("2026-00-10"), None);
        assert_eq!(parse_day("0000-01-01"), None);
        assert_eq!(parse_day("2026-12-32"), None);
        assert_eq!(parse_day("2026-12-1"), None);
        assert_eq!(parse_day("26-12-17"), None);
        assert_eq!(parse_day("2026/12/17"), None);
        assert_eq!(parse_day("notes"), None);
        assert_eq!(parse_day_file("2026-12-17.jsonl"), Some((2026, 12, 17)));
        assert_eq!(parse_day_file("2026-12-17.txt"), None);
        assert_eq!(parse_day_file("2026-13-01.jsonl"), None);
    }

    /// The HTTP date header matches hyper's IMF-fixdate shape: the epoch is a
    /// Thursday, and a known modern UTC instant keeps its weekday and month.
    #[test]
    fn http_date_is_imf_fixdate() {
        assert_eq!(http_date(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        // 2026-12-17T19:18:00Z is a Thursday.
        let secs = u64::try_from(days_from_civil(2026, 12, 17)).expect("a modern date is positive") * 86_400
            + 19 * 3600
            + 18 * 60;
        assert_eq!(http_date(secs), "Thu, 17 Dec 2026 19:18:00 GMT");
    }

    /// The ISO stamp carries milliseconds and the trailing `Z`, and agrees with
    /// [`day_name`] for the same instant (the record's `start` and its day file
    /// come off one `now_utc`).
    #[test]
    fn iso_ms_carries_millis_and_z() {
        let stamp = iso_ms(1_800_000_000, 42);
        // `YYYY-MM-DDTHH:MM:SS.mmmZ` is 24 characters.
        assert_eq!(stamp.len(), 24, "{stamp}");
        // The last five characters are the millisecond and the `Z`; the first ten
        // are the day file's stem, and the eleventh is the `T`.
        assert_eq!(&stamp[stamp.len() - 5..], ".042Z", "{stamp}");
        assert_eq!(&stamp[..10], day_name(1_800_000_000), "{stamp}");
        assert_eq!(&stamp[10..11], "T");
        // The same instant with zero milliseconds reads `.000Z`.
        let zero = iso_ms(1_800_000_000, 0);
        assert_eq!(&zero[zero.len() - 5..], ".000Z");
    }
}

mod record {
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use flowtilla_server::recorder::record::{encode_chunks, random_id, redact_headers, text_or_b64, Record, REDACTED};

    /// `text_or_b64` is Python's: text for UTF-8, base64 otherwise.
    #[test]
    fn text_or_b64_splits_on_utf8() {
        assert_eq!(text_or_b64(b"hello"), ("hello".to_owned(), false));
        assert_eq!(text_or_b64(b""), (String::new(), false));
        // A valid multi-byte UTF-8 sequence is text.
        assert_eq!(text_or_b64("é".as_bytes()), ("é".to_owned(), false));
        // A lone continuation byte is not UTF-8: base64, flagged.
        let (text, flag) = text_or_b64(&[0xff, 0xfe]);
        assert!(flag);
        assert_eq!(STANDARD.decode(&text).unwrap_or_default(), vec![0xff, 0xfe]);
    }

    /// Redaction replaces the value of every secret header, case-insensitively,
    /// and keeps every other header's value.
    #[test]
    fn redaction_covers_every_secret_header() {
        let pairs = vec![
            ("Authorization".to_owned(), "Bearer secret".to_owned()),
            ("authorization".to_owned(), "lower secret".to_owned()),
            ("Proxy-Authorization".to_owned(), "p".to_owned()),
            ("X-Api-Key".to_owned(), "k".to_owned()),
            ("api-key".to_owned(), "k2".to_owned()),
            ("Cookie".to_owned(), "session=x".to_owned()),
            ("Set-Cookie".to_owned(), "a=b".to_owned()),
            ("Content-Type".to_owned(), "application/json".to_owned()),
            ("X-Other".to_owned(), "kept".to_owned()),
        ];
        let redacted = redact_headers(&pairs);
        assert_eq!(redacted[0], ("Authorization".to_owned(), REDACTED.to_owned()));
        assert_eq!(redacted[1], ("authorization".to_owned(), REDACTED.to_owned()));
        assert_eq!(redacted[2], ("Proxy-Authorization".to_owned(), REDACTED.to_owned()));
        assert_eq!(redacted[3], ("X-Api-Key".to_owned(), REDACTED.to_owned()));
        assert_eq!(redacted[4], ("api-key".to_owned(), REDACTED.to_owned()));
        assert_eq!(redacted[5], ("Cookie".to_owned(), REDACTED.to_owned()));
        assert_eq!(redacted[6], ("Set-Cookie".to_owned(), REDACTED.to_owned()));
        // Non-secret headers keep their values.
        assert_eq!(redacted[7], ("Content-Type".to_owned(), "application/json".to_owned()));
        assert_eq!(redacted[8], ("X-Other".to_owned(), "kept".to_owned()));
        // No real secret value survives anywhere in the output.
        let json = serde_json::to_string(&redacted).unwrap_or_default();
        assert!(!json.contains("secret"), "{json}");
        assert!(!json.contains("session=x"), "{json}");
    }

    /// `encode_chunks` is Python's: all text when every piece is UTF-8, every
    /// piece base64 when any one is not.
    #[test]
    fn chunks_go_base64_when_any_piece_is_not_utf8() {
        let text_pieces = vec![(1.0, b"aa".to_vec()), (2.0, b"bb".to_vec())];
        let (chunks, flag) = encode_chunks(&text_pieces);
        assert!(!flag);
        assert_eq!(chunks, vec![(1.0, "aa".to_owned()), (2.0, "bb".to_owned())]);

        // The second piece is a lone continuation byte: the whole record goes
        // base64, first piece included.
        let mixed = vec![(1.0, b"aa".to_vec()), (2.0, vec![0xff])];
        let (chunks, flag) = encode_chunks(&mixed);
        assert!(flag);
        assert_eq!(chunks[0], (1.0, STANDARD.encode(b"aa")));
        assert_eq!(chunks[1], (2.0, STANDARD.encode(&[0xff][..])));
    }

    /// A record serialises with the v1 keys in order and the right types.
    #[test]
    fn record_serialises_to_the_v1_shape() {
        let record = Record {
            v: 1,
            id: "0".repeat(32),
            start: "1970-01-01T00:00:00.000Z".to_owned(),
            method: "GET".to_owned(),
            path: "/health".to_owned(),
            req_headers: vec![("host".to_owned(), "x".to_owned())],
            req_body: String::new(),
            req_body_b64: false,
            status: Some(200),
            resp_headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            chunks: vec![(0.0, "{}".to_owned())],
            chunks_b64: false,
            end_ms: 1.5,
            error: None,
            truncated: false,
        };
        let line = record.to_line();
        assert!(line.ends_with(b"\n"));
        let value: serde_json::Value = serde_json::from_slice(&line).unwrap_or_default();
        assert_eq!(value["v"], 1);
        assert_eq!(value["status"], 200);
        assert_eq!(value["error"], serde_json::Value::Null);
        assert_eq!(value["truncated"], false);
        assert!(value["req_headers"].is_array());
        assert!(value["chunks"].is_array());
        // The keys come out in the Python's order.
        let object = value.as_object().expect("the record is a JSON object");
        let keys: Vec<&str> = object.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "v",
                "id",
                "start",
                "method",
                "path",
                "req_headers",
                "req_body",
                "req_body_b64",
                "status",
                "resp_headers",
                "chunks",
                "chunks_b64",
                "end_ms",
                "error",
                "truncated",
            ]
        );
    }

    /// A record with no response yet serialises `status: null` and the
    /// pre-header disconnect error, the shape RC1a writes for a client that
    /// left before headers (`recorder.py`'s `status = None`).
    #[test]
    fn a_pre_header_disconnect_has_null_status() {
        let record = Record {
            v: 1,
            id: "0".repeat(32),
            start: "1970-01-01T00:00:00.000Z".to_owned(),
            method: "GET".to_owned(),
            path: "/".to_owned(),
            req_headers: vec![],
            req_body: String::new(),
            req_body_b64: false,
            status: None,
            resp_headers: vec![],
            chunks: vec![],
            chunks_b64: false,
            end_ms: 0.0,
            error: Some("client disconnected".to_owned()),
            truncated: false,
        };
        let value: serde_json::Value = serde_json::from_slice(&record.to_line()).unwrap_or_default();
        assert!(value["status"].is_null(), "{value}");
        assert_eq!(value["error"], "client disconnected");
    }

    /// `random_id` gives 32 hex chars, and two calls differ.
    #[test]
    fn random_id_is_32_hex_chars() {
        let a = random_id();
        let b = random_id();
        assert_eq!(a.len(), 32);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }
}

mod store {
    use std::io::Read;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};

    use flowtilla_server::recorder::store::{append_record, check_store, list_record_files, prepare_store};

    /// A scratch directory that removes itself on drop, under the system temp
    /// dir with a per-test name. The store tests never write outside it.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("flowtilla_rc1b_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("the scratch dir");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A store under a `.git` parent is refused, naming git.
    #[test]
    fn a_git_parent_is_refused() {
        let scratch = Scratch::new("git_parent");
        let repo = scratch.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        std::fs::create_dir_all(repo.join("store")).unwrap();
        let err = check_store(&repo.join("store")).unwrap_err();
        assert!(err.contains(".git"), "{err}");
        assert!(err.contains("git"), "{err}");
    }

    /// A symlink at the store path is refused rather than followed, with or
    /// without a trailing slash (the slash otherwise makes `symlink_metadata`
    /// follow the leaf).
    #[test]
    fn a_symlink_store_is_refused() {
        let scratch = Scratch::new("symlink");
        let real = scratch.path().join("real");
        std::fs::create_dir_all(&real).unwrap();
        let link = scratch.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let err = check_store(&link).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        let with_slash = PathBuf::from(format!("{}/", link.display()));
        let err = check_store(&with_slash).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
        let with_dot = link.join(".");
        let err = check_store(&with_dot).unwrap_err();
        assert!(err.contains("symlink"), "{err}");
    }

    /// Newly created store parents are mode 0700 as well, and the leaf is 0700.
    #[test]
    fn created_store_parents_are_0700() {
        let scratch = Scratch::new("parents");
        let leaf = scratch.path().join("a").join("b").join("store");
        prepare_store(&leaf).unwrap();
        #[cfg(unix)]
        for dir in [
            scratch.path().join("a"),
            scratch.path().join("a").join("b"),
            leaf.clone(),
        ] {
            let mode = std::fs::metadata(&dir).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "{}: {mode:o}", dir.display());
        }
    }

    /// `prepare_store` makes a 0700 directory and forces 0700 on an existing one
    /// that has group/other bits.
    #[test]
    fn prepare_store_is_0700() {
        let scratch = Scratch::new("prepare");
        let store = scratch.path().join("store");
        prepare_store(&store).unwrap();
        #[cfg(unix)]
        {
            let mode = std::fs::metadata(&store).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "{mode:o}");
            std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o755)).unwrap();
            prepare_store(&store).unwrap();
            let mode = std::fs::metadata(&store).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "{mode:o}");
        }
    }

    /// `append_record` writes a 0600 day file and appends whole lines.
    #[test]
    fn append_record_is_0600_and_appends() {
        let scratch = Scratch::new("append");
        let store = scratch.path().join("store");
        prepare_store(&store).unwrap();
        let day = store.join("2026-12-17.jsonl");
        append_record(&day, b"{\"v\":1}\n").unwrap();
        append_record(&day, b"{\"v\":1}\n").unwrap();
        #[cfg(unix)]
        {
            let mode = std::fs::metadata(&day).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "{mode:o}");
        }
        let mut contents = String::new();
        std::fs::File::open(&day)
            .unwrap()
            .read_to_string(&mut contents)
            .unwrap();
        assert_eq!(contents.lines().count(), 2);
    }

    /// `list_record_files` takes only date-shaped, real-date, regular files.
    #[test]
    fn list_takes_only_record_files() {
        let scratch = Scratch::new("list");
        let store = scratch.path().join("store");
        prepare_store(&store).unwrap();
        std::fs::write(store.join("2026-12-17.jsonl"), b"{}\n").unwrap();
        std::fs::write(store.join("2026-12-16.jsonl"), b"{}\n").unwrap();
        std::fs::write(store.join("notes.txt"), b"keep").unwrap();
        std::fs::write(store.join("2026-13-01.jsonl"), b"{}\n").unwrap();
        let files = list_record_files(&store);
        let names: Vec<&str> = files.iter().map(|(_d, name, _p)| name.as_str()).collect();
        assert_eq!(names, vec!["2026-12-16.jsonl", "2026-12-17.jsonl"]);
    }
}
