//! One safe writer for the engine stubs the LA4 tests build at run time and hand to a
//! [`flowtilla_engine::basalt::backend::life::BasaltBackend`], plus one formatter that says how a
//! child died when a `start` never reaches READY (LA4 fix run fl1,
//! `logs/briefs/la4-fix-fl1-stub-write.md`).
//!
//! It is a `#[path]` module shared by the six LA4 fix tests that used to carry their own copy of
//! the write helper. Every crate that pulls it in carries `#![allow(clippy::unwrap_used,
//! clippy::expect_used)]` at its root, which is what keeps this file's `expect` calls legal under
//! the workspace's `expect_used = "deny"`.

use std::fs::{self, File, Permissions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

/// Write an executable engine stub into `dir` under `name` and return its final path.
///
/// `body` is the script without the shebang; the `#!/usr/bin/env python3` header is prepended
/// here, so the bytes match what the six former per-file helpers wrote. The write is closed and
/// renamed into place before anyone can `exec` it, so no process ever execs a file still open for
/// writing (`ETXTBSY`) or half written: the bytes land on `dir/<name>.tmp` through a `File` this
/// function opens, are `write_all`-ed, `sync_all`-ed and then DROPPED (closed) before anything
/// else happens; `set_permissions` sets `0o755` on the closed temp file and only then
/// `std::fs::rename` moves it onto `dir/<name>`. A forked `exec` therefore sees either the old
/// file or the whole new executable one, never a partial or non-executable one.
///
/// # Panics
///
/// If any step of the atomic write fails: opening the temp file, writing or syncing its bytes,
/// setting its mode, or renaming it into place. Each `expect` names the step that failed.
#[must_use]
pub fn write_stub(dir: &Path, name: &str, body: &str) -> String {
    let tmp = dir.join(format!("{name}.tmp"));
    let path = dir.join(name);

    let mut file = File::create(&tmp).expect("write_stub: opening the temp stub failed");
    file.write_all(b"#!/usr/bin/env python3\n")
        .expect("write_stub: writing the shebang failed");
    file.write_all(body.as_bytes())
        .expect("write_stub: writing the stub body failed");
    file.sync_all().expect("write_stub: syncing the stub failed");
    drop(file);

    fs::set_permissions(&tmp, Permissions::from_mode(0o755)).expect("write_stub: chmod 755 on the temp stub failed");
    fs::rename(&tmp, &path).expect("write_stub: renaming the stub into place failed");

    path.display().to_string()
}

/// The panic message for a `start` that never reached READY, so a start failure says how the child
/// died instead of only "the stub reaches READY".
///
/// It names the error `e`, the backend's `state` (a `RunState::Exited { exit, .. }` holds the death
/// note, which carries the exit status or the signal) and the content of the engine log at `log`,
/// read as bytes and decoded lossy - a log holding one non-UTF-8 byte still prints its other bytes
/// instead of vanishing to empty; a missing file is still empty. The caller panics with the
/// returned `String`.
#[must_use]
pub fn start_failure(e: &dyn std::fmt::Debug, state: &dyn std::fmt::Debug, log: &Path) -> String {
    let engine_log = fs::read(log).map_or_else(|_| String::new(), |bytes| String::from_utf8_lossy(&bytes).into_owned());
    let path = log.display();
    format!("the stub did not reach READY: {e:?}\nbackend state: {state:?}\nengine log {path}: {engine_log:?}")
}
