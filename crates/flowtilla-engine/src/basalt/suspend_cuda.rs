//! The real CUDA checkpoint driver (CC1 sleep slice A): the
//! `cuCheckpointProcess*` family through `libloading`, Python's
//! `serve/engine/suspend.py` (basalt @ 0db0a4faa) call for call and string for
//! string. The seam is [`CheckpointDriver`], frozen; this is the implementation
//! the server installs on every Basalt engine (`flowtilla-server/src/main.rs`,
//! `basalt_backend`'s `with_driver`).
//!
//! Linux only, like Python (`suspend.py:26-27`): off Linux, or where
//! `libcuda.so.1` is absent, a symbol is missing or `cuInit(0)` fails,
//! [`Driver::available`] answers `false` and `suspend`/`resume` answer the same
//! refusals the absent driver answers (`sleep_book.rs`'s `NoCheckpointDriver`):
//! nothing sleeps here and the server unloads instead.
//!
//! The unsafe is the dlopen, the symbol loads and the entry-point calls,
//! nothing else; each is scoped and allowed here and nowhere else - the engine
//! root's `#![deny(unsafe_code)]` yields only to this module's documented
//! allow, whose exact-path `[[unsafe]]` entry in `tools/lint-allows.toml` is
//! the audited exception. The tests' one further `unsafe extern "C"` fn
//! (`stub_entry`, scoped allow with it) records the entry-point call's
//! arguments - a safe fn item does not coerce to an unsafe fn pointer. The
//! workspace's `unwrap_used` and `expect_used` denies stand - every `libloading`
//! answer is matched.
//!
//! The load is the process-global table (Python's module `_cu`/`_tried` pair,
//! `suspend.py:14-16`): the one dlopen + `cuInit(0)` of the process, shared by
//! every [`Driver::new()`] however many engines install one. [`warm`] pays it
//! on a blocking thread at boot, so no capability query or sleep path ever
//! does. The entry points are `extern "C"` - the Linux target's cdecl, as
//! Python's ctypes default calls them.

use std::ffi::c_void;
use std::os::raw::{c_int, c_uint};
use std::sync::OnceLock;

use libloading::{Library, Symbol};

use crate::basalt::suspend::CheckpointDriver;

/// The `cuCheckpointProcess*` entry points: `(pid, reserved) -> CUresult`
/// (Python: `argtypes = [c_int, c_void_p]`, `restype = c_int`,
/// `suspend.py:30-34`; the reserved pointer is `None` at every call,
/// `suspend.py:54,57,59,69,72`). `extern "C"` is the Linux target's cdecl,
/// the calling convention Python's ctypes uses by default.
type CheckpointFn = unsafe extern "C" fn(c_int, *mut c_void) -> c_int;

/// `cuInit`: `(flags) -> CUresult` (Python: `argtypes = [c_uint]`, `restype =
/// c_int`, `suspend.py:35-36`; called once with `0`, `suspend.py:37-38`).
type InitFn = unsafe extern "C" fn(c_uint) -> c_int;

/// The four entry points as fn pointers, plus the `Library` handle that keeps
/// `libcuda.so.1` mapped for the struct's whole life (Python's `cu` object,
/// `suspend.py:29-42`).
struct Cuda {
    /// Held, never read: dropping it would `dlclose` the library the fn pointers
    /// came from.
    _lib: Library,
    lock: CheckpointFn,
    checkpoint: CheckpointFn,
    restore: CheckpointFn,
    unlock: CheckpointFn,
}

// No `unsafe impl Send/Sync` to write: the `Library` handle is Send+Sync
// (libloading's own impls) and a fn pointer is Send+Sync on its own, so the
// struct earns both bounds from its fields. The checkpoint API is the
// driver's thread-safe one; the sleep book's claims serialise the calls and
// the session task owns the engine.

/// Python's `_driver()` (`suspend.py:19-42`): the Linux gate, then
/// `libcuda.so.1`, then the four entry points, then `cuInit(0)` - any failure
/// answers `None` and nothing sleeps here. `lib_name` is `libcuda.so.1` in
/// production; the absent-driver tests name one that never exists.
#[allow(unsafe_code)]
fn load_from(lib_name: &str) -> Option<Cuda> {
    if !cfg!(target_os = "linux") {
        // Python's platform gate (`suspend.py:26-27`): the driver offers the
        // checkpoint on Linux only.
        return None;
    }
    // Safety: `lib_name` is the fixed, trusted library name this module
    // carries (`libcuda.so.1` in production - the NVIDIA driver the engine
    // already runs under); dlopen runs the library's own initializers, as
    // Python's `ctypes.CDLL` does (`suspend.py:29`), and nothing else runs
    // here. An `Err` (no such library) answers `None`, as Python's `OSError`
    // does (`suspend.py:28-40`).
    let lib = unsafe { Library::new(lib_name) }.ok()?;
    // Safety: each `get` resolves one of the driver's own entry points by name;
    // a missing symbol answers `Err` and the load fails, as Python's
    // `AttributeError` does (`suspend.py:30-40`). The fn pointers are copied
    // out of the symbols inside the block, so nothing borrowing the library
    // outlives it.
    let (lock, checkpoint, restore, unlock, init): (CheckpointFn, CheckpointFn, CheckpointFn, CheckpointFn, InitFn) = unsafe {
        let lock: Symbol<CheckpointFn> = lib.get(b"cuCheckpointProcessLock\0").ok()?;
        let checkpoint: Symbol<CheckpointFn> = lib.get(b"cuCheckpointProcessCheckpoint\0").ok()?;
        let restore: Symbol<CheckpointFn> = lib.get(b"cuCheckpointProcessRestore\0").ok()?;
        let unlock: Symbol<CheckpointFn> = lib.get(b"cuCheckpointProcessUnlock\0").ok()?;
        let init: Symbol<InitFn> = lib.get(b"cuInit\0").ok()?;
        (*lock, *checkpoint, *restore, *unlock, *init)
    };
    // Safety: `cuInit(0)` initialises the driver with no flags, once per
    // process, exactly as Python does (`suspend.py:37-38`); a non-zero
    // `CUresult` answers `None`.
    if unsafe { init(0) } != 0 {
        return None;
    }
    Some(Cuda {
        _lib: lib,
        lock,
        checkpoint,
        restore,
        unlock,
    })
}

/// The process-global CUDA table (Python's module `_cu`/`_tried` pair,
/// `suspend.py:14-16`): the one dlopen + `cuInit(0)` of the process, however
/// many drivers the server installs; a failure stays a failure, as Python's
/// `_tried` flag keeps it.
static CUDA: OnceLock<Option<Cuda>> = OnceLock::new();

/// The real checkpoint driver: [`CheckpointDriver`] over the
/// `cuCheckpointProcess*` family. The load happens on first use into the
/// process-global table and is cached for the process's life; [`warm`] pays it
/// ahead of time on a blocking thread.
pub struct Driver {
    // `None`: the process-global table - every production driver shares the
    // one dlopen + `cuInit(0)`. `Some(name)`: a driver of its own over `name`,
    // the absent-driver test's library that never loads.
    own_lib: Option<&'static str>,
    own: OnceLock<Option<Cuda>>,
}

impl Driver {
    /// The production driver: the process-global `libcuda.so.1` table,
    /// `available()` false off Linux or wherever the library, its symbols or
    /// `cuInit(0)` are absent - so installing it unconditionally is safe.
    #[must_use]
    pub fn new() -> Self {
        Self {
            own_lib: None,
            own: OnceLock::new(),
        }
    }

    /// A driver that can never load: the absent-driver tests.
    #[cfg(test)]
    fn absent() -> Self {
        Self {
            own_lib: Some("libflowtilla-absent-cuda.so"),
            own: OnceLock::new(),
        }
    }

    fn cu(&self) -> Option<&Cuda> {
        match self.own_lib {
            None => CUDA.get_or_init(|| load_from("libcuda.so.1")).as_ref(),
            Some(name) => self.own.get_or_init(|| load_from(name)).as_ref(),
        }
    }
}

/// The one-time init of the process-global table - the dlopen, the symbol
/// loads and `cuInit(0)` - answered as [`Driver::available`] would. The server
/// pays it on a blocking thread at boot (CC1 review MEDIUM 2), so ON THE
/// SERVER no capability query - `capabilities()` is synchronous and the
/// routes ask it - nor a sleep or wake ever pays the init on the async
/// executor; an engine used outside the server pays the bounded one-time init
/// at its first `available()` call instead.
#[must_use]
pub fn warm() -> bool {
    Driver::new().available()
}

impl Default for Driver {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointDriver for Driver {
    fn available(&self) -> bool {
        self.cu().is_some()
    }

    fn suspend(&self, pid: u32) -> Option<String> {
        let Some(cu) = self.cu() else {
            // Python's absent answer (`suspend.py:52-53`).
            return Some("the driver cannot suspend a process here".to_string());
        };
        suspend_order(
            || call(cu.lock, pid),
            || call(cu.checkpoint, pid),
            || call(cu.unlock, pid),
        )
    }

    fn resume(&self, pid: u32) -> Option<String> {
        let Some(cu) = self.cu() else {
            // Python's absent answer (`suspend.py:67-68`).
            return Some("the driver cannot resume a process here".to_string());
        };
        resume_order(|| call(cu.restore, pid), || call(cu.unlock, pid))
    }
}

/// One entry-point call: `(pid, None)`, the reserved pointer `None` as Python
/// passes it at every call (`suspend.py:54,57,59,69,72`).
#[allow(unsafe_code)]
fn call(f: CheckpointFn, pid: u32) -> c_int {
    // Safety: `f` is one of the driver's own entry points, resolved at load and
    // kept mapped by the `Cuda`'s `_lib` field; the checkpoint API takes the
    // pid and the reserved pointer. A real pid never reaches `i32::MAX` (the
    // Linux `pid_max` stops far below it); the `unwrap_or` arm is a dead
    // defence that sends the driver a pid it answers with an error `CUresult`,
    // never a panic.
    let pid = i32::try_from(pid).unwrap_or(i32::MAX);
    unsafe { f(pid, std::ptr::null_mut()) }
}

/// Python's `suspend()` order (`suspend.py:49-61`): Lock, then Checkpoint - and
/// a failed Checkpoint unlocks first, its own answer dropped as Python drops it
/// (`suspend.py:59`). `None` = ok, `Some(why)` = refused.
fn suspend_order(
    lock: impl Fn() -> c_int,
    checkpoint: impl Fn() -> c_int,
    unlock: impl Fn() -> c_int,
) -> Option<String> {
    let rc = lock();
    if rc != 0 {
        return Some(format!("the driver could not lock the engine (CUresult {rc})"));
    }
    let rc = checkpoint();
    if rc != 0 {
        unlock();
        return Some(format!(
            "the driver could not save the engine's GPU state (CUresult {rc})"
        ));
    }
    None
}

/// Python's `resume()` order (`suspend.py:64-75`): Restore, then Unlock - and a
/// failed Restore does NOT unlock, Python returns straight there
/// (`suspend.py:70-71`). `None` = ok, `Some(why)` = refused.
fn resume_order(restore: impl Fn() -> c_int, unlock: impl Fn() -> c_int) -> Option<String> {
    let rc = restore();
    if rc != 0 {
        return Some(format!(
            "the driver could not restore the engine's GPU state (CUresult {rc})"
        ));
    }
    let rc = unlock();
    if rc != 0 {
        return Some(format!("the driver could not unlock the engine (CUresult {rc})"));
    }
    None
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

    use super::{c_int, c_void, call, resume_order, suspend_order, CheckpointDriver, Driver};

    /// A pid no process carries: above any reachable `pid_max`, so the real
    /// driver's calls against it answer an error `CUresult` and never touch a
    /// live process.
    const ABSENT_PID: u32 = 1_999_999_999;

    /// The call log a stubbed entry-point family writes into.
    #[derive(Default)]
    struct Seen(RefCell<Vec<&'static str>>);

    impl Seen {
        fn say(&self, what: &'static str, rc: c_int) -> c_int {
            self.0.borrow_mut().push(what);
            rc
        }
        fn calls(&self) -> Vec<&'static str> {
            self.0.borrow().clone()
        }
    }

    /// A working suspend: Lock then Checkpoint, and no Unlock - Python
    /// (`suspend.py:54-61`) unlocks only after a failed Checkpoint.
    #[test]
    fn a_working_suspension_locks_then_checkpoints_and_never_unlocks() {
        let seen = Seen::default();
        let why = suspend_order(
            || seen.say("lock", 0),
            || seen.say("checkpoint", 0),
            || seen.say("unlock", 0),
        );
        assert_eq!(why, None, "a driver that answers 0 everywhere suspends");
        assert_eq!(seen.calls(), vec!["lock", "checkpoint"], "Unlock is not called");
    }

    /// A failed Lock: the engine is untouched, Checkpoint and Unlock never run,
    /// and the text is Python's (`suspend.py:55-56`).
    #[test]
    fn a_failed_lock_answers_its_curesult_and_calls_nothing_else() {
        let seen = Seen::default();
        let why = suspend_order(
            || seen.say("lock", 12),
            || seen.say("checkpoint", 0),
            || seen.say("unlock", 0),
        );
        assert_eq!(
            why.as_deref(),
            Some("the driver could not lock the engine (CUresult 12)"),
            "Python's exact text, `suspend.py:56`"
        );
        assert_eq!(seen.calls(), vec!["lock"], "Checkpoint and Unlock never run");
    }

    /// A failed Checkpoint: Unlock runs FIRST and its answer is dropped, and the
    /// text is Python's (`suspend.py:57-60`).
    #[test]
    fn a_failed_checkpoint_unlocks_first_and_answers_the_save_text() {
        let seen = Seen::default();
        let why = suspend_order(
            || seen.say("lock", 0),
            || seen.say("checkpoint", 3),
            || seen.say("unlock", 0),
        );
        assert_eq!(
            why.as_deref(),
            Some("the driver could not save the engine's GPU state (CUresult 3)"),
            "Python's exact text, `suspend.py:60`"
        );
        assert_eq!(
            seen.calls(),
            vec!["lock", "checkpoint", "unlock"],
            "the unlock comes after the failed checkpoint"
        );
    }

    /// A working resume: Restore then Unlock (`suspend.py:69-74`).
    #[test]
    fn a_working_resumption_restores_then_unlocks() {
        let seen = Seen::default();
        let why = resume_order(|| seen.say("restore", 0), || seen.say("unlock", 0));
        assert_eq!(why, None, "a driver that answers 0 everywhere resumes");
        assert_eq!(seen.calls(), vec!["restore", "unlock"], "in Python's order");
    }

    /// A failed Restore: NO unlock - Python returns straight there
    /// (`suspend.py:70-71`) - and the text is Python's.
    #[test]
    fn a_failed_restore_never_unlocks() {
        let seen = Seen::default();
        let why = resume_order(|| seen.say("restore", 7), || seen.say("unlock", 0));
        assert_eq!(
            why.as_deref(),
            Some("the driver could not restore the engine's GPU state (CUresult 7)"),
            "Python's exact text, `suspend.py:71`"
        );
        assert_eq!(seen.calls(), vec!["restore"], "the frozen process is never unlocked");
    }

    /// A failed Unlock after a good Restore: the text is Python's
    /// (`suspend.py:72-74`).
    #[test]
    fn a_failed_unlock_answers_the_unlock_text() {
        let seen = Seen::default();
        let why = resume_order(|| seen.say("restore", 0), || seen.say("unlock", 5));
        assert_eq!(
            why.as_deref(),
            Some("the driver could not unlock the engine (CUresult 5)"),
            "Python's exact text, `suspend.py:74`"
        );
        assert_eq!(seen.calls(), vec!["restore", "unlock"]);
    }

    /// The absent driver: `available()` false and the two refusals, exactly the
    /// `NoCheckpointDriver` strings (`sleep_book.rs:34-40`, Python
    /// `suspend.py:52-53,67-68`).
    #[test]
    fn an_absent_driver_is_unavailable_and_refuses_in_python_s_words() {
        let driver = Driver::absent();
        assert!(!driver.available(), "a library that never opens sleeps nothing");
        assert_eq!(
            driver.suspend(1).as_deref(),
            Some("the driver cannot suspend a process here")
        );
        assert_eq!(
            driver.resume(1).as_deref(),
            Some("the driver cannot resume a process here")
        );
    }

    /// The real load on this machine: `Driver::new()` opens `libcuda.so.1`,
    /// resolves the four entry points and runs `cuInit(0)` - the test asserts
    /// only that the load answers (never panics) and that `available()` and the
    /// calls agree. Where the driver IS available, the calls against a pid no
    /// process carries answer an error `CUresult` in Python's texts - the ABI
    /// of `call` exercised end to end, no GPU work involved.
    #[test]
    fn the_real_driver_loads_or_answers_unavailable_without_panicking() {
        let driver = Driver::new();
        let available = driver.available();
        if !available {
            // Off Linux, no `libcuda.so.1`, a missing symbol or a failed
            // `cuInit(0)`: the absent answers, as above.
            assert_eq!(
                driver.suspend(ABSENT_PID).as_deref(),
                Some("the driver cannot suspend a process here")
            );
            assert_eq!(
                driver.resume(ABSENT_PID).as_deref(),
                Some("the driver cannot resume a process here")
            );
            return;
        }
        let why = driver.suspend(ABSENT_PID);
        let Some(why) = why else {
            panic!("a pid no process carries cannot be locked; got ok");
        };
        assert!(
            why.starts_with("the driver could not lock the engine (CUresult ") && why.ends_with(')'),
            "Python's lock-failure text with the driver's CUresult: {why}"
        );
        let why = driver.resume(ABSENT_PID);
        let Some(why) = why else {
            panic!("a pid no process carries cannot be restored; got ok");
        };
        assert!(
            why.starts_with("the driver could not restore the engine's GPU state (CUresult ") && why.ends_with(')'),
            "Python's restore-failure text with the driver's CUresult: {why}"
        );
    }

    /// What the stub entry point was handed: the pid, and whether the reserved
    /// pointer arrived null.
    static STUB_PID: AtomicI32 = AtomicI32::new(0);
    static STUB_RESERVED_NULL: AtomicBool = AtomicBool::new(false);

    /// A stub entry point: it records its arguments and answers 0. The
    /// `unsafe extern "C"` shape is what `call` takes (a safe fn item does not
    /// coerce to an unsafe fn pointer); the body itself is safe.
    #[allow(unsafe_code)]
    unsafe extern "C" fn stub_entry(pid: c_int, reserved: *mut c_void) -> c_int {
        STUB_PID.store(pid, Ordering::SeqCst);
        STUB_RESERVED_NULL.store(reserved.is_null(), Ordering::SeqCst);
        0
    }

    /// `call` is the one entry-point wrapper, and its arguments are Python's
    /// (`suspend.py:54,57,59,69,72`): the pid as `c_int`, the reserved pointer
    /// null. The stub proves them; the real symbols' answers against a pid no
    /// process carries belong to
    /// [`the_real_driver_loads_or_answers_unavailable_without_panicking`].
    #[test]
    fn the_entry_point_call_passes_the_pid_and_a_null_pointer() {
        STUB_PID.store(0, Ordering::SeqCst);
        STUB_RESERVED_NULL.store(false, Ordering::SeqCst);
        let rc = call(stub_entry, 4242);
        assert_eq!(
            rc, 0,
            "the stub answers 0, and `call` answers what the entry point answers"
        );
        assert_eq!(STUB_PID.load(Ordering::SeqCst), 4242, "the pid goes as `c_int`");
        assert!(
            STUB_RESERVED_NULL.load(Ordering::SeqCst),
            "the reserved pointer goes null"
        );
    }
}
