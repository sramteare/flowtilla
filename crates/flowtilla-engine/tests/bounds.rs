//! Tests of `bounds`: the engine-side wait constants equal the Python values.

use flowtilla_engine::bounds;

/// Python: adapted: the start and close timeouts of `serve/engine/process.py`
/// (READY 900 s, QUIT 20 s, disk-tier QUIT 300 s, TERM and KILL 20 s each).
#[test]
fn start_and_close_bounds_match_the_python() {
    assert_eq!(bounds::ENGINE_READY_S, 900);
    assert_eq!(bounds::QUIT_S, 20);
    assert_eq!(bounds::QUIT_DISK_S, 300);
    assert_eq!(bounds::TERM_S, 20);
    assert_eq!(bounds::KILL_S, 20);
}

/// Python: adapted: the drain and wake bounds of `serve/service.py` and the
/// SLEEP/WAKE command bound of `serve/engine/process.py` (120 s).
#[test]
fn drain_wake_and_op_bounds_match_the_python() {
    assert_eq!(bounds::DRAIN_FIFO_S, 60);
    assert_eq!(bounds::WAKE_VRAM_WAIT_S, 15);
    assert_eq!(bounds::PARK_BUSY_WAIT_S, 3);
    assert_eq!(bounds::ENGINE_OP_S, 120);
}
