/* The SH1 fake CUDA checkpoint driver (docs/cutover/shadow.md §1, SH1).
 *
 * Both routers' sleep path dlopen libcuda.so.1 and resolve only cuInit and the
 * four cuCheckpointProcess* entry points (Python serve/engine/suspend.py;
 * Flowtilla crates/flowtilla-engine/src/basalt/suspend_cuda.rs). The fake
 * driver advertises that capability and makes every checkpoint step succeed;
 * the engine wrapper's SLEEP/WAKE answer drops and restores the fake engine's
 * VRAM claim, so the scripted sleep/wake rows exercise both routers without a
 * real GPU or NVIDIA driver. No GPU state is touched: the fake process is not
 * suspended, and the address-space contents stay where they are.
 */
#include <stddef.h>

int cuInit(unsigned int flags)
{
    (void)flags;
    return 0;
}

int cuCheckpointProcessLock(int pid, void *reserved)
{
    (void)pid;
    (void)reserved;
    return 0;
}

int cuCheckpointProcessCheckpoint(int pid, void *reserved)
{
    (void)pid;
    (void)reserved;
    return 0;
}

int cuCheckpointProcessRestore(int pid, void *reserved)
{
    (void)pid;
    (void)reserved;
    return 0;
}

int cuCheckpointProcessUnlock(int pid, void *reserved)
{
    (void)pid;
    (void)reserved;
    return 0;
}
