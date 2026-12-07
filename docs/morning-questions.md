# Questions for the morning

Parked overnight (2026-12-07). Each has the default I took so work could go on; tell me if you want it changed.

1. **Merging.** I merged PR #1 (static checks) after its Claude + DeepSeek reviews, following the repo's
   PR-then-merge workflow. Phase-1 work lands on the `phase1` branch, one local commit per accepted task, and goes
   to `main` as one PR per batch. Default: keep that. Alternative: one PR per task.
2. **Reviews while DeepSeek is busy.** GPU-QUEUE row 21 runs a standalone DeepSeek, so tasks finished before it is
   DONE get the independent Claude review only; the DeepSeek review of those diffs runs as one batch afterwards, and
   anything HIGH/MEDIUM it finds is fixed before the batch PR. Default: keep that.
3. **Prototype crates.** The pre-plan `basalt-*` crates moved to `prototype/` (outside the workspace, not built), so
   the fast checks are green. Pieces are reused later as plan §5 says. Default: keep them there until reused.
4. **RAM needs for `any` shapes** are kept per card (Python behaviour), so the first load on each new card is not
   checked even when the model measured its need on another card. Default: port exactly. Alternative: share a
   measured need within a placement group (safer for RAM; a behaviour change with a test).
5. **Start-up RamShort.** In ram-room a RamShort during the start-up load ends the server (exit 1), against its own
   docs ("a later request loads"). Default taken: Flowtilla answers 503 and lets a later request load.
6. **Wake credit.** ram-room can credit a finished wake twice; Flowtilla credits per replica, once. Default: keep.
