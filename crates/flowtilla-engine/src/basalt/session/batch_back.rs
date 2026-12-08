//! Where an `attach` reply lands: the routing the `BatchCore::attach_back` field (batch.rs)
//! carries, read by the reply's route and the no-meet fall-through (P1452-1460,
//! `batch_meet::after_attach`): the alone decision (P1491) until the slot wait owns the
//! request, its loop top after (P1632's `continue`), and in the claim's tail the give-way
//! check (P1643) or the admission send (P1660+), both `batch_admit`.  It is a module of its
//! own because the field's type may not live in `batch_admit`: the impl there already
//! reaches into `batch` (module-cycle gate), and a field type there would close the cycle.

/// Where an `attach` reply lands (the `while True` of P1585 vs part A's straight-on read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttachBack {
    /// Part A: the reply's match feeds the alone decision.
    Solo,
    /// The refresh re-attach returns to the wait's loop top (`batch_admit`).
    Admit,
    /// The claim's tail (P1633-1638): the take's `attach` reply continues the tail at the
    /// give-way check (P1643).
    ClaimTail,
    /// The give-way re-ask (P1652-1656): its `attach` reply reaches the admission send (P1660+).
    Admission,
}
