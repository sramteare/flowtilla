//! Logprob tracker hooks mirroring `serve/service.py` lines 1743, 1981-2021, 2231-2233,
//! 2367-2374 and the held-tail rule at the end of the token loop.

use crate::basalt::wire::Logprobs;
use crate::generate::ChannelEntry;
use crate::shaping::{logprob_entry, LogprobChannels};

use super::{Event, PState, ShapeTok, Step};

pub(super) fn token_entries<T: ShapeTok + ?Sized>(
    chan: Option<&mut LogprobChannels>,
    tok: &T,
    id: u32,
    line: Option<Logprobs>,
    is_stop: bool,
    step: &Step,
) -> Vec<ChannelEntry> {
    let Some(chan) = chan else {
        return Vec::new();
    };
    if is_stop {
        return Vec::new();
    }
    let entry = line.and_then(|l| (l.id == i64::from(id)).then(|| logprob_entry(tok, id, l.lp, &l.alts)));
    chan.token(entry, step.state_before, step.state_after, &step.events)
}

pub(super) fn extra_entries(
    chan: Option<&mut LogprobChannels>,
    steps: Vec<(PState, PState, Vec<Event>)>,
) -> Vec<ChannelEntry> {
    let Some(chan) = chan else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for (state0, state1, events) in steps {
        entries.extend(chan.token(None, state0, state1, &events));
    }
    entries
}

pub(super) fn finish_entries(
    chan: Option<&mut LogprobChannels>,
    events: &[Event],
    stop_hit: bool,
    parser_events: usize,
) -> Vec<ChannelEntry> {
    let Some(chan) = chan else {
        return Vec::new();
    };
    if stop_hit {
        chan.clear_pending();
    }
    chan.finish(&events[..parser_events.min(events.len())])
}
