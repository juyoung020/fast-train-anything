//! Step guard: inside [`step_scope`], every host synchronisation, blocking D2H copy and allocation
//! that goes through fta-core panics with the caller's location (debug builds, or any build with
//! `FTA_GUARD=1`). Counters (launches, syncs, copies, allocations) are kept in every build so
//! exact-count tests can pin "0 syncs and 1 graph launch per step". (Task A1)
//!
//! Scope of the trap: calls made through fta-core (`Stream::sync`, `Event::sync`, `Ctx::download`,
//! `Arena::alloc/freeze`, pinned allocations, `Graph::capture`). Raw CUDA calls made outside
//! fta-core and plain host `Vec` allocations are not seen.
use std::cell::Cell;
use std::panic::Location;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// kernel launch or graph launch (counted, allowed)
    Launch,
    /// host waits for the device (trapped)
    Sync,
    /// blocking device->host copy (trapped)
    D2h,
    /// async device->host copy into pinned staging (counted, allowed: async_io's sanctioned path)
    D2hAsync,
    /// host->device copy (counted, allowed)
    H2d,
    /// device or pinned allocation (trapped)
    Alloc,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub launches: u64,
    pub syncs: u64,
    pub d2h: u64,
    pub d2h_async: u64,
    pub h2d: u64,
    pub allocs: u64,
}

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    static C: Cell<Counters> = const { Cell::new(Counters { launches: 0, syncs: 0, d2h: 0, d2h_async: 0, h2d: 0, allocs: 0 }) };
    static IN_STEP: Cell<Counters> = const { Cell::new(Counters { launches: 0, syncs: 0, d2h: 0, d2h_async: 0, h2d: 0, allocs: 0 }) };
}

/// Whether in-step violations panic (debug builds, or `FTA_GUARD=1`).
pub fn trapping() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) || std::env::var("FTA_GUARD").map(|v| v == "1").unwrap_or(false))
}

fn bump(c: &mut Counters, k: Kind) {
    match k {
        Kind::Launch => c.launches += 1,
        Kind::Sync => c.syncs += 1,
        Kind::D2h => c.d2h += 1,
        Kind::D2hAsync => c.d2h_async += 1,
        Kind::H2d => c.h2d += 1,
        Kind::Alloc => c.allocs += 1,
    }
}

/// Record an event; panics inside a step scope for trapped kinds. Called by fta-core wrappers.
#[track_caller]
pub fn note(k: Kind) {
    note_at(k, Location::caller())
}

pub fn note_at(k: Kind, loc: &Location) {
    C.with(|c| {
        let mut v = c.get();
        bump(&mut v, k);
        c.set(v)
    });
    if in_step() {
        IN_STEP.with(|c| {
            let mut v = c.get();
            bump(&mut v, k);
            c.set(v)
        });
        if matches!(k, Kind::Sync | Kind::D2h | Kind::Alloc) && trapping() {
            panic!("fta guard: {k:?} inside step_scope at {}:{} (move it out of the step, or use async_io for host reads)", loc.file(), loc.line());
        }
    }
}

pub fn in_step() -> bool {
    DEPTH.with(|d| d.get() > 0)
}

/// RAII scope marking "inside one training step".
pub struct StepScope {
    _p: std::marker::PhantomData<*const ()>,
}
impl Drop for StepScope {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

/// Enter a step scope (nestable). Drop the returned value to leave it.
pub fn step_scope() -> StepScope {
    DEPTH.with(|d| d.set(d.get() + 1));
    StepScope { _p: std::marker::PhantomData }
}

/// Totals for this thread since the last [`reset`].
pub fn counters() -> Counters {
    C.with(|c| c.get())
}
/// Events that happened inside step scopes since the last [`reset`].
pub fn step_counters() -> Counters {
    IN_STEP.with(|c| c.get())
}
pub fn reset() {
    C.with(|c| c.set(Counters::default()));
    IN_STEP.with(|c| c.set(Counters::default()));
}
