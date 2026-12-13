//! that goes through fta-core panics with the caller's location (debug builds, or any build with
use std::cell::Cell;
use std::panic::Location;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
        Launch,
        Sync,
        D2h,
        D2hAsync,
        H2d,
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

pub struct StepScope {
    _p: std::marker::PhantomData<*const ()>,
}
impl Drop for StepScope {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

pub fn step_scope() -> StepScope {
    DEPTH.with(|d| d.set(d.get() + 1));
    StepScope { _p: std::marker::PhantomData }
}

pub fn counters() -> Counters {
    C.with(|c| c.get())
}
pub fn step_counters() -> Counters {
    IN_STEP.with(|c| c.get())
}
pub fn reset() {
    C.with(|c| c.set(Counters::default()));
    IN_STEP.with(|c| c.set(Counters::default()));
}
