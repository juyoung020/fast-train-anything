//! GPU memory arena: one allocation per run, named aligned sub-buffers, freeze, layout. (Task A1)
//!
//! Two phases. Planning: `alloc::<T>(name, len)` (lives for the whole run) or
//! `alloc_live(name, len, first..=last)` (lives only between two positions of the contract step
//! order) records a request and returns a typed handle [`Buf<T>`]. `freeze()` plans offsets
//! (256-byte aligned, sizes padded to 256 B; buffers whose live ranges do not overlap may share
//! bytes), checks the total against free VRAM, makes the single device allocation, zeroes it and,
//! when red zones are on, writes 0xA5 guard bytes after every buffer. After freeze the base pointer
//! never changes and `alloc` is an error, so a captured graph's addresses stay valid.
//! `get(buf)` gives the [`Dev<T>`] view; `Dev::slice` gives zero-copy sub-views (per-layer views
//! of one flat parameter buffer).
use crate::guard::{self, Kind};
use crate::stream::{Ctx, Stream};
use crate::types::*;

pub const ALIGN: usize = 256;
pub const REDZONE: usize = 256;

/// Typed handle to an arena buffer (valid after `freeze`).
#[derive(Debug)]
pub struct Buf<T> {
    pub id: u32,
    pub len: usize,
    _p: std::marker::PhantomData<T>,
}
impl<T> Clone for Buf<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Buf<T> {}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub name: String,
    pub dtype: DType,
    pub len: usize,
    pub bytes: usize,
    pub offset: usize,
    /// inclusive step-order positions; None = whole run
    pub live: Option<(u32, u32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub entries: Vec<Entry>,
    pub total: usize,
    pub redzones: bool,
}

pub struct Arena {
    cpu: bool,
    entries: Vec<Entry>,
    frozen: bool,
    redzones: bool,
    base: u64,
    total: usize,
    host: Option<Box<[u128]>>,
}
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

fn pad(n: usize) -> usize {
    n.div_ceil(ALIGN).max(1) * ALIGN
}

impl Arena {
    /// Red zones default on when `FTA_REDZONES=1` or the process runs `--fta-verify`.
    pub fn new(ctx: &Ctx) -> Arena {
        let rz = std::env::var("FTA_REDZONES").map(|v| v == "1").unwrap_or(false) || std::env::args().any(|a| a == "--fta-verify");
        Arena { cpu: ctx.is_cpu(), entries: vec![], frozen: false, redzones: rz, base: 0, total: 0, host: None }
    }
    pub fn set_redzones(&mut self, on: bool) {
        assert!(!self.frozen, "set_redzones after freeze");
        self.redzones = on;
    }
    /// Whole-run buffer.
    #[track_caller]
    pub fn alloc<T: Pod>(&mut self, name: &str, len: usize) -> Res<Buf<T>> {
        self.push::<T>(name, len, None)
    }
    /// Buffer live only between step-order positions `first..=last`; may alias other buffers whose
    /// live ranges do not overlap (liveness-based reuse).
    #[track_caller]
    pub fn alloc_live<T: Pod>(&mut self, name: &str, len: usize, live: std::ops::RangeInclusive<u32>) -> Res<Buf<T>> {
        self.push::<T>(name, len, Some((*live.start(), *live.end())))
    }
    #[track_caller]
    fn push<T: Pod>(&mut self, name: &str, len: usize, live: Option<(u32, u32)>) -> Res<Buf<T>> {
        guard::note(Kind::Alloc);
        if self.frozen {
            crate::fta_bail!("arena: alloc '{name}' after freeze (all buffers must be declared before the first step; size it from the contract maximum)");
        }
        if self.entries.iter().any(|e| e.name == name) {
            crate::fta_bail!("arena: duplicate buffer name '{name}'");
        }
        let bytes = len * std::mem::size_of::<T>();
        self.entries.push(Entry { name: name.into(), dtype: T::DTYPE, len, bytes, offset: 0, live });
        Ok(Buf { id: (self.entries.len() - 1) as u32, len, _p: std::marker::PhantomData })
    }

    /// Planned offsets without allocating (preflight, reports).
    pub fn plan(&self) -> Layout {
        let rz = if self.redzones { REDZONE } else { 0 };
        let mut order: Vec<usize> = (0..self.entries.len()).collect();
        // whole-run buffers first in declaration order, then live-ranged ones largest first
        order.sort_by_key(|&i| (self.entries[i].live.is_some(), if self.entries[i].live.is_some() { usize::MAX - self.entries[i].bytes } else { i }));
        let mut placed: Vec<(usize, usize, Option<(u32, u32)>)> = vec![]; // (offset, reserved, live)
        let mut entries = self.entries.clone();
        let overlap = |a: Option<(u32, u32)>, b: Option<(u32, u32)>| match (a, b) {
            (Some(x), Some(y)) => x.0 <= y.1 && y.0 <= x.1,
            _ => true,
        };
        let mut total = rz; // leading red zone
        for i in order {
            let need = pad(entries[i].bytes) + rz;
            let live = entries[i].live;
            let mut off = rz;
            // first fit among conflicting intervals (sorted by offset)
            let mut busy: Vec<(usize, usize)> = placed.iter().filter(|p| overlap(p.2, live)).map(|p| (p.0, p.0 + p.1)).collect();
            busy.sort();
            for (s, e) in busy {
                if off + need <= s {
                    break;
                }
                off = off.max(e);
            }
            entries[i].offset = off;
            placed.push((off, need, live));
            total = total.max(off + need);
        }
        Layout { entries, total, redzones: self.redzones }
    }

    /// Plan, preflight against free VRAM, allocate once, zero, write red zones.
    #[track_caller]
    pub fn freeze(&mut self, ctx: &Ctx, s: &Stream) -> Res<()> {
        if self.frozen {
            return Ok(());
        }
        guard::note(Kind::Alloc);
        let lay = self.plan();
        let total = lay.total.max(ALIGN);
        if self.cpu {
            let words = (total + ALIGN).div_ceil(16);
            let mut h = vec![0u128; words].into_boxed_slice();
            self.base = (h.as_mut_ptr() as u64).div_ceil(ALIGN as u64) * ALIGN as u64;
            self.host = Some(h);
        } else {
            #[cfg(fta_cuda)]
            {
                let (free, _) = ctx.mem_info()?;
                if total > free {
                    crate::fta_bail!("arena: layout needs {} MiB but only {} MiB VRAM is free (lower n_env or buffer sizes in the contract)", total >> 20, free >> 20);
                }
                let mut p = std::ptr::null_mut();
                ck(unsafe { sys::fta_malloc(&mut p, total) }, &format!("arena cudaMalloc {total} B"))?;
                self.base = p as u64;
                ck(unsafe { sys::fta_memset_async(p, 0, total, s.raw()) }, "arena zero")?;
            }
        }
        self.entries = lay.entries;
        self.total = total;
        self.frozen = true;
        if self.redzones {
            for (o, n) in self.zones() {
                let d: Dev<u8> = unsafe { Dev::from_raw(self.base + o as u64, n) };
                ctx.memset(s, d, 0xA5)?;
            }
        }
        let _ = (ctx, s);
        Ok(())
    }

    /// (offset, len) of every red-zone byte range (gaps not covered by any buffer's padded body).
    fn zones(&self) -> Vec<(usize, usize)> {
        if !self.redzones {
            return vec![];
        }
        // with aliasing a gap of one buffer can be another's body: red zones are only the
        // REDZONE bytes after each body, and only when no buffer body covers them
        let mut bodies: Vec<(usize, usize)> = self.entries.iter().map(|e| (e.offset, e.offset + pad(e.bytes))).collect();
        bodies.sort();
        let mut z = vec![(0usize, REDZONE)];
        for e in &self.entries {
            let s = e.offset + pad(e.bytes);
            let (s, t) = (s, s + REDZONE);
            if bodies.iter().all(|&(a, b)| t <= a || s >= b) {
                z.push((s, REDZONE));
            }
        }
        z.sort();
        z.dedup();
        z
    }

    pub fn frozen(&self) -> bool {
        self.frozen
    }
    pub fn base(&self) -> u64 {
        self.base
    }
    pub fn total_bytes(&self) -> usize {
        self.total
    }
    pub fn layout(&self) -> Layout {
        if self.frozen {
            Layout { entries: self.entries.clone(), total: self.total, redzones: self.redzones }
        } else {
            self.plan()
        }
    }
    /// Hash of (base, offsets): a captured graph stores it and debug launches assert it unchanged.
    pub fn census(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325 ^ self.base;
        for e in &self.entries {
            for x in [e.offset as u64, e.bytes as u64] {
                h = (h ^ x).wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    /// Device view of a buffer. Panics before freeze.
    pub fn get<T: Pod>(&self, b: Buf<T>) -> Dev<T> {
        assert!(self.frozen, "arena.get before freeze");
        let e = &self.entries[b.id as usize];
        unsafe { Dev::from_raw(self.base + e.offset as u64, b.len) }
    }
    pub fn name_of<T>(&self, b: Buf<T>) -> &str {
        &self.entries[b.id as usize].name
    }
    /// Entry by name.
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.name == name)
    }
    /// Untyped byte view of a named buffer.
    pub fn bytes_of(&self, name: &str) -> Option<Dev<u8>> {
        let e = self.entry(name)?;
        Some(unsafe { Dev::from_raw(self.base + e.offset as u64, e.bytes) })
    }

    /// Names of buffers followed by an overwritten red zone (a write past the end). Blocking: call
    /// outside the step (verify mode).
    pub fn check_redzones(&self, ctx: &Ctx, s: &Stream) -> Res<Vec<String>> {
        let mut bad = vec![];
        for (o, n) in self.zones() {
            let d: Dev<u8> = unsafe { Dev::from_raw(self.base + o as u64, n) };
            let v = ctx.download(s, d)?;
            if v.iter().any(|&b| b != 0xA5) {
                // owner = buffer whose padded body ends right at o
                let owner = self.entries.iter().find(|e| e.offset + pad(e.bytes) == o).map(|e| e.name.clone()).unwrap_or_else(|| "<arena start>".into());
                bad.push(owner);
            }
        }
        Ok(bad)
    }

    /// Copy the whole arena to host (setup-time snapshot, e.g. before a warm-up step).
    pub fn snapshot(&self, ctx: &Ctx, s: &Stream) -> Res<Vec<u8>> {
        let d: Dev<u8> = unsafe { Dev::from_raw(self.base, self.total) };
        ctx.download(s, d)
    }
    pub fn restore(&self, ctx: &Ctx, s: &Stream, snap: &[u8]) -> Res<()> {
        let d: Dev<u8> = unsafe { Dev::from_raw(self.base, self.total) };
        ctx.upload(s, d, snap)?;
        s.sync()
    }
}
impl Drop for Arena {
    fn drop(&mut self) {
        #[cfg(fta_cuda)]
        if !self.cpu && self.base != 0 {
            unsafe { sys::fta_free(self.base as *mut _) };
        }
    }
}
