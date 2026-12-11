//! Oracle mixing (part `replay`): slots of modules in `FTA_REPLAY_MODULES` do not run their kernels;
//! their boundary tensors (the outputs the reference recorded) are served instead, so a failure can
//! be pinned to one module while every other module runs native code.
//!
//! - L1 (verify mode): the expected outputs of the case, staged as
//!   `verify_in/replay/<case>.safetensors` (keys = output buffer keys), are written into the arena in
//!   place of the launch ([`apply_l1`]).
//! - Graph mode (L2 / `--fta-final`): every record of a replayed kernel's outputs is uploaded once
//!   into a device table; inside the captured step the kernel becomes a `copy_indexed` node that
//!   picks record `step * launches_per_step + launch` from the device step counter, so the graph
//!   stays fixed and replay costs one copy per boundary tensor.
use crate::arena::Arena;
use crate::io::{self, Tensor, Tensors};
use crate::philox::{copy_indexed_strided, StepSrc};
use crate::runner::{BufDesc, Runner, Slots, Step};
use crate::stream::{Ctx, Stream};
use crate::types::*;
use std::collections::BTreeMap;
use std::path::Path;

/// `buf` or `buf[i]` -> (buffer, row)
pub fn parse_key<'b>(bufs: &'b [BufDesc], k: &str) -> Res<(&'b BufDesc, Option<usize>)> {
    let (name, row) = match k.split_once('[') {
        Some((n, r)) => (n, Some(r.trim_end_matches(']').parse::<usize>().map_err(|_| Error(format!("key {k}: bad row")))?)),
        None => (k, None),
    };
    let b = bufs.iter().find(|b| b.name == name).ok_or(Error(format!("key {k}: unknown buffer {name}")))?;
    if let Some(r) = row {
        if b.shape.is_empty() || r >= b.shape[0] {
            crate::fta_bail!("key {k}: row {r} out of range {:?}", b.shape);
        }
    }
    Ok((b, row))
}
/// Logical (start, count) and shape of a key.
pub fn key_span(b: &BufDesc, row: Option<usize>) -> (usize, usize, Vec<usize>) {
    let n = b.numel();
    match row {
        None => (0, n, b.shape.to_vec()),
        Some(r) => {
            let w = n / b.shape[0];
            (r * w, w, b.shape[1..].to_vec())
        }
    }
}
/// Write logical row-major tensor data of `key` into a host arena image (layout-aware).
pub fn put(img: &mut [u8], bufs: &[BufDesc], key: &str, t: &Tensor) -> Res<()> {
    let (b, row) = parse_key(bufs, key)?;
    let (start, n, _) = key_span(b, row);
    let w = b.dtype.size();
    if t.dtype != b.dtype || t.data.len() != n * w {
        crate::fta_bail!("{key}: tensor {:?} {} bytes, buffer slice needs {:?} {} bytes", t.dtype, t.data.len(), b.dtype, n * w);
    }
    for i in 0..n {
        let p = b.offset + b.phys(start + i) * w;
        img[p..p + w].copy_from_slice(&t.data[i * w..(i + 1) * w]);
    }
    Ok(())
}
/// Read `key` from a host arena image as a logical row-major tensor.
pub fn get(img: &[u8], bufs: &[BufDesc], key: &str) -> Res<Tensor> {
    let (b, row) = parse_key(bufs, key)?;
    let (start, n, shape) = key_span(b, row);
    let w = b.dtype.size();
    let mut data = vec![0u8; n * w];
    for i in 0..n {
        let p = b.offset + b.phys(start + i) * w;
        data[i * w..(i + 1) * w].copy_from_slice(&img[p..p + w]);
    }
    Ok(Tensor { dtype: b.dtype, shape, data })
}

/// L1: substitute the case's recorded outputs (from `verify_in/replay/<case>.safetensors`).
pub fn apply_l1(img: &mut [u8], bufs: &[BufDesc], file: &Path) -> Res<usize> {
    let ts = io::st_read(file)?;
    for (k, t) in &ts {
        put(img, bufs, k, t)?;
    }
    Ok(ts.len())
}

struct Entry {
    dst: Dev<u8>,
    table: Dev<u8>,
    nrec: usize,
}

/// Graph-mode replay tables.
pub struct Replay {
    pub modules: Vec<String>,
    /// per kernel: (launches per step, boundary tensors)
    per_kernel: BTreeMap<usize, (u64, Vec<Entry>)>,
    _arena: Arena,
    /// launch counter of the kernel within the step currently being enqueued
    launch_no: std::cell::RefCell<BTreeMap<usize, u64>>,
}

/// Launches of every kernel in one step (repeats unrolled).
pub fn launches_per_step(order: &[Step], out: &mut BTreeMap<usize, u64>, mul: u64) {
    for s in order {
        match s {
            Step::Kernel(k) => *out.entry(*k).or_default() += mul,
            Step::Repeat { count, body, .. } => launches_per_step(body, out, mul * *count as u64),
        }
    }
}

impl Replay {
    pub fn covers(&self, module: &str) -> bool {
        self.modules.iter().any(|m| m == module)
    }
    /// Build tables from recorded truth tensors `<name>@<call>`; `l2_outputs` of each replayed
    /// kernel names the boundary tensors. Call `c` of a kernel = step `c / launches` launch `c % launches`.
    pub fn build<S: Slots>(ctx: &Ctx, s: &Stream, r: &Runner<'_, S>, modules: &[String], truth: &Tensors) -> Res<Replay> {
        let slots = r.slots;
        let mut lps = BTreeMap::new();
        launches_per_step(slots.order(), &mut lps, 1);
        let mut arena = Arena::new(ctx);
        arena.set_redzones(false);
        let mut plan: Vec<(usize, u64, Vec<(Dev<u8>, crate::arena::Buf<u8>, Vec<u8>, usize)>)> = vec![];
        for (k, kd) in slots.kernels().iter().enumerate() {
            if !modules.iter().any(|m| m == kd.module) {
                continue;
            }
            let outs = slots.l2_outputs(k);
            if outs.is_empty() {
                crate::fta_bail!("replay {}: slot {} declares no boundary tensors (Slots::l2_outputs)", kd.module, kd.name);
            }
            let mut ents = vec![];
            for (name, key) in outs {
                let (b, row) = parse_key(slots.buffers(), &key)?;
                if b.layout != crate::runner::Layout::RowMajor && b.layout != crate::runner::Layout::Opaque && row.is_some() {
                    crate::fta_bail!("replay {key}: row keys of {:?} buffers are not contiguous", b.layout);
                }
                let (start, n, _) = key_span(b, row);
                let w = b.dtype.size();
                let mut recs: Vec<&Tensor> = vec![];
                let mut c = 0;
                while let Some(t) = truth.get(&format!("{name}@{c}")) {
                    recs.push(t);
                    c += 1;
                }
                if recs.is_empty() {
                    crate::fta_bail!("replay {}: no recorded {name}@0", kd.name);
                }
                let mut blob = Vec::with_capacity(recs.len() * n * w);
                for t in &recs {
                    if t.data.len() != n * w {
                        crate::fta_bail!("replay {name}: record has {} bytes, {key} needs {}", t.data.len(), n * w);
                    }
                    if b.layout == crate::runner::Layout::Soa || b.layout == crate::runner::Layout::ColMajor {
                        // to storage order
                        let mut st = vec![0u8; n * w];
                        for i in 0..n {
                            let p = b.phys(i);
                            st[p * w..(p + 1) * w].copy_from_slice(&t.data[i * w..(i + 1) * w]);
                        }
                        blob.extend(st);
                    } else {
                        blob.extend(&t.data);
                    }
                }
                let dst = r.arena.get(r.main).slice(b.offset + start * w, n * w);
                let tb = arena.alloc::<u8>(&format!("replay:{name}"), blob.len())?;
                ents.push((dst, tb, blob, recs.len()));
            }
            plan.push((k, *lps.get(&k).unwrap_or(&1), ents));
        }
        arena.freeze(ctx, s)?;
        let mut per_kernel = BTreeMap::new();
        for (k, l, ents) in plan {
            let mut v = vec![];
            for (dst, tb, blob, nrec) in ents {
                let table = arena.get(tb);
                ctx.upload(s, table, &blob)?;
                v.push(Entry { dst, table, nrec });
            }
            per_kernel.insert(k, (l, v));
        }
        s.sync()?;
        Ok(Replay { modules: modules.to_vec(), per_kernel, _arena: arena, launch_no: Default::default() })
    }

    /// `--fta-final` with `FTA_REPLAY_MODULES`: truth from `$FTA_VERIFY_IN/replay/truth/seed<seed>.safetensors`.
    pub fn from_env_truth<S: Slots>(r: &Runner<'_, S>, modules: &[String]) -> Res<Replay> {
        let dir = std::env::var("FTA_VERIFY_IN").unwrap_or_else(|_| "verify_in".into());
        let p = Path::new(&dir).join("replay").join("truth").join(format!("seed{}.safetensors", r.seed));
        let truth = io::st_read(&p).map_err(|e| Error(format!("FTA_REPLAY_MODULES needs recorded boundary tensors: {e}")))?;
        Replay::build(&r.ctx, r.s(), r, modules, &truth)
    }

    /// Enqueue the replacement of one launch of kernel `k` (capturable).
    pub fn enqueue(&self, ctx: &Ctx, s: &Stream, k: usize, ctl: Dev<StepCtl>) -> Res<()> {
        let Some((lps, ents)) = self.per_kernel.get(&k) else { crate::fta_bail!("replay: kernel {k} has no table") };
        let mut ln = self.launch_no.borrow_mut();
        let no = ln.entry(k).or_default();
        let add = *no % *lps;
        *no += 1;
        for e in ents {
            copy_indexed_strided(ctx, s, e.dst, e.table, e.nrec, StepSrc::Device(ctl, add), *lps)?;
        }
        Ok(())
    }
}
