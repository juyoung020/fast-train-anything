use crate::arena::Arena;
use crate::io::{self, Tensor, Tensors};
use crate::philox::{copy_indexed_strided, StepSrc};
use crate::runner::{BufDesc, Runner, Slots, Step};
use crate::stream::{Ctx, Stream};
use crate::types::*;
use std::collections::BTreeMap;
use std::path::Path;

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
pub fn put(img: &mut [u8], bufs: &[BufDesc], key: &str, t: &Tensor) -> Res<()> {
    let (b, row) = parse_key(bufs, key)?;
    let (start, n, _) = key_span(b, row);
    let w = b.dtype.size();
    if t.numel() != n {
        crate::fta_bail!("{key}: tensor {:?} {:?} has {} elements, buffer slice needs {:?} {n}", t.dtype, t.shape, t.numel(), b.dtype);
    }
    let data = if t.dtype == b.dtype {
        t.data.clone()
    } else {
        t.f64s().into_iter().map(|v| crate::runner::encode_value(b.dtype, v)).collect::<Res<Vec<_>>>()?.concat()
    };
    for i in 0..n {
        let p = b.offset + b.phys(start + i) * w;
        img[p..p + w].copy_from_slice(&data[i * w..(i + 1) * w]);
    }
    Ok(())
}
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

pub struct Replay {
    pub modules: Vec<String>,
        per_kernel: BTreeMap<usize, (u64, Vec<Entry>)>,
    _arena: Arena,
        launch_no: std::cell::RefCell<BTreeMap<usize, u64>>,
}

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
    pub fn replays(&self, k: usize) -> bool {
        self.per_kernel.contains_key(&k)
    }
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
                continue;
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
                let rb = recs[0].data.len();
                let g = if rb > 0 && rb < n * w && (n * w) % rb == 0 { n * w / rb } else { 1 };
                let whole: Vec<Vec<u8>> = recs.chunks_exact(g).map(|c| c.iter().flat_map(|t| t.data.iter().copied()).collect()).collect();
                let mut blob = Vec::with_capacity(whole.len() * n * w);
                for t in &whole {
                    if t.len() != n * w {
                        crate::fta_bail!("replay {name}: record has {} bytes, {key} needs {}", t.len(), n * w);
                    }
                    if b.layout == crate::runner::Layout::Soa || b.layout == crate::runner::Layout::ColMajor {
                        let mut st = vec![0u8; n * w];
                        for i in 0..n {
                            let p = b.phys(i);
                            st[p * w..(p + 1) * w].copy_from_slice(&t[i * w..(i + 1) * w]);
                        }
                        blob.extend(st);
                    } else {
                        blob.extend(t);
                    }
                }
                let dst = r.arena.get(r.main).slice(b.offset + start * w, n * w);
                let tb = arena.alloc::<u8>(&format!("replay:{name}"), blob.len())?;
                ents.push((dst, tb, blob, whole.len()));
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

        pub fn from_env_truth<S: Slots>(r: &Runner<'_, S>, modules: &[String]) -> Res<Replay> {
        let dir = std::env::var("FTA_VERIFY_IN").unwrap_or_else(|_| "verify_in".into());
        let p = Path::new(&dir).join("replay").join("truth").join(format!("seed{}.safetensors", r.seed));
        let truth = io::st_read(&p).map_err(|e| Error(format!("FTA_REPLAY_MODULES needs recorded boundary tensors: {e}")))?;
        Replay::build(&r.ctx, r.s(), r, modules, &truth)
    }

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
